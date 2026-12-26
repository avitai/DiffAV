"""Held-out validation evaluator for the map-conditioned trajectory model.

Samples rollouts from a map-conditioned model over prepared validation scenes
and scores them against the logged futures with the metrics that reveal whether
physics training helps: the minimum ADE over K samples, the exact WOSAC
off-road rate (memory-bounded), and the bicycle kinematic residual. Reuses the
shared metrics, geometry, and kinematics primitives; only the sampling seam is
new, and it is a structural :class:`Protocol` so this module does not depend on
the ``api`` layer.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
from flax import nnx
from substrax.solver import nan_when_false

from diffav.core.config import validate_positive_int
from diffav.core.geometry import RoadEdges
from diffav.core.types import TrajectoryPrediction
from diffav.evaluation.clustering import select_representative_modes
from diffav.evaluation.metrics import (
    benchmark_min_ade,
    min_fde,
    miss_rate,
    offroad_rate,
)
from diffav.physics.kinematics import BicycleModelConfig, BicycleModelConstraint


@runtime_checkable
class MapConditionedSampler(Protocol):
    """Consumer-side protocol for the evaluator's model seam.

    ``MapConditionedTrajectoryModel`` satisfies it structurally.
    """

    def sample(
        self,
        scene: Mapping[str, Any],
        agent_rows: jax.Array,
        *,
        reference_pose: jax.Array,
        key: jax.Array,
    ) -> TrajectoryPrediction:
        """Sample trajectories for the selected agents conditioned on the map."""
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class WosacSceneMetadata:
    """Optional WOSAC 2025 per-scene metadata for full 10-feature realism scoring.

    Attributes:
        history_trajectories: Logged history ``(num_agents, history_steps, 4)``
            in the shared frame for left-edge-continuous kinematic scoring.
        history_z: Ego-centered history elevation ``(num_agents, history_steps)``.
        future_z: Ego-centered future elevation ``(num_agents, future_steps)``.
        box_dimensions: Per-agent ``[length, width]`` ``(num_agents, 2)``.
        box_heights: Per-agent box heights ``(num_agents,)``.
        object_types: Integer WOD object types ``(num_agents,)``.
        is_sdc: Boolean ``(num_agents,)`` flag identifying the SDC.
    """

    history_trajectories: jax.Array | None = None
    history_z: jax.Array | None = None
    future_z: jax.Array | None = None
    box_dimensions: jax.Array | None = None
    box_heights: jax.Array | None = None
    object_types: jax.Array | None = None
    is_sdc: jax.Array | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ValidationScene:
    """One prepared held-out validation scene.

    Attributes:
        scene: Raw WOD scenario dict carrying the tokenizer keys.
        trajectories: Logged futures, shape ``(num_agents, future_steps, 4)``.
        agent_rows: Anchor-row indices for the agents to generate, ``(num_agents,)``.
        valid: Per-step validity, shape ``(num_agents, future_steps)``.
        tracks_to_predict: Per-agent benchmark flag, ``(num_agents,)`` bool — the
            agents scored for minADE (the WOMD ``tracks_to_predict`` subset, all
            valid at the current step). Off-road and kinematic metrics still cover
            every valid agent.
        reference_pose: Per-agent current pose, ``(num_agents, 3)``, defining each
            agent's local frame (passed to the sampler so its output returns in
            the shared frame).
        road_edges: Full-resolution per-scene road edges (uncapped).
        wosac_metadata: Optional :class:`WosacSceneMetadata` carrying history,
            3D elevation, box geometry, object types, and SDC flags for WOSAC
            2025 scoring.
    """

    scene: Mapping[str, Any]
    trajectories: jax.Array
    agent_rows: jax.Array
    valid: jax.Array
    tracks_to_predict: jax.Array
    reference_pose: jax.Array
    road_edges: RoadEdges
    wosac_metadata: WosacSceneMetadata | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ValidationEvalConfig:
    """Configuration for the held-out validation evaluation.

    Attributes:
        num_rollouts: Number of rollouts sampled per scene. With ``num_modes``
            set this is the oversample count ``N`` (SOTA draws 32-64); otherwise
            it is the ``K`` scored directly.
        num_modes: When set, reduce the ``num_rollouts`` samples to this many
            density-weighted representative modes before scoring, so the metrics
            are the SOTA oversample-and-cluster ``minADE_K`` rather than a raw
            best-of-K. ``None`` (default) scores all rollouts.
        offroad_chunk_size: Polyline-chunk size bounding the off-road distance
            memory (see :func:`~diffav.evaluation.metrics.offroad_rate`).
        num_sampling_steps: Optional strided DDIM step count; ``None`` runs the
            full DDPM reverse schedule.
        ddim_eta: DDIM stochasticity in ``[0, 1]`` (``0.0`` uses the
            deterministic probability-flow ODE fast path).
    """

    num_rollouts: int = 6
    num_modes: int | None = None
    offroad_chunk_size: int | None = 8
    num_sampling_steps: int | None = None
    ddim_eta: float = 0.0

    def __post_init__(self) -> None:
        """Validate sampling step count and DDIM stochasticity bounds."""
        if self.num_sampling_steps is not None:
            validate_positive_int("num_sampling_steps", self.num_sampling_steps)
        if not (math.isfinite(self.ddim_eta) and 0.0 <= self.ddim_eta <= 1.0):
            msg = f"ddim_eta must be in [0, 1], got {self.ddim_eta}"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True, kw_only=True)
class ValidationMetrics:
    """Aggregated held-out validation metrics.

    Attributes:
        min_ade: Mean over scenes of the per-scene minimum ADE (over K samples,
            averaged across the tracks_to_predict agents).
        offroad_rate: Mean off-road rate over scenes.
        kinematic_residual: Mean bicycle kinematic residual over scenes.
        num_scenes: Number of scenes scored.
        min_fde: Mean over scenes of the per-scene minimum FDE across the
            ``tracks_to_predict`` agents.
        miss_rate: Mean over scenes of the 2.0 m miss rate across the
            ``tracks_to_predict`` agents.
    """

    min_ade: float
    offroad_rate: float
    kinematic_residual: float
    num_scenes: int
    min_fde: float = float("nan")
    miss_rate: float = float("nan")


def _masked_agent_mean(values: jax.Array, mask: jax.Array) -> jax.Array:
    """Mean of ``values`` over ``mask`` returning ``NaN`` when no entry is active."""
    count = jnp.sum(mask.astype(values.dtype))
    safe = jnp.where(mask, values, 0.0)
    return nan_when_false(count > 0.0, jnp.sum(safe) / jnp.maximum(count, 1.0))


def _scene_metrics(
    rollouts: jax.Array,
    trajectories: jax.Array,
    valid: jax.Array,
    tracks_to_predict: jax.Array,
    road_edges: RoadEdges,
    bicycle: BicycleModelConstraint,
    chunk_size: int | None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Score one scene's rollouts, keeping every metric on-device.

    Returns device scalars (no host sync) so the batched evaluator can ``vmap``
    this over the whole validation set and realize the aggregates in a single
    transfer. The WOMD-style minADE (2 Hz subsample, mean over the 3/5/8 s
    horizons), minFDE, and 2.0 m miss rate are taken per agent over the K
    rollouts, then averaged across the ``tracks_to_predict`` agents.

    Args:
        rollouts: Sampled rollouts, ``(num_rollouts, num_agents, future_steps, >=2)``.
        trajectories: Logged futures, ``(num_agents, future_steps, >=2)``.
        valid: Per-step validity, ``(num_agents, future_steps)``.
        tracks_to_predict: Per-agent minADE scoring mask, ``(num_agents,)`` bool.
        road_edges: Per-scene road edges.
        bicycle: Bicycle kinematic constraint.
        chunk_size: Polyline-chunk size bounding the off-road distance memory.

    Returns:
        ``(min_ade, offroad_rate, kinematic_residual, min_fde, miss_rate)`` as
        device scalars.
    """
    rollout_xy = rollouts[..., :2]
    gt_xy = trajectories[..., :2]
    per_agent_min_ade = jax.vmap(benchmark_min_ade, in_axes=(1, 0, 0))(rollout_xy, gt_xy, valid)
    per_agent_min_fde = jax.vmap(min_fde, in_axes=(1, 0, 0))(rollout_xy, gt_xy, valid)
    per_agent_mr = jax.vmap(
        lambda pred_k, gt, v: miss_rate(pred_k, gt, v, threshold=2.0), in_axes=(1, 0, 0)
    )(rollout_xy, gt_xy, valid)

    agent_active = jnp.any(valid, axis=-1) & tracks_to_predict
    scene_min_ade = _masked_agent_mean(
        per_agent_min_ade, agent_active & jnp.isfinite(per_agent_min_ade)
    )
    scene_min_fde = _masked_agent_mean(
        per_agent_min_fde, agent_active & jnp.isfinite(per_agent_min_fde)
    )
    scene_mr = _masked_agent_mean(per_agent_mr, agent_active & jnp.isfinite(per_agent_mr))
    scene_offroad = offroad_rate(rollouts, road_edges, valid, chunk_size=chunk_size)
    scene_kinematic = jnp.mean(
        jax.vmap(lambda rollout: bicycle.compute_residuals(rollout, valid))(rollouts)
    )
    return scene_min_ade, scene_offroad, scene_kinematic, scene_min_fde, scene_mr


@partial(jax.jit, static_argnames=("num_modes", "bicycle_config", "chunk_size"))
def _jit_score_single_scene(
    rollouts: jax.Array,
    trajectories: jax.Array,
    valid: jax.Array,
    tracks_to_predict: jax.Array,
    road_edges: RoadEdges,
    *,
    num_modes: int | None,
    bicycle_config: BicycleModelConfig,
    chunk_size: int | None,
) -> jax.Array:
    """Select optional modes and score one scene in a single compiled XLA graph."""
    if num_modes is not None:
        rollouts = select_representative_modes(rollouts, num_modes)
    bicycle = BicycleModelConstraint(bicycle_config)
    scene_min_ade, scene_offroad, scene_kinematic, scene_min_fde, scene_mr = _scene_metrics(
        rollouts, trajectories, valid, tracks_to_predict, road_edges, bicycle, chunk_size
    )
    return jnp.stack([scene_min_ade, scene_offroad, scene_kinematic, scene_min_fde, scene_mr])


@partial(jax.jit, static_argnames=("num_modes", "bicycle_config", "chunk_size"))
def _jit_score_batched_scenes(
    rollouts: jax.Array,
    trajectories: jax.Array,
    valid: jax.Array,
    tracks_to_predict: jax.Array,
    road_edges: RoadEdges,
    *,
    num_modes: int | None,
    bicycle_config: BicycleModelConfig,
    chunk_size: int | None,
) -> jax.Array:
    """Select optional modes and aggregate metrics across a scene batch under JIT."""
    if num_modes is not None:
        rollouts = jax.vmap(
            lambda scene_rollouts: select_representative_modes(scene_rollouts, num_modes)
        )(rollouts)
    bicycle = BicycleModelConstraint(bicycle_config)

    def _score_one(
        scene_rollouts: jax.Array,
        scene_traj: jax.Array,
        scene_valid: jax.Array,
        scene_tracks: jax.Array,
        scene_edges: RoadEdges,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        return _scene_metrics(
            scene_rollouts,
            scene_traj,
            scene_valid,
            scene_tracks,
            scene_edges,
            bicycle,
            chunk_size,
        )

    min_ades, offroads, kinematics, min_fdes, miss_rates = jax.vmap(_score_one)(
        rollouts, trajectories, valid, tracks_to_predict, road_edges
    )
    mean_min_ade = _masked_agent_mean(min_ades, jnp.isfinite(min_ades))
    mean_min_fde = _masked_agent_mean(min_fdes, jnp.isfinite(min_fdes))
    mean_miss_rate = _masked_agent_mean(miss_rates, jnp.isfinite(miss_rates))
    return jnp.stack(
        [mean_min_ade, jnp.mean(offroads), jnp.mean(kinematics), mean_min_fde, mean_miss_rate]
    )


@partial(nnx.jit, static_argnames=("num_sampling_steps", "ddim_eta"))
def _jit_sample_scene_rollouts(  # noqa: PLR0913
    model: Any,
    one_scene: Mapping[str, Any],
    rows: jax.Array,
    pose: jax.Array,
    valid: jax.Array,
    rollout_keys: jax.Array,
    *,
    num_sampling_steps: int | None = None,
    ddim_eta: float = 0.0,
) -> jax.Array:
    """Encode one scene once and vmap K rollouts under a single compiled XLA graph."""
    anchor, scene_tokens, scene_token_valid, scene_token_pose = model.encode_conditioning(
        one_scene, rows, freeze_tokenizer=True
    )
    agent_valid_mask = jnp.any(valid.astype(bool), axis=-1)
    return jax.vmap(
        lambda rollout_key: (
            model.sample_given_conditioning(
                anchor,
                scene_tokens,
                scene_token_valid,
                reference_pose=pose,
                key=rollout_key,
                agent_valid_mask=agent_valid_mask,
                scene_token_pose=scene_token_pose,
                num_sampling_steps=num_sampling_steps,
                ddim_eta=ddim_eta,
            ).trajectories
        )
    )(rollout_keys)


@partial(nnx.jit, static_argnames=("num_sampling_steps", "ddim_eta"))
def _jit_sample_batched_rollouts(  # noqa: PLR0913
    model: Any,
    scene_batch: Mapping[str, Any],
    agent_rows: jax.Array,
    reference_pose: jax.Array,
    valid: jax.Array,
    keys: jax.Array,
    *,
    num_sampling_steps: int | None = None,
    ddim_eta: float = 0.0,
) -> jax.Array:
    """Encode each scene in a batch once and sample K rollouts per scene under JIT."""

    def sample_one(
        one_scene: Mapping[str, Any],
        rows: jax.Array,
        pose: jax.Array,
        scene_valid: jax.Array,
        rollout_keys: jax.Array,
    ) -> jax.Array:
        """Encode one scene once and sample K rollouts from shared conditioning."""
        anchor, scene_tokens, scene_token_valid, scene_token_pose = model.encode_conditioning(
            one_scene, rows, freeze_tokenizer=True
        )
        agent_valid_mask = jnp.any(scene_valid.astype(bool), axis=-1)
        return jax.vmap(
            lambda rollout_key: (
                model.sample_given_conditioning(
                    anchor,
                    scene_tokens,
                    scene_token_valid,
                    reference_pose=pose,
                    key=rollout_key,
                    agent_valid_mask=agent_valid_mask,
                    scene_token_pose=scene_token_pose,
                    num_sampling_steps=num_sampling_steps,
                    ddim_eta=ddim_eta,
                ).trajectories
            )
        )(rollout_keys)

    return jax.vmap(sample_one)(scene_batch, agent_rows, reference_pose, valid, keys)


def _supports_shared_conditioning(model: object) -> bool:
    """Return True when ``model`` is an NNX module supporting single-encode sampling."""
    return (
        isinstance(model, nnx.Module)
        and hasattr(model, "encode_conditioning")
        and hasattr(model, "sample_given_conditioning")
    )


def _sample_batched_rollouts(  # noqa: PLR0913
    model: MapConditionedSampler,
    scene_batch: Mapping[str, Any],
    agent_rows: jax.Array,
    reference_pose: jax.Array,
    valid: jax.Array,
    keys: jax.Array,
    *,
    num_sampling_steps: int | None = None,
    ddim_eta: float = 0.0,
) -> jax.Array:
    """Sample K rollouts per scene via compiled single-encode path or fallback sampler."""
    if _supports_shared_conditioning(model):
        return _jit_sample_batched_rollouts(
            model,
            scene_batch,
            agent_rows,
            reference_pose,
            valid,
            keys,
            num_sampling_steps=num_sampling_steps,
            ddim_eta=ddim_eta,
        )

    def sample_scene(
        one_scene: Mapping[str, Any],
        rows: jax.Array,
        pose: jax.Array,
        rollout_keys: jax.Array,
    ) -> jax.Array:
        """Fallback per-scene sampler for custom MapConditionedSampler mocks."""
        return jax.vmap(
            lambda rollout_key: (
                model.sample(one_scene, rows, reference_pose=pose, key=rollout_key).trajectories
            )
        )(rollout_keys)

    return jax.vmap(sample_scene)(scene_batch, agent_rows, reference_pose, keys)


class MapConditionedEvaluator:
    """Scores a map-conditioned model's rollouts against logged validation scenes."""

    def __init__(self, config: ValidationEvalConfig | None = None) -> None:
        """Initialize the evaluator.

        Args:
            config: Evaluation configuration. Uses defaults if ``None``.
        """
        self._config = config or ValidationEvalConfig()
        self._bicycle_config = BicycleModelConfig()

    def evaluate_scene(
        self,
        model: MapConditionedSampler,
        scene: ValidationScene,
        *,
        key: jax.Array,
    ) -> tuple[float, float, float]:
        """Sample K rollouts and score one scene.

        Args:
            model: Map-conditioned sampler.
            scene: Prepared validation scene.
            key: JAX random key; split into one per rollout.

        Returns:
            ``(min_ade, offroad_rate, kinematic_residual)`` for the scene.
        """
        keys = jax.random.split(key, self._config.num_rollouts)
        if _supports_shared_conditioning(model):
            rollouts = _jit_sample_scene_rollouts(
                model,
                scene.scene,
                scene.agent_rows,
                scene.reference_pose,
                scene.valid,
                keys,
                num_sampling_steps=self._config.num_sampling_steps,
                ddim_eta=self._config.ddim_eta,
            )
        else:
            rollouts = jax.vmap(
                lambda rollout_key: (
                    model.sample(
                        scene.scene,
                        scene.agent_rows,
                        reference_pose=scene.reference_pose,
                        key=rollout_key,
                    ).trajectories
                )
            )(keys)  # (num_rollouts, num_agents, future_steps, 4)
        metrics = jax.device_get(
            _jit_score_single_scene(
                rollouts,
                scene.trajectories,
                scene.valid,
                scene.tracks_to_predict,
                scene.road_edges,
                num_modes=self._config.num_modes,
                bicycle_config=self._bicycle_config,
                chunk_size=self._config.offroad_chunk_size,
            )
        )
        return float(metrics[0]), float(metrics[1]), float(metrics[2])

    def evaluate(
        self,
        model: MapConditionedSampler,
        scenes: Iterable[ValidationScene],
        *,
        key: jax.Array,
    ) -> ValidationMetrics:
        """Aggregate per-scene metrics over the validation set in one device pass.

        The scenes are stacked along a leading axis (this requires uniform
        shapes, including fixed-shape road edges) so the ``K`` rollouts sample in
        a single ``num_scenes * K``-batched reverse-diffusion pass rather than a
        per-scene Python loop, and every metric reduces on-device with a single
        host transfer at the end. This keeps the accelerator saturated during
        evaluation instead of stalling on a per-scene host sync each iteration.

        Args:
            model: Map-conditioned sampler.
            scenes: Iterable of prepared validation scenes with uniform shapes.
            key: JAX random key; split into one per (scene, rollout).

        Returns:
            The scene-averaged :class:`ValidationMetrics`.
        """
        scene_list = list(scenes)
        num_scenes = len(scene_list)
        if num_scenes == 0:
            return ValidationMetrics(
                min_ade=0.0, offroad_rate=0.0, kinematic_residual=0.0, num_scenes=0
            )

        stack = lambda *arrays: jnp.stack(arrays)  # noqa: E731
        scene_batch = jax.tree_util.tree_map(stack, *[dict(scene.scene) for scene in scene_list])
        road_edges = jax.tree_util.tree_map(stack, *[scene.road_edges for scene in scene_list])
        trajectories = jnp.stack([scene.trajectories for scene in scene_list])
        agent_rows = jnp.stack([scene.agent_rows for scene in scene_list])
        valid = jnp.stack([scene.valid for scene in scene_list])
        tracks_to_predict = jnp.stack([scene.tracks_to_predict for scene in scene_list])
        reference_pose = jnp.stack([scene.reference_pose for scene in scene_list])

        num_rollouts = self._config.num_rollouts
        keys = jax.random.split(key, num_scenes * num_rollouts).reshape(num_scenes, num_rollouts)

        rollouts = _sample_batched_rollouts(
            model,
            scene_batch,
            agent_rows,
            reference_pose,
            valid,
            keys,
            num_sampling_steps=self._config.num_sampling_steps,
            ddim_eta=self._config.ddim_eta,
        )
        means = jax.device_get(
            _jit_score_batched_scenes(
                rollouts,
                trajectories,
                valid,
                tracks_to_predict,
                road_edges,
                num_modes=self._config.num_modes,
                bicycle_config=self._bicycle_config,
                chunk_size=self._config.offroad_chunk_size,
            )
        )
        return ValidationMetrics(
            min_ade=float(means[0]),
            offroad_rate=float(means[1]),
            kinematic_residual=float(means[2]),
            num_scenes=num_scenes,
            min_fde=float(means[3]),
            miss_rate=float(means[4]),
        )
