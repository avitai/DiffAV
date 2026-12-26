"""Measurement axes for adversarial scenarios over map-conditioned scenes.

The shared, library-grade metrics behind the Pillar B demonstrations: pick an
adversary/victim pair, then score a set of rollouts along the axes that define a
useful safety-critical scenario — how close the adversary comes to the victim
(adversariality), whether it stays drivable (feasibility), how realistic the
rollouts remain against the logged scenario (the WOSAC metametric), and how much
the model still depends on the map (the map-sensitivity probe that guards the
freeze-vs-learnable ablation against reward-hacking).

Both the guidance sweep and the DPO ablation import these so the two
demonstrations report the same quantities computed the same way.
"""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
from substrax.math import safe_norm

from diffav.alignment.steering_spine import candidate_offroad_fractions
from diffav.api.map_conditioned import MapConditionedTrajectoryModel
from diffav.api.map_conditioned_steering import sample_scene_candidates
from diffav.core.constants import ROADGRAPH_VALID
from diffav.evaluation.map_conditioned_evaluator import ValidationScene
from diffav.evaluation.wosac_metametric import (
    compute_metametric_features,
    MetametricFeatures,
    sim_validity_from_log,
    WosacMetametric,
)


def select_adversary_victim(scene: ValidationScene) -> tuple[int, int] | None:
    """Choose the victim and its nearest adversary for a scene.

    The victim is the first ``tracks_to_predict`` agent with a valid future; the
    adversary is the nearest other agent (by current-pose distance) that also has
    a valid future.

    Args:
        scene: The validation scene.

    Returns:
        ``(adversary_index, victim_index)`` or ``None`` when no such pair exists.
    """
    usable = np.asarray(jnp.any(scene.valid.astype(bool), axis=1))
    tracks = np.asarray(scene.tracks_to_predict) & usable
    if not bool(tracks.any()):
        return None
    victim_index = int(np.argmax(tracks))
    positions = np.asarray(scene.reference_pose)[:, :2]
    distances = np.linalg.norm(positions - positions[victim_index], axis=1)
    distances[victim_index] = np.inf
    distances[~usable] = np.inf
    if not np.isfinite(distances).any():
        return None
    return int(np.argmin(distances)), victim_index


def victim_min_distance(rollouts: jax.Array, adversary_index: int, victim_index: int) -> float:
    """Mean-over-rollouts minimum-over-time adversary-to-victim distance (m)."""
    adversary = rollouts[:, adversary_index, :, :2]
    victim = rollouts[:, victim_index, :, :2]
    per_step = safe_norm(adversary - victim, axis=-1)
    return float(jnp.mean(jnp.min(per_step, axis=1)))


def adversary_offroad_fraction(
    rollouts: jax.Array,
    adversary_index: int,
    scene: ValidationScene,
    *,
    offroad_chunk_size: int | None = None,
) -> float:
    """Mean adversary off-road fraction against the scene's real road edges."""
    adversary = rollouts[:, adversary_index : adversary_index + 1, :, :]
    fractions = candidate_offroad_fractions(
        adversary, scene.road_edges, chunk_size=offroad_chunk_size
    )
    return float(jnp.mean(fractions))


def rollout_realism(
    rollouts: jax.Array, scene: ValidationScene, *, offroad_chunk_size: int
) -> float:
    """WOSAC normalized metametric of the rollouts against the logged scenario."""
    log_valid = scene.valid.astype(bool)
    sim_valid = sim_validity_from_log(log_valid)
    meta = scene.wosac_metadata

    def _features(trajs: jax.Array, valid_mask: jax.Array) -> MetametricFeatures:
        """Compute metametric features with optional WOSAC scene metadata."""
        return compute_metametric_features(
            trajs,
            valid_mask,
            scene.road_edges,
            offroad_chunk_size=offroad_chunk_size,
            box_dimensions=None if meta is None else meta.box_dimensions,
            box_heights=None if meta is None else meta.box_heights,
            object_types=None if meta is None else meta.object_types,
            history_trajectories=None if meta is None else meta.history_trajectories,
            history_z=None if meta is None else meta.history_z,
            future_z=None if meta is None else meta.future_z,
        )

    log_features = _features(scene.trajectories[jnp.newaxis], log_valid)
    sim_features = _features(rollouts, sim_valid)
    evaluated_agents = (
        (meta.is_sdc.astype(bool) | scene.tracks_to_predict.astype(bool))
        if (meta is not None and meta.is_sdc is not None)
        else None
    )
    return (
        WosacMetametric()
        .compute(log_features, sim_features, evaluated_agents=evaluated_agents)
        .normalized_metametric
    )


def map_zeroed_scene(scene: ValidationScene) -> ValidationScene:
    """Return a copy of ``scene`` whose road-graph is marked entirely invalid.

    Zeroing ``roadgraph_samples/valid`` masks every map token out of the
    tokenizer, so the diffuser conditions on the agents alone — the "no map"
    counterfactual for the map-sensitivity probe.

    Args:
        scene: The validation scene to blind to the map.

    Returns:
        A new :class:`ValidationScene` sharing everything but a map-zeroed scene
        dict.
    """
    zeroed = dict(scene.scene)
    rg_valid = zeroed[ROADGRAPH_VALID]
    zeroed[ROADGRAPH_VALID] = (
        jnp.zeros_like(rg_valid) if isinstance(rg_valid, jax.Array) else np.zeros_like(rg_valid)
    )
    return replace(scene, scene=zeroed)


def map_sensitivity(  # noqa: PLR0913
    model: MapConditionedTrajectoryModel,
    scene: ValidationScene,
    *,
    num_rollouts: int,
    key: jax.Array,
    num_sampling_steps: int | None = None,
    ddim_eta: float = 0.0,
) -> float:
    """Divergence between normal and map-zeroed rollouts — the map-integrity guard.

    Samples the same rollouts (shared keys) from the real scene and from its
    map-zeroed counterfactual and returns their mean per-position displacement. A
    model that genuinely conditions on the map diverges when the map is removed; a
    collapse toward zero after fine-tuning signals the map grounding was corrupted
    to satisfy the adversarial reward (reward-hacking).

    Args:
        model: The map-conditioned model.
        scene: The validation scene.
        num_rollouts: Rollouts to average over.
        key: JAX random key (shared across both scenes so only the map differs).
        num_sampling_steps: Optional strided DDIM step count; ``None`` uses the
            full DDPM reverse schedule.
        ddim_eta: DDIM stochasticity in ``[0, 1]`` (``0.0`` = deterministic ODE).

    Returns:
        Mean per-position displacement (m) between normal and map-zeroed rollouts.
    """
    normal = sample_scene_candidates(
        model,
        scene,
        num_candidates=num_rollouts,
        key=key,
        num_sampling_steps=num_sampling_steps,
        ddim_eta=ddim_eta,
    )
    zeroed = sample_scene_candidates(
        model,
        map_zeroed_scene(scene),
        num_candidates=num_rollouts,
        key=key,
        num_sampling_steps=num_sampling_steps,
        ddim_eta=ddim_eta,
    )
    displacement = safe_norm(normal[..., :2] - zeroed[..., :2], axis=-1)
    return float(jnp.mean(displacement))
