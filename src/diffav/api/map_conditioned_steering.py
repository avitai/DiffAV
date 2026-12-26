"""Map-conditioned adversarial candidate spine over real validation scenes.

The offline counterpart to the test-time guidance loop: instead of steering a
single sample with x̂₀ guidance, draw a pool of full-scene rollouts from the
map-conditioned diffuser, rank them by the *same* grounded adversarial
victim-approach reward, gate feasibility on the scene's real road edges, and
emit reward-ranked chosen/rejected preference pairs for Diffusion-DPO.

Candidates are sampled and scored in the shared (world) frame — directly
comparable across agents and to the logged futures. The downstream DPO
log-probability re-projects the winning/losing sets into each agent's local
frame itself (:meth:`MapConditionedTrajectoryModel.denoising_log_prob`), so the
pairs stay world-frame here.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
from flax import nnx

from diffav.alignment.steering_spine import (
    adversarial_victim_reward,
    AdversarialRewardConfig,
    build_steering_pairs,
    CandidatePool,
)
from diffav.api.map_conditioned import MapConditionedTrajectoryModel
from diffav.core.geometry import RoadEdges, signed_distances_to_road_edges
from diffav.evaluation.map_conditioned_evaluator import ValidationScene
from diffav.models.trajectory_diffusion import GuidanceSpec


@partial(nnx.jit, static_argnames=("num_sampling_steps", "ddim_eta"))
def _jit_sample_candidates(  # noqa: PLR0913
    model: MapConditionedTrajectoryModel,
    scene: dict[str, jax.Array],
    agent_rows: jax.Array,
    reference_pose: jax.Array,
    valid: jax.Array,
    keys: jax.Array,
    *,
    guidance: GuidanceSpec | None = None,
    num_sampling_steps: int | None = None,
    ddim_eta: float = 0.0,
) -> jax.Array:
    """Encode a scene once and draw K candidates under one cached compiled graph."""
    anchor, scene_tokens, scene_token_valid, scene_token_pose = model.encode_conditioning(
        scene, agent_rows, freeze_tokenizer=True
    )
    agent_valid_mask = jnp.any(valid.astype(bool), axis=-1)
    return jax.lax.stop_gradient(
        jax.vmap(
            lambda sample_key: (
                model.sample_given_conditioning(
                    anchor,
                    scene_tokens,
                    scene_token_valid,
                    reference_pose=reference_pose,
                    key=sample_key,
                    agent_valid_mask=agent_valid_mask,
                    scene_token_pose=scene_token_pose,
                    guidance=guidance,
                    num_sampling_steps=num_sampling_steps,
                    ddim_eta=ddim_eta,
                ).trajectories
            )
        )(keys)
    )


@partial(
    jax.jit,
    static_argnames=("config", "feasibility_threshold", "offroad_chunk_size"),
)
def _jit_score_scene_candidates(  # noqa: PLR0913
    candidates: jax.Array,
    valid: jax.Array,
    road_edges: RoadEdges,
    *,
    adversary_index: jax.Array,
    victim_index: jax.Array,
    config: AdversarialRewardConfig,
    feasibility_threshold: float,
    offroad_chunk_size: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compiled candidate scoring and off-road feasibility gating."""
    valid_agents = jnp.any(valid.astype(bool), axis=1)
    adversary_xy = candidates[:, adversary_index, :, :2]
    adversary_signed = jax.vmap(
        lambda pts: signed_distances_to_road_edges(pts, road_edges, chunk_size=offroad_chunk_size)
    )(adversary_xy)

    def score_one(candidate: jax.Array, signed_dist: jax.Array) -> jax.Array:
        return adversarial_victim_reward(
            candidate[..., :2],
            adversary_index=adversary_index,
            victim_index=victim_index,
            road_edges=road_edges,
            valid_agents=valid_agents,
            config=config,
            adversary_road_signed_distances=signed_dist,
        )

    rewards = jax.vmap(score_one)(candidates, adversary_signed)
    offroad_fraction = jnp.mean((adversary_signed > 0.0).astype(jnp.float32), axis=-1)
    finite = jnp.all(jnp.isfinite(candidates), axis=(-3, -2, -1)) & jnp.isfinite(rewards)
    feasible = (offroad_fraction <= feasibility_threshold) & finite
    return rewards, feasible, offroad_fraction


def sample_scene_candidates(  # noqa: PLR0913
    model: MapConditionedTrajectoryModel,
    scene: ValidationScene,
    *,
    num_candidates: int,
    guidance: GuidanceSpec | None = None,
    key: jax.Array,
    num_sampling_steps: int | None = None,
    ddim_eta: float = 0.0,
) -> jax.Array:
    """Draw a pool of full-scene rollouts from the map-conditioned diffuser.

    Tokenizes the scene once and shares that conditioning across all ``K``
    rollouts under ``nnx.jit`` (eliminating ``K``-fold redundant tokenizer work).
    Candidates are selection material only (``stop_gradient``): the steering
    gradient flows through the downstream DPO loss on the selected pairs.

    Args:
        model: The map-conditioned model to sample from.
        scene: The validation scene supplying the raw scene dict, anchor rows and
            per-agent reference pose.
        num_candidates: Candidates to draw (at least 2).
        guidance: Optional test-time x̂₀ guidance forwarded to the sampler.
        key: JAX random key.
        num_sampling_steps: Optional strided DDIM step count; ``None`` uses the
            full DDPM reverse schedule.
        ddim_eta: DDIM stochasticity in ``[0, 1]`` (``0.0`` = deterministic ODE).

    Returns:
        World-frame candidates, shape ``(num_candidates, num_agents,
        future_steps, 4)``.

    Raises:
        ValueError: If ``num_candidates`` < 2.
    """
    if num_candidates < 2:
        msg = f"num_candidates must be at least 2, got {num_candidates}"
        raise ValueError(msg)
    keys = jax.random.split(key, num_candidates)
    return _jit_sample_candidates(
        model,
        dict(scene.scene),
        scene.agent_rows,
        scene.reference_pose,
        scene.valid,
        keys,
        guidance=guidance,
        num_sampling_steps=num_sampling_steps,
        ddim_eta=ddim_eta,
    )


def score_scene_candidates(  # noqa: PLR0913
    candidates: jax.Array,
    *,
    adversary_index: int,
    victim_index: int,
    scene: ValidationScene,
    config: AdversarialRewardConfig,
    feasibility_threshold: float = 0.0,
    offroad_chunk_size: int | None = None,
) -> CandidatePool:
    """Score a candidate pool by the adversarial reward and gate feasibility.

    Ranking is by the grounded adversarial victim-approach reward alone (which
    already regularizes the adversary's off-road excursions and non-victim
    crowding internally) — a generic whole-scene safety reward is deliberately
    omitted because it would penalize the very adversary-to-victim approach being
    steered for. Feasibility gates on the *adversary's* off-road fraction against
    the scene's real road edges: the other agents follow the model's prior and
    must not disqualify a candidate.

    Args:
        candidates: World-frame candidates, shape ``(num_candidates, num_agents,
            future_steps, 4)``.
        adversary_index: Row of the steered adversary agent.
        victim_index: Row of the victim (target) agent.
        scene: The validation scene supplying the real road edges and validity.
        config: Adversarial reward weights.
        feasibility_threshold: Maximum allowed adversary off-road fraction.
        offroad_chunk_size: Optional polyline-chunk size bounding peak road-edge
            distance memory.

    Returns:
        A scored, feasibility-gated :class:`CandidatePool`.
    """
    rewards, feasible, offroad_fraction = _jit_score_scene_candidates(
        candidates,
        scene.valid,
        scene.road_edges,
        adversary_index=jnp.asarray(adversary_index, dtype=jnp.int32),
        victim_index=jnp.asarray(victim_index, dtype=jnp.int32),
        config=config,
        feasibility_threshold=feasibility_threshold,
        offroad_chunk_size=offroad_chunk_size,
    )

    return CandidatePool(
        trajectories=candidates,
        rewards=rewards,
        feasible=feasible,
        offroad_fraction=offroad_fraction,
    )


def build_scene_pairs(  # noqa: PLR0913
    model: MapConditionedTrajectoryModel,
    scene: ValidationScene,
    *,
    adversary_index: int,
    victim_index: int,
    num_candidates: int,
    selection_pressure: float,
    num_pairs: int,
    config: AdversarialRewardConfig,
    feasibility_threshold: float = 0.0,
    key: jax.Array,
    num_sampling_steps: int | None = None,
    ddim_eta: float = 0.0,
    offroad_chunk_size: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array] | None:
    """Sample, score and pair adversarial candidates for one scene.

    Composes :func:`sample_scene_candidates`, :func:`score_scene_candidates` and
    :func:`~diffav.alignment.steering_spine.build_steering_pairs` into the
    per-scene half of the ranked-DPO data pipeline. All pairs come from the same
    scene (they share ``model``/``scene``), so the downstream DPO loss conditions
    both branches on one encoded map.

    Args:
        model: The map-conditioned model to sample from.
        scene: The validation scene.
        adversary_index: Row of the steered adversary agent.
        victim_index: Row of the victim (target) agent.
        num_candidates: Candidates to draw (at least 2).
        selection_pressure: α ∈ [0, 1]; 0 pairs randomly (the no-steering
            baseline), larger tightens the chosen set toward the reward extreme.
        num_pairs: Preference pairs to emit for this scene.
        config: Adversarial reward weights.
        feasibility_threshold: Maximum allowed adversary off-road fraction.
        key: JAX random key (split for sampling and pairing).
        num_sampling_steps: Optional strided DDIM step count; ``None`` uses the
            full DDPM reverse schedule.
        ddim_eta: DDIM stochasticity in ``[0, 1]`` (``0.0`` = deterministic ODE).
        offroad_chunk_size: Optional polyline-chunk size bounding peak road-edge
            distance memory.

    Returns:
        Tuple of (chosen ``(num_pairs, A, T, 4)``, rejected same shape, margins
        ``(num_pairs,)``) in the shared frame, or ``None`` when no valid pairing
        exists (e.g. no feasible candidate).
    """
    sample_key, pair_key = jax.random.split(key)
    candidates = sample_scene_candidates(
        model,
        scene,
        num_candidates=num_candidates,
        key=sample_key,
        num_sampling_steps=num_sampling_steps,
        ddim_eta=ddim_eta,
    )
    pool = score_scene_candidates(
        candidates,
        adversary_index=adversary_index,
        victim_index=victim_index,
        scene=scene,
        config=config,
        feasibility_threshold=feasibility_threshold,
        offroad_chunk_size=offroad_chunk_size,
    )
    return build_steering_pairs(
        pool,
        selection_pressure=selection_pressure,
        num_pairs=num_pairs,
        key=pair_key,
    )
