"""Representative-mode clustering and probability estimation over trajectory rollouts.

Multi-agent generative trajectory models report ``minADE_K``, ``minFDE_K``,
``MR``, and ``mAP`` by drawing many rollouts (e.g. 32--64) and condensing them
into ``K`` representative modes with calibrated mode probabilities
(MotionDiffuser iterative/k-means aggregation, MTR/EDA length-adaptive NMS).

This module implements a pure-JAX, deterministic two-stage reducer built on
``jax.lax.scan`` (zero Python-unrolled loops in XLA, full ``jit``/``vmap``
compatibility):

1. **Density-seeded basin discovery** with length-adaptive endpoint NMS radius
   (following the MTR / EDA length-scaled threshold ``[2.5, 3.5] m``) so dense
   behavioral basins are seeded first rather than sparse outliers, falling back
   to farthest-point dispersion without duplicate re-selection when fewer than
   ``K`` distinct basins exist.
2. **Lloyd k-means trajectory centroid refinement** over full ``(T, 2)`` paths
   (averaging heading via circular mean ``atan2(mean(sin), mean(cos))`` to avoid
   ``+/- pi`` branch-cut distortion) returning both refined mode centroids and
   normalized Voronoi cluster probabilities sorted descending by weight.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from substrax.math import safe_norm


# Length-adaptive endpoint NMS bounds (metres) following MTR / EDA.
_MIN_NMS_RADIUS_M = 2.5
_MAX_NMS_RADIUS_M = 3.5
_LOWER_LENGTH_M = 10.0
_UPPER_LENGTH_M = 50.0
_LENGTH_SCALAR = 1.5
_DEFAULT_KMEANS_ITERS = 10


def adaptive_nms_radius(trajectories: jax.Array) -> jax.Array:
    """Compute trajectory-length-adaptive NMS threshold in ``[2.5, 3.5] m``.

    Follows the MTR / EDA length-scaled endpoint NMS formula: faster, longer
    trajectories tolerate larger endpoint spread before counting as distinct
    behavioral modes.

    Args:
        trajectories: Trajectory samples for one agent, shape
            ``(num_rollouts, future_steps, >=2)``.

    Returns:
        Scalar radius in metres, dtype matching ``trajectories``.
    """
    xy = trajectories[..., :2]
    if xy.shape[-2] < 2:
        return jnp.asarray(_MIN_NMS_RADIUS_M, dtype=xy.dtype)
    step_lengths = safe_norm(xy[:, 1:, :] - xy[:, :-1, :], axis=-1)
    path_lengths = jnp.sum(step_lengths, axis=-1)
    ref_length = jnp.median(path_lengths)
    scaled = _MIN_NMS_RADIUS_M + _LENGTH_SCALAR * (
        (ref_length - _LOWER_LENGTH_M) / (_UPPER_LENGTH_M - _LOWER_LENGTH_M)
    )
    return jnp.clip(
        scaled,
        jnp.asarray(_MIN_NMS_RADIUS_M, dtype=xy.dtype),
        jnp.asarray(_MAX_NMS_RADIUS_M, dtype=xy.dtype),
    )


def _seed_mode_indices(
    endpoints: jax.Array,
    num_modes: int,
    radius: jax.Array,
) -> jax.Array:
    """Select ``num_modes`` distinct initial mode indices via density-NMS + dispersion."""
    num_rollouts = endpoints.shape[0]
    dtype = endpoints.dtype
    distances = safe_norm(endpoints[:, None, :] - endpoints[None, :, :], axis=-1)  # (N, N)
    within = distances < radius  # (N, N) bool
    density = jnp.sum(within.astype(dtype), axis=-1)  # (N,)

    def step(
        carry: tuple[jax.Array, jax.Array, jax.Array],
        _: None,
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], jax.Array]:
        """Select the next highest-density uncovered rollout or farthest dispersion seed."""
        picked, covered, min_dist = carry
        has_uncovered = jnp.any(~covered)
        density_scores = jnp.where(~covered & ~picked, density, jnp.asarray(-1.0, dtype=dtype))
        spread_scores = jnp.where(~picked, min_dist, jnp.asarray(-1.0, dtype=dtype))
        scores = jnp.where(has_uncovered, density_scores, spread_scores)
        idx = jnp.argmax(scores)
        picked_next = picked.at[idx].set(True)
        covered_next = covered | within[idx]
        min_dist_next = jnp.minimum(min_dist, distances[idx])
        return (picked_next, covered_next, min_dist_next), idx

    init_picked = jnp.zeros((num_rollouts,), dtype=bool)
    init_covered = jnp.zeros((num_rollouts,), dtype=bool)
    init_min_dist = jnp.full((num_rollouts,), jnp.inf, dtype=dtype)
    _, indices = jax.lax.scan(
        step,
        (init_picked, init_covered, init_min_dist),
        xs=None,
        length=num_modes,
    )
    return indices


def _average_cluster_trajectories(
    rollouts: jax.Array,
    assignments: jax.Array,
    prev_centroids: jax.Array,
    num_modes: int,
) -> tuple[jax.Array, jax.Array]:
    """Compute per-cluster centroid trajectories with circular heading mean."""
    dtype = rollouts.dtype
    one_hot = jax.nn.one_hot(assignments, num_modes, dtype=dtype)  # (N, K)
    counts = jnp.sum(one_hot, axis=0)  # (K,)
    safe_counts = jnp.maximum(counts, jnp.asarray(1.0, dtype=dtype))
    weights = one_hot / safe_counts[None, :]  # (N, K)

    linear_mean = jnp.einsum("nk,ntd->ktd", weights, rollouts)
    if rollouts.shape[-1] >= 3:
        sin_mean = jnp.einsum("nk,nt->kt", weights, jnp.sin(rollouts[..., 2]))
        cos_mean = jnp.einsum("nk,nt->kt", weights, jnp.cos(rollouts[..., 2]))
        circular_heading = jnp.arctan2(sin_mean, cos_mean)
        linear_mean = linear_mean.at[..., 2].set(circular_heading)

    non_empty = (counts > 0.0)[:, None, None]
    centroids = jnp.where(non_empty, linear_mean, prev_centroids)
    return centroids, counts


def _cluster_single_agent(
    agent_rollouts: jax.Array,
    num_modes: int,
    nms_radius: float | None,
    num_kmeans_iters: int,
) -> tuple[jax.Array, jax.Array]:
    """Cluster one agent's rollouts into ``(K, T, D)`` centroids and ``(K,)`` probs."""
    dtype = agent_rollouts.dtype
    num_rollouts = agent_rollouts.shape[0]
    radius = (
        adaptive_nms_radius(agent_rollouts)
        if nms_radius is None
        else jnp.asarray(nms_radius, dtype=dtype)
    )
    seed_indices = _seed_mode_indices(agent_rollouts[:, -1, :2], num_modes, radius)
    centroids = agent_rollouts[seed_indices]  # (K, T, D)

    rollout_xy = agent_rollouts[..., :2]  # (N, T, 2)

    def _assign(cur_centroids: jax.Array) -> jax.Array:
        """Assign each rollout to its nearest trajectory centroid by MSE."""
        diff = rollout_xy[:, None, :, :] - cur_centroids[None, :, :, :2]  # (N, K, T, 2)
        sq_dist = jnp.mean(jnp.sum(diff * diff, axis=-1), axis=-1)  # (N, K)
        return jnp.argmin(sq_dist, axis=-1)  # (N,)

    if num_kmeans_iters > 0:

        def lloyd_step(cur_centroids: jax.Array, _unused: None) -> tuple[jax.Array, None]:
            """Run one Lloyd assignment and centroid averaging iteration."""
            assignments = _assign(cur_centroids)
            next_centroids, _counts = _average_cluster_trajectories(
                agent_rollouts, assignments, cur_centroids, num_modes
            )
            return next_centroids, None

        centroids, _ = jax.lax.scan(lloyd_step, centroids, xs=None, length=num_kmeans_iters)

    final_assignments = _assign(centroids)
    final_counts = jnp.sum(jax.nn.one_hot(final_assignments, num_modes, dtype=dtype), axis=0)
    probs = final_counts / jnp.asarray(num_rollouts, dtype=dtype)
    order = jnp.argsort(-probs, stable=True)
    return centroids[order], probs[order]


def select_representative_modes_with_probs(
    rollouts: jax.Array,
    num_modes: int,
    *,
    nms_radius: float | None = None,
    num_kmeans_iters: int = _DEFAULT_KMEANS_ITERS,
) -> tuple[jax.Array, jax.Array]:
    """Cluster oversampled rollouts into ``K`` representative modes and probabilities.

    Args:
        rollouts: Sampled rollouts, shape ``(num_rollouts, num_agents,
            future_steps, state_dim)``.
        num_modes: Number of representative modes ``K`` to extract (clamped to
            ``num_rollouts``).
        nms_radius: Optional fixed endpoint NMS seeding radius in metres. When
            ``None`` (default), uses :func:`adaptive_nms_radius`.
        num_kmeans_iters: Number of ``lax.scan`` Lloyd k-means refinement
            iterations over full ``(T, 2)`` trajectories (``0`` returns the
            unrefined density-NMS medoids with Voronoi probabilities).

    Returns:
        Tuple ``(modes, probs)`` where ``modes`` has shape
        ``(min(num_modes, num_rollouts), num_agents, future_steps, state_dim)``
        and ``probs`` has shape ``(min(num_modes, num_rollouts), num_agents)``
        summing to ``1.0`` per agent, sorted descending by mode probability.

    Raises:
        ValueError: If ``num_modes <= 0``, ``nms_radius <= 0``, or
            ``num_kmeans_iters < 0``.
    """
    if num_modes <= 0:
        msg = f"num_modes must be positive, got {num_modes}"
        raise ValueError(msg)
    if nms_radius is not None and nms_radius <= 0.0:
        msg = f"nms_radius must be positive, got {nms_radius}"
        raise ValueError(msg)
    if num_kmeans_iters < 0:
        msg = f"num_kmeans_iters must be non-negative, got {num_kmeans_iters}"
        raise ValueError(msg)

    modes = min(num_modes, rollouts.shape[0])
    per_agent = jnp.swapaxes(rollouts, 0, 1)  # (A, N, T, D)
    centroids, probs = jax.vmap(
        lambda r: _cluster_single_agent(r, modes, nms_radius, num_kmeans_iters)
    )(per_agent)  # (A, K, T, D), (A, K)
    return jnp.swapaxes(centroids, 0, 1), jnp.swapaxes(probs, 0, 1)


def select_representative_modes(
    rollouts: jax.Array,
    num_modes: int,
    *,
    nms_radius: float | None = None,
    num_kmeans_iters: int = _DEFAULT_KMEANS_ITERS,
) -> jax.Array:
    """Cluster oversampled rollouts into ``K`` representative trajectory modes.

    Convenience wrapper around :func:`select_representative_modes_with_probs`
    returning only the mode trajectories.

    Args:
        rollouts: Sampled rollouts, shape ``(num_rollouts, num_agents,
            future_steps, state_dim)``.
        num_modes: Number of representative modes ``K`` to keep. Clamped to the
            available rollout count.
        nms_radius: Optional fixed endpoint NMS seeding radius in metres;
            defaults to :func:`adaptive_nms_radius`.
        num_kmeans_iters: Number of Lloyd trajectory refinement iterations.

    Returns:
        Refined mode trajectories, shape ``(min(num_modes, num_rollouts),
        num_agents, future_steps, state_dim)``.

    Raises:
        ValueError: If ``num_modes <= 0``, ``nms_radius <= 0``, or
            ``num_kmeans_iters < 0``.
    """
    modes, _ = select_representative_modes_with_probs(
        rollouts,
        num_modes,
        nms_radius=nms_radius,
        num_kmeans_iters=num_kmeans_iters,
    )
    return modes
