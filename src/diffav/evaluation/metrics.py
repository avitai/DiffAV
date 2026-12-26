"""JAX-native motion prediction and sim-agent evaluation metrics.

Implements motion prediction metrics (ADE, FDE, minADE, minFDE, miss rate,
mAP) and sim-agent realism proxies in pure JAX. Input shapes follow the
``waymo_open_dataset`` ``get_motion_metric_ops`` convention, but the
definitions are deliberate simplifications: miss rate and mAP use a single
Euclidean final-displacement threshold rather than WOD's speed-scaled
lateral/longitudinal criteria, and the sim-agent scores are
envelope-feasibility rates rather than WOSAC's histogram log-likelihoods.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
from calibrax.metrics.functional.classification import average_precision
from substrax.math import safe_norm
from substrax.solver import nan_when_false

from diffav.core.constants import WOSAC_2025_KINEMATIC_ENVELOPE
from diffav.core.geometry import RoadEdges, signed_distances_to_road_edges
from diffav.core.masks import to_bool_mask
from diffav.physics.kinematics import compute_kinematic_features


logger = logging.getLogger(__name__)

# Zero-based object type codes used by MotionMetrics (WOD ``state/type`` minus 1).
# WOD TFRecords store 1=VEHICLE, 2=PEDESTRIAN, 3=CYCLIST; use
# :func:`wod_object_type_to_motion_index` to convert raw WOD ``state/type`` arrays.
_VEHICLE_TYPE = 0
_PEDESTRIAN_TYPE = 1
_CYCLIST_TYPE = 2
_TYPE_NAMES: dict[int, str] = {
    _VEHICLE_TYPE: "VEHICLE",
    _PEDESTRIAN_TYPE: "PEDESTRIAN",
    _CYCLIST_TYPE: "CYCLIST",
}


def wod_object_type_to_motion_index(wod_object_type: jax.Array) -> jax.Array:
    """Convert raw WOD ``state/type`` codes (1/2/3) to 0-based ``MotionMetrics`` indices.

    Args:
        wod_object_type: Raw WOD object type tensor (``1=VEHICLE``, ``2=PEDESTRIAN``,
            ``3=CYCLIST``; ``0=UNSET`` and ``4=OTHER`` map outside ``[0, 2]`` and are
            excluded by ``MotionMetrics``).

    Returns:
        ``int32`` tensor shifted by ``-1`` for :class:`MotionMetrics`.
    """
    return jnp.asarray(wod_object_type, dtype=jnp.int32) - jnp.int32(1)


def ade(pred: jax.Array, gt: jax.Array, valid: jax.Array) -> jax.Array:
    """Average Displacement Error over valid timesteps.

    Args:
        pred: Predicted trajectory, shape (T, 2).
        gt: Ground truth trajectory, shape (T, 2).
        valid: Boolean validity mask, shape (T,).

    Returns:
        Scalar ADE value.
    """
    valid_bool = to_bool_mask(valid)
    safe_pred = jnp.where(valid_bool[:, jnp.newaxis], pred, 0.0)
    safe_gt = jnp.where(valid_bool[:, jnp.newaxis], gt, 0.0)
    dists = safe_norm(safe_pred - safe_gt, axis=-1)  # (T,)
    safe_dists = jnp.where(valid_bool, dists, 0.0)
    return jnp.sum(safe_dists) / jnp.maximum(jnp.sum(valid_bool.astype(dists.dtype)), 1.0)


def offroad_rate(
    rollouts: jax.Array,
    road_edges: RoadEdges,
    valid: jax.Array,
    *,
    chunk_size: int | None = None,
) -> jax.Array:
    """Fraction of valid agent-steps that are off-road (WOSAC definition).

    A position is off-road when its signed distance to the nearest oriented
    road edge is positive; the rate averages that indicator over the valid
    (rollout, agent, step) entries. Uses the exact WOSAC signed distance, so it
    matches the offline metric; ``chunk_size`` only bounds its memory.

    Args:
        rollouts: Rollouts, shape ``(num_rollouts, num_agents, num_steps,
            >=2)``; only the leading x, y are read.
        road_edges: Oriented road-edge polylines.
        valid: Per-step validity, shape ``(num_agents, num_steps)``, broadcast
            over rollouts.
        chunk_size: Optional polyline-chunk size bounding the closest-segment
            search memory (see
            :func:`~diffav.core.geometry.signed_distances_to_road_edges`).
            The rate is independent of it.

    Returns:
        Scalar off-road rate in ``[0, 1]``.
    """
    num_rollouts, num_agents, num_steps = rollouts.shape[:3]
    signed = signed_distances_to_road_edges(
        rollouts[..., :2], road_edges, chunk_size=chunk_size
    ).reshape(num_rollouts, num_agents, num_steps)
    offroad = signed > 0.0
    mask = jnp.broadcast_to(to_bool_mask(valid), offroad.shape)
    mask_f = mask.astype(signed.dtype)
    return jnp.sum((offroad & mask).astype(signed.dtype)) / jnp.maximum(
        jnp.sum(mask_f), jnp.asarray(1.0, dtype=signed.dtype)
    )


def fde(pred: jax.Array, gt: jax.Array, valid: jax.Array) -> jax.Array:
    """Final Displacement Error at the last valid timestep.

    The last valid index is located directly, so occlusion gaps in the
    validity mask are handled correctly.

    Args:
        pred: Predicted trajectory, shape (T, 2).
        gt: Ground truth trajectory, shape (T, 2).
        valid: Boolean validity mask, shape (T,).

    Returns:
        Scalar FDE value. Returns 0.0 if no valid timesteps.
    """
    valid_bool = to_bool_mask(valid)
    num_steps = valid_bool.shape[0]
    last_t = (num_steps - 1) - jnp.argmax(valid_bool[::-1])
    has_valid = jnp.any(valid_bool)
    safe_pred = jnp.where(has_valid, pred[last_t], 0.0)
    safe_gt = jnp.where(has_valid, gt[last_t], 0.0)
    return jnp.where(has_valid, safe_norm(safe_pred - safe_gt), jnp.asarray(0.0, dtype=pred.dtype))


def min_ade(pred_k: jax.Array, gt: jax.Array, valid: jax.Array) -> jax.Array:
    """Minimum ADE over K trajectory hypotheses.

    Args:
        pred_k: K predicted trajectories, shape (K, T, 2).
        gt: Ground truth trajectory, shape (T, 2).
        valid: Boolean validity mask, shape (T,).

    Returns:
        Scalar minADE value.
    """
    ade_per_k = jax.vmap(lambda p: ade(p, gt, valid))(pred_k)  # (K,)
    return jnp.min(ade_per_k)


def benchmark_min_ade(
    pred_k: jax.Array,
    gt: jax.Array,
    valid: jax.Array,
    *,
    sample_interval: int = 5,
    measurement_steps: tuple[int, ...] = (30, 50, 80),
) -> jax.Array:
    """WOMD-style minADE over K hypotheses.

    Matches the Waymo Open Motion metric aggregation rather than a dense
    single-horizon average: the trajectory is subsampled from the 10 Hz track
    rate to the 2 Hz prediction rate (``sample_interval=5``), the average
    displacement is measured up to each of the 3 s / 5 s / 8 s horizons
    (``measurement_steps`` in 10 Hz steps), the minimum over the K hypotheses is
    taken per horizon, and the three per-horizon minima are averaged. This is the
    number reported on the WOMD leaderboard (marginal). If the trajectory is
    shorter than ``sample_interval`` (e.g. a small test fixture), it falls back to
    a dense stride so the metric stays defined.

    Args:
        pred_k: K predicted trajectories, shape ``(K, T, 2)``.
        gt: Ground-truth trajectory, shape ``(T, 2)``.
        valid: Boolean per-step validity, shape ``(T,)``.
        sample_interval: 10 Hz-to-prediction-rate stride (5 gives 2 Hz).
        measurement_steps: Horizons in 10 Hz steps to average over (3/5/8 s).

    Returns:
        Scalar WOMD-style minADE.

    Raises:
        ValueError: If ``measurement_steps`` is empty.
    """
    if not measurement_steps:
        msg = "measurement_steps must be non-empty"
        raise ValueError(msg)
    num_steps = gt.shape[0]
    stride = sample_interval if sample_interval <= num_steps else 1
    sub = jnp.arange(stride - 1, num_steps, stride)  # subsampled step indices
    sub_valid_bool = to_bool_mask(valid[sub])  # (S,)
    safe_pred = jnp.where(sub_valid_bool[jnp.newaxis, :, jnp.newaxis], pred_k[:, sub, :], 0.0)
    safe_gt = jnp.where(sub_valid_bool[:, jnp.newaxis], gt[sub, :], 0.0)
    distances = safe_norm(safe_pred - safe_gt[jnp.newaxis], axis=-1)  # (K, S)
    dtype = distances.dtype
    horizon_min_ades = []
    horizon_active = []
    for step in measurement_steps:
        # Static horizon mask (no dynamic slicing): subsampled points at or before
        # the measurement step. Empty horizons are excluded from the average rather
        # than contributing fabricated 0.0 errors.
        h_mask = sub_valid_bool & (sub < step)  # (S,)
        h_count = jnp.sum(h_mask.astype(dtype))
        masked_dist = jnp.where(h_mask[jnp.newaxis, :], distances, 0.0)
        ade_per_k = jnp.sum(masked_dist, axis=-1) / jnp.maximum(h_count, 1.0)  # (K,)
        horizon_min_ades.append(jnp.min(ade_per_k))
        horizon_active.append(h_count > 0.0)
    mins = jnp.stack(horizon_min_ades)
    active = jnp.stack(horizon_active)
    active_count = jnp.sum(active.astype(dtype))
    active_sum = jnp.sum(jnp.where(active, mins, 0.0))
    return nan_when_false(active_count > 0.0, active_sum / jnp.maximum(active_count, 1.0))


def min_fde(pred_k: jax.Array, gt: jax.Array, valid: jax.Array) -> jax.Array:
    """Minimum FDE over K trajectory hypotheses.

    Args:
        pred_k: K predicted trajectories, shape (K, T, 2).
        gt: Ground truth trajectory, shape (T, 2).
        valid: Boolean validity mask, shape (T,).

    Returns:
        Scalar minFDE value.
    """
    fde_per_k = jax.vmap(lambda p: fde(p, gt, valid))(pred_k)  # (K,)
    return jnp.min(fde_per_k)


def miss_rate(
    pred_k: jax.Array,
    gt: jax.Array,
    valid: jax.Array,
    *,
    threshold: float,
) -> jax.Array:
    """Miss rate: 1.0 if minFDE exceeds threshold, else 0.0.

    Args:
        pred_k: K predicted trajectories, shape (K, T, 2).
        gt: Ground truth trajectory, shape (T, 2).
        valid: Boolean validity mask, shape (T,).
        threshold: Miss threshold in metres (WOD default: 2.0).

    Returns:
        Scalar 0.0 (hit) or 1.0 (miss).
    """
    return (min_fde(pred_k, gt, valid) > threshold).astype(jnp.float32)


def mean_average_precision(
    pred_k: jax.Array,
    scores_k: jax.Array,
    gt: jax.Array,
    valid: jax.Array,
    *,
    threshold: float = 2.0,
) -> jax.Array:
    """Mean Average Precision over K ranked hypotheses.

    Ranks hypotheses by score, computes precision at each rank,
    then averages precision at hit positions.

    Args:
        pred_k: K predicted trajectories, shape (K, T, 2).
        scores_k: Confidence scores per hypothesis, shape (K,).
        gt: Ground truth trajectory, shape (T, 2).
        valid: Boolean validity mask, shape (T,).
        threshold: Hit threshold in metres (default 2.0).

    Returns:
        Scalar mAP value in [0, 1].
    """
    fde_per_k = jax.vmap(lambda p: fde(p, gt, valid))(pred_k)  # (K,)
    hits = (fde_per_k <= threshold).astype(jnp.float32)  # (K,)
    return average_precision(scores_k, hits).astype(jnp.float32)


# ---------------------------------------------------------------------------
# MotionMetricsConfig + MotionMetrics
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class MotionMetricsConfig:
    """Configuration for WOD-compatible motion prediction metrics.

    Attributes:
        miss_rate_threshold: Displacement threshold for miss-rate (metres).
            WOD default is 2.0 m.
        top_k: Number of trajectory hypotheses per prediction group.
        num_future_steps: Prediction horizon length (WOD: 80 steps = 8 s).
    """

    miss_rate_threshold: float = 2.0
    top_k: int = 6
    num_future_steps: int = 80


_NUM_AGENT_TYPES = len(_TYPE_NAMES)


@partial(jax.jit, static_argnames=("threshold",))
def _jit_motion_metrics_by_type(
    pred_flat: jax.Array,
    scores_flat: jax.Array,
    gt_flat: jax.Array,
    valid_flat: jax.Array,
    obj_flat: jax.Array,
    *,
    threshold: float,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute static-shape per-agent-type motion metrics via ``segment_sum``."""
    per_ade = jax.vmap(min_ade)(pred_flat, gt_flat, valid_flat)
    per_fde = jax.vmap(min_fde)(pred_flat, gt_flat, valid_flat)
    per_miss = jax.vmap(lambda p, g, v: miss_rate(p, g, v, threshold=threshold))(
        pred_flat, gt_flat, valid_flat
    )
    per_map = jax.vmap(lambda p, s, g, v: mean_average_precision(p, s, g, v, threshold=threshold))(
        pred_flat, scores_flat, gt_flat, valid_flat
    )

    valid_type = (obj_flat >= 0) & (obj_flat < _NUM_AGENT_TYPES)
    seg_ids = jnp.where(valid_type, obj_flat.astype(jnp.int32), _NUM_AGENT_TYPES)
    num_segments = _NUM_AGENT_TYPES + 1
    ones = jnp.ones_like(per_ade)
    counts = jax.ops.segment_sum(ones, seg_ids, num_segments=num_segments)[:_NUM_AGENT_TYPES]
    denom = jnp.maximum(counts, 1.0)
    ade_means = (
        jax.ops.segment_sum(per_ade, seg_ids, num_segments=num_segments)[:_NUM_AGENT_TYPES] / denom
    )
    fde_means = (
        jax.ops.segment_sum(per_fde, seg_ids, num_segments=num_segments)[:_NUM_AGENT_TYPES] / denom
    )
    miss_means = (
        jax.ops.segment_sum(per_miss, seg_ids, num_segments=num_segments)[:_NUM_AGENT_TYPES] / denom
    )
    map_means = (
        jax.ops.segment_sum(per_map, seg_ids, num_segments=num_segments)[:_NUM_AGENT_TYPES] / denom
    )
    return counts, ade_means, fde_means, miss_means, map_means


class MotionMetrics:
    """Motion prediction evaluation metrics with WOD input shapes.

    Implements minADE, minFDE, miss rate, and mAP per agent type using the
    input shape convention of ``waymo_open_dataset``'s
    ``get_motion_metric_ops``. All computation is pure JAX. Miss rate and
    mAP use a single Euclidean final-displacement threshold
    (``miss_rate_threshold``) — a simplification of WOD's speed-scaled
    lateral/longitudinal criteria.
    """

    def __init__(self, config: MotionMetricsConfig) -> None:
        """Initialise MotionMetrics.

        Args:
            config: Metric configuration.
        """
        self._config = config

    def compute_with_counts(
        self,
        predictions: jax.Array,
        scores: jax.Array,
        ground_truth: jax.Array,
        ground_truth_is_valid: jax.Array,
        object_type: jax.Array,
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Compute motion metrics and per-type agent counts over a batch of scenarios.

        Args:
            predictions: Multi-hypothesis trajectory predictions, ``(B, M, K, N, T, 2)``.
            scores: Confidence scores per hypothesis, ``(B, M, K)``.
            ground_truth: Ground truth trajectories, ``(B, A, TG, 7)``.
            ground_truth_is_valid: Per-timestep validity mask, ``(B, A, TG)``.
            object_type: Integer agent type codes, ``(B, A)``.

        Returns:
            Tuple ``(results, type_counts)`` where ``results`` maps ``"TYPE/metric"``
            to float means and ``type_counts`` maps ``"TYPE"`` to the positive agent
            count contributing to each present breakdown.

        Raises:
            ValueError: If the ground-truth agent count does not equal ``M * N``.
        """
        b, m, k, n, t = predictions.shape[:5]
        num_ground_truth_agents = ground_truth.shape[1]
        if num_ground_truth_agents != m * n:
            msg = (
                f"ground_truth carries {num_ground_truth_agents} agents but "
                f"predictions imply {m} groups x {n} agents = {m * n}; the "
                "row-major group-to-agent correspondence requires A == M * N"
            )
            raise ValueError(msg)

        # Flatten (B, M, N) → single agent axis in row-major group order;
        # each agent has k hypotheses of t timesteps.
        num_agents = b * m * n
        tg = ground_truth.shape[2]
        use_t = min(t, tg)
        pred_flat = predictions.transpose(0, 1, 3, 2, 4, 5).reshape(num_agents, k, t, 2)
        pred_flat = pred_flat[:, :, :use_t, :]
        gt_flat = ground_truth[..., :2].reshape(num_agents, tg, 2)[:, :use_t, :]
        valid_flat = ground_truth_is_valid.reshape(num_agents, tg)[:, :use_t]
        obj_flat = object_type.reshape(num_agents)
        # Each agent in a group shares the group's hypothesis scores.
        scores_flat = jnp.broadcast_to(scores[:, :, jnp.newaxis, :], (b, m, n, k)).reshape(
            num_agents, k
        )

        threshold = self._config.miss_rate_threshold
        counts, ade_means, fde_means, miss_means, map_means = jax.device_get(
            _jit_motion_metrics_by_type(
                pred_flat, scores_flat, gt_flat, valid_flat, obj_flat, threshold=threshold
            )
        )
        results: dict[str, float] = {}
        type_counts: dict[str, float] = {}
        for type_id, type_name in _TYPE_NAMES.items():
            count_val = float(counts[type_id])
            if count_val <= 0.0:
                continue
            type_counts[type_name] = count_val
            results[f"{type_name}/minADE"] = float(ade_means[type_id])
            results[f"{type_name}/minFDE"] = float(fde_means[type_id])
            results[f"{type_name}/MissRate"] = float(miss_means[type_id])
            results[f"{type_name}/mAP"] = float(map_means[type_id])
        return results, type_counts

    def compute(
        self,
        predictions: jax.Array,
        scores: jax.Array,
        ground_truth: jax.Array,
        ground_truth_is_valid: jax.Array,
        object_type: jax.Array,
    ) -> dict[str, float]:
        """Compute motion metrics over a batch of scenarios.

        Input shapes mirror ``get_motion_metric_ops``:

        - predictions: ``(B, M, K, N, T, 2)``
        - scores: ``(B, M, K)``
        - ground_truth: ``(B, A, TG, 7)`` — last dim ``[x,y,len,wid,hdg,vx,vy]``
        - ground_truth_is_valid: ``(B, A, TG)``
        - object_type: ``(B, A)`` — 0=vehicle, 1=pedestrian, 2=cyclist

        Prediction groups map to ground-truth agents in row-major order:
        group ``m``, in-group agent ``n`` corresponds to ground-truth agent
        ``m * N + n``, so ``A`` must equal ``M * N``.

        Output keys match WOD breakdown names, e.g. ``"VEHICLE/minADE"``.

        Args:
            predictions: Multi-hypothesis trajectory predictions.
            scores: Confidence scores per hypothesis.
            ground_truth: Ground truth trajectories with full state.
            ground_truth_is_valid: Per-timestep validity mask.
            object_type: Integer agent type codes.

        Returns:
            Dict mapping ``"TYPE/metric"`` keys to float values.

        Raises:
            ValueError: If the ground-truth agent count does not equal
                ``M * N``.
        """
        results, _ = self.compute_with_counts(
            predictions, scores, ground_truth, ground_truth_is_valid, object_type
        )
        return results


# ---------------------------------------------------------------------------
# SimAgentMetricsConfig + SimAgentMetrics
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class SimAgentMetricsConfig:
    """Configuration for JAX-native sim agent realism proxies.

    Attributes:
        kinematic_weight: Weight for the kinematic bucket in the combined
            score.
        interactive_weight: Weight for the interactive bucket.
        map_weight: Weight for the map-based bucket.
        collision_threshold: Agent centre-to-centre collision distance
            (metres).
    """

    kinematic_weight: float = 0.4
    interactive_weight: float = 0.4
    map_weight: float = 0.2
    collision_threshold: float = 1.0


@dataclass(frozen=True, slots=True, kw_only=True)
class SimAgentMetricsResult:
    """Immutable sim agent evaluation results.

    Attributes:
        kinematic_score: Score in [0, 1] for speed/acceleration realism.
        interactive_score: Score in [0, 1] for collision/TTC/proximity realism.
        map_score: Score in [0, 1] for offroad/road-edge realism.
        metametric: Weighted combination of the three bucket scores.
        per_feature: Individual feature scores keyed by feature name.
    """

    kinematic_score: float
    interactive_score: float
    map_score: float
    metametric: float
    per_feature: dict[str, float]


def _fraction_within(values: jax.Array, lower: float, upper: float) -> jax.Array:
    """Fraction of finite entries within ``[lower, upper]``.

    The NaN boundary pads produced by the central-difference kinematic
    features are excluded from both numerator and denominator.
    """
    finite = jnp.isfinite(values)
    ok = finite & (values >= lower) & (values <= upper)
    return jnp.sum(ok) / jnp.maximum(jnp.sum(finite), 1)


@partial(jax.jit, static_argnames=("collision_threshold",))
def _jit_sim_agent_metrics(
    trajectories: jax.Array,
    road_edge_distances: jax.Array,
    *,
    collision_threshold: float,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compiled kinematic, interactive, and map sim-agent realism proxy scores."""
    num_agents = trajectories.shape[1]
    x = trajectories[..., 0]
    y = trajectories[..., 1]
    z = jnp.zeros_like(x)
    heading = trajectories[..., 2]
    linear_speed, linear_accel, angular_speed, angular_accel = compute_kinematic_features(
        x, y, z, heading
    )
    envelope = WOSAC_2025_KINEMATIC_ENVELOPE
    speed_ok = _fraction_within(linear_speed, envelope.linear_speed_min, envelope.linear_speed_max)
    accel_ok = _fraction_within(
        linear_accel, envelope.linear_acceleration_min, envelope.linear_acceleration_max
    )
    angular_speed_ok = _fraction_within(
        angular_speed, envelope.angular_speed_min, envelope.angular_speed_max
    )
    angular_accel_ok = _fraction_within(
        angular_accel, envelope.angular_acceleration_min, envelope.angular_acceleration_max
    )

    def rollout_collision_rate(rollout_xy: jax.Array) -> jax.Array:
        pos_i = rollout_xy[:, jnp.newaxis, :, :]  # (N, 1, T, 2)
        pos_j = rollout_xy[jnp.newaxis, :, :, :]  # (1, N, T, 2)
        pairwise = safe_norm(pos_i - pos_j, axis=-1)  # (N, N, T)
        eye = jnp.eye(num_agents, dtype=bool)[:, :, jnp.newaxis]
        invalid_dist = jnp.maximum(jnp.max(pairwise), collision_threshold) + 1.0
        pairwise_masked = jnp.where(eye, invalid_dist, pairwise)
        nearest = jnp.min(pairwise_masked, axis=1)  # (N, T)
        return jnp.mean((nearest < collision_threshold).astype(jnp.float32))

    interactive = 1.0 - jnp.mean(jax.vmap(rollout_collision_rate)(trajectories[..., :2]))
    map_free = 1.0 - jnp.mean((road_edge_distances > 0.0).astype(jnp.float32))
    road_edge_mean = jnp.mean(road_edge_distances)
    return (
        speed_ok,
        accel_ok,
        angular_speed_ok,
        angular_accel_ok,
        interactive,
        map_free,
        road_edge_mean,
    )


class SimAgentMetrics:
    """JAX-native sim agent realism proxies aligned with the WOSAC buckets.

    Computes kinematic, interactive (collision), and map-based (offroad)
    scores and combines them into a weighted summary. Kinematic features
    are derived from positions and headings via the WOSAC central
    differences at the scenario step rate and checked against the 2025
    challenge kinematic envelope; each rollout is scored individually.
    These are envelope-feasibility rates — a proxy, not the WOSAC
    histogram log-likelihood metametric.
    """

    def __init__(self, config: SimAgentMetricsConfig) -> None:
        """Initialise SimAgentMetrics.

        Args:
            config: Metric configuration with bucket weights.
        """
        self._config = config

    def compute(
        self,
        trajectories: jax.Array,
        road_edge_distances: jax.Array,
    ) -> SimAgentMetricsResult:
        """Compute sim agent realism scores.

        Args:
            trajectories: Simulated trajectories, shape ``(K, N, T, 4)``
                where the last dim is ``[x, y, heading, speed]``. Speeds
                and accelerations are derived from the positions and
                headings, not from the speed channel.
            road_edge_distances: Precomputed signed distance to the nearest
                road edge per agent per timestep, shape ``(N, T)``;
                positive is off-road.

        Returns:
            ``SimAgentMetricsResult`` with per-bucket and combined scores.
        """
        (
            speed_ok,
            accel_ok,
            angular_speed_ok,
            angular_accel_ok,
            interactive,
            map_free,
            road_edge_mean,
        ) = jax.device_get(
            _jit_sim_agent_metrics(
                trajectories,
                road_edge_distances,
                collision_threshold=self._config.collision_threshold,
            )
        )
        speed_f = float(speed_ok)
        accel_f = float(accel_ok)
        ang_speed_f = float(angular_speed_ok)
        ang_accel_f = float(angular_accel_ok)
        kinematic_score = (speed_f + accel_f + ang_speed_f + ang_accel_f) / 4.0
        interactive_score = float(interactive)
        map_score = float(map_free)

        cfg = self._config
        metametric = (
            cfg.kinematic_weight * kinematic_score
            + cfg.interactive_weight * interactive_score
            + cfg.map_weight * map_score
        )

        per_feature = {
            "linear_speed_ok": speed_f,
            "linear_acceleration_ok": accel_f,
            "angular_speed_ok": ang_speed_f,
            "angular_acceleration_ok": ang_accel_f,
            "collision_free": interactive_score,
            "distance_to_road_edge_mean": float(road_edge_mean),
            "offroad_free": map_score,
        }

        return SimAgentMetricsResult(
            kinematic_score=kinematic_score,
            interactive_score=interactive_score,
            map_score=map_score,
            metametric=float(metametric),
            per_feature=per_feature,
        )
