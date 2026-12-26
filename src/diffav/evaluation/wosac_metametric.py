"""WOSAC 2025 histogram log-likelihood realism metametric.

Scores simulated rollouts by estimating each feature's distribution across
rollouts and evaluating the logged scenario's feature values under it,
following the official 2025 sim-agents scoring specification across all ten
kinematic, interactive, and map-compliance features:

- Kinematic: ``linear_speed``, ``linear_acceleration``, ``angular_speed``,
  ``angular_acceleration``.
- Interactive: ``distance_to_nearest_object`` (rounded-OBB Minkowski signed
  distance with ``0.7`` corner rounding when ``box_dimensions`` is supplied,
  or neighbour-masked centre distance otherwise), ``collision_indication``,
  and two-tier longitudinal ``time_to_collision`` (when ``box_dimensions`` is
  supplied).
- Map & Signals: ``distance_to_road_edge``, ``offroad_indication``, and
  stop-line ``traffic_light_violation`` (when ``traffic_signals`` is supplied).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from substrax.math import safe_divide, safe_norm, safe_sqrt
from substrax.solver import nan_when_false

from diffav.core.constants import (
    EXTREMELY_LARGE_DISTANCE,
    ROAD_EDGE_Z_STRETCH,
    WOD_STEP_DURATION_SECONDS,
    WOSAC_2025_METAMETRIC_CONFIG,
    WosacMetametricConfig,
)
from diffav.core.geometry import (
    compute_rounded_box_distances,
    RoadEdges,
    signed_distance_to_polylines,
    wrap_angle,
)
from diffav.evaluation.estimators import (
    log_likelihood_estimate_scenario_level,
    log_likelihood_estimate_timeseries,
)
from diffav.physics.kinematics import (
    compute_kinematic_features,
    compute_kinematic_validity,
)


MAX_HEADING_DIFF_RAD: float = math.radians(75.0)
MAX_HEADING_DIFF_SMALL_OVERLAP_RAD: float = math.radians(10.0)
SMALL_OVERLAP_THRESHOLD_M: float = 0.5
MAXIMUM_TIME_TO_COLLISION_S: float = 5.0
DEFAULT_LANE_HALF_WIDTH_M: float = 3.5
OBJECT_TYPE_VEHICLE: int = 1
_STOP_SIGNAL_STATES: tuple[int, int] = (1, 4)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class TrafficSignalTrack:
    """Dynamic traffic-signal stop points, lane directions, states, and lane geometry.

    Attributes:
        stop_points: Stop-line coordinates ``(num_signals, num_steps, 2)``.
        directions: Controlled-lane forward tangent vectors ``(num_signals, num_steps, 2)``.
        states: Integer signal states ``(num_signals, num_steps)`` (``1`` and ``4`` are red/stop).
        valid: Boolean validity mask ``(num_signals, num_steps)``.
        lane_polylines: Scene lane centerlines ``(num_lanes, max_points, 2)`` used for
            nearest-lane-segment vehicle-to-signal association.
        lane_valid: Boolean point-validity mask ``(num_lanes, max_points)``
            paired with ``lane_polylines``.
        signal_lane_indices: ``(num_signals,)`` integer index mapping each
            signal to its controlled lane in ``lane_polylines``.
    """

    stop_points: jax.Array
    directions: jax.Array
    states: jax.Array
    valid: jax.Array
    lane_polylines: jax.Array
    lane_valid: jax.Array
    signal_lane_indices: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class OptionalMetametricFeatures:
    """Optional geometry-, signal-, and type-conditioned WOSAC 2025 feature tensors.

    Attributes:
        time_to_collision: Longitudinal TTC ``(num_rollouts, num_agents, num_steps)``
            when ``box_dimensions`` is supplied.
        traffic_light_violation_per_step: Boolean red-light crossing per step
            ``(num_rollouts, num_agents, num_steps)`` when ``traffic_signals`` is supplied.
        vehicle_mask: Optional boolean ``(num_agents,)`` mask selecting vehicles
            (``OBJECT_TYPE_VEHICLE == 1``) for TTC and red-light scoring.
    """

    time_to_collision: jax.Array | None = None
    traffic_light_violation_per_step: jax.Array | None = None
    vehicle_mask: jax.Array | None = None


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class MetametricFeatures:
    """Per-rollout metametric features for one scenario.

    Registered as a JAX pytree. The same container holds logged features
    (``num_rollouts`` = 1) and simulated features; ``valid`` is consulted
    on both neighbour masking and evaluated-agent averaging.

    Attributes:
        linear_speed: ``(num_rollouts, num_agents, num_steps)``.
        linear_acceleration: Same shape.
        angular_speed: Same shape.
        angular_acceleration: Same shape.
        distance_to_nearest_object: Signed rounded-box clearance (or centre
            distance when ``box_dimensions`` is omitted), same shape.
        collision_per_step: Boolean collisions per step, same shape.
        distance_to_road_edge: Signed distance (positive off-road), same shape.
        offroad_per_step: Boolean off-road indications, same shape.
        valid: Logged per-step validity, ``(num_agents, num_steps)``.
        optional: Optional TTC and traffic-light violation tensors.
    """

    linear_speed: jax.Array
    linear_acceleration: jax.Array
    angular_speed: jax.Array
    angular_acceleration: jax.Array
    distance_to_nearest_object: jax.Array
    collision_per_step: jax.Array
    distance_to_road_edge: jax.Array
    offroad_per_step: jax.Array
    valid: jax.Array
    optional: OptionalMetametricFeatures | None = None

    @property
    def time_to_collision(self) -> jax.Array | None:
        """Optional longitudinal TTC ``(num_rollouts, num_agents, num_steps)``."""
        return None if self.optional is None else self.optional.time_to_collision

    @property
    def traffic_light_violation_per_step(self) -> jax.Array | None:
        """Optional boolean red-light violation ``(num_rollouts, num_agents, num_steps)``."""
        return None if self.optional is None else self.optional.traffic_light_violation_per_step

    @property
    def vehicle_mask(self) -> jax.Array | None:
        """Optional boolean ``(num_agents,)`` vehicle indicator mask."""
        return None if self.optional is None else self.optional.vehicle_mask

    def as_dict(self) -> dict[str, jax.Array]:
        """Return active per-rollout feature arrays keyed by field name."""
        out: dict[str, jax.Array] = {
            "linear_speed": self.linear_speed,
            "linear_acceleration": self.linear_acceleration,
            "angular_speed": self.angular_speed,
            "angular_acceleration": self.angular_acceleration,
            "distance_to_nearest_object": self.distance_to_nearest_object,
            "collision_per_step": self.collision_per_step,
            "distance_to_road_edge": self.distance_to_road_edge,
            "offroad_per_step": self.offroad_per_step,
        }
        if self.time_to_collision is not None:
            out["time_to_collision"] = self.time_to_collision
        if self.traffic_light_violation_per_step is not None:
            out["traffic_light_violation_per_step"] = self.traffic_light_violation_per_step
        return out

    @staticmethod
    def _concat_optional(
        chunks: Sequence[MetametricFeatures],
        attr: str,
    ) -> jax.Array | None:
        """Concatenate an optional array attribute across ``chunks`` if present."""
        values = [val for chunk in chunks if (val := getattr(chunk, attr)) is not None]
        return jnp.concatenate(values, axis=0) if values else None

    @staticmethod
    def _concat_field(chunks: Sequence[MetametricFeatures], attr: str) -> jax.Array:
        """Concatenate a required array attribute across ``chunks`` along axis 0."""
        return jnp.concatenate([getattr(chunk, attr) for chunk in chunks], axis=0)

    @classmethod
    def concat(cls, chunks: Sequence[MetametricFeatures]) -> MetametricFeatures:
        """Concatenate rollout chunks along axis 0, preserving ``valid`` and optional fields."""
        if not chunks:
            msg = "MetametricFeatures.concat requires at least one chunk"
            raise ValueError(msg)
        first = chunks[0]
        ttc = cls._concat_optional(chunks, "time_to_collision")
        tl = cls._concat_optional(chunks, "traffic_light_violation_per_step")
        vmask = first.vehicle_mask
        optional = (
            OptionalMetametricFeatures(
                time_to_collision=ttc,
                traffic_light_violation_per_step=tl,
                vehicle_mask=vmask,
            )
            if (ttc is not None or tl is not None or vmask is not None)
            else None
        )
        return cls(
            linear_speed=cls._concat_field(chunks, "linear_speed"),
            linear_acceleration=cls._concat_field(chunks, "linear_acceleration"),
            angular_speed=cls._concat_field(chunks, "angular_speed"),
            angular_acceleration=cls._concat_field(chunks, "angular_acceleration"),
            distance_to_nearest_object=cls._concat_field(chunks, "distance_to_nearest_object"),
            collision_per_step=cls._concat_field(chunks, "collision_per_step"),
            distance_to_road_edge=cls._concat_field(chunks, "distance_to_road_edge"),
            offroad_per_step=cls._concat_field(chunks, "offroad_per_step"),
            valid=first.valid,
            optional=optional,
        )


def sim_validity_from_log(log_valid: jax.Array) -> jax.Array:
    """Derive full-horizon simulated validity ``(N, T)`` from logged track validity.

    In WOSAC evaluation, any evaluated track that appears in the scenario is
    simulated across all future steps even if its logged sensor track drops out
    mid-horizon; simulated collisions and map violations after logged dropout
    must still be detected.
    """
    valid_bool = jnp.asarray(log_valid).astype(bool)
    return jnp.broadcast_to(jnp.any(valid_bool, axis=-1, keepdims=True), valid_bool.shape)


@dataclass(frozen=True, slots=True, kw_only=True)
class WosacMetametricResult:
    """Scores produced by :class:`WosacMetametric`.

    Attributes:
        per_feature: Likelihood in ``[0, 1]`` per active feature name.
        kinematic_score: Weight-normalized kinematic bucket score.
        interactive_score: Weight-normalized interactive bucket score.
        map_score: Weight-normalized map & traffic-signal bucket score.
        metametric: Reference-formula weighted sum over active features.
        normalized_metametric: ``metametric / active_weight_sum``, in ``[0, 1]``.
        active_weight_sum: Total weight of active features (``1.0`` when all ten
            features are active; ``0.85`` when box geometry and signals are omitted).
    """

    per_feature: dict[str, float]
    kinematic_score: float
    interactive_score: float
    map_score: float
    metametric: float
    normalized_metametric: float
    active_weight_sum: float


def _broadcast_box_dimensions(
    box_dimensions: jax.Array,
    num_rollouts: int,
    num_agents: int,
    num_steps: int,
) -> jax.Array:
    """Broadcast ``(N, 2)``, ``(N, T, 2)``, or ``(K, N, T, 2)`` box sizes to ``(K, N, T, 2)``."""
    dims = jnp.asarray(box_dimensions)
    if dims.ndim == 2:
        return jnp.broadcast_to(
            dims[jnp.newaxis, :, jnp.newaxis, :], (num_rollouts, num_agents, num_steps, 2)
        )
    if dims.ndim == 3:
        return jnp.broadcast_to(dims[jnp.newaxis, ...], (num_rollouts, num_agents, num_steps, 2))
    return jnp.broadcast_to(dims, (num_rollouts, num_agents, num_steps, 2))


def compute_time_to_collision(  # noqa: PLR0913
    trajectories: jax.Array,
    box_dimensions: jax.Array,
    valid: jax.Array,
    *,
    object_types: jax.Array | None = None,
    seconds_per_step: float = WOD_STEP_DURATION_SECONDS,
    max_ttc: float = MAXIMUM_TIME_TO_COLLISION_S,
    linear_speed: jax.Array | None = None,
) -> jax.Array:
    """Compute WOSAC two-tier longitudinal time-to-collision ``(K, N, T)``.

    Args:
        trajectories: Rollout states ``(num_rollouts, num_agents, num_steps, 4)``.
        box_dimensions: Agent ``[length, width]`` ``(N, 2)`` (or ``(N, T, 2)`` / ``(K, N, T, 2)``).
        valid: Per-agent, per-step boolean validity ``(num_agents, num_steps)``.
        object_types: Optional integer WOD object types ``(num_agents,)``. When
            provided, only vehicles (``OBJECT_TYPE_VEHICLE == 1``) are scored as
            TTC ego agents (non-vehicles return ``max_ttc``).
        seconds_per_step: Step duration in seconds.
        max_ttc: Maximum / sentinel TTC value in seconds (default ``5.0``).
        linear_speed: Optional precomputed linear speed ``(K, N, T)`` from
            :func:`compute_kinematic_features` to avoid recomputing kinematics.

    Returns:
        Time-to-collision array ``(num_rollouts, num_agents, num_steps)`` in ``[0, max_ttc]``.
    """
    num_rollouts, num_agents, num_steps = trajectories.shape[:3]
    if num_agents < 2:
        return jnp.full((num_rollouts, num_agents, num_steps), max_ttc, dtype=trajectories.dtype)

    x = trajectories[..., 0]
    y = trajectories[..., 1]
    heading = trajectories[..., 2]
    speed = (
        linear_speed
        if linear_speed is not None
        else compute_kinematic_features(
            x, y, jnp.zeros_like(x), heading, seconds_per_step=seconds_per_step
        )[0]
    )  # (K, N, T)
    dims = _broadcast_box_dimensions(box_dimensions, num_rollouts, num_agents, num_steps)

    # Work in (K, T, N, ...) layout for pairwise ego-vs-other geometry.
    xy_kt = jnp.swapaxes(trajectories[..., :2], 1, 2)  # (K, T, N, 2)
    yaw_kt = jnp.swapaxes(heading, 1, 2)  # (K, T, N)
    speed_kt = jnp.swapaxes(speed, 1, 2)  # (K, T, N)
    dims_kt = jnp.swapaxes(dims, 1, 2)  # (K, T, N, 2)
    valid_tn = jnp.swapaxes(jnp.asarray(valid).astype(bool), 0, 1)  # (T, N)

    yaw_diff = jnp.abs(wrap_angle(yaw_kt[:, :, jnp.newaxis, :] - yaw_kt[:, :, :, jnp.newaxis]))
    abs_cos = jnp.abs(jnp.cos(yaw_diff))
    abs_sin = jnp.abs(jnp.sin(yaw_diff))

    other_half = 0.5 * dims_kt[:, :, jnp.newaxis, :, :]  # (K, T, 1, N, 2)
    other_long_offset = other_half[..., 0] * abs_cos + other_half[..., 1] * abs_sin
    other_lat_offset = other_half[..., 0] * abs_sin + other_half[..., 1] * abs_cos

    delta = xy_kt[:, :, jnp.newaxis, :, :] - xy_kt[:, :, :, jnp.newaxis, :]  # (K, T, N_e, N_o, 2)
    cos_ego = jnp.cos(yaw_kt)[:, :, :, jnp.newaxis]
    sin_ego = jnp.sin(yaw_kt)[:, :, :, jnp.newaxis]
    rel_x = cos_ego * delta[..., 0] + sin_ego * delta[..., 1]
    rel_y = -sin_ego * delta[..., 0] + cos_ego * delta[..., 1]

    ego_half = 0.5 * dims_kt[:, :, :, jnp.newaxis, :]
    long_dist = rel_x - ego_half[..., 0] - other_long_offset
    lat_overlap = jnp.abs(rel_y) - ego_half[..., 1] - other_lat_offset

    following = (
        (long_dist > 0.0)
        & (yaw_diff <= MAX_HEADING_DIFF_RAD)
        & (lat_overlap < 0.0)
        & (
            (lat_overlap < -SMALL_OVERLAP_THRESHOLD_M)
            | (yaw_diff <= MAX_HEADING_DIFF_SMALL_OVERLAP_RAD)
        )
    )
    not_self = ~jnp.eye(num_agents, dtype=bool)[jnp.newaxis, jnp.newaxis, :, :]
    other_valid = valid_tn[jnp.newaxis, :, jnp.newaxis, :]
    candidate_mask = following & not_self & other_valid

    masked_long = jnp.where(candidate_mask, long_dist, EXTREMELY_LARGE_DISTANCE)
    ahead_idx = jnp.argmin(masked_long, axis=-1, keepdims=True)  # (K, T, N_e, 1)
    dist_ahead = jnp.take_along_axis(masked_long, ahead_idx, axis=-1)[..., 0]
    other_speed_grid = jnp.broadcast_to(speed_kt[:, :, jnp.newaxis, :], masked_long.shape)
    speed_ahead = jnp.take_along_axis(other_speed_grid, ahead_idx, axis=-1)[..., 0]

    has_leader = jnp.any(candidate_mask, axis=-1)
    rel_speed = speed_kt - speed_ahead
    closing = has_leader & jnp.isfinite(rel_speed) & (rel_speed > 0.0)
    if object_types is not None:
        ego_vehicle = (jnp.asarray(object_types) == OBJECT_TYPE_VEHICLE)[
            jnp.newaxis, jnp.newaxis, :
        ]
        closing = closing & ego_vehicle
    safe_ttc = safe_divide(dist_ahead, jnp.where(closing, rel_speed, 1.0), fill_value=max_ttc)
    ttc_kt = jnp.where(closing, jnp.minimum(safe_ttc, max_ttc), max_ttc)
    return jnp.swapaxes(ttc_kt, 1, 2)


def _nearest_lane_for_points(
    points: jax.Array,
    lane_polylines: jax.Array,
    lane_valid: jax.Array | None,
) -> tuple[jax.Array, jax.Array]:
    """Associate points ``(..., 2)`` with their nearest valid lane polyline segment.

    Returns ``(nearest_lane_idx, nearest_distance)`` each shaped ``(...)``.
    """
    if lane_valid is None:
        safe_polylines = lane_polylines
        p0 = safe_polylines[:, :-1, :]  # (L, P-1, 2)
        p1 = safe_polylines[:, 1:, :]  # (L, P-1, 2)
        seg_vec = p1 - p0
        seg_len_sq = jnp.sum(seg_vec**2, axis=-1)  # (L, P-1)
        seg_valid = seg_len_sq > 0.0
    else:
        lv = jnp.asarray(lane_valid).astype(bool)
        safe_polylines = jnp.where(lv[..., jnp.newaxis], lane_polylines, 0.0)
        p0 = safe_polylines[:, :-1, :]  # (L, P-1, 2)
        p1 = safe_polylines[:, 1:, :]  # (L, P-1, 2)
        seg_vec = p1 - p0
        seg_len_sq = jnp.sum(seg_vec**2, axis=-1)  # (L, P-1)
        seg_valid = lv[:, :-1] & lv[:, 1:]

    flat_pts = points.reshape(-1, 2)  # (M, 2)
    safe_len_sq = jnp.where(seg_len_sq > 0.0, seg_len_sq, 1.0)

    def _nearest_for_point(pt: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Find nearest valid lane index and distance for a single 2D point."""
        rel = pt[jnp.newaxis, jnp.newaxis, :] - p0  # (L, P-1, 2)
        proj = jnp.sum(rel * seg_vec, axis=-1) / safe_len_sq
        t_clamped = jnp.clip(proj, 0.0, 1.0)
        closest = p0 + t_clamped[..., jnp.newaxis] * seg_vec
        dist_sq = jnp.sum((pt[jnp.newaxis, jnp.newaxis, :] - closest) ** 2, axis=-1)
        safe_dist_sq = jnp.where(seg_valid, dist_sq, 0.0)
        invalid_dist_sq = jnp.max(safe_dist_sq) + 1.0
        dist_sq = jnp.where(seg_valid, dist_sq, invalid_dist_sq)
        per_lane_sq = jnp.min(dist_sq, axis=-1)  # (L,)
        lane_idx = jnp.argmin(per_lane_sq, axis=-1)
        min_dist = safe_sqrt(jnp.maximum(jnp.min(per_lane_sq, axis=-1), 0.0))
        return lane_idx, min_dist

    batch_size = min(512, max(1, flat_pts.shape[0]))
    nearest_lane_flat, nearest_dist_flat = jax.lax.map(
        _nearest_for_point, flat_pts, batch_size=batch_size
    )
    return nearest_lane_flat.reshape(points.shape[:-1]), nearest_dist_flat.reshape(
        points.shape[:-1]
    )


def compute_red_light_violation(
    trajectories: jax.Array,
    valid: jax.Array,
    traffic_signals: TrafficSignalTrack,
    *,
    object_types: jax.Array | None = None,
    lane_half_width: float = DEFAULT_LANE_HALF_WIDTH_M,
) -> jax.Array:
    """Detect per-step red-light stop-point crossings ``(K, N, T)``.

    Associates each agent to its nearest valid lane centerline segment in
    ``traffic_signals.lane_polylines`` and checks crossings only against signals
    controlling that lane (via ``traffic_signals.signal_lane_indices``),
    preventing vehicles in an adjacent ``GO`` or uncontrolled through-lane from
    being falsely flagged by a nearby ``ARROW_STOP`` turn pocket.

    Args:
        trajectories: Rollout states ``(num_rollouts, num_agents, num_steps, 4)``.
        valid: Per-agent, per-step boolean validity ``(num_agents, num_steps)``.
        traffic_signals: Dynamic traffic-signal tracks with lane centerline geometry.
        object_types: Optional integer WOD object types ``(num_agents,)``. When
            provided, only vehicles (``OBJECT_TYPE_VEHICLE == 1``) are checked.
        lane_half_width: Maximum lateral distance (m) associating an agent with a lane/stop line.

    Returns:
        Boolean violation tensor ``(num_rollouts, num_agents, num_steps)``.
    """
    num_rollouts, num_agents, num_steps = trajectories.shape[:3]
    num_signals = traffic_signals.stop_points.shape[0]
    if num_steps < 2 or num_signals == 0:
        return jnp.zeros((num_rollouts, num_agents, num_steps), dtype=bool)
    if traffic_signals.lane_polylines.shape[0] == 0 or traffic_signals.lane_polylines.shape[1] < 2:
        msg = (
            "TrafficSignalTrack.lane_polylines must have shape (num_lanes >= 1, max_points >= 2, 2)"
        )
        raise ValueError(msg)

    unit_dirs = safe_divide(
        traffic_signals.directions,
        safe_norm(traffic_signals.directions, axis=-1, keepdims=True),
    )
    stop_ts = jnp.swapaxes(traffic_signals.stop_points, 0, 1)  # (T, S, 2)
    dir_ts = jnp.swapaxes(unit_dirs, 0, 1)  # (T, S, 2)
    state_ts = jnp.swapaxes(traffic_signals.states, 0, 1)  # (T, S)
    sig_valid_ts = jnp.swapaxes(jnp.asarray(traffic_signals.valid).astype(bool), 0, 1)  # (T, S)

    xy = trajectories[..., :2]  # (K, N, T, 2)
    rel = (
        xy[:, :, :, jnp.newaxis, :] - stop_ts[jnp.newaxis, jnp.newaxis, :, :, :]
    )  # (K, N, T, S, 2)
    long_proj = (
        rel[..., 0] * dir_ts[jnp.newaxis, jnp.newaxis, :, :, 0]
        + rel[..., 1] * dir_ts[jnp.newaxis, jnp.newaxis, :, :, 1]
    )
    lat_dist = jnp.abs(
        rel[..., 0] * dir_ts[jnp.newaxis, jnp.newaxis, :, :, 1]
        - rel[..., 1] * dir_ts[jnp.newaxis, jnp.newaxis, :, :, 0]
    )

    crossed = (long_proj[:, :, :-1, :] <= 0.0) & (long_proj[:, :, 1:, :] > 0.0)
    on_corridor = (lat_dist[:, :, :-1, :] <= lane_half_width) & (
        lat_dist[:, :, 1:, :] <= lane_half_width
    )
    nearest_lane, nearest_dist = _nearest_lane_for_points(
        xy[:, :, :-1, :],
        traffic_signals.lane_polylines,
        traffic_signals.lane_valid,
    )
    sig_lanes = jnp.asarray(traffic_signals.signal_lane_indices, dtype=jnp.int32)
    associated = (
        (nearest_lane[..., jnp.newaxis] == sig_lanes[jnp.newaxis, jnp.newaxis, jnp.newaxis, :])
        & (nearest_dist[..., jnp.newaxis] <= lane_half_width)
        & on_corridor
    )

    is_stop = (state_ts == _STOP_SIGNAL_STATES[0]) | (state_ts == _STOP_SIGNAL_STATES[1])
    valid_bool = jnp.asarray(valid).astype(bool)
    step_pair_valid = valid_bool[:, :-1] & valid_bool[:, 1:]
    if object_types is not None:
        is_vehicle = jnp.asarray(object_types) == OBJECT_TYPE_VEHICLE
        step_pair_valid = step_pair_valid & is_vehicle[:, jnp.newaxis]

    per_transition = jnp.any(
        crossed
        & associated
        & step_pair_valid[jnp.newaxis, :, :, jnp.newaxis]
        & sig_valid_ts[jnp.newaxis, jnp.newaxis, 1:, :]
        & is_stop[jnp.newaxis, jnp.newaxis, 1:, :],
        axis=-1,
    )
    pad0 = jnp.zeros((num_rollouts, num_agents, 1), dtype=bool)
    return jnp.concatenate([pad0, per_transition], axis=-1)


def _broadcast_scalar_track(
    values: jax.Array,
    num_rollouts: int,
    num_agents: int,
    num_steps: int,
) -> jax.Array:
    """Broadcast ``(N,)``, ``(N, T)``, or ``(K, N, T)`` track array to ``(K, N, T)``."""
    arr = jnp.asarray(values)
    if arr.ndim == 1:
        return jnp.broadcast_to(
            arr[jnp.newaxis, :, jnp.newaxis], (num_rollouts, num_agents, num_steps)
        )
    if arr.ndim == 2:
        return jnp.broadcast_to(arr[jnp.newaxis, :, :], (num_rollouts, num_agents, num_steps))
    return arr


def _compute_kinematics_with_optional_history(
    trajectories: jax.Array,
    future_z: jax.Array | None,
    history_trajectories: jax.Array | None,
    history_z: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute WOSAC kinematics, prepending history when provided to remove left-edge NaNs."""
    num_rollouts, num_agents, num_steps = trajectories.shape[:3]
    x = trajectories[..., 0]
    y = trajectories[..., 1]
    z = (
        jnp.zeros_like(x)
        if future_z is None
        else _broadcast_scalar_track(future_z, num_rollouts, num_agents, num_steps).astype(x.dtype)
    )
    heading = trajectories[..., 2]
    if history_trajectories is None:
        ls, la, as_, aa = compute_kinematic_features(x, y, z, heading)
        return ls, la, as_, aa, z

    hist = jnp.asarray(history_trajectories, dtype=x.dtype)
    if hist.ndim == 3:
        hist = jnp.broadcast_to(hist[jnp.newaxis], (num_rollouts, *hist.shape))
    hist_steps = hist.shape[2]
    hz = (
        jnp.zeros((num_rollouts, num_agents, hist_steps), dtype=x.dtype)
        if history_z is None
        else _broadcast_scalar_track(history_z, num_rollouts, num_agents, hist_steps).astype(
            x.dtype
        )
    )
    full_x = jnp.concatenate([hist[..., 0], x], axis=-1)
    full_y = jnp.concatenate([hist[..., 1], y], axis=-1)
    full_z = jnp.concatenate([hz, z], axis=-1)
    full_h = jnp.concatenate([hist[..., 2], heading], axis=-1)
    ls, la, as_, aa = compute_kinematic_features(full_x, full_y, full_z, full_h)
    return (
        ls[:, :, hist_steps:],
        la[:, :, hist_steps:],
        as_[:, :, hist_steps:],
        aa[:, :, hist_steps:],
        z,
    )


def _road_edge_distances_with_boxes(  # noqa: PLR0913
    xy: jax.Array,
    z: jax.Array,
    heading: jax.Array,
    road_edges: RoadEdges,
    *,
    box_dimensions: jax.Array | None,
    box_heights: jax.Array | None,
    offroad_chunk_size: int | None,
) -> jax.Array:
    """Signed distance to road edges using 4 bottom 3D box corners when box dims are given."""
    num_rollouts, num_agents, num_steps = xy.shape[:3]
    if box_dimensions is None:
        points = jnp.concatenate([xy, z[..., jnp.newaxis]], axis=-1).reshape(-1, 3)
        return signed_distance_to_polylines(
            points,
            road_edges.polylines,
            road_edges.is_cyclic,
            z_stretch=ROAD_EDGE_Z_STRETCH,
            chunk_size=offroad_chunk_size,
        ).reshape(num_rollouts, num_agents, num_steps)

    dims_knt = _broadcast_box_dimensions(box_dimensions, num_rollouts, num_agents, num_steps)
    half_l = 0.5 * dims_knt[..., 0]
    half_w = 0.5 * dims_knt[..., 1]
    z_bottom = (
        z
        if box_heights is None
        else z
        - 0.5
        * _broadcast_scalar_track(box_heights, num_rollouts, num_agents, num_steps).astype(z.dtype)
    )
    cos_h = jnp.cos(heading)
    sin_h = jnp.sin(heading)
    # Four upright 3D bottom box corners matching WOD box_utils.get_upright_3d_box_corners[:, :4].
    signs_l = jnp.asarray([1.0, 1.0, -1.0, -1.0], dtype=xy.dtype)
    signs_w = jnp.asarray([1.0, -1.0, -1.0, 1.0], dtype=xy.dtype)
    dx = signs_l * half_l[..., jnp.newaxis]
    dy = signs_w * half_w[..., jnp.newaxis]
    corner_x = xy[..., 0:1] + cos_h[..., jnp.newaxis] * dx - sin_h[..., jnp.newaxis] * dy
    corner_y = xy[..., 1:2] + sin_h[..., jnp.newaxis] * dx + cos_h[..., jnp.newaxis] * dy
    corner_z = jnp.broadcast_to(z_bottom[..., jnp.newaxis], corner_x.shape)
    corners = jnp.stack([corner_x, corner_y, corner_z], axis=-1).reshape(-1, 3)
    corner_dists = signed_distance_to_polylines(
        corners,
        road_edges.polylines,
        road_edges.is_cyclic,
        z_stretch=ROAD_EDGE_Z_STRETCH,
        chunk_size=offroad_chunk_size,
    ).reshape(num_rollouts, num_agents, num_steps, 4)
    return jnp.max(corner_dists, axis=-1)


def compute_metametric_features(  # noqa: PLR0913
    trajectories: jax.Array,
    valid: jax.Array,
    road_edges: RoadEdges,
    collision_threshold: float = 1.0,
    offroad_chunk_size: int | None = None,
    *,
    box_dimensions: jax.Array | None = None,
    box_heights: jax.Array | None = None,
    traffic_signals: TrafficSignalTrack | None = None,
    object_types: jax.Array | None = None,
    history_trajectories: jax.Array | None = None,
    history_z: jax.Array | None = None,
    future_z: jax.Array | None = None,
) -> MetametricFeatures:
    """Assemble WOSAC metametric features from rollout trajectories.

    Args:
        trajectories: Rollouts, shape ``(num_rollouts, num_agents,
            num_steps, 4)`` with state ``[x, y, heading, speed]``.
        valid: Per-step validity ``(num_agents, num_steps)`` for these rollouts
            (pass logged validity for logged features and simulated validity —
            e.g. :func:`sim_validity_from_log` — for simulated rollouts so
            post-dropout simulated collisions remain detected).
        road_edges: Oriented road-edge polylines.
        collision_threshold: Centre-to-centre distance threshold (metres) used
            only when ``box_dimensions`` is ``None``.
        offroad_chunk_size: Optional polyline-chunk size bounding peak memory
            of the road-edge distance search.
        box_dimensions: Optional per-agent ``[length, width]`` ``(N, 2)`` (or
            ``(N, T, 2)`` / ``(K, N, T, 2)``). When provided, enables exact
            ``0.7``-rounded OBB clearance, OBB overlap collisions, two-tier
            ``time_to_collision``, and 4-corner upright box road-edge distance.
        box_heights: Optional per-agent box heights ``(N,)`` or ``(N, T)``
            offsetting bottom corners to ``z - height / 2`` for road-edge checks.
        traffic_signals: Optional :class:`TrafficSignalTrack` enabling
            ``traffic_light_violation``.
        object_types: Optional integer WOD object types ``(num_agents,)``
            restricting ``time_to_collision`` and ``traffic_light_violation``
            to vehicles (``OBJECT_TYPE_VEHICLE == 1``).
        history_trajectories: Optional logged history ``(N, H, >=3)`` or
            ``(K, N, H, >=3)`` prepended before kinematic finite differences and
            sliced off afterwards so ``t = 0, 1`` kinematics have zero edge NaNs.
        history_z: Optional history elevation ``(N, H)`` matching
            ``history_trajectories``.
        future_z: Optional future elevation ``(N, T)`` or ``(K, N, T)`` used in
            3D speed and z-stretched road-edge distance checks.

    Returns:
        The assembled :class:`MetametricFeatures`.
    """
    num_rollouts, num_agents, num_steps = trajectories.shape[:3]
    valid_bool = jnp.asarray(valid).astype(bool)
    heading = trajectories[..., 2]
    linear_speed, linear_acceleration, angular_speed, angular_acceleration, z = (
        _compute_kinematics_with_optional_history(
            trajectories, future_z, history_trajectories, history_z
        )
    )

    xy = trajectories[..., :2]  # (K, N, T, 2)
    ttc: jax.Array | None = None
    if box_dimensions is None:
        pairwise = safe_norm(
            xy[:, :, jnp.newaxis, :, :] - xy[:, jnp.newaxis, :, :, :],
            axis=-1,
        )  # (K, N, N, T)
        self_mask = jnp.eye(num_agents, dtype=bool)[jnp.newaxis, :, :, jnp.newaxis]
        neighbor_valid = valid_bool[jnp.newaxis, jnp.newaxis, :, :] & (~self_mask)
        pairwise = jnp.where(neighbor_valid, pairwise, EXTREMELY_LARGE_DISTANCE)
        distance_to_nearest_object = jnp.min(pairwise, axis=2)
        collision_per_step = distance_to_nearest_object < collision_threshold
    else:
        dims_knt = _broadcast_box_dimensions(box_dimensions, num_rollouts, num_agents, num_steps)
        # Vectorize single-frame rounded-OBB signed clearance over (K, T).
        xy_kt = jnp.swapaxes(xy, 1, 2)  # (K, T, N, 2)
        head_kt = jnp.swapaxes(heading, 1, 2)  # (K, T, N)
        dims_kt = jnp.swapaxes(dims_knt, 1, 2)  # (K, T, N, 2)
        valid_tn = jnp.broadcast_to(
            jnp.swapaxes(valid_bool, 0, 1)[jnp.newaxis, :, :],
            (num_rollouts, num_steps, num_agents),
        )
        per_frame_fn = jax.vmap(jax.vmap(compute_rounded_box_distances))
        dist_kt = per_frame_fn(xy_kt, head_kt, dims_kt, valid_tn)
        distance_to_nearest_object = jnp.swapaxes(dist_kt, 1, 2)
        collision_per_step = distance_to_nearest_object <= 0.0
        ttc = compute_time_to_collision(
            trajectories,
            box_dimensions,
            valid_bool,
            object_types=object_types,
            linear_speed=linear_speed,
        )

    tl_violation: jax.Array | None = None
    if traffic_signals is not None:
        tl_violation = compute_red_light_violation(
            trajectories, valid_bool, traffic_signals, object_types=object_types
        )

    vehicle_mask = (
        (jnp.asarray(object_types) == OBJECT_TYPE_VEHICLE) if object_types is not None else None
    )
    optional = (
        OptionalMetametricFeatures(
            time_to_collision=ttc,
            traffic_light_violation_per_step=tl_violation,
            vehicle_mask=vehicle_mask,
        )
        if (ttc is not None or tl_violation is not None or vehicle_mask is not None)
        else None
    )

    distance_to_road_edge = _road_edge_distances_with_boxes(
        xy,
        z,
        heading,
        road_edges,
        box_dimensions=box_dimensions,
        box_heights=box_heights,
        offroad_chunk_size=offroad_chunk_size,
    )
    offroad_per_step = distance_to_road_edge > 0.0

    return MetametricFeatures(
        linear_speed=linear_speed,
        linear_acceleration=linear_acceleration,
        angular_speed=angular_speed,
        angular_acceleration=angular_acceleration,
        distance_to_nearest_object=distance_to_nearest_object,
        collision_per_step=collision_per_step,
        distance_to_road_edge=distance_to_road_edge,
        offroad_per_step=offroad_per_step,
        valid=valid_bool,
        optional=optional,
    )


def _masked_mean(values: jax.Array, validity: jax.Array) -> jax.Array:
    """Mean of ``values`` over the True entries of ``validity`` (``NaN`` if none)."""
    valid_bool = jnp.asarray(validity).astype(bool)
    count = jnp.sum(valid_bool.astype(jnp.float32))
    total = jnp.sum(jnp.where(valid_bool, values, 0.0))
    return nan_when_false(count > 0.0, total / jnp.maximum(count, 1.0))


def _aggregate_metametric_scores(
    config: WosacMetametricConfig,
    per_feature: dict[str, float],
    *,
    kinematic: tuple[str, ...],
    interactive: tuple[str, ...],
    map_features: tuple[str, ...],
) -> WosacMetametricResult:
    """Aggregate finite per-feature likelihoods into bucket and combined scores."""
    active_features = {name: score for name, score in per_feature.items() if math.isfinite(score)}

    def weight_of(feature_name: str) -> float:
        return getattr(config, feature_name).metametric_weight

    def bucket_score(feature_names: tuple[str, ...]) -> float:
        active = [name for name in feature_names if name in active_features]
        if not active:
            return float("nan")
        weighted = sum(weight_of(name) * active_features[name] for name in active)
        weight_sum = sum(weight_of(name) for name in active)
        return weighted / weight_sum

    active_weight_sum = sum(weight_of(name) for name in active_features)
    metametric = sum(weight_of(name) * score for name, score in active_features.items())
    normalized_metametric = (
        metametric / active_weight_sum if active_weight_sum > 0.0 else float("nan")
    )
    return WosacMetametricResult(
        per_feature=per_feature,
        kinematic_score=bucket_score(kinematic),
        interactive_score=bucket_score(interactive),
        map_score=bucket_score(map_features),
        metametric=metametric,
        normalized_metametric=normalized_metametric,
        active_weight_sum=active_weight_sum,
    )


class WosacMetametric:
    """WOSAC 2025 realism metametric over simulated rollouts."""

    _KINEMATIC = (
        "linear_speed",
        "linear_acceleration",
        "angular_speed",
        "angular_acceleration",
    )
    _INTERACTIVE = (
        "distance_to_nearest_object",
        "collision_indication",
        "time_to_collision",
    )
    _MAP = (
        "distance_to_road_edge",
        "offroad_indication",
        "traffic_light_violation",
    )

    def __init__(self, config: WosacMetametricConfig = WOSAC_2025_METAMETRIC_CONFIG) -> None:
        """Initialise with the metametric configuration.

        Args:
            config: Per-feature estimator specs; defaults to the 2025
                challenge configuration.
        """
        self._config = config

    def compute(
        self,
        log_features: MetametricFeatures,
        sim_features: MetametricFeatures,
        *,
        evaluated_agents: jax.Array | None = None,
    ) -> WosacMetametricResult:
        """Score simulated rollouts against the logged scenario.

        Args:
            log_features: Logged-scenario features (``num_rollouts`` = 1).
            sim_features: Simulated-rollout features.
            evaluated_agents: Optional boolean ``(num_agents,)`` mask
                restricting likelihood aggregation to the evaluated subset
                (e.g. ``{SDC} ∪ tracks_to_predict`` per official WOSAC) while
                keeping all agents present as interactive obstacles.

        Returns:
            The per-feature, per-bucket, and combined scores.
        """
        config = self._config
        log_valid = jnp.asarray(log_features.valid).astype(bool)
        if evaluated_agents is not None:
            log_valid = log_valid & jnp.asarray(evaluated_agents).astype(bool)[:, jnp.newaxis]
        sim_valid = jnp.asarray(sim_features.valid).astype(bool)
        agent_valid = jnp.any(log_valid, axis=-1)
        vehicle_mask = (
            log_features.vehicle_mask
            if log_features.vehicle_mask is not None
            else sim_features.vehicle_mask
        )
        speed_validity, acceleration_validity = compute_kinematic_validity(log_valid)

        def timeseries_likelihood(
            feature_name: str, log_array: jax.Array, sim_array: jax.Array, validity: jax.Array
        ) -> jax.Array:
            log_likelihood = log_likelihood_estimate_timeseries(
                getattr(config, feature_name), log_array[0], sim_array
            )
            return jnp.exp(_masked_mean(log_likelihood, validity))

        def indication_likelihood(
            feature_name: str,
            log_per_step: jax.Array,
            sim_per_step: jax.Array,
            eval_agents: jax.Array = agent_valid,
        ) -> jax.Array:
            log_indication = jnp.any(log_per_step & log_valid[jnp.newaxis], axis=-1)
            sim_indication = jnp.any(sim_per_step & sim_valid[jnp.newaxis], axis=-1)
            score = log_likelihood_estimate_scenario_level(
                getattr(config, feature_name), log_indication[0], sim_indication
            )
            return jnp.exp(_masked_mean(score, eval_agents))

        per_feature_arrays: dict[str, jax.Array] = {
            "linear_speed": timeseries_likelihood(
                "linear_speed",
                log_features.linear_speed,
                sim_features.linear_speed,
                speed_validity,
            ),
            "linear_acceleration": timeseries_likelihood(
                "linear_acceleration",
                log_features.linear_acceleration,
                sim_features.linear_acceleration,
                acceleration_validity,
            ),
            "angular_speed": timeseries_likelihood(
                "angular_speed",
                log_features.angular_speed,
                sim_features.angular_speed,
                speed_validity,
            ),
            "angular_acceleration": timeseries_likelihood(
                "angular_acceleration",
                log_features.angular_acceleration,
                sim_features.angular_acceleration,
                acceleration_validity,
            ),
            "distance_to_nearest_object": timeseries_likelihood(
                "distance_to_nearest_object",
                log_features.distance_to_nearest_object,
                sim_features.distance_to_nearest_object,
                log_valid,
            ),
            "collision_indication": indication_likelihood(
                "collision_indication",
                log_features.collision_per_step,
                sim_features.collision_per_step,
            ),
            "distance_to_road_edge": timeseries_likelihood(
                "distance_to_road_edge",
                log_features.distance_to_road_edge,
                sim_features.distance_to_road_edge,
                log_valid,
            ),
            "offroad_indication": indication_likelihood(
                "offroad_indication",
                log_features.offroad_per_step,
                sim_features.offroad_per_step,
            ),
        }

        if (
            log_features.time_to_collision is not None
            and sim_features.time_to_collision is not None
        ):
            ttc_validity = (
                speed_validity & jnp.asarray(vehicle_mask).astype(bool)[:, jnp.newaxis]
                if vehicle_mask is not None
                else speed_validity
            )
            per_feature_arrays["time_to_collision"] = timeseries_likelihood(
                "time_to_collision",
                log_features.time_to_collision,
                sim_features.time_to_collision,
                ttc_validity,
            )

        if (
            log_features.traffic_light_violation_per_step is not None
            and sim_features.traffic_light_violation_per_step is not None
        ):
            tl_agents = (
                agent_valid & jnp.asarray(vehicle_mask).astype(bool)
                if vehicle_mask is not None
                else agent_valid
            )
            per_feature_arrays["traffic_light_violation"] = indication_likelihood(
                "traffic_light_violation",
                log_features.traffic_light_violation_per_step,
                sim_features.traffic_light_violation_per_step,
                eval_agents=tl_agents,
            )

        # Transfer all scalar feature likelihoods in a single host sync.
        host_scores = jax.device_get(per_feature_arrays)
        per_feature: dict[str, float] = {name: float(val) for name, val in host_scores.items()}
        return _aggregate_metametric_scores(
            config,
            per_feature,
            kinematic=self._KINEMATIC,
            interactive=self._INTERACTIVE,
            map_features=self._MAP,
        )
