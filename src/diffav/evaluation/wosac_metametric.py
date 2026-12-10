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
from substrax.math import safe_divide, safe_norm

from diffav.core.constants import (
    EXTREMELY_LARGE_DISTANCE,
    ROAD_EDGE_Z_STRETCH,
    WOD_STEP_DURATION_SECONDS,
    WOSAC_2025_METAMETRIC_CONFIG,
    WosacMetametricConfig,
)
from diffav.core.geometry import RoadEdges, signed_distance_to_polylines, wrap_angle
from diffav.evaluation.estimators import (
    log_likelihood_estimate_scenario_level,
    log_likelihood_estimate_timeseries,
)
from diffav.physics.kinematics import (
    compute_kinematic_features,
    compute_kinematic_validity,
)


CORNER_ROUNDING_FACTOR: float = 0.7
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
    """Dynamic traffic-signal stop points, lane directions, states, and optional lane geometry.

    Attributes:
        stop_points: Stop-line coordinates ``(num_signals, num_steps, 2)``.
        directions: Controlled-lane forward tangent vectors ``(num_signals, num_steps, 2)``.
        states: Integer signal states ``(num_signals, num_steps)`` (``1`` and ``4`` are red/stop).
        valid: Boolean validity mask ``(num_signals, num_steps)``.
        lane_polylines: Optional lane centerlines ``(num_lanes, max_points, 2)`` for
            nearest-lane-segment vehicle-to-signal association.
        lane_valid: Optional boolean point-validity mask ``(num_lanes, max_points)``
            paired with ``lane_polylines``.
        signal_lane_indices: Optional ``(num_signals,)`` integer index mapping each
            signal to its controlled lane in ``lane_polylines``.
    """

    stop_points: jax.Array
    directions: jax.Array
    states: jax.Array
    valid: jax.Array
    lane_polylines: jax.Array | None = None
    lane_valid: jax.Array | None = None
    signal_lane_indices: jax.Array | None = None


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


def _ccw_box_corners(
    centers: jax.Array,
    headings: jax.Array,
    dims: jax.Array,
) -> jax.Array:
    """Build counter-clockwise 2D box vertices ``(N, 4, 2)``."""
    hl = 0.5 * dims[:, 0]
    hw = 0.5 * dims[:, 1]
    local_x = jnp.stack([-hl, hl, hl, -hl], axis=-1)
    local_y = jnp.stack([-hw, -hw, hw, hw], axis=-1)
    cos_h = jnp.cos(headings)[:, jnp.newaxis]
    sin_h = jnp.sin(headings)[:, jnp.newaxis]
    world_x = local_x * cos_h - local_y * sin_h + centers[:, 0:1]
    world_y = local_x * sin_h + local_y * cos_h + centers[:, 1:2]
    return jnp.stack([world_x, world_y], axis=-1)


def _downmost_edge(box: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return downmost vertex index ``(B, 1)`` and unit CCW edge vector ``(B, 1, 2)``."""
    idx = jnp.argmin(box[..., 1], axis=-1)[:, jnp.newaxis]
    next_idx = (idx + 1) % 4
    start = jnp.take_along_axis(box, idx[:, :, jnp.newaxis], axis=1)
    end = jnp.take_along_axis(box, next_idx[:, :, jnp.newaxis], axis=1)
    edge = end - start
    direction = safe_divide(edge, safe_norm(edge, axis=-1, keepdims=True))
    return idx, direction


def _minkowski_sum_ccw_boxes(box1: jax.Array, box2: jax.Array) -> jax.Array:
    """Compute CCW 8-vertex Minkowski sum ``(B, 8, 2)`` of two CCW 2D boxes."""
    order_a = jnp.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=jnp.int32)
    order_b = jnp.array([0, 1, 1, 2, 2, 3, 3, 0], dtype=jnp.int32)
    idx1, dir1 = _downmost_edge(box1)
    idx2, dir2 = _downmost_edge(box2)
    cross = dir1[..., 0] * dir2[..., 1] - dir1[..., 1] * dir2[..., 0]
    cond = cross >= 0.0  # (B, 1)

    seq1 = (jnp.where(cond, order_b[jnp.newaxis, :], order_a[jnp.newaxis, :]) + idx1) % 4
    seq2 = (jnp.where(cond, order_a[jnp.newaxis, :], order_b[jnp.newaxis, :]) + idx2) % 4
    pts1 = jnp.take_along_axis(box1, seq1[:, :, jnp.newaxis], axis=1)
    pts2 = jnp.take_along_axis(box2, seq2[:, :, jnp.newaxis], axis=1)
    return pts1 + pts2


def _origin_signed_distance_to_ccw_polygon(polygon: jax.Array) -> jax.Array:
    """Signed distance from the origin ``(0, 0)`` to a batched CCW convex polygon ``(B, M, 2)``."""
    shifted = jnp.concatenate([polygon[:, 1:, :], polygon[:, :1, :]], axis=1)
    edges = shifted - polygon
    edge_lengths = safe_norm(edges, axis=-1)
    tangents = safe_divide(edges, edge_lengths[:, :, jnp.newaxis])
    normals = jnp.stack([-tangents[..., 1], tangents[..., 0]], axis=-1)

    to_origin = -polygon
    vertex_dists = safe_norm(to_origin, axis=-1)
    edge_signed_perp = jnp.sum(-normals * to_origin, axis=-1)
    is_inside = jnp.all(edge_signed_perp <= 0.0, axis=-1)

    proj = jnp.sum(tangents * to_origin, axis=-1)
    prop = safe_divide(proj, edge_lengths, fill_value=-1.0)
    on_edge = (edge_lengths > 0.0) & (prop >= 0.0) & (prop <= 1.0)
    edge_dists = jnp.where(on_edge, jnp.abs(edge_signed_perp), jnp.inf)

    min_dist = jnp.min(jnp.concatenate([edge_dists, vertex_dists], axis=-1), axis=-1)
    return jnp.where(is_inside, -min_dist, min_dist)


def compute_rounded_box_distances(
    centers: jax.Array,
    headings: jax.Array,
    box_dimensions: jax.Array,
    valid: jax.Array,
    *,
    corner_rounding_factor: float = CORNER_ROUNDING_FACTOR,
) -> jax.Array:
    """Signed nearest-neighbour clearance between rounded 2D oriented bounding boxes.

    Mirrors the official WOSAC rounded-rectangle Minkowski signed distance:
    each box is shrunk isotropically by ``0.5 * corner_rounding_factor * min(L, W)``,
    signed distances between shrunk core boxes are evaluated via the 8-gon
    Minkowski difference, and the shrinking radii of both boxes are subtracted.

    Args:
        centers: Planar box centres ``(num_agents, 2)``.
        headings: Box headings in radians ``(num_agents,)``.
        box_dimensions: Box ``[length, width]`` in metres ``(num_agents, 2)``.
        valid: Per-agent boolean validity ``(num_agents,)``.
        corner_rounding_factor: Corner-rounding ratio in ``[0, 1]`` (default ``0.7``).

    Returns:
        Minimum signed clearance to any valid other agent ``(num_agents,)``
        (negative when overlapping, :data:`EXTREMELY_LARGE_DISTANCE` when isolated).
    """
    num_agents = centers.shape[0]
    if num_agents < 2:
        return jnp.full((num_agents,), EXTREMELY_LARGE_DISTANCE, dtype=centers.dtype)

    shrinking = jnp.minimum(box_dimensions[:, 0], box_dimensions[:, 1]) * (
        0.5 * corner_rounding_factor
    )
    core_dims = jnp.maximum(box_dimensions - 2.0 * shrinking[:, jnp.newaxis], 0.0)
    corners = _ccw_box_corners(centers, headings, core_dims)
    neg_corners = -corners

    box1 = jnp.broadcast_to(corners[:, jnp.newaxis, :, :], (num_agents, num_agents, 4, 2)).reshape(
        num_agents * num_agents, 4, 2
    )
    box2 = jnp.broadcast_to(
        neg_corners[jnp.newaxis, :, :, :], (num_agents, num_agents, 4, 2)
    ).reshape(num_agents * num_agents, 4, 2)

    minkowski = _minkowski_sum_ccw_boxes(box1, box2)
    signed_core = _origin_signed_distance_to_ccw_polygon(minkowski).reshape(num_agents, num_agents)
    signed = signed_core - shrinking[:, jnp.newaxis] - shrinking[jnp.newaxis, :]

    valid_bool = jnp.asarray(valid).astype(bool)
    pair_valid = (
        valid_bool[:, jnp.newaxis] & valid_bool[jnp.newaxis, :] & (~jnp.eye(num_agents, dtype=bool))
    )
    masked = jnp.where(pair_valid, signed, EXTREMELY_LARGE_DISTANCE)
    return jnp.min(masked, axis=1)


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


def compute_time_to_collision(
    trajectories: jax.Array,
    box_dimensions: jax.Array,
    valid: jax.Array,
    *,
    object_types: jax.Array | None = None,
    seconds_per_step: float = WOD_STEP_DURATION_SECONDS,
    max_ttc: float = MAXIMUM_TIME_TO_COLLISION_S,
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

    Returns:
        Time-to-collision array ``(num_rollouts, num_agents, num_steps)`` in ``[0, max_ttc]``.
    """
    num_rollouts, num_agents, num_steps = trajectories.shape[:3]
    if num_agents < 2:
        return jnp.full((num_rollouts, num_agents, num_steps), max_ttc, dtype=trajectories.dtype)

    x = trajectories[..., 0]
    y = trajectories[..., 1]
    heading = trajectories[..., 2]
    speed = compute_kinematic_features(
        x, y, jnp.zeros_like(x), heading, seconds_per_step=seconds_per_step
    )[0]  # (K, N, T)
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
    p0 = lane_polylines[:, :-1, :]  # (L, P-1, 2)
    p1 = lane_polylines[:, 1:, :]  # (L, P-1, 2)
    seg_vec = p1 - p0
    seg_len_sq = jnp.sum(seg_vec**2, axis=-1)  # (L, P-1)
    if lane_valid is None:
        seg_valid = seg_len_sq > 0.0
    else:
        lv = jnp.asarray(lane_valid).astype(bool)
        seg_valid = lv[:, :-1] & lv[:, 1:]

    flat_pts = points.reshape(-1, 2)  # (M, 2)
    rel = flat_pts[:, jnp.newaxis, jnp.newaxis, :] - p0[jnp.newaxis, :, :, :]  # (M, L, P-1, 2)
    safe_len_sq = jnp.where(seg_len_sq > 0.0, seg_len_sq, 1.0)
    proj = jnp.sum(rel * seg_vec[jnp.newaxis, :, :, :], axis=-1) / safe_len_sq[jnp.newaxis, :, :]
    t_clamped = jnp.clip(proj, 0.0, 1.0)
    closest = p0[jnp.newaxis, :, :, :] + t_clamped[..., jnp.newaxis] * seg_vec[jnp.newaxis, :, :, :]
    dist_sq = jnp.sum((flat_pts[:, jnp.newaxis, jnp.newaxis, :] - closest) ** 2, axis=-1)
    dist_sq = jnp.where(seg_valid[jnp.newaxis, :, :], dist_sq, jnp.inf)

    per_lane_sq = jnp.min(dist_sq, axis=-1)  # (M, L)
    nearest_lane = jnp.argmin(per_lane_sq, axis=-1).reshape(points.shape[:-1])
    nearest_dist = jnp.sqrt(jnp.maximum(jnp.min(per_lane_sq, axis=-1), 0.0)).reshape(
        points.shape[:-1]
    )
    return nearest_lane, nearest_dist


def compute_red_light_violation(
    trajectories: jax.Array,
    valid: jax.Array,
    traffic_signals: TrafficSignalTrack,
    *,
    object_types: jax.Array | None = None,
    lane_half_width: float = DEFAULT_LANE_HALF_WIDTH_M,
) -> jax.Array:
    """Detect per-step red-light stop-point crossings ``(K, N, T)``.

    Associates each agent to its nearest controlled lane segment (when
    ``traffic_signals.lane_polylines`` is supplied) or its nearest valid stop
    line (when only stop points are supplied), preventing vehicles in an
    adjacent ``GO`` through-lane beside an ``ARROW_STOP`` turn pocket from
    being falsely flagged.

    Args:
        trajectories: Rollout states ``(num_rollouts, num_agents, num_steps, 4)``.
        valid: Per-agent, per-step boolean validity ``(num_agents, num_steps)``.
        traffic_signals: Dynamic traffic-signal tracks.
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
    if traffic_signals.lane_polylines is not None:
        nearest_lane, nearest_dist = _nearest_lane_for_points(
            xy[:, :, :-1, :],
            traffic_signals.lane_polylines,
            traffic_signals.lane_valid,
        )
        sig_lanes = (
            jnp.arange(num_signals, dtype=jnp.int32)
            if traffic_signals.signal_lane_indices is None
            else jnp.asarray(traffic_signals.signal_lane_indices, dtype=jnp.int32)
        )
        associated = (
            (nearest_lane[..., jnp.newaxis] == sig_lanes[jnp.newaxis, jnp.newaxis, jnp.newaxis, :])
            & (nearest_dist[..., jnp.newaxis] <= lane_half_width)
            & on_corridor
        )
    else:
        # Associate to the single nearest valid stop line at t-1 so an agent on
        # an adjacent GO lane is bound to its own lane's signal rather than an
        # adjacent ARROW_STOP pocket within lane_half_width.
        stop_dist_sq = jnp.sum(rel[:, :, :-1, :, :] ** 2, axis=-1)
        valid_sig_prev = sig_valid_ts[jnp.newaxis, jnp.newaxis, 1:, :]
        masked_stop_dist = jnp.where(valid_sig_prev, stop_dist_sq, jnp.inf)
        nearest_sig = jnp.argmin(masked_stop_dist, axis=-1)
        sig_ids = jnp.arange(num_signals, dtype=jnp.int32)[jnp.newaxis, jnp.newaxis, jnp.newaxis, :]
        associated = (nearest_sig[..., jnp.newaxis] == sig_ids) & on_corridor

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


def compute_metametric_features(
    trajectories: jax.Array,
    valid: jax.Array,
    road_edges: RoadEdges,
    collision_threshold: float = 1.0,
    offroad_chunk_size: int | None = None,
    *,
    box_dimensions: jax.Array | None = None,
    traffic_signals: TrafficSignalTrack | None = None,
    object_types: jax.Array | None = None,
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
            ``0.7``-rounded OBB clearance, OBB overlap collisions, and two-tier
            ``time_to_collision``.
        traffic_signals: Optional :class:`TrafficSignalTrack` enabling
            ``traffic_light_violation``.
        object_types: Optional integer WOD object types ``(num_agents,)``
            restricting ``time_to_collision`` and ``traffic_light_violation``
            to vehicles (``OBJECT_TYPE_VEHICLE == 1``).

    Returns:
        The assembled :class:`MetametricFeatures`.
    """
    num_rollouts, num_agents, num_steps = trajectories.shape[:3]
    valid_bool = jnp.asarray(valid).astype(bool)
    x = trajectories[..., 0]
    y = trajectories[..., 1]
    z = jnp.zeros_like(x)
    heading = trajectories[..., 2]
    linear_speed, linear_acceleration, angular_speed, angular_acceleration = (
        compute_kinematic_features(x, y, z, heading)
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
            trajectories, box_dimensions, valid_bool, object_types=object_types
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

    points = jnp.concatenate(
        [xy.reshape(-1, 2), jnp.zeros((num_rollouts * num_agents * num_steps, 1), dtype=xy.dtype)],
        axis=-1,
    )
    distance_to_road_edge = signed_distance_to_polylines(
        points,
        road_edges.polylines,
        road_edges.is_cyclic,
        z_stretch=ROAD_EDGE_Z_STRETCH,
        chunk_size=offroad_chunk_size,
    ).reshape(num_rollouts, num_agents, num_steps)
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
    """Mean of ``values`` over the True entries of ``validity``."""
    valid_bool = jnp.asarray(validity).astype(bool)
    total = jnp.sum(jnp.where(valid_bool, values, 0.0))
    return total / jnp.maximum(jnp.sum(valid_bool.astype(jnp.float32)), 1.0)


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
    ) -> WosacMetametricResult:
        """Score simulated rollouts against the logged scenario.

        Args:
            log_features: Logged-scenario features (``num_rollouts`` = 1).
            sim_features: Simulated-rollout features.

        Returns:
            The per-feature, per-bucket, and combined scores.
        """
        config = self._config
        log_valid = jnp.asarray(log_features.valid).astype(bool)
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
        ) -> float:
            log_likelihood = log_likelihood_estimate_timeseries(
                getattr(config, feature_name), log_array[0], sim_array
            )
            return float(jnp.exp(_masked_mean(log_likelihood, validity)))

        def indication_likelihood(
            feature_name: str,
            log_per_step: jax.Array,
            sim_per_step: jax.Array,
            eval_agents: jax.Array = agent_valid,
        ) -> float:
            log_indication = jnp.any(log_per_step & log_valid[jnp.newaxis], axis=-1)
            sim_indication = jnp.any(sim_per_step & sim_valid[jnp.newaxis], axis=-1)
            score = log_likelihood_estimate_scenario_level(
                getattr(config, feature_name), log_indication[0], sim_indication
            )
            return float(jnp.exp(_masked_mean(score, eval_agents)))

        per_feature: dict[str, float] = {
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
            per_feature["time_to_collision"] = timeseries_likelihood(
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
            per_feature["traffic_light_violation"] = indication_likelihood(
                "traffic_light_violation",
                log_features.traffic_light_violation_per_step,
                sim_features.traffic_light_violation_per_step,
                eval_agents=tl_agents,
            )

        def weight_of(feature_name: str) -> float:
            return getattr(config, feature_name).metametric_weight

        def bucket_score(feature_names: tuple[str, ...]) -> float:
            active = [name for name in feature_names if name in per_feature]
            weighted = sum(weight_of(name) * per_feature[name] for name in active)
            weight_sum = sum(weight_of(name) for name in active)
            return weighted / weight_sum

        active_weight_sum = sum(weight_of(name) for name in per_feature)
        metametric = sum(weight_of(name) * score for name, score in per_feature.items())

        return WosacMetametricResult(
            per_feature=per_feature,
            kinematic_score=bucket_score(self._KINEMATIC),
            interactive_score=bucket_score(self._INTERACTIVE),
            map_score=bucket_score(self._MAP),
            metametric=metametric,
            normalized_metametric=metametric / active_weight_sum,
            active_weight_sum=active_weight_sum,
        )
