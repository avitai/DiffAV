"""Shared geometry utilities for trajectory evaluation.

Provides the WOSAC-conformant signed distance to oriented road-edge
polylines — the shared primitive behind the physics boundary loss, the
safety boundary reward, and offroad evaluation — together with the
:class:`RoadEdges` container and the off-road hinge penalty built on it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from substrax.math import safe_atan2, safe_divide, safe_hypot, safe_norm

from diffav.core.constants import (
    CYCLIC_POLYLINE_TOLERANCE_M2,
    EXTREMELY_LARGE_DISTANCE,
    ROAD_EDGE_Z_STRETCH,
)
from diffav.core.masks import to_bool_mask


def _safe_large_distance(dtype: jnp.dtype, *, for_squared: bool = False) -> jax.Array:
    """Return ``EXTREMELY_LARGE_DISTANCE`` clamped to a finite ceiling for ``dtype``."""
    max_val = float(jnp.finfo(dtype).max)
    limit = 0.5 * math.sqrt(max_val) if for_squared else 0.5 * max_val
    return jnp.asarray(min(EXTREMELY_LARGE_DISTANCE, limit), dtype=dtype)


def _dot_2d(a: jax.Array, b: jax.Array) -> jax.Array:
    """Dot product over the last (2D) axis."""
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1]


def _cross_2d(a: jax.Array, b: jax.Array) -> jax.Array:
    """Signed magnitude of the 2D cross product over the last axis."""
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def wrap_angle(angle: jax.Array) -> jax.Array:
    """Wrap angles into the principal range ``[-pi, pi]``.

    Args:
        angle: Angles in radians, any shape.

    Returns:
        Wrapped angles with the same shape.
    """
    return (angle + jnp.pi) % (2.0 * jnp.pi) - jnp.pi


def to_agent_frame(trajectories: jax.Array, reference_pose: jax.Array) -> jax.Array:
    """Transform trajectories into each agent's own local frame.

    Re-expresses every agent's ``[x, y, heading, speed]`` trajectory relative to
    that agent's reference pose: translate by the reference position, then rotate
    by the negative reference heading so forward is ``+x_local``. This is the
    agent-centric (roto-translation) convention used by the reference trajectory
    models; predicting in it makes each agent's target a small local displacement
    around the origin rather than a large absolute offset. The scalar speed
    channel is rotation-invariant and passes through unchanged. Inverted by
    :func:`from_agent_frame`.

    Args:
        trajectories: ``(..., T, 4)`` with channels ``[x, y, heading, speed]``.
        reference_pose: ``(..., 3)`` per-agent reference ``[x0, y0, yaw0]``,
            broadcasting over the trajectory's step axis.

    Returns:
        Local-frame trajectories with the same shape as ``trajectories``.
    """
    x0 = reference_pose[..., 0, None]
    y0 = reference_pose[..., 1, None]
    yaw0 = reference_pose[..., 2, None]
    cos_yaw = jnp.cos(yaw0)
    sin_yaw = jnp.sin(yaw0)
    delta_x = trajectories[..., 0] - x0
    delta_y = trajectories[..., 1] - y0
    local_x = delta_x * cos_yaw + delta_y * sin_yaw
    local_y = -delta_x * sin_yaw + delta_y * cos_yaw
    local_heading = wrap_angle(trajectories[..., 2] - yaw0)
    return jnp.stack([local_x, local_y, local_heading, trajectories[..., 3]], axis=-1)


def from_agent_frame(local: jax.Array, reference_pose: jax.Array) -> jax.Array:
    """Invert :func:`to_agent_frame`, recovering the shared (world/ego) frame.

    Rotate each agent's local ``[x, y, heading, speed]`` trajectory by the
    positive reference heading, then translate by the reference position. The
    scalar speed channel passes through unchanged.

    Args:
        local: ``(..., T, 4)`` local-frame trajectories ``[x, y, heading, speed]``.
        reference_pose: ``(..., 3)`` per-agent reference ``[x0, y0, yaw0]``.

    Returns:
        Trajectories in the reference pose's frame, same shape as ``local``.
    """
    x0 = reference_pose[..., 0, None]
    y0 = reference_pose[..., 1, None]
    yaw0 = reference_pose[..., 2, None]
    cos_yaw = jnp.cos(yaw0)
    sin_yaw = jnp.sin(yaw0)
    local_x = local[..., 0]
    local_y = local[..., 1]
    world_x = local_x * cos_yaw - local_y * sin_yaw + x0
    world_y = local_x * sin_yaw + local_y * cos_yaw + y0
    world_heading = wrap_angle(local[..., 2] + yaw0)
    return jnp.stack([world_x, world_y, world_heading, local[..., 3]], axis=-1)


def _signed_distance_chunk(
    xyzs: jax.Array,
    polylines: jax.Array,
    is_polyline_cyclic: jax.Array,
    z_stretch: float,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Closest-segment reduction over one chunk of polylines.

    The per-query search core of :func:`signed_distance_to_polylines`, kept
    separate so it can be tiled over polyline chunks. Selects, per query point,
    the segment of minimum ``z_stretch``-scaled 3D distance and reports that
    minimum distance alongside the WOSAC sign and planar 2D distance at it; the
    sign follows the adjacent pair's local convexity when a point projects
    beyond a segment end, exactly as in the reference.

    Args:
        xyzs: Query points, shape ``(num_points, 3)``.
        polylines: Padded polylines, shape ``(num_polylines, num_segments+1,
            4)`` (x, y, z, validity).
        is_polyline_cyclic: Boolean flags, shape ``(num_polylines,)``.
        z_stretch: Factor scaling vertical distances during association.

    Returns:
        A 4-tuple of ``(has_valid, min_distance_sq_3d, sign, distance_2d)``,
        each shape ``(num_points,)``: whether the winning segment is valid, the
        minimum squared scaled 3D distance, the signed convention, and the
        planar 2D distance.
    """
    num_points = xyzs.shape[0]
    num_polylines = polylines.shape[0]
    num_segments = polylines.shape[1] - 1

    # shape: (num_polylines, num_segments+1)
    is_point_valid = to_bool_mask(polylines[:, :, 3])
    # shape: (num_polylines, num_segments)
    is_segment_valid = is_point_valid[:, :-1] & is_point_valid[:, 1:]

    # shape: (num_points, num_polylines, num_segments, 3)
    polylines_xyz = polylines[:, :, :3]
    xyz_starts = polylines_xyz[jnp.newaxis, :, :-1, :]
    xyz_ends = polylines_xyz[jnp.newaxis, :, 1:, :]
    start_to_point = xyzs[:, jnp.newaxis, jnp.newaxis, :3] - xyz_starts
    start_to_end = xyz_ends - xyz_starts

    # Relative coordinate of the point projection on each segment.
    # shape: (num_points, num_polylines, num_segments)
    rel_t = safe_divide(
        _dot_2d(start_to_point[..., :2], start_to_end[..., :2]),
        _dot_2d(start_to_end[..., :2], start_to_end[..., :2]),
    )

    # Squared 3D (z-stretched) distance for association (0 sqrts across P*S).
    segment_to_point = start_to_point - (start_to_end * jnp.clip(rel_t, 0.0, 1.0)[..., jnp.newaxis])
    stretch_vector = jnp.array([1.0, 1.0, z_stretch], dtype=xyzs.dtype)
    stretched = segment_to_point * stretch_vector
    dist_sq_3d = jnp.sum(stretched * stretched, axis=-1)

    flat = (num_points, num_polylines * num_segments)
    dist_sq_3d_flat = dist_sq_3d.reshape(flat)
    is_segment_valid_flat = is_segment_valid.reshape(num_polylines * num_segments)
    large_dist = _safe_large_distance(xyzs.dtype, for_squared=True)
    large_dist_sq = large_dist * large_dist
    masked_dist_sq_3d = jnp.where(
        is_segment_valid_flat[jnp.newaxis], dist_sq_3d_flat, large_dist_sq
    )

    # Closest segment by squared (z-stretched) 3D distance.
    closest_segment_index = jnp.argmin(masked_dist_sq_3d, axis=-1)
    point_idx = jnp.arange(num_points)
    p_idx = closest_segment_index // num_segments
    s_idx = closest_segment_index % num_segments
    best_valid = is_segment_valid_flat[closest_segment_index]
    min_dist_sq_3d = masked_dist_sq_3d[point_idx, closest_segment_index]

    # Evaluate planar Euclidean norm only on the winning segment (N sqrts total)
    # with double-where input guarding when all segments are invalid.
    best_seg_to_pt_2d = segment_to_point[point_idx, p_idx, s_idx, :2]
    safe_best_seg_to_pt_2d = jnp.where(
        best_valid[:, jnp.newaxis],
        best_seg_to_pt_2d,
        jax.lax.stop_gradient(jnp.zeros_like(best_seg_to_pt_2d)),
    )
    distance_2d = jnp.where(best_valid, safe_norm(safe_best_seg_to_pt_2d, axis=-1), large_dist)

    # Polyline-only local convexity (independent of num_points): shape (P, S+1).
    seg_vecs_2d = polylines_xyz[:, 1:, :2] - polylines_xyz[:, :-1, :2]
    seg_starts_2d = polylines_xyz[:, :-1, :2]
    seg_vecs_padded = jnp.concatenate(
        [seg_vecs_2d[:, -1:, :], seg_vecs_2d, seg_vecs_2d[:, :1, :]], axis=-2
    )
    is_locally_convex = _cross_2d(seg_vecs_padded[:, :-1], seg_vecs_padded[:, 1:]) > 0.0

    # Compute sign only on the winning segment and its two adjacent neighbours.
    win_cyclic = is_polyline_cyclic[p_idx]
    prior_s = jnp.where(s_idx > 0, s_idx - 1, jnp.where(win_cyclic, num_segments - 1, 0))
    next_s = jnp.where(
        s_idx < num_segments - 1, s_idx + 1, jnp.where(win_cyclic, 0, num_segments - 1)
    )
    pts_2d = xyzs[:, :2]
    n_win = jnp.sign(_cross_2d(pts_2d - seg_starts_2d[p_idx, s_idx], seg_vecs_2d[p_idx, s_idx]))
    n_prior = jnp.sign(
        _cross_2d(pts_2d - seg_starts_2d[p_idx, prior_s], seg_vecs_2d[p_idx, prior_s])
    )
    n_next = jnp.sign(_cross_2d(pts_2d - seg_starts_2d[p_idx, next_s], seg_vecs_2d[p_idx, next_s]))

    rel_t_win = rel_t[point_idx, p_idx, s_idx]
    prior_valid = is_segment_valid[p_idx, prior_s]
    next_valid = is_segment_valid[p_idx, next_s]
    convex_before = is_locally_convex[p_idx, s_idx]
    convex_after = is_locally_convex[p_idx, s_idx + 1]

    sign_if_before = jnp.where(
        convex_before, jnp.maximum(n_win, n_prior), jnp.minimum(n_win, n_prior)
    )
    sign_if_after = jnp.where(convex_after, jnp.maximum(n_win, n_next), jnp.minimum(n_win, n_next))
    distance_sign = jnp.where(
        (rel_t_win < 0.0) & prior_valid,
        sign_if_before,
        jnp.where((rel_t_win > 1.0) & next_valid, sign_if_after, n_win),
    )
    return best_valid, min_dist_sq_3d, distance_sign, distance_2d


def signed_distance_to_polylines(
    xyzs: jax.Array,
    polylines: jax.Array,
    is_polyline_cyclic: jax.Array | None = None,
    z_stretch: float = 1.0,
    chunk_size: int | None = None,
) -> jax.Array:
    """Signed 2D distance to the boundary defined by oriented polylines.

    Mirrors the official WOSAC map metric: negative distances are inside the
    boundary (on-road), positive outside (off-road). Polylines must be oriented
    with counterclockwise winding, so their port side is on-road. The closest
    segment per query point is selected by 3D distance with the vertical
    component scaled by ``z_stretch``; the returned magnitude is the planar 2D
    distance, and beyond a segment end the sign follows the local convexity of
    the adjacent segment pair, exactly as in the reference implementation.

    Args:
        xyzs: Query points, shape ``(num_points, 3)``.
        polylines: Padded polylines, shape ``(num_polylines, num_segments+1,
            4)`` holding x, y, z, and a validity flag per point (see
            :func:`stack_polylines`). Degenerate (zero-length) segments cause
            undefined behaviour, as in the reference.
        is_polyline_cyclic: Boolean flags, shape ``(num_polylines,)``. When
            ``None``, all polylines are treated as open.
        z_stretch: Factor scaling vertical distances during closest-segment
            association. Road-edge evaluation uses
            :data:`diffav.core.constants.ROAD_EDGE_Z_STRETCH`.
        chunk_size: When set, tile the closest-segment search over polyline
            chunks of this many polylines via :func:`jax.lax.scan`, bounding
            peak memory to ``num_points * chunk_size * num_segments`` instead of
            the full product. The running minimum over chunks reproduces the
            monolithic ``argmin`` exactly, so the result is independent of
            ``chunk_size``; ``None`` (default) evaluates every polyline at once.

    Returns:
        Signed planar distances, shape ``(num_points,)``.
    """
    num_polylines = polylines.shape[0]
    if is_polyline_cyclic is None:
        is_polyline_cyclic = jnp.zeros((num_polylines,), dtype=bool)

    # Sanitize padded invalid vertices once before slicing/reshaping/arithmetic so
    # NaN or overflow-scale padding never triggers debug_nans/debug_infs or leaks
    # NaN gradients through unchunked or chunked scans.
    is_point_valid = polylines[:, :, 3].astype(bool)
    polylines = jnp.where(
        is_point_valid[..., jnp.newaxis],
        polylines,
        jax.lax.stop_gradient(jnp.zeros_like(polylines)),
    )

    if chunk_size is None or chunk_size >= num_polylines:
        _, _, distance_sign, distance_2d = _signed_distance_chunk(
            xyzs, polylines, is_polyline_cyclic, z_stretch
        )
        return distance_sign * distance_2d

    # Pad the polyline axis to a whole number of chunks with all-invalid rows
    # (masked out of the search), then fold a running minimum over the chunks.
    max_length = polylines.shape[1]
    pad = (-num_polylines) % chunk_size
    if pad:
        polylines = jnp.concatenate(
            [polylines, jnp.zeros((pad, max_length, 4), dtype=polylines.dtype)], axis=0
        )
        is_polyline_cyclic = jnp.concatenate(
            [is_polyline_cyclic, jnp.zeros((pad,), dtype=bool)], axis=0
        )
    num_chunks = polylines.shape[0] // chunk_size
    polyline_chunks = polylines.reshape(num_chunks, chunk_size, max_length, 4)
    cyclic_chunks = is_polyline_cyclic.reshape(num_chunks, chunk_size)

    num_points = xyzs.shape[0]
    large_dist = _safe_large_distance(xyzs.dtype, for_squared=True)
    init = (
        jnp.zeros((num_points,), dtype=bool),
        jnp.full((num_points,), large_dist * large_dist, dtype=xyzs.dtype),
        jnp.zeros((num_points,), dtype=xyzs.dtype),
        jnp.zeros((num_points,), dtype=xyzs.dtype),
    )

    def _fold(
        carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
        chunk: tuple[jax.Array, jax.Array],
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array, jax.Array], None]:
        best_valid, best_sq_3d, best_sign, best_2d = carry
        chunk_polylines, chunk_cyclic = chunk
        chunk_valid, min_sq_3d, sign, dist_2d = _signed_distance_chunk(
            xyzs, chunk_polylines, chunk_cyclic, z_stretch
        )
        is_closer = chunk_valid & ((~best_valid) | (min_sq_3d < best_sq_3d))
        return (
            best_valid | chunk_valid,
            jnp.where(is_closer, min_sq_3d, best_sq_3d),
            jnp.where(is_closer, sign, best_sign),
            jnp.where(is_closer, dist_2d, best_2d),
        ), None

    (_, _, distance_sign, distance_2d), _ = jax.lax.scan(
        _fold, init, (polyline_chunks, cyclic_chunks)
    )
    return distance_sign * distance_2d


def _write_polyline(destination: np.ndarray, index: int, polyline: np.ndarray) -> bool:
    """Write one polyline into ``destination[index]`` and report its cyclicity.

    Fills the leading points with ``(x, y, z, validity=1)``, leaving the
    remaining slots at their zero (invalid) initialization.

    Args:
        destination: Pre-zeroed array of shape ``(num_polylines, max_length,
            4)`` written in place.
        index: Row to write into.
        polyline: Points of shape ``(num_points, 3)``; ``num_points`` must not
            exceed ``destination.shape[1]``.

    Returns:
        ``True`` when the polyline's endpoints lie within
        :data:`CYCLIC_POLYLINE_TOLERANCE_M2` of each other (a closed loop).
    """
    length = polyline.shape[0]
    destination[index, :length, :3] = polyline
    destination[index, :length, 3] = 1.0
    gap_sq = float(np.sum((polyline[0] - polyline[-1]) ** 2))
    return gap_sq < CYCLIC_POLYLINE_TOLERANCE_M2


def stack_polylines(
    polylines: Sequence[np.ndarray],
) -> tuple[jax.Array, jax.Array]:
    """Pack variable-length polylines into the padded tensor format.

    Mirrors the reference tensorization: polylines shorter than two points
    are dropped, the rest are zero-padded (validity 0) to the longest
    length, and a polyline whose endpoints lie within
    :data:`CYCLIC_POLYLINE_TOLERANCE_M2` of each other is flagged cyclic.

    Args:
        polylines: Sequence of arrays with shape ``(num_points_i, 3)``.

    Returns:
        A pair of the padded polylines array with shape
        ``(num_polylines, max_length, 4)`` (x, y, z, validity) and the
        boolean cyclic flags with shape ``(num_polylines,)``.

    Raises:
        ValueError: If no polyline has at least two points.
    """
    usable = [np.asarray(p, dtype=np.float32) for p in polylines if len(p) >= 2]
    if not usable:
        raise ValueError("No usable polyline with at least two points was provided.")

    max_length = max(p.shape[0] for p in usable)
    stacked = np.zeros((len(usable), max_length, 4), dtype=np.float32)
    cyclic = np.zeros((len(usable),), dtype=bool)
    for i, polyline in enumerate(usable):
        cyclic[i] = _write_polyline(stacked, i, polyline)
    return jnp.asarray(stacked), jnp.asarray(cyclic)


def stack_polylines_fixed(
    polylines: Sequence[np.ndarray],
    *,
    max_polylines: int,
    max_length: int,
) -> tuple[jax.Array, jax.Array]:
    """Pack polylines into a global fixed ``(max_polylines, max_length, 4)`` tensor.

    Unlike :func:`stack_polylines`, the output shape is independent of the
    input, so a jitted consumer compiles once and reuses the trace across
    every scene. Excess polylines and points beyond the caps are dropped,
    shorter inputs are zero-padded (validity 0), and an empty input yields an
    all-invalid tensor rather than raising — an edge-less scene contributes no
    boundary. To preserve a long polyline's full extent, resample it to
    ``max_length`` before packing; this function truncates.

    Args:
        polylines: Sequence of arrays with shape ``(num_points_i, 3)``.
        max_polylines: Fixed number of polyline rows.
        max_length: Fixed number of points per polyline.

    Returns:
        A pair of the padded polylines array with shape ``(max_polylines,
        max_length, 4)`` and the boolean cyclic flags ``(max_polylines,)``.
    """
    usable = [np.asarray(p, dtype=np.float32)[:max_length] for p in polylines if len(p) >= 2]
    usable = usable[:max_polylines]
    stacked = np.zeros((max_polylines, max_length, 4), dtype=np.float32)
    cyclic = np.zeros((max_polylines,), dtype=bool)
    for i, polyline in enumerate(usable):
        cyclic[i] = _write_polyline(stacked, i, polyline)
    return jnp.asarray(stacked), jnp.asarray(cyclic)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class RoadEdges:
    """Oriented road-edge polylines in the padded tensor format.

    Registered as a JAX pytree so instances trace through ``jit``,
    ``grad``, and ``vmap``. Polylines follow the WOSAC convention:
    counterclockwise winding, so the port side is on-road (negative
    signed distance) and starboard off-road (positive).

    Attributes:
        polylines: Padded polylines, shape ``(num_polylines,
            max_length, 4)`` holding x, y, z, and a validity flag per
            point (see :func:`stack_polylines`).
        is_cyclic: Boolean flags, shape ``(num_polylines,)``, marking
            closed-loop polylines.
    """

    polylines: jax.Array
    is_cyclic: jax.Array

    @classmethod
    def from_polylines(cls, polylines: Sequence[np.ndarray]) -> RoadEdges:
        """Build road edges from variable-length raw polylines.

        Args:
            polylines: Sequence of arrays with shape ``(num_points_i, 3)``.

        Returns:
            The packed road edges.

        Raises:
            ValueError: If no polyline has at least two points.
        """
        stacked, cyclic = stack_polylines(polylines)
        return cls(polylines=stacked, is_cyclic=cyclic)


def signed_distances_to_road_edges(
    positions: jax.Array, road_edges: RoadEdges, chunk_size: int | None = None
) -> jax.Array:
    """Signed road-edge distance at planar positions.

    Query points are placed at ``z = 0``, and closest-segment association
    uses the standard
    :data:`~diffav.core.constants.ROAD_EDGE_Z_STRETCH` vertical scaling.

    Args:
        positions: Planar positions, shape ``(..., 2)``; leading axes
            (agents, timesteps) are flattened.
        road_edges: Oriented road-edge polylines.
        chunk_size: Optional polyline-chunk size bounding peak memory of the
            closest-segment search (see
            :func:`signed_distance_to_polylines`). The result is independent of
            it; ``None`` (default) evaluates every polyline at once.

    Returns:
        Signed distances (positive = off-road), shape ``(num_positions,)``.
    """
    flat = positions.reshape(-1, 2)
    xyzs = jnp.concatenate([flat, jnp.zeros((flat.shape[0], 1), dtype=flat.dtype)], axis=-1)
    return signed_distance_to_polylines(
        xyzs,
        road_edges.polylines,
        road_edges.is_cyclic,
        z_stretch=ROAD_EDGE_Z_STRETCH,
        chunk_size=chunk_size,
    )


def mean_offroad_penalty(
    positions: jax.Array,
    road_edges: RoadEdges,
    valid_mask: jax.Array | None = None,
    *,
    chunk_size: int | None = None,
) -> jax.Array:
    """Mean squared hinge on the signed distance to road edges.

    On-road positions (negative signed distance) contribute zero;
    off-road positions contribute their squared distance to the nearest
    boundary. The penalty is differentiable, so its gradient pushes
    off-road positions back inside the drivable area.

    Args:
        positions: Planar positions, shape ``(..., 2)``; leading axes
            (agents, timesteps) are flattened.
        road_edges: Oriented road-edge polylines.
        valid_mask: Optional boolean validity mask matching ``positions.shape[:-1]``.
            Masked entries are zero-substituted before distance evaluation
            (double-where) so padded ``NaN`` positions never leak ``NaN``
            gradients into valid entries.
        chunk_size: Optional polyline-chunk size forwarded to
            :func:`signed_distances_to_road_edges` to bound peak memory.

    Returns:
        Scalar mean penalty over all valid positions.
    """
    if valid_mask is None:
        signed = signed_distances_to_road_edges(positions, road_edges, chunk_size=chunk_size)
        return jnp.mean(jnp.maximum(signed, 0.0) ** 2)
    mask = to_bool_mask(valid_mask)
    safe_positions = jnp.where(mask[..., jnp.newaxis], positions, 0.0)
    signed = signed_distances_to_road_edges(safe_positions, road_edges, chunk_size=chunk_size)
    mask_flat = mask.reshape(-1)
    penalties = jnp.where(mask_flat, jnp.maximum(signed, 0.0) ** 2, 0.0)
    denom = jnp.maximum(jnp.sum(mask_flat.astype(penalties.dtype)), 1.0)
    return jnp.sum(penalties) / denom


_FRENET_DENOMINATOR_EPS: float = 1e-4


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class FrenetReferencePoint:
    """Matched reference-curve sample for third-order Frenet-Serret conversion.

    Attributes:
        s: Arc-length station along the reference curve, shape ``(...)``.
        x: Reference planar x-coordinate in meters, shape ``(...)``.
        y: Reference planar y-coordinate in meters, shape ``(...)``.
        theta: Reference tangent heading in radians, shape ``(...)``.
        kappa: Reference signed curvature ``d(theta)/ds`` in ``1/m``, shape ``(...)``.
        dkappa: Reference curvature derivative ``d(kappa)/ds`` in ``1/m^2``, shape ``(...)``.
    """

    s: jax.Array
    x: jax.Array
    y: jax.Array
    theta: jax.Array
    kappa: jax.Array
    dkappa: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class FrenetState:
    """Third-order longitudinal and lateral Frenet state (Werling et al., ICRA 2010).

    Attributes:
        s: Longitudinal state ``[s, s_dot, s_ddot]`` wrt time, shape ``(..., 3)``.
        d: Lateral state ``[d, d', d'']`` wrt arc length ``s``, shape ``(..., 3)``.
    """

    s: jax.Array
    d: jax.Array


def _guarded_divide(
    numerator: jax.Array,
    denominator: jax.Array,
    eps: float,
) -> jax.Array:
    """Unbiased quotient where ``|denominator| > eps``, zero with zero gradient otherwise."""
    active_den = jnp.where(jnp.abs(denominator) > eps, denominator, 0.0)
    return safe_divide(numerator, active_den)


def cartesian_to_frenet(
    reference: FrenetReferencePoint,
    *,
    x: jax.Array,
    y: jax.Array,
    v: jax.Array,
    a: jax.Array,
    theta: jax.Array,
    kappa: jax.Array,
    eps: float = _FRENET_DENOMINATOR_EPS,
) -> FrenetState:
    """Convert planar Cartesian state to third-order Frenet coordinates.

    Implements the third-order Frenet-Serret equations of Werling et al.
    (ICRA 2010), guarding both chart singularities — the center-of-curvature
    focal boundary ``1 - r_kappa * d = 0`` and perpendicular heading
    ``cos(theta - r_theta) = 0`` — via :func:`substrax.math.safe_divide` and
    preserving the exact unit-normal derivative right at ``d = 0``.

    Args:
        reference: Closest point on the reference curve.
        x: Cartesian x-position in meters, shape ``(...)``.
        y: Cartesian y-position in meters, shape ``(...)``.
        v: Scalar speed in ``m/s``, shape ``(...)``.
        a: Tangential acceleration in ``m/s^2``, shape ``(...)``.
        theta: Heading angle in radians, shape ``(...)``.
        kappa: Path curvature in ``1/m``, shape ``(...)``.
        eps: Positive chart-singularity guard threshold.

    Returns:
        :class:`FrenetState` with ``s`` ``[s, s_dot, s_ddot]`` and ``d`` ``[d, d', d'']``.
    """
    dx = x - reference.x
    dy = y - reference.y
    cos_theta_r = jnp.cos(reference.theta)
    sin_theta_r = jnp.sin(reference.theta)

    cross_rd_nd = cos_theta_r * dy - sin_theta_r * dx
    sign = jnp.where(cross_rd_nd >= 0.0, 1.0, -1.0)
    on_curve = (dx == 0.0) & (dy == 0.0)
    d = jnp.where(on_curve, cross_rd_nd, sign * safe_hypot(dx, dy))

    delta_theta = wrap_angle(theta - reference.theta)
    cos_delta_theta = jnp.cos(delta_theta)
    sin_delta_theta = jnp.sin(delta_theta)
    tan_delta_theta = _guarded_divide(sin_delta_theta, cos_delta_theta, eps)

    one_minus_kappa_r_d = 1.0 - reference.kappa * d
    d_prime = one_minus_kappa_r_d * tan_delta_theta
    kappa_r_d_prime = reference.dkappa * d + reference.kappa * d_prime

    one_over_cos = _guarded_divide(one_minus_kappa_r_d, cos_delta_theta, eps)
    delta_theta_prime = one_over_cos * kappa - reference.kappa
    cos_sq = cos_delta_theta * cos_delta_theta
    d_pprime = -kappa_r_d_prime * tan_delta_theta + _guarded_divide(
        one_minus_kappa_r_d * delta_theta_prime,
        cos_sq,
        eps * eps,
    )

    s_dot = _guarded_divide(v * cos_delta_theta, one_minus_kappa_r_d, eps)
    s_ddot = _guarded_divide(
        a * cos_delta_theta - (s_dot * s_dot) * (d_prime * delta_theta_prime - kappa_r_d_prime),
        one_minus_kappa_r_d,
        eps,
    )

    s_cond = jnp.stack([jnp.broadcast_to(reference.s, d.shape), s_dot, s_ddot], axis=-1)
    d_cond = jnp.stack([d, d_prime, d_pprime], axis=-1)
    return FrenetState(s=s_cond, d=d_cond)


def frenet_to_cartesian(
    reference: FrenetReferencePoint,
    state: FrenetState,
    *,
    eps: float = _FRENET_DENOMINATOR_EPS,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Invert :func:`cartesian_to_frenet`, recovering Cartesian ``(x, y, theta, kappa, v, a)``.

    Args:
        reference: Reference-curve sample at station ``s = state.s[..., 0]``.
        state: Third-order :class:`FrenetState` ``(s, d)``.
        eps: Positive chart-singularity guard threshold.

    Returns:
        Six-tuple ``(x, y, theta, kappa, v, a)``, each matching the leading shape of ``state``.
    """
    s_dot = state.s[..., 1]
    s_ddot = state.s[..., 2]
    d = state.d[..., 0]
    d_prime = state.d[..., 1]
    d_pprime = state.d[..., 2]

    cos_theta_r = jnp.cos(reference.theta)
    sin_theta_r = jnp.sin(reference.theta)
    x = reference.x - sin_theta_r * d
    y = reference.y + cos_theta_r * d

    one_minus_kappa_r_d = 1.0 - reference.kappa * d
    tan_delta_theta = _guarded_divide(d_prime, one_minus_kappa_r_d, eps)
    guarded_den = jnp.where(jnp.abs(one_minus_kappa_r_d) > eps, one_minus_kappa_r_d, 0.0)
    delta_theta = safe_atan2(d_prime, guarded_den)
    cos_delta_theta = jnp.cos(delta_theta)
    theta = wrap_angle(delta_theta + reference.theta)

    kappa_r_d_prime = reference.dkappa * d + reference.kappa * d_prime
    inner_kappa = (
        _guarded_divide(
            (d_pprime + kappa_r_d_prime * tan_delta_theta) * (cos_delta_theta * cos_delta_theta),
            one_minus_kappa_r_d,
            eps,
        )
        + reference.kappa
    )
    kappa = _guarded_divide(inner_kappa * cos_delta_theta, one_minus_kappa_r_d, eps)

    d_dot = d_prime * s_dot
    v = safe_hypot(one_minus_kappa_r_d * s_dot, d_dot)

    delta_theta_prime = (
        _guarded_divide(one_minus_kappa_r_d * kappa, cos_delta_theta, eps) - reference.kappa
    )
    a = _guarded_divide(
        s_ddot * one_minus_kappa_r_d
        + (s_dot * s_dot) * (d_prime * delta_theta_prime - kappa_r_d_prime),
        cos_delta_theta,
        eps,
    )
    return x, y, theta, kappa, v, a


CORNER_ROUNDING_FACTOR: float = 0.7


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
    cond = cross >= 0.0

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
    # A degenerate 0-area polygon (point or 1-D segment at corner_rounding_factor=1.0)
    # has empty interior; checking positive shoelace area prevents sign inversion.
    two_area = jnp.sum(
        polygon[..., 0] * shifted[..., 1] - polygon[..., 1] * shifted[..., 0],
        axis=-1,
    )
    is_inside = (two_area > 0.0) & jnp.all(edge_signed_perp <= 0.0, axis=-1)

    proj = jnp.sum(tangents * to_origin, axis=-1)
    prop = safe_divide(proj, edge_lengths, fill_value=-1.0)
    on_edge = (edge_lengths > 0.0) & (prop >= 0.0) & (prop <= 1.0)
    off_edge_bound = jax.lax.stop_gradient(jnp.max(vertex_dists, axis=-1, keepdims=True) + 1.0)
    edge_dists = jnp.where(on_edge, jnp.abs(edge_signed_perp), off_edge_bound)

    min_dist = jnp.min(jnp.concatenate([edge_dists, vertex_dists], axis=-1), axis=-1)
    return jnp.where(is_inside, -min_dist, min_dist)


def pairwise_rounded_box_distances(
    centers: jax.Array,
    headings: jax.Array,
    box_dimensions: jax.Array,
    *,
    corner_rounding_factor: float = CORNER_ROUNDING_FACTOR,
) -> jax.Array:
    """Compute full ``(N, N)`` signed clearance matrix between 2D rounded OBBs.

    Supports sharp OBBs (``corner_rounding_factor=0.0``), WOSAC rounded OBBs
    (``0.7``), and exact analytic capsules/circles (``1.0``) under one unified
    differentiable Minkowski formulation.

    Args:
        centers: Planar box centres ``(num_agents, 2)``.
        headings: Box headings in radians ``(num_agents,)``.
        box_dimensions: Box ``[length, width]`` in metres ``(num_agents, 2)``.
        corner_rounding_factor: Corner-rounding ratio in ``[0, 1]``.

    Returns:
        Symmetric signed clearance matrix ``(num_agents, num_agents)``.
    """
    num_agents = centers.shape[0]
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
    return signed_core - shrinking[:, jnp.newaxis] - shrinking[jnp.newaxis, :]


def one_to_many_rounded_box_distances(
    ego_center: jax.Array,
    ego_heading: jax.Array,
    ego_dimensions: jax.Array,
    other_centers: jax.Array,
    other_headings: jax.Array,
    other_dimensions: jax.Array,
    *,
    corner_rounding_factor: float = CORNER_ROUNDING_FACTOR,
) -> jax.Array:
    """Signed clearance from one ego rounded OBB to ``N`` other OBBs in ``O(N)`` work.

    Matches row ``0, 1:`` of :func:`pairwise_rounded_box_distances` without
    forming the ``(N + 1, N + 1)`` all-pairs Minkowski matrix.

    Args:
        ego_center: Ego centre ``(2,)``.
        ego_heading: Ego heading scalar (rad).
        ego_dimensions: Ego ``[length, width]`` ``(2,)``.
        other_centers: Neighbour centres ``(N, 2)``.
        other_headings: Neighbour headings ``(N,)`` (rad).
        other_dimensions: Neighbour ``[length, width]`` ``(N, 2)``.
        corner_rounding_factor: Corner-rounding ratio in ``[0, 1]``.

    Returns:
        Signed clearances ``(N,)`` (negative when overlapping).
    """
    num_others = other_centers.shape[0]
    if num_others == 0:
        return jnp.zeros((0,), dtype=ego_center.dtype)
    ego_shrink = jnp.minimum(ego_dimensions[0], ego_dimensions[1]) * (0.5 * corner_rounding_factor)
    ego_core = jnp.maximum(ego_dimensions - 2.0 * ego_shrink, 0.0)
    ego_corners = _ccw_box_corners(
        ego_center[jnp.newaxis, :],
        jnp.asarray(ego_heading)[jnp.newaxis],
        ego_core[jnp.newaxis, :],
    )  # (1, 4, 2)
    other_shrink = jnp.minimum(other_dimensions[:, 0], other_dimensions[:, 1]) * (
        0.5 * corner_rounding_factor
    )
    other_core = jnp.maximum(other_dimensions - 2.0 * other_shrink[:, jnp.newaxis], 0.0)
    neg_other_corners = -_ccw_box_corners(other_centers, other_headings, other_core)  # (N, 4, 2)
    ego_box = jnp.broadcast_to(ego_corners, (num_others, 4, 2))
    minkowski = _minkowski_sum_ccw_boxes(ego_box, neg_other_corners)
    signed_core = _origin_signed_distance_to_ccw_polygon(minkowski)
    return signed_core - ego_shrink - other_shrink


def compute_rounded_box_distances(
    centers: jax.Array,
    headings: jax.Array,
    box_dimensions: jax.Array,
    valid: jax.Array,
    *,
    corner_rounding_factor: float = CORNER_ROUNDING_FACTOR,
) -> jax.Array:
    """Signed nearest-neighbour clearance between rounded 2D oriented bounding boxes.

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
        return jnp.full((num_agents,), _safe_large_distance(centers.dtype), dtype=centers.dtype)

    signed = pairwise_rounded_box_distances(
        centers,
        headings,
        box_dimensions,
        corner_rounding_factor=corner_rounding_factor,
    )
    valid_bool = to_bool_mask(valid)
    pair_valid = (
        valid_bool[:, jnp.newaxis] & valid_bool[jnp.newaxis, :] & (~jnp.eye(num_agents, dtype=bool))
    )
    masked = jnp.where(pair_valid, signed, _safe_large_distance(signed.dtype))
    return jnp.min(masked, axis=1)


def pairwise_collision_penalty(
    trajectories: jax.Array,
    threshold: float,
    *,
    valid_mask: jax.Array | None = None,
    box_dimensions: jax.Array | None = None,
    corner_rounding_factor: float = CORNER_ROUNDING_FACTOR,
) -> jax.Array:
    """Compute mean squared pairwise clearance violation ``max(0, threshold - d)^2``.

    Uses centre-to-centre Euclidean distance when ``box_dimensions`` is ``None``
    and exact rounded-OBB signed clearance (:func:`pairwise_rounded_box_distances`)
    when ``box_dimensions`` ``(num_agents, 2)`` is supplied.

    Args:
        trajectories: Scene trajectories ``(num_agents, future_steps, 4)``.
        threshold: Minimum safe clearance threshold in metres.
        valid_mask: Optional per-step validity ``(num_agents, future_steps)``.
        box_dimensions: Optional per-agent ``[length, width]`` ``(num_agents, 2)``.
        corner_rounding_factor: OBB corner-rounding ratio in ``[0, 1]``.

    Returns:
        Scalar non-negative collision penalty.
    """
    num_agents = trajectories.shape[0]
    if num_agents < 2:
        return jnp.asarray(0.0, dtype=trajectories.dtype)

    step_bool = valid_mask.astype(bool) if valid_mask is not None else None
    safe_trajectories = (
        jnp.where(step_bool[:, :, jnp.newaxis], trajectories, 0.0)
        if step_bool is not None
        else trajectories
    )
    positions = safe_trajectories[:, :, :2]

    if box_dimensions is None:
        diff = positions[:, jnp.newaxis, :, :] - positions[jnp.newaxis, :, :, :]
        dist = safe_norm(diff, axis=-1)
    else:
        headings = safe_trajectories[:, :, 2]
        dims = jnp.asarray(box_dimensions, dtype=trajectories.dtype)
        if step_bool is not None:
            agent_valid = jnp.any(step_bool, axis=-1)
            dims = jnp.where(agent_valid[:, jnp.newaxis], dims, jnp.asarray(1.0, dtype=dims.dtype))
        # vmap over time axis T: (T, N, 2) & (T, N) -> (T, N, N) -> (N, N, T).
        dist_t = jax.vmap(
            lambda pos_t, head_t: pairwise_rounded_box_distances(
                pos_t,
                head_t,
                dims,
                corner_rounding_factor=corner_rounding_factor,
            )
        )(jnp.swapaxes(positions, 0, 1), jnp.swapaxes(headings, 0, 1))
        dist = jnp.moveaxis(dist_t, 0, -1)

    penalty = jax.nn.relu(jnp.asarray(threshold, dtype=dist.dtype) - dist) ** 2
    not_self = ~jnp.eye(num_agents, dtype=bool)[:, :, jnp.newaxis]
    penalty = jnp.where(not_self, penalty, 0.0)

    if step_bool is None:
        denom = float(num_agents * (num_agents - 1) * positions.shape[1])
        return jnp.sum(penalty) / max(denom, 1.0)

    pair_bool = step_bool[:, jnp.newaxis, :] & step_bool[jnp.newaxis, :, :] & not_self
    pair_count = jnp.sum(pair_bool.astype(penalty.dtype))
    return safe_divide(jnp.sum(jnp.where(pair_bool, penalty, 0.0)), pair_count)
