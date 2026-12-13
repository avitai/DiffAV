"""Pure-JAX/NumPy conversion from aggregated WOD dicts to :class:`DrivingSceneBatch`."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax.numpy as jnp
import numpy as np

from diffav.core.constants import (
    ROADGRAPH_DIR,
    ROADGRAPH_ID,
    ROADGRAPH_TYPE,
    ROADGRAPH_VALID,
    ROADGRAPH_XYZ,
    STATE_BBOX_YAW,
    STATE_HEIGHT,
    STATE_IS_SDC,
    STATE_LENGTH,
    STATE_TIMESTAMP_MICROS,
    STATE_TRACKS_TO_PREDICT,
    STATE_TYPE,
    STATE_VALID,
    STATE_VELOCITY_X,
    STATE_VELOCITY_Y,
    STATE_WIDTH,
    STATE_X,
    STATE_Y,
    STATE_Z,
    WOD_FUTURE_STEPS,
    WOD_HISTORY_STEPS,
    WOD_STEP_DURATION_SECONDS,
)
from diffav.core.geometry import wrap_angle
from diffav.core.masks import SceneMaskBundle
from diffav.core.scene import (
    AgentTrajectoryBatch,
    CoordinateFrame,
    DrivingSceneBatch,
    ScenarioClock,
    VectorMapBatch,
)
from diffav.data.road_edges import fixed_shape_road_edges_from_wod_dict
from diffav.evaluation.wosac_metametric import TrafficSignalTrack


_WOD_LANE_CENTER_TYPES: tuple[int, int, int] = (1, 2, 3)


def _masked_finite_diff(series: np.ndarray, valid: np.ndarray, dt: float) -> np.ndarray:
    """Compute forward/backward finite differences masked by consecutive validity."""
    diff = np.zeros_like(series, dtype=np.float32)
    if series.shape[-1] < 2:
        return diff
    pair_valid = valid[..., :-1] & valid[..., 1:]
    delta = np.where(pair_valid, (series[..., 1:] - series[..., :-1]) / dt, 0.0)
    diff[..., :-1] = delta
    diff[..., -1] = delta[..., -1]
    return np.where(valid, diff, 0.0).astype(np.float32)


def _masked_yaw_rate(yaw: np.ndarray, valid: np.ndarray, dt: float) -> np.ndarray:
    """Compute wrapped angular velocity ``d(yaw)/dt`` masked by consecutive validity."""
    rate = np.zeros_like(yaw, dtype=np.float32)
    if yaw.shape[-1] < 2:
        return rate
    pair_valid = valid[..., :-1] & valid[..., 1:]
    dyaw = ((yaw[..., 1:] - yaw[..., :-1] + np.pi) % (2.0 * np.pi)) - np.pi
    delta = np.where(pair_valid, dyaw / dt, 0.0)
    rate[..., :-1] = delta
    rate[..., -1] = delta[..., -1]
    return np.where(valid, rate, 0.0).astype(np.float32)


def _pack_vector_map(
    raw: Mapping[str, Any],
    *,
    max_polylines: int,
    max_points_per_polyline: int,
) -> VectorMapBatch:
    """Group ``roadgraph_samples/*`` points by feature ID into fixed-shape polylines."""
    rg_xyz = np.asarray(raw[ROADGRAPH_XYZ], dtype=np.float32).reshape(-1, 3)
    rg_dir = np.asarray(raw[ROADGRAPH_DIR], dtype=np.float32).reshape(-1, 3)
    rg_type = np.asarray(raw[ROADGRAPH_TYPE], dtype=np.int32).reshape(-1)
    rg_id = np.asarray(raw[ROADGRAPH_ID], dtype=np.int64).reshape(-1)
    rg_valid = np.asarray(raw[ROADGRAPH_VALID]).reshape(-1) == 1

    poly_xyz = np.zeros((max_polylines, max_points_per_polyline, 3), dtype=np.float32)
    poly_dir = np.zeros((max_polylines, max_points_per_polyline, 3), dtype=np.float32)
    poly_types = np.zeros((max_polylines,), dtype=np.int32)
    poly_valid = np.zeros((max_polylines, max_points_per_polyline), dtype=bool)

    valid_ids = np.unique(rg_id[rg_valid])[:max_polylines]
    for slot, feat_id in enumerate(valid_ids):
        mask = rg_valid & (rg_id == feat_id)
        pts = rg_xyz[mask][:max_points_per_polyline]
        dirs = rg_dir[mask][:max_points_per_polyline]
        count = pts.shape[0]
        poly_xyz[slot, :count] = pts
        poly_dir[slot, :count] = dirs
        poly_types[slot] = int(rg_type[mask][0])
        poly_valid[slot, :count] = True

    edges = fixed_shape_road_edges_from_wod_dict(
        raw,
        max_edges=max_polylines,
        max_points=max_points_per_polyline,
    )
    return VectorMapBatch(
        polylines_xyz=jnp.asarray(poly_xyz),
        polyline_directions=jnp.asarray(poly_dir),
        polyline_types=jnp.asarray(poly_types),
        polyline_valid=jnp.asarray(poly_valid),
        road_edges=edges,
    )


def _representative_dimensions(
    length: np.ndarray,
    width: np.ndarray,
    height: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    """Extract per-agent ``(length, width, height)`` from the first valid observation."""
    first_idx = np.argmax(valid, axis=-1)
    has_valid = np.any(valid, axis=-1)
    rows = np.arange(valid.shape[0])
    rep_l = np.where(has_valid, length[rows, first_idx], 0.0)
    rep_w = np.where(has_valid, width[rows, first_idx], 0.0)
    rep_h = np.where(has_valid, height[rows, first_idx], 0.0)
    return np.stack([rep_l, rep_w, rep_h], axis=-1).astype(np.float32)


def wod_dict_to_driving_scene_batch(
    raw: Mapping[str, Any],
    *,
    max_polylines: int = 256,
    max_points_per_polyline: int = 32,
    dt: float = WOD_STEP_DURATION_SECONDS,
    history_steps: int = WOD_HISTORY_STEPS,
    future_steps: int = WOD_FUTURE_STEPS,
) -> DrivingSceneBatch:
    """Convert an aggregated WOD Motion scenario dict into a FLU :class:`DrivingSceneBatch`.

    Args:
        raw: Scenario dict carrying ``state/all/*`` and ``roadgraph_samples/*`` arrays.
        max_polylines: Fixed polyline capacity for :class:`VectorMapBatch`.
        max_points_per_polyline: Fixed sample count per polyline.
        dt: Step duration in seconds.
        history_steps: Number of history steps including current decision step.
        future_steps: Number of future steps.

    Returns:
        Populated :class:`DrivingSceneBatch` in right-handed FLU coordinates.
    """
    valid = np.asarray(raw[STATE_VALID]) == 1
    x = np.where(valid, np.asarray(raw[STATE_X], dtype=np.float32), 0.0)
    y = np.where(valid, np.asarray(raw[STATE_Y], dtype=np.float32), 0.0)
    z = np.where(
        valid,
        np.asarray(raw.get(STATE_Z, np.zeros_like(x)), dtype=np.float32),
        0.0,
    )
    yaw_wrapped = np.asarray(wrap_angle(jnp.asarray(raw[STATE_BBOX_YAW], dtype=jnp.float32)))
    yaw = np.where(valid, yaw_wrapped, 0.0)
    vx = np.where(valid, np.asarray(raw[STATE_VELOCITY_X], dtype=np.float32), 0.0)
    vy = np.where(valid, np.asarray(raw[STATE_VELOCITY_Y], dtype=np.float32), 0.0)
    vz = _masked_finite_diff(z, valid, dt)
    ax = _masked_finite_diff(vx, valid, dt)
    ay = _masked_finite_diff(vy, valid, dt)
    yaw_rate = _masked_yaw_rate(yaw, valid, dt)

    sin_yaw = np.where(valid, np.sin(yaw), 0.0).astype(np.float32)
    cos_yaw = np.where(valid, np.cos(yaw), 1.0).astype(np.float32)
    kinematics = np.stack(
        [x, y, z, sin_yaw, cos_yaw, vx, vy, vz, ax, ay, yaw_rate],
        axis=-1,
    ).astype(np.float32)

    dims = _representative_dimensions(
        np.asarray(raw[STATE_LENGTH], dtype=np.float32),
        np.asarray(raw[STATE_WIDTH], dtype=np.float32),
        np.asarray(raw.get(STATE_HEIGHT, np.zeros_like(x)), dtype=np.float32),
        valid,
    )
    raw_types = np.maximum(np.asarray(raw[STATE_TYPE], dtype=np.int32), 0)
    is_ego = np.asarray(raw[STATE_IS_SDC]) == 1
    is_eval = np.asarray(raw.get(STATE_TRACKS_TO_PREDICT, raw[STATE_IS_SDC])) > 0

    vector_map = _pack_vector_map(
        raw,
        max_polylines=max_polylines,
        max_points_per_polyline=max_points_per_polyline,
    )
    poly_token_valid = jnp.any(vector_map.polyline_valid, axis=-1)
    masks = SceneMaskBundle.from_step_valid(
        jnp.asarray(valid),
        evaluated_mask=jnp.asarray(is_eval),
        scene_token_valid=poly_token_valid,
    )
    agents = AgentTrajectoryBatch(
        kinematics=jnp.asarray(kinematics),
        dimensions=jnp.asarray(dims),
        agent_classes=jnp.asarray(raw_types, dtype=jnp.int32),
        is_ego=jnp.asarray(is_ego),
        is_eval_target=jnp.asarray(is_eval),
        masks=masks,
    )

    total_steps = valid.shape[-1]
    if STATE_TIMESTAMP_MICROS in raw:
        ego_rows = np.where(is_ego)[0]
        ref_row = int(ego_rows[0]) if len(ego_rows) > 0 else 0
        ts_micros = np.asarray(raw[STATE_TIMESTAMP_MICROS])[ref_row]
        timestamps_s = np.where(
            ts_micros >= 0,
            ts_micros.astype(np.float64) * 1e-6,
            np.arange(total_steps, dtype=np.float64) * dt,
        ).astype(np.float32)
    else:
        timestamps_s = (np.arange(total_steps, dtype=np.float32) * dt).astype(np.float32)

    return DrivingSceneBatch(
        agents=agents,
        vector_map=vector_map,
        timestamps_s=jnp.asarray(timestamps_s),
        clock=ScenarioClock(dt=dt, history_steps=history_steps, future_steps=future_steps),
        frame=CoordinateFrame.FLU,
        source_dataset="waymo_open_dataset",
    )


def _extract_lane_centerlines(
    raw: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[int, int], dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Extract all valid WOD roadgraph lane centerlines ``(L, P, 2)`` and tangent dirs."""
    rg_xyz = np.asarray(raw[ROADGRAPH_XYZ], dtype=np.float32).reshape(-1, 3)
    rg_dir = np.asarray(raw[ROADGRAPH_DIR], dtype=np.float32).reshape(-1, 3)
    rg_type = np.asarray(raw[ROADGRAPH_TYPE], dtype=np.int32).reshape(-1)
    rg_id = np.asarray(raw[ROADGRAPH_ID], dtype=np.int64).reshape(-1)
    rg_valid = (np.asarray(raw[ROADGRAPH_VALID]).reshape(-1) == 1) & np.isin(
        rg_type, _WOD_LANE_CENTER_TYPES
    )

    lane_points: list[np.ndarray] = []
    lane_id_to_idx: dict[int, int] = {}
    lane_geom: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for lane_id in np.unique(rg_id[rg_valid]):
        mask = rg_valid & (rg_id == lane_id)
        pts = rg_xyz[mask, :2]
        if pts.shape[0] < 2:
            continue
        lane_id_int = int(lane_id)
        lane_id_to_idx[lane_id_int] = len(lane_points)
        lane_points.append(pts)
        lane_geom[lane_id_int] = (pts, rg_dir[mask, :2])

    if not lane_points:
        return (
            np.zeros((0, 2, 2), dtype=np.float32),
            np.zeros((0, 2), dtype=bool),
            lane_id_to_idx,
            lane_geom,
        )

    max_pts = max(p.shape[0] for p in lane_points)
    polys = np.zeros((len(lane_points), max_pts, 2), dtype=np.float32)
    valid = np.zeros((len(lane_points), max_pts), dtype=bool)
    for idx, pts in enumerate(lane_points):
        polys[idx, : pts.shape[0]] = pts
        valid[idx, : pts.shape[0]] = True
    return polys, valid, lane_id_to_idx, lane_geom


def _load_tl_window(
    raw: Mapping[str, Any],
    *,
    start_step: int,
    num_steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read ``(T, S)`` traffic-light arrays from ``traffic_light_state/{all,future}/*``."""
    prefix = (
        "traffic_light_state/all"
        if "traffic_light_state/all/id" in raw
        else "traffic_light_state/future"
    )
    end_step = start_step + num_steps
    sl = slice(start_step, end_step) if prefix.endswith("/all") else slice(0, num_steps)
    tl_id = np.asarray(raw[f"{prefix}/id"], dtype=np.int64)[sl]
    tl_state = np.asarray(raw[f"{prefix}/state"], dtype=np.int32)[sl]
    tl_valid = np.asarray(raw[f"{prefix}/valid"])[sl] == 1
    tl_x = np.asarray(raw[f"{prefix}/x"], dtype=np.float32)[sl]
    tl_y = np.asarray(raw[f"{prefix}/y"], dtype=np.float32)[sl]
    return tl_id, tl_state, tl_valid, tl_x, tl_y


def _lane_tangent_at_point(
    stop_xy: np.ndarray,
    lane_pts: np.ndarray,
    lane_dirs: np.ndarray,
) -> np.ndarray:
    """Return unit lane forward tangent at the lane sample nearest ``stop_xy``."""
    nearest = int(np.argmin(np.sum((lane_pts - stop_xy) ** 2, axis=-1)))
    tangent = lane_dirs[nearest]
    norm = float(np.linalg.norm(tangent))
    if norm > 1e-6:
        return (tangent / norm).astype(np.float32)
    seg = lane_pts[min(nearest + 1, lane_pts.shape[0] - 1)] - lane_pts[max(nearest - 1, 0)]
    seg_norm = float(np.linalg.norm(seg))
    if seg_norm > 1e-6:
        return (seg / seg_norm).astype(np.float32)
    return np.array([1.0, 0.0], dtype=np.float32)


def traffic_signal_track_from_wod_dict(
    raw: Mapping[str, Any],
    *,
    start_step: int = WOD_HISTORY_STEPS,
    num_steps: int = WOD_FUTURE_STEPS,
) -> TrafficSignalTrack:
    """Build a lane-associated :class:`TrafficSignalTrack` from a WOD Motion scenario dict.

    Extracts all valid roadgraph lane centerlines (types 1–3) and binds each
    unique controlled lane ID in ``traffic_light_state/all/*`` (or
    ``traffic_light_state/future/*``) to its exact lane polyline index and
    forward lane tangent so :func:`compute_red_light_violation` performs exact
    nearest-lane association.

    Args:
        raw: WOD scenario dict carrying ``roadgraph_samples/*`` and
            ``traffic_light_state/{all,future}/*`` arrays.
        start_step: First timestep index when slicing ``traffic_light_state/all/*``
            (defaults to :data:`WOD_HISTORY_STEPS` for the 80-step future horizon).
        num_steps: Number of timesteps to include in the returned signal track.

    Returns:
        Populated :class:`TrafficSignalTrack` with lane geometry attached.
    """
    lane_polys, lane_valid, lane_id_to_idx, lane_geom = _extract_lane_centerlines(raw)
    tl_id, tl_state, tl_valid, tl_x, tl_y = _load_tl_window(
        raw, start_step=start_step, num_steps=num_steps
    )
    steps = tl_id.shape[0]
    active_ids = [int(lid) for lid in np.unique(tl_id[tl_valid]) if int(lid) in lane_id_to_idx]
    num_signals = len(active_ids)
    stop_points = np.zeros((num_signals, steps, 2), dtype=np.float32)
    directions = np.zeros((num_signals, steps, 2), dtype=np.float32)
    states = np.zeros((num_signals, steps), dtype=np.int32)
    valid = np.zeros((num_signals, steps), dtype=bool)
    signal_lane_indices = np.array([lane_id_to_idx[lid] for lid in active_ids], dtype=np.int32)

    for sig_idx, lid in enumerate(active_ids):
        lane_pts, lane_dirs = lane_geom[lid]
        match = tl_valid & (tl_id == lid)
        has_step = np.any(match, axis=1)
        slot_idx = np.argmax(match, axis=1)
        t_rows = np.where(has_step)[0]
        for t in t_rows:
            slot = int(slot_idx[t])
            pt = np.array([tl_x[t, slot], tl_y[t, slot]], dtype=np.float32)
            stop_points[sig_idx, t] = pt
            directions[sig_idx, t] = _lane_tangent_at_point(pt, lane_pts, lane_dirs)
            states[sig_idx, t] = tl_state[t, slot]
            valid[sig_idx, t] = True

    return TrafficSignalTrack(
        stop_points=jnp.asarray(stop_points),
        directions=jnp.asarray(directions),
        states=jnp.asarray(states),
        valid=jnp.asarray(valid),
        lane_polylines=jnp.asarray(lane_polys),
        lane_valid=jnp.asarray(lane_valid),
        signal_lane_indices=jnp.asarray(signal_lane_indices),
    )
