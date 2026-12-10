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
