"""AV-specific preprocessing operators for scene tokenization.

Provides coordinate normalization, map cropping, and temporal stacking
operators that extend datarax OperatorModule for use in the tokenization
pipeline.

All operators use JAX operations for vmap/JIT compatibility inside the
datarax CompositeOperatorModule DAG. Config values accessed via
``self._cfg.*`` are static (not traced), so they work safely under JIT.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from datarax.core.config import OperatorConfig
from datarax.core.element_batch import Element
from datarax.core.operator import OperatorModule
from flax import nnx
from substrax.math import safe_hypot

from diffav.core.constants import (
    ROADGRAPH_DIR,
    ROADGRAPH_VALID,
    ROADGRAPH_XYZ,
    STACKED_HISTORY,
    STATE_BBOX_YAW,
    STATE_IS_SDC,
    STATE_VALID,
    STATE_VELOCITY_X,
    STATE_VELOCITY_Y,
    STATE_X,
    STATE_Y,
    STATE_Z,
    WOD_CURRENT_TIME_INDEX,
    WOD_HISTORY_STEPS,
)
from diffav.core.geometry import wrap_angle
from diffav.core.masks import to_bool_mask


def _get_ego_position(
    data: dict[str, Any],
    step_idx: int,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Extract SDC index and position at a given timestep.

    Args:
        data: WOD scenario dict with state/is_sdc and state/all/* arrays.
        step_idx: Timestep index to read position from.

    Returns:
        Tuple of (sdc_idx, ego_x, ego_y) as JAX arrays.
    """
    sdc_idx = jnp.argmax(jnp.asarray(data[STATE_IS_SDC]))
    ego_x = jnp.asarray(data[STATE_X])[sdc_idx, step_idx]
    ego_y = jnp.asarray(data[STATE_Y])[sdc_idx, step_idx]
    return sdc_idx, ego_x, ego_y


@dataclass(frozen=True, slots=True, kw_only=True)
class AgentNormalizationConfig(OperatorConfig):
    """Configuration for ego-centric normalization.

    Attributes:
        current_step_idx: Index of current timestep in temporal arrays.
    """

    current_step_idx: int = WOD_CURRENT_TIME_INDEX


class AgentNormalizationOperator(OperatorModule):
    """Center coordinates on ego vehicle and rotate to ego heading frame."""

    def __init__(
        self,
        config: AgentNormalizationConfig,
        *,
        rngs: nnx.Rngs | None = None,
        name: str | None = None,
    ) -> None:
        """Initialize normalization operator."""
        super().__init__(config, rngs=rngs, name=name)
        self._cfg = config

    def apply(
        self,
        element: Element,
        key: jax.Array | None = None,
        stats: dict[str, Any] | None = None,
    ) -> Element:
        """Apply ego-centric normalization."""
        del key, stats
        data = element.data
        result = dict(data)
        t = self._cfg.current_step_idx

        sdc_idx, ego_x, ego_y = _get_ego_position(data, t)
        ego_yaw = jnp.asarray(data[STATE_BBOX_YAW])[sdc_idx, t]

        cos_yaw = jnp.cos(-ego_yaw)
        sin_yaw = jnp.sin(-ego_yaw)

        x_centered = jnp.asarray(data[STATE_X]) - ego_x
        y_centered = jnp.asarray(data[STATE_Y]) - ego_y

        result[STATE_X] = x_centered * cos_yaw - y_centered * sin_yaw
        result[STATE_Y] = x_centered * sin_yaw + y_centered * cos_yaw

        result[STATE_BBOX_YAW] = wrap_angle(jnp.asarray(data[STATE_BBOX_YAW]) - ego_yaw)

        vx = jnp.asarray(data[STATE_VELOCITY_X])
        vy = jnp.asarray(data[STATE_VELOCITY_Y])
        result[STATE_VELOCITY_X] = vx * cos_yaw - vy * sin_yaw
        result[STATE_VELOCITY_Y] = vx * sin_yaw + vy * cos_yaw

        ego_z = jnp.asarray(data[STATE_Z])[sdc_idx, t] if STATE_Z in data else None
        if ego_z is not None:
            result[STATE_Z] = jnp.asarray(data[STATE_Z]) - ego_z

        if ROADGRAPH_XYZ in data:
            xyz = jnp.asarray(data[ROADGRAPH_XYZ])
            rg_x = xyz[:, 0] - ego_x
            rg_y = xyz[:, 1] - ego_y
            rg_norm = (
                xyz.at[:, 0]
                .set(rg_x * cos_yaw - rg_y * sin_yaw)
                .at[:, 1]
                .set(rg_x * sin_yaw + rg_y * cos_yaw)
            )
            if ego_z is not None:
                rg_norm = rg_norm.at[:, 2].set(xyz[:, 2] - ego_z)
            result[ROADGRAPH_XYZ] = rg_norm
        if ROADGRAPH_DIR in data:
            dirs = jnp.asarray(data[ROADGRAPH_DIR])
            d_x = dirs[:, 0]
            d_y = dirs[:, 1]
            result[ROADGRAPH_DIR] = (
                dirs.at[:, 0]
                .set(d_x * cos_yaw - d_y * sin_yaw)
                .at[:, 1]
                .set(d_x * sin_yaw + d_y * cos_yaw)
            )
        if "traffic_light_state/all/x" in data and "traffic_light_state/all/y" in data:
            tl_x = jnp.asarray(data["traffic_light_state/all/x"]) - ego_x
            tl_y = jnp.asarray(data["traffic_light_state/all/y"]) - ego_y
            result["traffic_light_state/all/x"] = tl_x * cos_yaw - tl_y * sin_yaw
            result["traffic_light_state/all/y"] = tl_x * sin_yaw + tl_y * cos_yaw

        return element.replace(data=result)


@dataclass(frozen=True, slots=True, kw_only=True)
class MapCroppingConfig(OperatorConfig):
    """Configuration for map radius cropping.

    Attributes:
        crop_radius: Maximum distance from ego to keep (meters).
        current_step_idx: Index of current timestep.
    """

    crop_radius: float = 150.0
    current_step_idx: int = WOD_CURRENT_TIME_INDEX


class MapCroppingOperator(OperatorModule):
    """Crop roadgraph samples to a radius around the ego vehicle."""

    def __init__(
        self,
        config: MapCroppingConfig,
        *,
        rngs: nnx.Rngs | None = None,
        name: str | None = None,
    ) -> None:
        """Initialize map cropping operator."""
        super().__init__(config, rngs=rngs, name=name)
        self._cfg = config

    def apply(
        self,
        element: Element,
        key: jax.Array | None = None,
        stats: dict[str, Any] | None = None,
    ) -> Element:
        """Crop map to radius around ego."""
        del key, stats
        data = element.data
        t = self._cfg.current_step_idx

        _, ego_x, ego_y = _get_ego_position(data, t)

        xyz = jnp.asarray(data[ROADGRAPH_XYZ])
        dx = xyz[:, 0] - ego_x
        dy = xyz[:, 1] - ego_y
        dist = safe_hypot(dx, dy)

        existing_valid = jnp.asarray(data[ROADGRAPH_VALID]).flatten()
        within_radius = (dist <= self._cfg.crop_radius).astype(existing_valid.dtype)
        return element.update_data(
            {ROADGRAPH_VALID: (existing_valid * within_radius).reshape(-1, 1)}
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class TemporalStackingConfig(OperatorConfig):
    """Configuration for temporal feature stacking.

    Attributes:
        history_steps: Number of history timesteps to stack.
        feature_fields: Field names to stack along temporal dimension.
    """

    history_steps: int = WOD_HISTORY_STEPS
    feature_fields: tuple[str, ...] = (STATE_X, STATE_Y)


class TemporalStackingOperator(OperatorModule):
    """Stack historical timesteps into a feature vector."""

    def __init__(
        self,
        config: TemporalStackingConfig,
        *,
        rngs: nnx.Rngs | None = None,
        name: str | None = None,
    ) -> None:
        """Initialize temporal stacking operator."""
        super().__init__(config, rngs=rngs, name=name)
        self._cfg = config

    def apply(
        self,
        element: Element,
        key: jax.Array | None = None,
        stats: dict[str, Any] | None = None,
    ) -> Element:
        """Stack history and separate future."""
        del key, stats
        data = element.data
        updates: dict[str, Any] = {}
        h = self._cfg.history_steps

        history_step_valid = to_bool_mask(data[STATE_VALID])[:, :h] if STATE_VALID in data else None
        history_parts: list[jnp.ndarray] = []
        for field_name in self._cfg.feature_fields:
            arr = jnp.asarray(data[field_name])
            hist_slice = arr[:, :h]
            if history_step_valid is not None:
                hist_slice = jnp.where(history_step_valid, hist_slice, 0.0)
            history_parts.append(hist_slice)
            future_key = f"future_{field_name.split('/')[-1]}"
            updates[future_key] = arr[:, h:]

        updates[STACKED_HISTORY] = jnp.concatenate(history_parts, axis=-1)

        return element.update_data(updates)
