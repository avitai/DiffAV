"""Occupancy flow prediction via Fourier Neural Operators.

This module provides the OccupancyFlowModel, which wraps
opifex.neural.operators.fno.multiscale.MultiScaleFourierNeuralOperator
to predict future occupancy grids and flow vectors from rasterized scenes.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from flax import nnx
from opifex.neural.operators.fno.multiscale import MultiScaleFourierNeuralOperator


@dataclass(frozen=True, slots=True, kw_only=True)
class OccupancyFlowConfig:
    """Configuration for the occupancy flow prediction model.

    Attributes:
        grid_resolution: Height and width of the occupancy grid in pixels.
        grid_size_m: Scene coverage in metres per side (H x W region).
        temporal_horizon: Number of future timesteps to predict (4s at 2Hz).
        num_agent_types: Number of agent classes (vehicle, pedestrian, cyclist).
        num_map_channels: Number of map feature channels (road, crosswalk, signal).
        hidden_channels: FNO hidden dimension.
        modes_per_scale: Fourier modes at each scale level.
        num_layers_per_scale: Number of FNO layers at each scale.
        use_cross_scale_attention: Enable cross-scale attention gating in FNO backbone.
        use_gradient_checkpointing: Enable gradient checkpointing in FNO backbone.
    """

    grid_resolution: int | tuple[int, int] = 128
    grid_size_m: float = 80.0
    temporal_horizon: int = 8
    num_agent_types: int = 3
    num_map_channels: int = 3
    hidden_channels: int = 32
    modes_per_scale: tuple[int, ...] = (12, 6, 3)
    num_layers_per_scale: tuple[int, ...] = (2, 2, 2)
    use_cross_scale_attention: bool = True
    use_gradient_checkpointing: bool = True

    @property
    def grid_shape(self) -> tuple[int, int]:
        """Spatial ``(height, width)`` of the occupancy grid in pixels."""
        if isinstance(self.grid_resolution, tuple):
            return self.grid_resolution
        return (self.grid_resolution, self.grid_resolution)

    def _validate_grid_and_modes(self) -> None:
        """Validate positive spatial dimensions, scale divisibility, and Nyquist bounds."""
        grid_h, grid_w = self.grid_shape
        if grid_h <= 0 or grid_w <= 0:
            raise ValueError(f"grid_resolution must be positive, got {self.grid_resolution}")
        num_scales = len(self.modes_per_scale)
        coarsest_factor = 2 ** (num_scales - 1)
        if grid_h % coarsest_factor != 0 or grid_w % coarsest_factor != 0:
            raise ValueError(
                f"grid_resolution ({self.grid_resolution}) must be divisible by "
                f"2**(num_scales - 1) = {coarsest_factor} so every scale downsamples evenly."
            )
        min_side = min(grid_h, grid_w)
        for scale_index, modes in enumerate(self.modes_per_scale):
            scale_resolution = min_side // (2**scale_index)
            if modes <= 0 or modes > scale_resolution // 2:
                raise ValueError(
                    f"modes_per_scale[{scale_index}] = {modes} must be in "
                    f"[1, {scale_resolution // 2}] for the scale's "
                    f"{scale_resolution}-pixel resolution."
                )

    def __post_init__(self) -> None:
        """Validate positivity and the coupling between grid and FNO scales."""
        if self.grid_size_m <= 0.0:
            raise ValueError(f"grid_size_m must be positive, got {self.grid_size_m}")
        if self.temporal_horizon <= 0:
            raise ValueError(f"temporal_horizon must be positive, got {self.temporal_horizon}")
        if len(self.modes_per_scale) != len(self.num_layers_per_scale):
            raise ValueError(
                f"modes_per_scale and num_layers_per_scale must have equal lengths, "
                f"got {len(self.modes_per_scale)} and {len(self.num_layers_per_scale)} "
                f"(the FNO backbone would silently truncate the longer list)."
            )
        self._validate_grid_and_modes()

    @property
    def cell_size_m(self) -> float:
        """Grid cell size in metres along the primary height axis (``grid_size_m / H``)."""
        return self.grid_size_m / self.grid_shape[0]

    @property
    def cell_sizes_m(self) -> tuple[float, float]:
        """Per-axis grid cell spacings ``(dx, dy)`` in metres for ``(H, W)`` grids."""
        grid_h, grid_w = self.grid_shape
        return (self.grid_size_m / grid_h, self.grid_size_m / grid_w)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class OccupancyGrid:
    """Rasterized top-down occupancy grid for a single scene snapshot.

    Attributes:
        occupancy: Per-type occupancy probability, shape (H, W, num_agent_types).
        flow: Aggregate velocity field, shape (H, W, 2) as (vx, vy) in m/s.
        map_features: Map channel probabilities, shape (H, W, num_map_channels).
    """

    occupancy: jax.Array
    flow: jax.Array
    map_features: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class OccupancyGridPrediction:
    """Predicted future occupancy grids and flow vectors.

    Attributes:
        occupancy: Predicted occupancy, shape (B, T, num_agent_types, H, W).
        flow: Predicted flow vectors, shape (B, T, H, W, 2) as (vx, vy) in m/s.
        occupancy_logits: Pre-sigmoid occupancy, same shape as ``occupancy``.
    """

    occupancy: jax.Array
    flow: jax.Array
    occupancy_logits: jax.Array | None = None


class OccupancyFlowModel(nnx.Module):
    """Occupancy flow prediction model using Multi-Scale Fourier Neural Operator."""

    def __init__(self, config: OccupancyFlowConfig, *, rngs: nnx.Rngs) -> None:
        """Initialize OccupancyFlowModel.

        Args:
            config: Model configuration.
            rngs: Random number generators for parameter initialization.
        """
        self.config = config

        in_channels = config.num_agent_types + 2 + config.num_map_channels
        out_channels = config.temporal_horizon * config.num_agent_types * 3

        self.backbone = MultiScaleFourierNeuralOperator(
            in_channels=in_channels,
            out_channels=out_channels,
            hidden_channels=config.hidden_channels,
            modes_per_scale=list(config.modes_per_scale),
            num_layers_per_scale=list(config.num_layers_per_scale),
            use_cross_scale_attention=config.use_cross_scale_attention,
            use_gradient_checkpointing=config.use_gradient_checkpointing,
            rngs=rngs,
        )

    def __call__(self, grid: OccupancyGrid) -> OccupancyGridPrediction:
        """Predict future occupancy and flow from current scene grid."""
        height, width = grid.occupancy.shape[:2]
        expected_shape = self.config.grid_shape
        if (height, width) != expected_shape:
            raise ValueError(
                f"grid spatial size {(height, width)} does not match config.grid_resolution "
                f"{expected_shape}; construct the model with the resolution it will consume."
            )

        channels = jnp.concatenate([grid.occupancy, grid.flow, grid.map_features], axis=-1)
        x = channels.transpose(2, 0, 1)[jnp.newaxis]
        raw = self.backbone(x)

        horizon = self.config.temporal_horizon
        types = self.config.num_agent_types
        raw_reshaped = raw.reshape(1, horizon, types, 3, height, width)

        occupancy_logits = raw_reshaped[:, :, :, 0, :, :]
        occupancy = jax.nn.sigmoid(occupancy_logits)
        flow_x = raw_reshaped[:, :, :, 1, :, :].mean(axis=2)
        flow_y = raw_reshaped[:, :, :, 2, :, :].mean(axis=2)
        flow = jnp.stack([flow_x, flow_y], axis=-1)

        return OccupancyGridPrediction(
            occupancy=occupancy, flow=flow, occupancy_logits=occupancy_logits
        )


def create_occupancy_flow_model(config: OccupancyFlowConfig, rngs: nnx.Rngs) -> OccupancyFlowModel:
    """Create an OccupancyFlowModel from config."""
    return OccupancyFlowModel(config, rngs=rngs)
