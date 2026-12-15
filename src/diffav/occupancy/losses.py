"""PDE-informed losses for occupancy flow training.

Delegates the local Eulerian continuity equation ``∂ρ/∂t + ∇·(ρv) = 0``
directly to :func:`opifex.core.physics.continuity.continuity_residual_loss`
using second-order midpoint flux averaging on interior Cartesian grid cells.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
from opifex.core.physics.continuity import continuity_residual_loss

from diffav.occupancy.flow_model import OccupancyGridPrediction


@dataclass(frozen=True, slots=True, kw_only=True)
class FlowConsistencyLossConfig:
    """Configuration for FlowConsistencyLoss.

    Attributes:
        weight: Loss weight multiplier for combining with other losses.
        dt: Time interval between predicted frames in seconds.
            Occupancy-flow waypoints are 1 s apart (8 waypoints over the
            8 s horizon), so the default is 1.0.
        cell_size_m: Uniform scalar spacing or ``(dx, dy)`` per-axis grid cell
            spacings in metres. Derive from the grid configuration
            (``OccupancyFlowConfig.cell_sizes_m`` or ``RasterizerConfig.cell_size_m``)
            so spatial derivatives match rectangular or square grids.
        axis_signs: Chart orientation signs ``(sign_x, sign_y)`` in ``{-1.0, +1.0}``
            mapping grid row/column index increments to physical ``(+x, +y)`` axes.
            Defaults to ``(-1.0, -1.0)`` matching :class:`SceneRasterizer`.
    """

    weight: float = 1.0
    dt: float = 1.0
    cell_size_m: float | tuple[float, float]
    axis_signs: tuple[float, float] = (-1.0, -1.0)

    def __post_init__(self) -> None:
        """Validate physical parameters are strictly positive."""
        if self.dt <= 0.0:
            raise ValueError(f"dt must be positive, got {self.dt}")
        if isinstance(self.cell_size_m, tuple):
            if len(self.cell_size_m) != 2 or any(s <= 0.0 for s in self.cell_size_m):
                raise ValueError(f"cell_size_m must be positive, got {self.cell_size_m}")
        elif self.cell_size_m <= 0.0:
            raise ValueError(f"cell_size_m must be positive, got {self.cell_size_m}")
        if self.axis_signs[0] not in (-1.0, 1.0) or self.axis_signs[1] not in (-1.0, 1.0):
            raise ValueError(f"axis_signs entries must be -1.0 or +1.0, got {self.axis_signs}")


class FlowConsistencyLoss:
    """Continuity equation loss: ∂ρ/∂t + ∇·(ρv) = 0.

    Delegates directly to
    :func:`opifex.core.physics.continuity.continuity_residual_loss` with
    second-order ``"midpoint"`` time discretization and ``"interior"``
    non-periodic boundaries over occupancy summed across agent types.
    """

    def __init__(self, config: FlowConsistencyLossConfig) -> None:
        """Initialise loss function.

        Args:
            config: Loss configuration.
        """
        self.config = config

    def compute(self, prediction: OccupancyGridPrediction) -> jax.Array:
        """Compute continuity equation violation via opifex's midpoint operator.

        Args:
            prediction: OccupancyGridPrediction from OccupancyFlowModel.

        Returns:
            Scalar loss value (non-negative).
        """
        # Sum over agent types for a scalar density field: (B, T, H, W)
        rho = prediction.occupancy.sum(axis=2)
        residual = continuity_residual_loss(
            rho,
            prediction.flow,
            dt=self.config.dt,
            cell_sizes=self.config.cell_size_m,
            axis_signs=self.config.axis_signs,
            time_discretization="midpoint",
            boundary="interior",
        )
        return self.config.weight * residual
