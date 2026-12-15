"""Physics-informed loss functions for trajectory generation.

Composes opifex's adaptive weight scheduling with driving-domain residuals:
bicycle-model kinematics, collision avoidance, road-boundary penalties, and a
soft momentum-variation regularizer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import cast

import jax
import jax.numpy as jnp
from opifex.core.physics.losses import AdaptiveWeightScheduler

from diffav.core.config import validate_positive
from diffav.core.geometry import (
    pairwise_collision_penalty,
    RoadEdges,
    signed_distances_to_road_edges,
)
from diffav.core.types import PhysicsScheduleType
from diffav.physics.kinematics import BicycleModelConfig, BicycleModelConstraint


@dataclass(frozen=True, slots=True, kw_only=True)
class PhysicsWeightSchedule:
    """Curriculum schedule configuration for adaptive physics loss weighting.

    Attributes:
        enabled: Enable adaptive physics weight scheduling.
        schedule_type: Weight schedule type (``"exponential"`` or ``"linear"``).
        initial_weight: Starting weight for physics loss.
        final_weight: Final weight for physics loss.
        transition_epochs: Epochs over which weight transitions.
    """

    enabled: bool = True
    schedule_type: PhysicsScheduleType = PhysicsScheduleType.EXPONENTIAL
    initial_weight: float = 0.01
    final_weight: float = 1.0
    transition_epochs: int = 100

    def __post_init__(self) -> None:
        """Validate curriculum schedule constraints."""
        PhysicsScheduleType(self.schedule_type)
        validate_positive("initial_physics_weight", self.initial_weight)
        validate_positive("final_physics_weight", self.final_weight)
        validate_positive("transition_epochs", self.transition_epochs)


@dataclass(frozen=True, slots=True, kw_only=True)
class DiffAVPhysicsConfig:
    """Configuration for driving-domain physics losses.

    Attributes:
        kinematic_weight: Weight for bicycle model kinematic residual.
        collision_weight: Weight for pairwise collision penalty.
        collision_threshold: Minimum safe distance between agents (metres).
        road_boundary_weight: Weight for road boundary violation.
        offroad_chunk_size: Optional polyline-chunk size bounding peak memory.
        momentum_variation_weight: Weight for the momentum-variation penalty.
        weight_schedule: Curriculum schedule for adaptive physics weighting.
    """

    kinematic_weight: float = 1.0
    collision_weight: float = 1.0
    collision_threshold: float = 2.0
    road_boundary_weight: float = 1.0
    offroad_chunk_size: int | None = None
    momentum_variation_weight: float = 0.1
    weight_schedule: PhysicsWeightSchedule = field(default_factory=PhysicsWeightSchedule)

    def __post_init__(self) -> None:
        """Validate configuration constraints."""
        if self.kinematic_weight < 0:
            msg = f"kinematic_weight must be non-negative, got {self.kinematic_weight}"
            raise ValueError(msg)
        if self.collision_weight < 0:
            msg = f"collision_weight must be non-negative, got {self.collision_weight}"
            raise ValueError(msg)
        validate_positive("collision_threshold", self.collision_threshold)
        if self.road_boundary_weight < 0:
            msg = f"road_boundary_weight must be non-negative, got {self.road_boundary_weight}"
            raise ValueError(msg)
        if self.offroad_chunk_size is not None and self.offroad_chunk_size <= 0:
            msg = f"offroad_chunk_size must be positive when set, got {self.offroad_chunk_size}"
            raise ValueError(msg)
        if self.momentum_variation_weight < 0:
            msg = (
                f"momentum_variation_weight must be non-negative, "
                f"got {self.momentum_variation_weight}"
            )
            raise ValueError(msg)


class DiffAVPhysicsLoss:
    """Physics-informed loss combining kinematics, collision, and boundary terms.

    Combines :class:`BicycleModelConstraint`, a pairwise collision penalty, a
    signed-distance road-boundary penalty, and a soft momentum-variation
    regularizer into a single differentiable physics loss, scaled by opifex's
    :class:`AdaptiveWeightScheduler` for curriculum-style weighting during
    training.
    """

    def __init__(self, config: DiffAVPhysicsConfig | None = None) -> None:
        """Initialize the physics loss module.

        Args:
            config: Physics loss configuration. Uses defaults if ``None``.
        """
        self.config = config or DiffAVPhysicsConfig()
        self._bicycle = BicycleModelConstraint(BicycleModelConfig())

        # Adaptive weight scheduler (opifex) — the sole shared building block.
        self._scheduler: AdaptiveWeightScheduler | None = None
        schedule = self.config.weight_schedule
        if schedule.enabled:
            self._scheduler = AdaptiveWeightScheduler(
                schedule_type=schedule.schedule_type,
                initial_physics_weight=schedule.initial_weight,
                final_physics_weight=schedule.final_weight,
                transition_epochs=schedule.transition_epochs,
            )

    def compute_loss(
        self,
        trajectories: jax.Array,
        epoch: jax.Array | int,
        road_edges: RoadEdges | None = None,
        valid_mask: jax.Array | None = None,
        *,
        box_dimensions: jax.Array | None = None,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        """Compute combined physics loss for generated trajectories.

        Args:
            trajectories: Generated trajectories,
                shape ``(num_agents, future_steps, 4)``
                with state ``[x, y, heading, velocity]``.
            epoch: Current training epoch (traced or static) for
                adaptive weighting.
            road_edges: Optional oriented road-edge polylines. If ``None``,
                boundary loss is zero.
            valid_mask: Optional per-step validity ``(num_agents,
                future_steps)``. When given, padded agents and out-of-horizon
                steps are excluded from the kinematic, collision, and boundary
                terms (masked averages over the valid entries). ``None``
                (default) averages over every entry.
            box_dimensions: Optional agent ``[length, width]`` array of shape
                ``(num_agents, 2)``. When provided, pairwise collision uses
                rounded-OBB signed clearance instead of centre-to-centre
                Euclidean distance.

        Returns:
            Tuple of (scalar loss, component dict) where the dict contains
            ``kinematic_loss``, ``collision_loss``, ``boundary_loss``,
            ``momentum_loss``, and ``total_loss``.
        """
        # Kinematic residual from bicycle model. A 0/1 float validity mask (as
        # the data pipeline emits) is accepted: the bicycle residual normalizes
        # it to bool, and the collision and boundary terms multiply by it.
        kinematic_loss = self._bicycle.compute_residuals(trajectories, valid_mask)

        # Collision penalty: pairwise soft penalty
        collision_loss = self._compute_collision_loss(
            trajectories,
            valid_mask,
            box_dimensions=box_dimensions,
        )

        # Off-road boundary penalty
        boundary_loss = self._compute_boundary_loss(trajectories, road_edges, valid_mask)

        # Momentum conservation
        momentum_loss = self._compute_momentum_loss(trajectories, valid_mask)

        # Get physics weight for this epoch
        physics_weight = self.get_current_weight(epoch)

        # Compose weighted total
        total = physics_weight * (
            self.config.kinematic_weight * kinematic_loss
            + self.config.collision_weight * collision_loss
            + self.config.road_boundary_weight * boundary_loss
            + self.config.momentum_variation_weight * momentum_loss
        )

        components = {
            "kinematic_loss": kinematic_loss,
            "collision_loss": collision_loss,
            "boundary_loss": boundary_loss,
            "momentum_loss": momentum_loss,
            "total_loss": total,
        }
        return total, components

    def get_current_weight(self, epoch: jax.Array | int) -> jax.Array:
        """Get the adaptive physics weight for the given epoch.

        Args:
            epoch: Current training epoch (traced or static).

        Returns:
            Scalar weight value.
        """
        if self._scheduler is not None:
            # cast: opifex annotates get_weight(epoch: int) but converts to
            # a jax array internally, so traced epochs are runtime-safe.
            return self._scheduler.get_weight(cast(int, epoch))
        return jnp.array(1.0)

    def _compute_collision_loss(
        self,
        trajectories: jax.Array,
        valid_mask: jax.Array | None = None,
        *,
        box_dimensions: jax.Array | None = None,
    ) -> jax.Array:
        """Compute pairwise collision penalty via :func:`pairwise_collision_penalty`."""
        return pairwise_collision_penalty(
            trajectories,
            self.config.collision_threshold,
            valid_mask=valid_mask,
            box_dimensions=box_dimensions,
        )

    def _compute_boundary_loss(
        self,
        trajectories: jax.Array,
        road_edges: RoadEdges | None,
        valid_mask: jax.Array | None = None,
    ) -> jax.Array:
        """Compute the off-road boundary violation penalty.

        Hinges on the signed distance to the oriented road edges: on-road
        positions contribute zero, off-road positions their squared
        distance to the boundary.

        Args:
            trajectories: Shape ``(num_agents, future_steps, 4)``.
            road_edges: Oriented road-edge polylines or ``None``.
            valid_mask: Optional per-step validity ``(num_agents,
                future_steps)``; invalid positions are excluded from the mean.

        Returns:
            Scalar boundary loss (zero if ``road_edges`` is ``None``).
        """
        if road_edges is None:
            return jnp.array(0.0)

        positions = trajectories[:, :, :2]
        if valid_mask is not None:
            step_bool = valid_mask.astype(bool)
            positions = jnp.where(step_bool[:, :, jnp.newaxis], positions, 0.0)
        signed = signed_distances_to_road_edges(
            positions, road_edges, chunk_size=self.config.offroad_chunk_size
        )
        penalty = jnp.maximum(signed, 0.0) ** 2
        if valid_mask is None:
            return jnp.mean(penalty)
        mask_bool = valid_mask.reshape(-1).astype(bool)
        mask = mask_bool.astype(penalty.dtype)
        return jnp.sum(jnp.where(mask_bool, penalty, 0.0)) / jnp.maximum(jnp.sum(mask), 1.0)

    def _compute_momentum_loss(
        self,
        trajectories: jax.Array,
        valid_mask: jax.Array | None = None,
    ) -> jax.Array:
        """Compute the momentum-variation penalty.

        Penalizes the variance over time of the scene's total momentum — a soft
        smoothness prior discouraging large collective momentum swings. Padded
        agents and invalid timesteps are masked via ``double-where`` so they
        contribute zero momentum and zero gradient.

        Args:
            trajectories: Shape ``(num_agents, future_steps, 4)``.
            valid_mask: Optional per-step validity ``(num_agents, future_steps)``.

        Returns:
            Scalar momentum-variation loss (zero when the weight is disabled).
        """
        if self.config.momentum_variation_weight <= 0:
            return jnp.array(0.0)

        if valid_mask is None:
            velocity = trajectories[:, :, 3:4]
            heading = trajectories[:, :, 2:3]
            momentum = velocity * jnp.concatenate([jnp.cos(heading), jnp.sin(heading)], axis=-1)
            total_momentum = jnp.sum(momentum, axis=0)
            return jnp.mean(jnp.var(total_momentum, axis=0))

        step_bool = valid_mask.astype(bool)
        safe_velocity = jnp.where(step_bool[:, :, None], trajectories[:, :, 3:4], 0.0)
        safe_heading = jnp.where(step_bool[:, :, None], trajectories[:, :, 2:3], 0.0)
        momentum = safe_velocity * jnp.concatenate(
            [jnp.cos(safe_heading), jnp.sin(safe_heading)], axis=-1
        )
        safe_momentum = jnp.where(step_bool[:, :, None], momentum, 0.0)
        total_momentum = jnp.sum(safe_momentum, axis=0)
        any_valid_t = jnp.any(step_bool, axis=0)
        count_t = jnp.maximum(jnp.sum(any_valid_t.astype(total_momentum.dtype)), 1.0)
        mean_mom = (
            jnp.sum(jnp.where(any_valid_t[:, None], total_momentum, 0.0), axis=0, keepdims=True)
            / count_t
        )
        var_mom = (
            jnp.sum(jnp.where(any_valid_t[:, None], (total_momentum - mean_mom) ** 2, 0.0), axis=0)
            / count_t
        )
        return jnp.mean(var_mom)
