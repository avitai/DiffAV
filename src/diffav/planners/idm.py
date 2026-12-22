"""Pure-JAX Intelligent Driver Model (IDM) closed-loop route-following planner.

Implements the Intelligent Driver Model longitudinal car-following law
(Treiber, Hennecke & Helbing, *Physical Review E* 2000; Waymax reference)
paired with Pure-Pursuit geometric steering along the ego route centerline.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
from substrax.math import safe_divide, safe_sqrt

from diffav.core.config import validate_positive
from diffav.physics.kinematics import BicycleModelConfig
from diffav.planners.protocol import (
    bicycle_rollout_step,
    PlannerAction,
    PlannerObservation,
    pure_pursuit_steering,
)


_NO_LEAD_GAP_M = 1e6
DEFAULT_VEHICLE_LENGTH_M = 4.5


@dataclass(frozen=True, slots=True, kw_only=True)
class IDMConfig:
    """Static parameters for :class:`IDMRoutePlanner`.

    Attributes:
        target_speed: Desired free-road cruising speed (m/s).
        min_spacing: Minimum jam distance to lead vehicle (m).
        time_headway: Desired safe time headway (s).
        max_acceleration: Comfortable maximum acceleration (m/s^2).
        comfortable_deceleration: Comfortable braking deceleration (m/s^2).
        delta_exponent: Free-road acceleration exponent (typically ``4.0``).
        lookahead_distance: Pure-Pursuit lookahead distance (m).
        lateral_corridor_m: Half-width of ego corridor for lead-vehicle detection (m).
        horizon_steps: Closed-loop rollout horizon length.
        bicycle: Kinematic bicycle model limits and timestep.
    """

    target_speed: float = 15.0
    min_spacing: float = 2.0
    time_headway: float = 1.5
    max_acceleration: float = 2.5
    comfortable_deceleration: float = 3.0
    delta_exponent: float = 4.0
    lookahead_distance: float = 8.0
    lateral_corridor_m: float = 2.0
    horizon_steps: int = 20
    bicycle: BicycleModelConfig = field(default_factory=BicycleModelConfig)

    def __post_init__(self) -> None:
        """Validate positive IDM parameters."""
        validate_positive("target_speed", self.target_speed)
        validate_positive("min_spacing", self.min_spacing)
        validate_positive("time_headway", self.time_headway)
        validate_positive("max_acceleration", self.max_acceleration)
        validate_positive("comfortable_deceleration", self.comfortable_deceleration)
        validate_positive("delta_exponent", self.delta_exponent)
        validate_positive("lookahead_distance", self.lookahead_distance)
        validate_positive("lateral_corridor_m", self.lateral_corridor_m)
        if self.horizon_steps < 1:
            msg = f"horizon_steps must be >= 1, got {self.horizon_steps}"
            raise ValueError(msg)


def closest_lead_gap_and_speed(
    ego_state: jax.Array,
    agent_states: jax.Array,
    agent_valid: jax.Array,
    *,
    lateral_corridor_m: float,
    vehicle_length_m: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Find the closest valid leading vehicle inside ego's longitudinal corridor.

    Args:
        ego_state: Ego state ``(4,)`` as ``[x, y, heading, speed]``.
        agent_states: Surrounding agent states ``(N, 4)``.
        agent_valid: Boolean validity mask ``(N,)``.
        lateral_corridor_m: Half-width of ego longitudinal corridor (m).
        vehicle_length_m: Nominal bumper-to-bumper vehicle length subtraction (m).

    Returns:
        Tuple ``(gap, lead_speed_along_ego, has_lead)`` for the nearest valid lead.
    """
    dtype = ego_state.dtype
    if agent_states.shape[0] == 0:
        return (
            jnp.asarray(_NO_LEAD_GAP_M, dtype=dtype),
            jnp.asarray(0.0, dtype=dtype),
            jnp.asarray(False),
        )
    valid = agent_valid.astype(bool)
    safe_agents = jnp.where(valid[:, None], agent_states, jnp.asarray(0.0, dtype=dtype))
    cos_h = jnp.cos(ego_state[2])
    sin_h = jnp.sin(ego_state[2])
    dx = safe_agents[:, 0] - ego_state[0]
    dy = safe_agents[:, 1] - ego_state[1]
    longitudinal = dx * cos_h + dy * sin_h
    lateral = -dx * sin_h + dy * cos_h

    in_corridor = valid & (longitudinal > 0.0) & (jnp.abs(lateral) <= lateral_corridor_m)
    has_lead = jnp.any(in_corridor)
    no_lead_gap = jnp.asarray(_NO_LEAD_GAP_M, dtype=dtype)
    masked_long = jnp.where(in_corridor, longitudinal, no_lead_gap)
    lead_idx = jnp.argmin(masked_long)

    raw_gap = masked_long[lead_idx] - jnp.asarray(vehicle_length_m, dtype=dtype)
    gap = jnp.where(has_lead, jnp.maximum(raw_gap, jnp.asarray(0.25, dtype=dtype)), no_lead_gap)
    lead_heading = safe_agents[lead_idx, 2]
    lead_speed_along_ego = jnp.where(
        has_lead,
        safe_agents[lead_idx, 3] * jnp.cos(lead_heading - ego_state[2]),
        jnp.asarray(0.0, dtype=dtype),
    )
    return gap, lead_speed_along_ego, has_lead


def idm_acceleration(
    ego_state: jax.Array,
    agent_states: jax.Array,
    agent_valid: jax.Array,
    *,
    config: IDMConfig,
    target_speed_override: jax.Array | float | None = None,
) -> jax.Array:
    """Compute scalar IDM longitudinal acceleration for ``ego_state``.

    Args:
        ego_state: Ego state ``(4,)`` as ``[x, y, heading, speed]``.
        agent_states: Surrounding agent states ``(N, 4)``.
        agent_valid: Boolean validity mask ``(N,)``.
        config: IDM parameters.
        target_speed_override: Optional override for ``config.target_speed`` (m/s).

    Returns:
        Clipped longitudinal acceleration scalar (m/s^2).
    """
    dtype = ego_state.dtype
    v = jnp.maximum(ego_state[3], jnp.asarray(0.0, dtype=dtype))
    v0 = jnp.asarray(
        config.target_speed if target_speed_override is None else target_speed_override,
        dtype=dtype,
    )
    a_max = jnp.asarray(config.max_acceleration, dtype=dtype)
    b_comf = jnp.asarray(config.comfortable_deceleration, dtype=dtype)

    # Free-road term: when v0 == 0 (stop target), brake smoothly to rest.
    # Double-where guards v_ratio**delta_exponent against singular d/dv at v <= 0
    # when 0 < delta_exponent < 1.
    v_ratio = safe_divide(v, v0, fill_value=0.0)
    pos_ratio = v_ratio > 0.0
    safe_v_ratio = jnp.where(pos_ratio, v_ratio, jnp.asarray(1.0, dtype=dtype))
    v_pow = jnp.where(pos_ratio, jnp.power(safe_v_ratio, config.delta_exponent), 0.0)
    free_term = jnp.where(
        v0 > 0.0,
        a_max * (1.0 - v_pow),
        -b_comf * jnp.tanh(v),
    )

    gap, lead_speed, has_lead = closest_lead_gap_and_speed(
        ego_state,
        agent_states,
        agent_valid,
        lateral_corridor_m=config.lateral_corridor_m,
        vehicle_length_m=DEFAULT_VEHICLE_LENGTH_M,
    )
    delta_v = v - lead_speed
    braking_denom = 2.0 * safe_sqrt(a_max * b_comf)
    s_star = config.min_spacing + jnp.maximum(
        0.0, v * config.time_headway + safe_divide(v * delta_v, braking_denom, fill_value=0.0)
    )
    interaction_ratio = safe_divide(s_star, gap, fill_value=0.0)
    interaction_term = jnp.where(has_lead, a_max * (interaction_ratio**2), 0.0)
    accel = free_term - interaction_term
    return jnp.clip(accel, -config.bicycle.max_acceleration, config.bicycle.max_acceleration)


def _advance_agents_constant_velocity(agent_states: jax.Array, dt: float) -> jax.Array:
    """Propagate surrounding agents one step under constant-velocity kinematics."""
    x = agent_states[:, 0] + agent_states[:, 3] * jnp.cos(agent_states[:, 2]) * dt
    y = agent_states[:, 1] + agent_states[:, 3] * jnp.sin(agent_states[:, 2]) * dt
    return jnp.stack([x, y, agent_states[:, 2], agent_states[:, 3]], axis=-1)


class IDMRoutePlanner:
    """Pure-JAX Intelligent Driver Model + Pure-Pursuit closed-loop planner."""

    def __init__(self, config: IDMConfig | None = None) -> None:
        """Initialize the IDM planner with static configuration."""
        self.config = config or IDMConfig()

    def plan(self, obs: PlannerObservation) -> PlannerAction:
        """Compute IDM acceleration, Pure-Pursuit steering, and horizon rollout.

        Args:
            obs: Current scene observation.

        Returns:
            :class:`PlannerAction` with first-step controls and ``(H, 4)`` rollout.
        """
        cfg = self.config
        dtype = obs.ego_state.dtype
        safe_route = jnp.where(
            obs.route_valid.astype(bool)[:, jnp.newaxis],
            obs.route_waypoints,
            jnp.asarray(0.0, dtype=dtype),
        )

        def _step(
            carry: tuple[jax.Array, jax.Array],
            _unused: None,
        ) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]]:
            ego, agents = carry
            accel = idm_acceleration(ego, agents, obs.agent_valid, config=cfg)
            steer = pure_pursuit_steering(
                ego,
                obs.route_waypoints,
                obs.route_valid,
                wheelbase=cfg.bicycle.wheelbase,
                lookahead_distance=cfg.lookahead_distance,
                max_steering_angle=cfg.bicycle.max_steering_angle,
                shifted_route=safe_route,
            )
            next_ego = bicycle_rollout_step(ego, accel, steer, config=cfg.bicycle)
            next_agents = _advance_agents_constant_velocity(agents, cfg.bicycle.dt)
            return (next_ego, next_agents), (accel, steer, next_ego)

        safe_agents = jnp.where(obs.agent_valid[:, jnp.newaxis], obs.agent_states, 0.0)
        _, (accels, steers, traj) = jax.lax.scan(
            _step,
            (obs.ego_state, safe_agents),
            None,
            length=cfg.horizon_steps,
        )
        return PlannerAction(
            acceleration=accels[0],
            steering_angle=steers[0],
            planned_trajectory=traj,
            is_fallback_mrm=jnp.asarray(False),
        )
