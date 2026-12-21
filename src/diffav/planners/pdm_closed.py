"""Pure-JAX PDM-Closed candidate-set scoring planner.

Implements the Predictive Driver Model (Dauner et al., CoRL 2023; V-Max pure-JAX
reference): generates a structured grid of ``(target_speed, lateral_offset)``
proposals rolled out with IDM longitudinal safety, Pure-Pursuit tracking, and
first-order actuator lag, then scores every candidate against constant-velocity
neighbour forecasts, route progress, comfort, and optional road-edge boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
from artifex.generative_models.extensions.base.constraints import flat_bottom_excess
from substrax.math import safe_norm

from diffav.core.config import validate_positive
from diffav.core.geometry import (
    one_to_many_rounded_box_distances,
    signed_distances_to_road_edges,
)
from diffav.physics.kinematics import BicycleModelConfig
from diffav.planners.idm import idm_acceleration, IDMConfig
from diffav.planners.protocol import (
    bicycle_rollout_step,
    compute_route_left_normals,
    PlannerAction,
    PlannerObservation,
    pure_pursuit_steering,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class PDMScoringWeights:
    """Relative weights for :class:`PDMClosedPlanner` candidate scoring.

    Attributes:
        collision: Penalty weight on collision clearance excess.
        offroad: Penalty weight on positive road-edge signed distance.
        progress: Reward weight on longitudinal progress along the route.
        comfort: Penalty weight on RMS acceleration and steering effort.
        lateral_offset: Mild penalty on deviating from lane centreline.
    """

    collision: float = 100.0
    offroad: float = 50.0
    progress: float = 1.0
    comfort: float = 0.5
    lateral_offset: float = 0.1


@dataclass(frozen=True, slots=True, kw_only=True)
class PDMClosedConfig:
    """Static parameters for :class:`PDMClosedPlanner`.

    Attributes:
        target_speeds: Candidate longitudinal target speeds (m/s).
        lateral_offsets: Candidate centerline lateral offsets (m).
        horizon_steps: Proposal rollout horizon length.
        actuator_tau: First-order actuator lag time constant (s).
        collision_radius_m: Centre-to-centre safety radius for collision scoring (m).
        lookahead_distance: Pure-Pursuit lookahead distance (m).
        weights: Candidate scoring weights.
        bicycle: Kinematic bicycle limits and timestep.
    """

    target_speeds: tuple[float, ...] = (0.0, 4.0, 8.0, 12.0, 16.0)
    lateral_offsets: tuple[float, ...] = (-1.5, 0.0, 1.5)
    horizon_steps: int = 20
    actuator_tau: float = 0.2
    collision_radius_m: float = 2.5
    lookahead_distance: float = 8.0
    weights: PDMScoringWeights = field(default_factory=PDMScoringWeights)
    bicycle: BicycleModelConfig = field(default_factory=BicycleModelConfig)

    def __post_init__(self) -> None:
        """Validate candidate grids and positive weights."""
        if not self.target_speeds:
            msg = "target_speeds must be non-empty"
            raise ValueError(msg)
        if not self.lateral_offsets:
            msg = "lateral_offsets must be non-empty"
            raise ValueError(msg)
        if self.horizon_steps < 1:
            msg = f"horizon_steps must be >= 1, got {self.horizon_steps}"
            raise ValueError(msg)
        if self.actuator_tau < 0.0:
            msg = f"actuator_tau must be non-negative, got {self.actuator_tau}"
            raise ValueError(msg)
        validate_positive("collision_radius_m", self.collision_radius_m)
        validate_positive("lookahead_distance", self.lookahead_distance)


def _forecast_agents(agent_states: jax.Array, horizon_steps: int, dt: float) -> jax.Array:
    """Constant-velocity forecast ``(H, N, 4)`` for surrounding agents."""
    steps = jnp.arange(1, horizon_steps + 1, dtype=agent_states.dtype)[:, None] * dt
    vx = agent_states[:, 3] * jnp.cos(agent_states[:, 2])
    vy = agent_states[:, 3] * jnp.sin(agent_states[:, 2])
    xs = agent_states[None, :, 0] + steps * vx[None, :]
    ys = agent_states[None, :, 1] + steps * vy[None, :]
    headings = jnp.broadcast_to(agent_states[None, :, 2], xs.shape)
    speeds = jnp.broadcast_to(agent_states[None, :, 3], xs.shape)
    return jnp.stack([xs, ys, headings, speeds], axis=-1)


def _rollout_single_proposal(  # noqa: PLR0913
    obs: PlannerObservation,
    target_speed: jax.Array,
    lateral_offset: jax.Array,
    agent_forecast: jax.Array,
    *,
    config: PDMClosedConfig,
    idm_cfg: IDMConfig,
    route_left_normals: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Roll out one ``(target_speed, lateral_offset)`` candidate with actuator lag."""
    dtype = obs.ego_state.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    alpha = jnp.asarray(
        1.0
        if config.actuator_tau == 0.0
        else config.bicycle.dt / (config.actuator_tau + config.bicycle.dt),
        dtype=dtype,
    )
    init_carry = (obs.ego_state, zero, zero)

    effective_valid = jnp.where(
        jnp.abs(lateral_offset) < 1e-3,
        obs.agent_valid,
        jnp.zeros_like(obs.agent_valid),
    )
    route_valid = obs.route_valid.astype(bool)
    safe_waypoints = jnp.where(route_valid[:, None], obs.route_waypoints, zero)
    if obs.route_waypoints.shape[0] >= 2:
        left_normal = (
            route_left_normals
            if route_left_normals is not None
            else compute_route_left_normals(obs.route_waypoints, obs.route_valid)
        ).astype(dtype)
        shifted_route = safe_waypoints + jnp.asarray(lateral_offset, dtype=dtype) * left_normal
    else:
        shifted_route = safe_waypoints

    def _step(
        carry: tuple[jax.Array, jax.Array, jax.Array],
        agents_t: jax.Array,
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]]:
        """Advance one closed-loop IDM + Pure-Pursuit bicycle step."""
        ego, prev_a, prev_steer = carry
        # Only use IDM longitudinal braking on the zero-offset proposal so lateral
        # overtaking proposals remain free to evaluate steering around a stopped obstacle.
        cmd_a = idm_acceleration(
            ego,
            agents_t,
            effective_valid,
            config=idm_cfg,
            target_speed_override=target_speed,
        )
        cmd_steer = pure_pursuit_steering(
            ego,
            obs.route_waypoints,
            obs.route_valid,
            wheelbase=config.bicycle.wheelbase,
            lookahead_distance=config.lookahead_distance,
            max_steering_angle=config.bicycle.max_steering_angle,
            lateral_offset=lateral_offset,
            shifted_route=shifted_route,
        )
        eff_a = prev_a + alpha * (cmd_a - prev_a)
        eff_steer = prev_steer + alpha * (cmd_steer - prev_steer)
        next_ego = bicycle_rollout_step(ego, eff_a, eff_steer, config=config.bicycle)
        return (next_ego, eff_a, eff_steer), (eff_a, eff_steer, next_ego)

    _, (accels, steers, traj) = jax.lax.scan(_step, init_carry, agent_forecast)
    return accels, steers, traj


def _proposal_collision_penalty(
    traj: jax.Array,
    agent_forecast: jax.Array,
    obs: PlannerObservation,
    *,
    config: PDMClosedConfig,
) -> jax.Array:
    """Compute squared collision clearance violation against forecasted neighbours."""
    dtype = traj.dtype
    agent_valid = obs.agent_valid.astype(bool)
    valid = agent_valid[None, :]
    safe_forecast = jnp.where(valid[..., None], agent_forecast, 0.0)
    if obs.ego_box_dimensions is not None and obs.agent_box_dimensions is not None:
        ego_dims = obs.ego_box_dimensions
        safe_agent_dims = jnp.where(
            agent_valid[:, None],
            obs.agent_box_dimensions,
            jnp.ones_like(obs.agent_box_dimensions),
        )

        def _frame_clearances(ego_t: jax.Array, agents_t: jax.Array) -> jax.Array:
            """Compute ego-to-neighbour rounded-OBB signed clearances in O(N)."""
            return one_to_many_rounded_box_distances(
                ego_t[:2],
                ego_t[2],
                ego_dims,
                agents_t[:, :2],
                agents_t[:, 2],
                safe_agent_dims,
            )

        dists = jax.vmap(_frame_clearances)(traj, safe_forecast)
        lower_bound = 0.0
    else:
        rel_xy = traj[:, None, :2] - safe_forecast[:, :, :2]  # (H, N, 2)
        dists = safe_norm(rel_xy, axis=-1)  # (H, N)
        lower_bound = config.collision_radius_m

    safe_dists = jnp.where(valid, dists, jnp.asarray(lower_bound + 10.0, dtype=dtype))
    clearance_violation = flat_bottom_excess(safe_dists, lower=lower_bound)
    return jnp.sum(clearance_violation**2)


def _score_proposal(
    traj: jax.Array,
    accels: jax.Array,
    steers: jax.Array,
    lateral_offset: jax.Array,
    agent_forecast: jax.Array,
    obs: PlannerObservation,
    *,
    config: PDMClosedConfig,
) -> jax.Array:
    """Compute scalar PDM score (higher is better) for one rolled-out proposal."""
    dtype = traj.dtype
    collision_penalty = _proposal_collision_penalty(traj, agent_forecast, obs, config=config)

    # Offroad penalty when road edges are available.
    if obs.road_edges is not None:
        signed_dist = signed_distances_to_road_edges(traj[:, :2], obs.road_edges)
        offroad_penalty = jnp.sum(flat_bottom_excess(signed_dist, upper=0.0) ** 2)
    else:
        offroad_penalty = jnp.asarray(0.0, dtype=dtype)

    # Progress along initial ego heading / route direction.
    displacement = traj[-1, :2] - obs.ego_state[:2]
    heading = obs.ego_state[2]
    progress = displacement[0] * jnp.cos(heading) + displacement[1] * jnp.sin(heading)

    comfort_penalty = jnp.mean(accels**2) + jnp.mean(steers**2)
    offset_penalty = lateral_offset**2
    weights = config.weights
    return (
        weights.progress * progress
        - weights.collision * collision_penalty
        - weights.offroad * offroad_penalty
        - weights.comfort * comfort_penalty
        - weights.lateral_offset * offset_penalty
    )


class PDMClosedPlanner:
    """Pure-JAX PDM-Closed candidate-set scoring ego planner."""

    def __init__(self, config: PDMClosedConfig | None = None) -> None:
        """Initialize the PDM-Closed planner with static configuration."""
        self.config = config or PDMClosedConfig()
        self._idm_config = IDMConfig(
            target_speed=max(max(self.config.target_speeds), 1.0),
            lookahead_distance=self.config.lookahead_distance,
            horizon_steps=self.config.horizon_steps,
            bicycle=self.config.bicycle,
        )

    def score_candidates(
        self, obs: PlannerObservation
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Evaluate every ``(target_speed, lateral_offset)`` proposal in parallel.

        Args:
            obs: Current scene observation.

        Returns:
            Tuple ``(scores, accels, steers, trajectories)`` with leading candidate
            axis ``K = len(target_speeds) * len(lateral_offsets)``.
        """
        cfg = self.config
        dtype = obs.ego_state.dtype
        speeds = jnp.asarray(
            [s for s in cfg.target_speeds for _ in cfg.lateral_offsets],
            dtype=dtype,
        )
        offsets = jnp.asarray(
            [lat for _ in cfg.target_speeds for lat in cfg.lateral_offsets],
            dtype=dtype,
        )
        safe_agents = jnp.where(obs.agent_valid[:, jnp.newaxis], obs.agent_states, 0.0)
        agent_forecast = _forecast_agents(safe_agents, cfg.horizon_steps, cfg.bicycle.dt)
        route_left_normals = compute_route_left_normals(obs.route_waypoints, obs.route_valid)

        def _eval_one(
            v_target: jax.Array, lat_off: jax.Array
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            accels, steers, traj = _rollout_single_proposal(
                obs,
                v_target,
                lat_off,
                agent_forecast,
                config=cfg,
                idm_cfg=self._idm_config,
                route_left_normals=route_left_normals,
            )
            score = _score_proposal(traj, accels, steers, lat_off, agent_forecast, obs, config=cfg)
            return score, accels, steers, traj

        return jax.vmap(_eval_one)(speeds, offsets)

    def plan(self, obs: PlannerObservation) -> PlannerAction:
        """Select the highest-scoring candidate proposal via ``jnp.argmax``.

        Args:
            obs: Current scene observation.

        Returns:
            :class:`PlannerAction` from the winning candidate proposal.
        """
        scores, accels, steers, trajectories = self.score_candidates(obs)
        best = jnp.argmax(scores)
        return PlannerAction(
            acceleration=accels[best, 0],
            steering_angle=steers[best, 0],
            planned_trajectory=trajectories[best],
            is_fallback_mrm=jnp.asarray(False),
        )
