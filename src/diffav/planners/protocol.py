"""Closed-loop planner protocol, PyTree contracts, and shared bicycle rollout."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import jax
import jax.numpy as jnp
from substrax.math import safe_atan2, safe_divide, safe_norm

from diffav.core.geometry import RoadEdges, wrap_angle
from diffav.physics.kinematics import BicycleModelConfig


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class PlannerObservation:
    """Pure-JAX observation consumed by a closed-loop ego planner.

    Attributes:
        ego_state: Current ego kinematic state ``(4,)`` as ``[x, y, heading, speed]``.
        route_waypoints: Reference centerline waypoints ``(M, 2)`` in world metres.
        route_valid: Boolean validity mask ``(M,)`` for ``route_waypoints``.
        agent_states: Surrounding agent states ``(N, 4)`` as ``[x, y, heading, speed]``.
        agent_valid: Boolean validity mask ``(N,)`` for ``agent_states``.
        road_edges: Optional road-edge polyline container for boundary compliance.
        ego_uncertainty: Optional scalar predictive uncertainty score for MRM gating.
        ego_box_dimensions: Optional ego vehicle ``[length, width]`` in metres ``(2,)``
            for rounded-OBB collision scoring.
        agent_box_dimensions: Optional surrounding agent ``[length, width]`` in metres
            ``(N, 2)`` paired with ``ego_box_dimensions``.
    """

    ego_state: jax.Array
    route_waypoints: jax.Array
    route_valid: jax.Array
    agent_states: jax.Array
    agent_valid: jax.Array
    road_edges: RoadEdges | None = None
    ego_uncertainty: jax.Array | None = None
    ego_box_dimensions: jax.Array | None = None
    agent_box_dimensions: jax.Array | None = None


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class PlannerAction:
    """Closed-loop control command and planned rollout emitted by a planner.

    Attributes:
        acceleration: Longitudinal acceleration command (m/s^2), scalar array.
        steering_angle: Front-wheel steering command (rad), scalar array.
        planned_trajectory: Planned ego trajectory ``(H, 4)`` as ``[x, y, heading, speed]``.
        is_fallback_mrm: Scalar boolean flag, ``True`` when a Minimum-Risk Maneuver
            abstention fallback overrode the nominal plan.
    """

    acceleration: jax.Array
    steering_angle: jax.Array
    planned_trajectory: jax.Array
    is_fallback_mrm: jax.Array


@runtime_checkable
class ClosedLoopPlanner(Protocol):
    """Protocol implemented by every pure-JAX closed-loop ego planner."""

    def plan(self, obs: PlannerObservation) -> PlannerAction:
        """Compute the next control action and horizon rollout from ``obs``.

        Args:
            obs: Current scene observation for the ego vehicle.

        Returns:
            Action and rolled-out ego trajectory over the planning horizon.
        """
        ...


def bicycle_rollout_step(
    state: jax.Array,
    acceleration: jax.Array,
    steering_angle: jax.Array,
    *,
    config: BicycleModelConfig,
) -> jax.Array:
    """Advance ``[x, y, heading, speed]`` one step under clipped bicycle kinematics.

    Uses exact trapezoidal longitudinal displacement ``v * dt + 0.5 * a_eff * dt^2``
    with non-negative speed clamping so straight constant-acceleration motion is exact.

    Args:
        state: Current ego state ``(4,)`` as ``[x, y, heading, speed]``.
        acceleration: Commanded longitudinal acceleration (m/s^2).
        steering_angle: Commanded front-wheel steering angle (rad).
        config: Kinematic bicycle limits and timestep.

    Returns:
        Next state ``(4,)`` as ``[x, y, heading, speed]``.
    """
    dtype = state.dtype
    dt = jnp.asarray(config.dt, dtype=dtype)
    wheelbase = jnp.asarray(config.wheelbase, dtype=dtype)
    a_cmd = jnp.clip(
        jnp.asarray(acceleration, dtype=dtype),
        -config.max_acceleration,
        config.max_acceleration,
    )
    steer_cmd = jnp.clip(
        jnp.asarray(steering_angle, dtype=dtype),
        -config.max_steering_angle,
        config.max_steering_angle,
    )

    x, y, heading, speed = state[0], state[1], state[2], state[3]
    next_speed = jnp.clip(speed + a_cmd * dt, 0.0, config.max_velocity)
    eff_accel = (next_speed - speed) / dt
    distance = speed * dt + 0.5 * eff_accel * dt * dt
    yaw_rate = (speed / wheelbase) * jnp.tan(steer_cmd)
    mid_heading = heading + 0.5 * yaw_rate * dt
    next_x = x + distance * jnp.cos(mid_heading)
    next_y = y + distance * jnp.sin(mid_heading)
    next_heading = wrap_angle(heading + yaw_rate * dt)
    return jnp.stack([next_x, next_y, next_heading, next_speed], axis=0)


def rollout_bicycle_controls(
    initial_state: jax.Array,
    accelerations: jax.Array,
    steering_angles: jax.Array,
    *,
    config: BicycleModelConfig,
    actuator_tau: float = 0.0,
) -> jax.Array:
    """Roll out a sequence of ``(acceleration, steering_angle)`` controls via ``lax.scan``.

    Supports an optional first-order low-pass actuator lag ``tau >= 0`` matching
    closed-loop tracking benchmarks (Dauner et al., CoRL 2023).

    Args:
        initial_state: Initial ego state ``(4,)`` as ``[x, y, heading, speed]``.
        accelerations: Planned accelerations ``(H,)`` in m/s^2.
        steering_angles: Planned steering angles ``(H,)`` in rad.
        config: Kinematic bicycle limits and timestep.
        actuator_tau: First-order actuator time constant in seconds (``0.0`` disables lag).

    Returns:
        Rolled-out trajectory ``(H, 4)`` as ``[x, y, heading, speed]``.

    Raises:
        ValueError: If ``actuator_tau < 0``.
    """
    if actuator_tau < 0.0:
        msg = f"actuator_tau must be non-negative, got {actuator_tau}"
        raise ValueError(msg)

    dtype = initial_state.dtype
    alpha = jnp.asarray(
        1.0 if actuator_tau == 0.0 else config.dt / (actuator_tau + config.dt),
        dtype=dtype,
    )
    init_carry = (
        initial_state,
        jnp.asarray(0.0, dtype=dtype),
        jnp.asarray(0.0, dtype=dtype),
    )

    def _scan_step(
        carry: tuple[jax.Array, jax.Array, jax.Array],
        controls: tuple[jax.Array, jax.Array],
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], jax.Array]:
        state, prev_a, prev_steer = carry
        cmd_a, cmd_steer = controls
        eff_a = prev_a + alpha * (cmd_a - prev_a)
        eff_steer = prev_steer + alpha * (cmd_steer - prev_steer)
        next_state = bicycle_rollout_step(state, eff_a, eff_steer, config=config)
        return (next_state, eff_a, eff_steer), next_state

    _, trajectory = jax.lax.scan(_scan_step, init_carry, (accelerations, steering_angles))
    return trajectory


def compute_route_left_normals(
    route_waypoints: jax.Array,
    route_valid: jax.Array,
) -> jax.Array:
    """Compute unit left-hand normals for valid route waypoints.

    Precomputing normals once outside a candidate ``vmap`` or closed-loop
    ``lax.scan`` avoids recomputing finite differences and vector norms on every
    proposal and rollout timestep.

    Args:
        route_waypoints: Route centerline waypoints ``(M, 2)``.
        route_valid: Boolean mask ``(M,)`` of valid waypoints.

    Returns:
        Unit left-hand normals ``(M, 2)`` (zeros when ``M < 2`` or invalid).
    """
    dtype = route_waypoints.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    if route_waypoints.shape[0] < 2:
        return jnp.zeros_like(route_waypoints)

    valid = route_valid.astype(bool)
    safe_waypoints = jnp.where(valid[:, None], route_waypoints, zero)
    fwd_diffs = jnp.diff(safe_waypoints, axis=0, append=safe_waypoints[-1:])
    fwd_valid = jnp.concatenate([valid[:-1] & valid[1:], jnp.array([False])])
    bwd_diffs = jnp.diff(safe_waypoints, axis=0, prepend=safe_waypoints[:1])
    bwd_valid = jnp.concatenate([jnp.array([False]), valid[:-1] & valid[1:]])
    tangents = jnp.where(
        fwd_valid[:, None],
        fwd_diffs,
        jnp.where(bwd_valid[:, None], bwd_diffs, zero),
    )
    seg_norm = safe_norm(tangents, axis=-1, keepdims=True)
    unit_t = safe_divide(tangents, seg_norm, fill_value=0.0)
    return jnp.stack([-unit_t[:, 1], unit_t[:, 0]], axis=-1)


def pure_pursuit_steering(  # noqa: PLR0913
    ego_state: jax.Array,
    route_waypoints: jax.Array,
    route_valid: jax.Array,
    *,
    wheelbase: float,
    lookahead_distance: float,
    max_steering_angle: float,
    lateral_offset: jax.Array | float = 0.0,
    shifted_route: jax.Array | None = None,
) -> jax.Array:
    """Compute Pure-Pursuit steering toward a lookahead target along ``route_waypoints``.

    Args:
        ego_state: Ego state ``(4,)`` as ``[x, y, heading, speed]``.
        route_waypoints: Route centerline waypoints ``(M, 2)``.
        route_valid: Boolean mask ``(M,)`` of valid waypoints.
        wheelbase: Vehicle wheelbase in metres.
        lookahead_distance: Geometric lookahead distance in metres.
        max_steering_angle: Steering clamp in radians.
        lateral_offset: Optional lateral offset (m, positive = left of centerline).
        shifted_route: Optional precomputed laterally shifted route ``(M, 2)``
            hoisted outside ``lax.scan`` / ``vmap`` when invariant across steps.

    Returns:
        Clipped steering angle scalar (rad).
    """
    dtype = ego_state.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    num_waypoints = route_waypoints.shape[0]
    if num_waypoints == 0:
        return zero

    ego_xy = ego_state[:2]
    heading = ego_state[2]
    valid = route_valid.astype(bool)
    if shifted_route is None:
        safe_waypoints = jnp.where(valid[:, None], route_waypoints, zero)
        is_zero_offset = isinstance(lateral_offset, (int, float)) and lateral_offset == 0.0
        if num_waypoints >= 2 and not is_zero_offset:
            left_normal = compute_route_left_normals(route_waypoints, route_valid).astype(dtype)
            shifted_route = safe_waypoints + jnp.asarray(lateral_offset, dtype=dtype) * left_normal
        else:
            shifted_route = safe_waypoints

    rel = jnp.where(valid[:, None], shifted_route - ego_xy[None, :], zero)
    cos_h = jnp.cos(heading)
    sin_h = jnp.sin(heading)
    local_x = rel[:, 0] * cos_h + rel[:, 1] * sin_h
    local_y = -rel[:, 0] * sin_h + rel[:, 1] * cos_h
    dists = safe_norm(rel, axis=-1)

    # Prefer valid waypoints ahead of ego closest to lookahead_distance.
    ahead = valid & (local_x > 0.0)
    raw_score = jnp.abs(dists - lookahead_distance)
    invalid_score = jnp.max(jnp.where(valid, raw_score, zero)) + jnp.asarray(1.0, dtype=dtype)
    score = jnp.where(ahead, raw_score, invalid_score)
    fallback_score = jnp.where(valid, raw_score, invalid_score)
    use_ahead = jnp.any(ahead)
    idx = jnp.argmin(jnp.where(use_ahead, score, fallback_score))

    has_valid = jnp.any(valid)
    target_x = jnp.where(has_valid, local_x[idx], jnp.asarray(1.0, dtype=dtype))
    target_y = jnp.where(has_valid, local_y[idx], zero)
    target_dist = jnp.maximum(safe_norm(jnp.stack([target_x, target_y])), 1.0)
    alpha = safe_atan2(target_y, target_x)
    steer = jnp.arctan(2.0 * wheelbase * jnp.sin(alpha) / target_dist)
    clipped = jnp.clip(steer, -max_steering_angle, max_steering_angle)
    return jnp.where(has_valid, clipped, zero)
