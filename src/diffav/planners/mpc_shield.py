"""Differentiable CBF-QP safety filter, piecewise-jerk speed QP, and RCPS MRM guard.

Delegates all convex quadratic programming to ``opifex.solvers.qp.solve_qp``
(Ruiz equilibration, restarted PDHG, OSQP §4.3 reduced KKT active-set polish,
``ImplicitAdjoint`` dual-mode AD, and ``guard_unconverged_tangents``) and
selective MRM abstention to ``opifex.uncertainty.{selective,conformal}``
(Geifman & El-Yaniv 2017; Bates et al. 2021 RCPS).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
from opifex.solvers.qp import PrimalDualQP, QuadraticProgram, solve_qp
from opifex.uncertainty.conformal import (
    minimum_calibration_size,
    RiskControlConfig,
    select_threshold_rcps,
)
from opifex.uncertainty.selective import abstention_decision
from substrax.math import safe_divide, safe_hypot
from substrax.solver.status import is_successful

from diffav.core.config import validate_positive
from diffav.physics.kinematics import BicycleModelConfig
from diffav.planners.idm import IDMConfig, IDMRoutePlanner
from diffav.planners.protocol import (
    PlannerAction,
    PlannerObservation,
    pure_pursuit_steering,
    rollout_bicycle_controls,
)


_INACTIVE_AGENT_SCORE = 1e9
_REG_EPS = 1e-5


@dataclass(frozen=True, slots=True, kw_only=True)
class CBFShieldConfig:
    """Configuration for the higher-order Control Barrier Function QP safety filter.

    Attributes:
        safe_distance_m: Minimum centre-to-centre safety separation (m).
        k0: Position-barrier gain in ``h_ddot + k1 * h_dot + k0 * h >= 0``.
        k1: Velocity-barrier damping gain.
        accel_weight: Quadratic tracking weight on ``(a - a_nom)^2``.
        steer_weight: Quadratic tracking weight on ``(delta - delta_nom)^2``.
        slack_quad_weight: Quadratic penalty on barrier feasibility slack ``sigma >= 0``.
        slack_linear_weight: Linear penalty on barrier feasibility slack ``sigma >= 0``.
        qp_max_iterations: Maximum PDHG iterations passed to ``opifex.solvers.qp``.
        bicycle: Kinematic bicycle actuator bounds and wheelbase.
    """

    safe_distance_m: float = 5.0
    k0: float = 1.0
    k1: float = 2.0
    accel_weight: float = 1.0
    steer_weight: float = 4.0
    slack_quad_weight: float = 1e3
    slack_linear_weight: float = 1e3
    qp_max_iterations: int = 2000
    bicycle: BicycleModelConfig = field(default_factory=BicycleModelConfig)

    def __post_init__(self) -> None:
        """Validate positive barrier gains and weights."""
        validate_positive("safe_distance_m", self.safe_distance_m)
        validate_positive("k0", self.k0)
        validate_positive("k1", self.k1)
        validate_positive("accel_weight", self.accel_weight)
        validate_positive("steer_weight", self.steer_weight)
        validate_positive("slack_quad_weight", self.slack_quad_weight)
        validate_positive("slack_linear_weight", self.slack_linear_weight)
        if self.qp_max_iterations < 1:
            msg = f"qp_max_iterations must be >= 1, got {self.qp_max_iterations}"
            raise ValueError(msg)


def _select_critical_obstacle(
    ego_state: jax.Array,
    agent_states: jax.Array,
    agent_valid: jax.Array,
    *,
    safe_distance_m: float,
    k1: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Select the valid obstacle with smallest barrier score ``h + (1/k1)*h_dot``."""
    dtype = ego_state.dtype
    ego_p = ego_state[:2]
    ego_v = jnp.stack(
        [ego_state[3] * jnp.cos(ego_state[2]), ego_state[3] * jnp.sin(ego_state[2])],
        axis=0,
    )
    obs_p = agent_states[:, :2]
    obs_v = jnp.stack(
        [
            agent_states[:, 3] * jnp.cos(agent_states[:, 2]),
            agent_states[:, 3] * jnp.sin(agent_states[:, 2]),
        ],
        axis=-1,
    )
    dp = ego_p[None, :] - obs_p  # (N, 2)
    dv = ego_v[None, :] - obs_v  # (N, 2)
    h = jnp.sum(dp**2, axis=-1) - jnp.asarray(safe_distance_m**2, dtype=dtype)
    h_dot = 2.0 * jnp.sum(dp * dv, axis=-1)

    valid = agent_valid.astype(bool)
    has_valid = jnp.any(valid)
    scores = jnp.where(valid, h + h_dot / k1, jnp.asarray(_INACTIVE_AGENT_SCORE, dtype=dtype))
    idx = jnp.argmin(scores)
    return dp[idx], dv[idx], has_valid


def cbf_qp_safety_filter(
    nominal_accel: jax.Array,
    nominal_steer: jax.Array,
    ego_state: jax.Array,
    agent_states: jax.Array,
    agent_valid: jax.Array,
    *,
    config: CBFShieldConfig | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Project nominal ``(a, delta)`` onto the HOCBF-safe set via ``opifex.solvers.qp``.

    Decision variables ``x = [a, delta, sigma, s]`` solve::

        min  0.5*w_a*(a - a_nom)^2 + 0.5*w_d*(delta - d_nom)^2
             + 0.5*w_s*sigma^2 + rho_s*sigma
        s.t. c_a * a + c_d * delta + sigma - s = b_cbf
             -a_max <= a <= a_max,  -d_max <= delta <= d_max,  sigma >= 0,  s >= 0.

    Args:
        nominal_accel: Nominal longitudinal acceleration (m/s^2).
        nominal_steer: Nominal steering angle (rad).
        ego_state: Current ego state ``(4,)`` as ``[x, y, heading, speed]``.
        agent_states: Surrounding agent states ``(N, 4)``.
        agent_valid: Boolean validity mask ``(N,)``.
        config: Barrier and QP solver parameters.

    Returns:
        Tuple ``(safe_accel, safe_steer, converged)`` as scalar JAX arrays.
    """
    cfg = config or CBFShieldConfig()
    dtype = ego_state.dtype
    dp, dv, has_valid = _select_critical_obstacle(
        ego_state,
        agent_states,
        agent_valid,
        safe_distance_m=cfg.safe_distance_m,
        k1=cfg.k1,
    )

    heading = ego_state[2]
    speed = ego_state[3]
    e_par = jnp.stack([jnp.cos(heading), jnp.sin(heading)], axis=0)
    e_perp = jnp.stack([-jnp.sin(heading), jnp.cos(heading)], axis=0)

    h = jnp.dot(dp, dp) - jnp.asarray(cfg.safe_distance_m**2, dtype=dtype)
    h_dot = 2.0 * jnp.dot(dp, dv)
    c_a_raw = 2.0 * jnp.dot(dp, e_par)
    c_d_raw = 2.0 * (speed * speed / cfg.bicycle.wheelbase) * jnp.dot(dp, e_perp)
    b_raw = -(2.0 * jnp.dot(dv, dv) + cfg.k1 * h_dot + cfg.k0 * h)

    zero = jnp.asarray(0.0, dtype=dtype)
    row_scale = jnp.maximum(jnp.asarray(1.0, dtype=dtype), safe_hypot(c_a_raw, c_d_raw))
    c_a = jnp.where(has_valid, c_a_raw / row_scale, zero)
    c_d = jnp.where(has_valid, c_d_raw / row_scale, zero)
    b_cbf = jnp.where(has_valid, b_raw / row_scale, jnp.asarray(-1.0, dtype=dtype))

    q_mat = jnp.diag(
        jnp.array(
            [cfg.accel_weight, cfg.steer_weight, cfg.slack_quad_weight, 0.0],
            dtype=dtype,
        )
    )
    q_vec = jnp.stack(
        [
            -cfg.accel_weight * jnp.asarray(nominal_accel, dtype=dtype),
            -cfg.steer_weight * jnp.asarray(nominal_steer, dtype=dtype),
            jnp.asarray(cfg.slack_linear_weight, dtype=dtype),
            zero,
        ],
        axis=0,
    )
    eq_matrix = jnp.stack(
        [c_a, c_d, jnp.asarray(1.0, dtype=dtype), jnp.asarray(-1.0, dtype=dtype)]
    )[None, :]
    eq_rhs = jnp.array([b_cbf], dtype=dtype)
    lower = jnp.array(
        [-cfg.bicycle.max_acceleration, -cfg.bicycle.max_steering_angle, 0.0, 0.0],
        dtype=dtype,
    )
    upper = jnp.array(
        [cfg.bicycle.max_acceleration, cfg.bicycle.max_steering_angle, jnp.inf, jnp.inf],
        dtype=dtype,
    )

    problem = QuadraticProgram(
        linear=q_vec,
        eq_matrix=eq_matrix,
        eq_rhs=eq_rhs,
        lower=lower,
        upper=upper,
        quadratic=q_mat,
    )
    method = PrimalDualQP(max_iterations=cfg.qp_max_iterations, polish=True)
    solution = solve_qp(problem, method=method)
    primal = solution.fields["primal"]
    return primal[0], primal[1], is_successful(solution.status)


@dataclass(frozen=True, slots=True, kw_only=True)
class PiecewiseJerkSpeedConfig:
    """Configuration for the Apollo-style piecewise-jerk longitudinal speed QP.

    Attributes:
        horizon_steps: Number of discrete speed-profile steps ``H >= 2``.
        dt: Step duration in seconds.
        max_speed: Maximum speed bound (m/s).
        max_accel: Symmetric acceleration/deceleration magnitude bound (m/s^2).
        safe_distance_m: Minimum longitudinal clearance behind ``lead_positions`` (m).
        speed_weight: Tracking weight on ``(v_k - target_speed)^2``.
        accel_weight: Energy weight on ``a_k^2``.
        jerk_weight: Smoothness weight on ``((a_{k+1} - a_k) / dt)^2``.
        qp_max_iterations: Maximum PDHG iterations for ``opifex.solvers.qp``.
    """

    horizon_steps: int = 10
    dt: float = 0.2
    max_speed: float = 20.0
    max_accel: float = 5.0
    safe_distance_m: float = 4.0
    speed_weight: float = 1.0
    accel_weight: float = 0.5
    jerk_weight: float = 0.2
    qp_max_iterations: int = 4000

    def __post_init__(self) -> None:
        """Validate positive horizon, timestep, bounds, and weights."""
        if self.horizon_steps < 2:
            msg = f"horizon_steps must be >= 2, got {self.horizon_steps}"
            raise ValueError(msg)
        validate_positive("dt", self.dt)
        validate_positive("max_speed", self.max_speed)
        validate_positive("max_accel", self.max_accel)
        validate_positive("safe_distance_m", self.safe_distance_m)
        validate_positive("speed_weight", self.speed_weight)
        validate_positive("accel_weight", self.accel_weight)
        validate_positive("jerk_weight", self.jerk_weight)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class PiecewiseJerkSpeedSolution:
    """Solved longitudinal ``(s, v, a)`` profile from :func:`solve_piecewise_jerk_speed_qp`.

    Attributes:
        positions: Longitudinal arc-length profile ``(H,)`` in metres.
        speeds: Speed profile ``(H,)`` in m/s.
        accelerations: Acceleration profile ``(H,)`` in m/s^2.
        converged: Scalar boolean convergence indicator from ``opifex.solvers.qp``.
    """

    positions: jax.Array
    speeds: jax.Array
    accelerations: jax.Array
    converged: jax.Array


def _build_piecewise_jerk_matrices(
    horizon: int,
    config: PiecewiseJerkSpeedConfig,
    dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array]:
    """Assemble static Hessian ``Q`` and kinematic equality matrix ``A``."""
    n_vars = 3 * horizon
    dt = config.dt
    # Hessian Q: tiny regularizer on s, speed tracking on v, accel + jerk on a.
    diag_s = jnp.full((horizon,), _REG_EPS, dtype=dtype)
    diag_v = jnp.full((horizon,), config.speed_weight, dtype=dtype)
    q_a = jnp.eye(horizon, dtype=dtype) * config.accel_weight
    diff_a = (
        jnp.eye(horizon - 1, horizon, k=1, dtype=dtype)
        - jnp.eye(horizon - 1, horizon, k=0, dtype=dtype)
    ) / dt
    q_a = q_a + config.jerk_weight * (diff_a.T @ diff_a)
    q_mat = jnp.zeros((n_vars, n_vars), dtype=dtype)
    q_mat = q_mat.at[:horizon, :horizon].set(jnp.diag(diag_s))
    q_mat = q_mat.at[horizon : 2 * horizon, horizon : 2 * horizon].set(jnp.diag(diag_v))
    q_mat = q_mat.at[2 * horizon :, 2 * horizon :].set(q_a)

    # Equalities A x = b: s_0 = 0, v_0 = v_init, trapezoidal s_{k+1}, Euler v_{k+1}.
    n_eq = 2 * horizon
    a_mat = jnp.zeros((n_eq, n_vars), dtype=dtype)
    a_mat = a_mat.at[0, 0].set(1.0)
    a_mat = a_mat.at[1, horizon].set(1.0)
    idx = jnp.arange(horizon - 1)
    # Position dynamics rows [2 .. H]: s_{k+1} - s_k - dt*v_k - 0.5*dt^2*a_k = 0
    a_mat = a_mat.at[2 + idx, idx + 1].set(1.0)
    a_mat = a_mat.at[2 + idx, idx].set(-1.0)
    a_mat = a_mat.at[2 + idx, horizon + idx].set(-dt)
    a_mat = a_mat.at[2 + idx, 2 * horizon + idx].set(-0.5 * dt * dt)
    # Velocity dynamics rows [H+1 .. 2H-1]: v_{k+1} - v_k - dt*a_k = 0
    row_v = horizon + 1 + idx
    a_mat = a_mat.at[row_v, horizon + idx + 1].set(1.0)
    a_mat = a_mat.at[row_v, horizon + idx].set(-1.0)
    a_mat = a_mat.at[row_v, 2 * horizon + idx].set(-dt)
    return q_mat, a_mat


def _min_braking_positions(
    initial_speed: jax.Array,
    horizon: int,
    dt: float,
    max_accel: float,
) -> jax.Array:
    """Minimum physically reachable longitudinal positions under full braking."""
    dtype = initial_speed.dtype

    def _brake_step(
        carry: tuple[jax.Array, jax.Array],
        _unused: None,
    ) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
        s_k, v_k = carry
        v_next = jnp.maximum(v_k - max_accel * dt, jnp.asarray(0.0, dtype=dtype))
        eff_a = (v_next - v_k) / dt
        s_next = s_k + v_k * dt + 0.5 * eff_a * dt * dt
        return (s_next, v_next), s_next

    s0 = jnp.asarray(0.0, dtype=dtype)
    _, tail = jax.lax.scan(_brake_step, (s0, initial_speed), None, length=horizon - 1)
    return jnp.concatenate([s0[None], tail], axis=0)


def solve_piecewise_jerk_speed_qp(
    *,
    initial_speed: jax.Array,
    target_speed: jax.Array,
    lead_positions: jax.Array,
    config: PiecewiseJerkSpeedConfig | None = None,
) -> PiecewiseJerkSpeedSolution:
    """Solve a convex piecewise-jerk longitudinal speed profile via ``opifex.solvers.qp``.

    Args:
        initial_speed: Scalar ego initial speed (m/s).
        target_speed: Scalar target cruising speed (m/s).
        lead_positions: Leading-vehicle longitudinal positions ``(H,)`` along the route.
        config: Speed QP horizon, dynamics, and weights.

    Returns:
        :class:`PiecewiseJerkSpeedSolution` containing ``(s, v, a)`` and convergence status.
    """
    cfg = config or PiecewiseJerkSpeedConfig()
    horizon = cfg.horizon_steps
    dtype = jnp.result_type(initial_speed, target_speed, lead_positions, jnp.float32)
    v0 = jnp.clip(jnp.asarray(initial_speed, dtype=dtype), 0.0, cfg.max_speed)
    v_ref = jnp.clip(jnp.asarray(target_speed, dtype=dtype), 0.0, cfg.max_speed)
    lead_s = jnp.asarray(lead_positions, dtype=dtype)

    q_mat, a_mat = _build_piecewise_jerk_matrices(horizon, cfg, dtype)
    q_vec = jnp.concatenate(
        [
            jnp.zeros((horizon,), dtype=dtype),
            jnp.full((horizon,), -cfg.speed_weight, dtype=dtype) * v_ref,
            jnp.zeros((horizon,), dtype=dtype),
        ],
        axis=0,
    )
    b_vec = jnp.zeros((2 * horizon,), dtype=dtype).at[1].set(v0)

    # Guarantee feasibility even under sudden close cut-ins by lower-bounding
    # the longitudinal upper corridor by the full-braking trajectory.
    min_brake_s = _min_braking_positions(v0, horizon, cfg.dt, cfg.max_accel)
    upper_s = jnp.maximum(lead_s - cfg.safe_distance_m, min_brake_s)
    lower = jnp.concatenate(
        [
            jnp.zeros((horizon,), dtype=dtype),
            jnp.zeros((horizon,), dtype=dtype),
            jnp.full((horizon,), -cfg.max_accel, dtype=dtype),
        ],
        axis=0,
    )
    upper = jnp.concatenate(
        [
            upper_s,
            jnp.full((horizon,), cfg.max_speed, dtype=dtype),
            jnp.full((horizon,), cfg.max_accel, dtype=dtype),
        ],
        axis=0,
    )

    problem = QuadraticProgram(
        linear=q_vec,
        eq_matrix=a_mat,
        eq_rhs=b_vec,
        lower=lower,
        upper=upper,
        quadratic=q_mat,
    )
    method = PrimalDualQP(max_iterations=cfg.qp_max_iterations, polish=True)
    solution = solve_qp(problem, method=method)
    primal = solution.fields["primal"]
    return PiecewiseJerkSpeedSolution(
        positions=primal[:horizon],
        speeds=primal[horizon : 2 * horizon],
        accelerations=primal[2 * horizon :],
        converged=is_successful(solution.status),
    )


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class SelectiveMRMGuard:
    """Calibrated RCPS selective-abstention guard for Minimum-Risk Maneuvers.

    Attributes:
        confidence_threshold: Calibrated confidence cutoff from ``select_threshold_rcps``.
        mrm_deceleration: Controlled braking deceleration (m/s^2, positive magnitude).
    """

    confidence_threshold: jax.Array
    mrm_deceleration: float = 4.0

    def should_abstain(self, ego_uncertainty: jax.Array) -> jax.Array:
        """Return scalar boolean ``True`` when uncertainty triggers an MRM fallback.

        Maps non-negative predictive uncertainty ``u`` to confidence ``1 / (1 + u)``
        and delegates the decision to ``opifex.uncertainty.selective.abstention_decision``.

        Args:
            ego_uncertainty: Scalar non-negative predictive uncertainty score.

        Returns:
            Scalar boolean array, ``True`` when abstaining into MRM.
        """
        unc = jnp.maximum(jnp.asarray(ego_uncertainty, dtype=jnp.float32), 0.0)
        confidence = safe_divide(jnp.asarray(1.0, dtype=jnp.float32), 1.0 + unc)
        decision = abstention_decision(
            confidences=confidence[None],
            threshold=self.confidence_threshold,
        )
        return decision.rejected_mask[0]


def calibrate_mrm_guard(
    *,
    calibration_confidences: jax.Array,
    calibration_losses: jax.Array,
    alpha: float = 0.1,
    delta: float = 0.1,
    num_grid_points: int = 51,
    mrm_deceleration: float = 4.0,
) -> SelectiveMRMGuard:
    """Calibrate a :class:`SelectiveMRMGuard` via ``opifex`` RCPS with sample-size guard.

    Enforces ``n >= minimum_calibration_size(alpha=alpha)`` before invoking
    ``opifex.uncertainty.conformal.select_threshold_rcps`` so underfilled
    calibration splits fail fast rather than emitting silent ``+inf`` thresholds.

    Args:
        calibration_confidences: 1-D calibration confidence scores ``(n,)`` in ``[0, 1]``.
        calibration_losses: 1-D bounded calibration losses ``(n,)`` in ``[0, 1]``.
        alpha: Target selective risk bound in ``(0, 1)``.
        delta: Confidence failure probability in ``(0, 1)``.
        num_grid_points: Number of ascending candidate thresholds in ``[0, 1]``.
        mrm_deceleration: Braking deceleration magnitude (m/s^2) during MRM.

    Returns:
        Calibrated :class:`SelectiveMRMGuard`.

    Raises:
        ValueError: If calibration arrays are underfilled, mismatched, or non-1D.
    """
    confs = jnp.asarray(calibration_confidences, dtype=jnp.float32)
    losses = jnp.asarray(calibration_losses, dtype=jnp.float32)
    if confs.ndim != 1 or losses.ndim != 1 or confs.shape != losses.shape:
        msg = (
            f"calibration_confidences and calibration_losses must be 1-D with matching shape, "
            f"got {confs.shape} and {losses.shape}"
        )
        raise ValueError(msg)
    min_size = minimum_calibration_size(alpha=alpha)
    if confs.shape[0] < min_size:
        msg = (
            f"Calibration set has {confs.shape[0]} samples, below "
            f"minimum_calibration_size(alpha={alpha}) = {min_size}"
        )
        raise ValueError(msg)
    validate_positive("mrm_deceleration", mrm_deceleration)

    thresholds = jnp.linspace(0.0, 1.0, num_grid_points, dtype=jnp.float32)
    # Selective loss l(x, tau) = loss(x) * 1[conf(x) >= tau] is monotonically non-increasing in tau.
    accepted = confs[:, None] >= thresholds[None, :]
    loss_matrix = losses[:, None] * accepted.astype(jnp.float32)
    rcps_config = RiskControlConfig(
        alpha=alpha,
        delta=delta,
        loss_name="mrm_selective_risk",
        monotonic=True,
    )
    state = select_threshold_rcps(thresholds=thresholds, losses=loss_matrix, config=rcps_config)
    return SelectiveMRMGuard(
        confidence_threshold=state.threshold,
        mrm_deceleration=mrm_deceleration,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class MPCShieldPlannerConfig:
    """Configuration for :class:`DifferentiableMPCShieldPlanner`.

    Attributes:
        horizon_steps: Rollout horizon length.
        idm: Nominal longitudinal/route IDM parameters.
        cbf: Higher-order CBF-QP safety filter parameters.
        mrm_guard: Optional calibrated RCPS selective-abstention guard.
        bicycle: Kinematic bicycle model parameters.
    """

    horizon_steps: int = 20
    idm: IDMConfig = field(default_factory=IDMConfig)
    cbf: CBFShieldConfig = field(default_factory=CBFShieldConfig)
    mrm_guard: SelectiveMRMGuard | None = None
    bicycle: BicycleModelConfig = field(default_factory=BicycleModelConfig)

    def __post_init__(self) -> None:
        """Validate positive horizon."""
        if self.horizon_steps < 1:
            msg = f"horizon_steps must be >= 1, got {self.horizon_steps}"
            raise ValueError(msg)


class DifferentiableMPCShieldPlanner:
    """Closed-loop planner combining nominal route tracking, CBF-QP shield, and RCPS MRM."""

    def __init__(self, config: MPCShieldPlannerConfig | None = None) -> None:
        """Initialize the shielded planner with static configuration."""
        self.config = config or MPCShieldPlannerConfig()
        self._nominal = IDMRoutePlanner(
            IDMConfig(
                target_speed=self.config.idm.target_speed,
                min_spacing=self.config.idm.min_spacing,
                time_headway=self.config.idm.time_headway,
                max_acceleration=self.config.idm.max_acceleration,
                comfortable_deceleration=self.config.idm.comfortable_deceleration,
                delta_exponent=self.config.idm.delta_exponent,
                lookahead_distance=self.config.idm.lookahead_distance,
                lateral_corridor_m=self.config.idm.lateral_corridor_m,
                horizon_steps=self.config.horizon_steps,
                bicycle=self.config.bicycle,
            )
        )

    def plan(self, obs: PlannerObservation) -> PlannerAction:
        """Plan nominal controls, filter through CBF-QP, and apply RCPS MRM fallback.

        Args:
            obs: Current scene observation (including optional ``ego_uncertainty``).

        Returns:
            Safe :class:`PlannerAction` with MRM fallback indicator.
        """
        cfg = self.config
        nominal_action = self._nominal.plan(obs)
        safe_a, safe_steer, _ = cbf_qp_safety_filter(
            nominal_action.acceleration,
            nominal_action.steering_angle,
            obs.ego_state,
            obs.agent_states,
            obs.agent_valid,
            config=cfg.cbf,
        )

        dtype = obs.ego_state.dtype
        if cfg.mrm_guard is not None and obs.ego_uncertainty is not None:
            is_mrm = cfg.mrm_guard.should_abstain(obs.ego_uncertainty)
            mrm_a = jnp.asarray(-cfg.mrm_guard.mrm_deceleration, dtype=dtype)
            mrm_steer = pure_pursuit_steering(
                obs.ego_state,
                obs.route_waypoints,
                obs.route_valid,
                wheelbase=cfg.bicycle.wheelbase,
                lookahead_distance=cfg.idm.lookahead_distance,
                max_steering_angle=cfg.bicycle.max_steering_angle,
            )
            final_a = jnp.where(is_mrm, jnp.minimum(safe_a, mrm_a), safe_a)
            final_steer = jnp.where(is_mrm, mrm_steer, safe_steer)
        else:
            is_mrm = jnp.asarray(False)
            final_a = safe_a
            final_steer = safe_steer

        accels = jnp.full((cfg.horizon_steps,), final_a, dtype=dtype)
        steers = jnp.full((cfg.horizon_steps,), final_steer, dtype=dtype)
        traj = rollout_bicycle_controls(obs.ego_state, accels, steers, config=cfg.bicycle)
        return PlannerAction(
            acceleration=final_a,
            steering_angle=final_steer,
            planned_trajectory=traj,
            is_fallback_mrm=is_mrm,
        )
