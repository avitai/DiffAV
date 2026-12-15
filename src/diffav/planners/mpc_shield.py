"""Differentiable CBF-QP safety filter, piecewise-jerk speed QP, and RCPS MRM guard.

Delegates all convex quadratic programming to ``opifex.solvers.qp.solve_qp``
(Ruiz equilibration, restarted PDHG, OSQP §4.3 reduced KKT active-set polish,
``ImplicitAdjoint`` dual-mode AD, and ``guard_unconverged_tangents``) and
selective MRM abstention and risk-coverage scoring to
``opifex.uncertainty.{selective,conformal}`` and
``calibrax.metrics.functional.uncertainty.area_under_risk_coverage``
(Geifman & El-Yaniv 2017; Bates et al. 2021 RCPS).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from calibrax.metrics.functional.uncertainty import area_under_risk_coverage
from opifex.solvers.qp import PrimalDualQP, QuadraticProgram, solve_qp
from opifex.uncertainty.conformal import (
    minimum_calibration_size,
    RiskControlConfig,
    select_threshold_crc,
    select_threshold_rcps,
)
from opifex.uncertainty.selective import abstention_decision
from substrax.control_flow.ad import filter_custom_jvp
from substrax.math import safe_divide, safe_hypot
from substrax.solver.status import is_successful

from diffav.core.config import validate_positive
from diffav.physics.kinematics import BicycleModelConfig
from diffav.planners.idm import (
    closest_lead_gap_and_speed,
    DEFAULT_VEHICLE_LENGTH_M,
    idm_acceleration,
    IDMConfig,
)
from diffav.planners.protocol import (
    bicycle_rollout_step,
    PlannerAction,
    PlannerObservation,
    pure_pursuit_steering,
)


_INACTIVE_AGENT_SCORE = 1e9
_REG_EPS = 1e-5
_FREE_LEAD_HORIZON_M = 1e4


@dataclass(frozen=True, slots=True, kw_only=True)
class CBFShieldConfig:
    """Configuration for the multi-obstacle exact-curvature HOCBF-QP safety filter.

    Attributes:
        safe_distance_m: Minimum centre-to-centre safety separation (m).
        k0: Position-barrier gain in ``h_ddot + k1 * h_dot + k0 * h >= 0``.
        k1: Velocity-barrier damping gain.
        accel_weight: Quadratic tracking weight on ``(a - a_nom)^2``.
        steer_weight: Equivalent steering weight scaled by ``wheelbase^2`` on curvature.
        slack_quad_weight: Quadratic penalty on barrier feasibility slack ``sigma >= 0``.
        slack_linear_weight: Linear penalty on barrier feasibility slack ``sigma >= 0``.
        max_constraints: Maximum simultaneous top-K obstacle barriers lifted into the QP.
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
    max_constraints: int = 4
    qp_max_iterations: int = 2000
    bicycle: BicycleModelConfig = field(default_factory=BicycleModelConfig)

    def __post_init__(self) -> None:
        """Validate positive barrier gains, constraint cap, and weights."""
        validate_positive("safe_distance_m", self.safe_distance_m)
        validate_positive("k0", self.k0)
        validate_positive("k1", self.k1)
        validate_positive("accel_weight", self.accel_weight)
        validate_positive("steer_weight", self.steer_weight)
        validate_positive("slack_quad_weight", self.slack_quad_weight)
        validate_positive("slack_linear_weight", self.slack_linear_weight)
        if self.max_constraints < 1:
            msg = f"max_constraints must be >= 1, got {self.max_constraints}"
            raise ValueError(msg)
        if self.qp_max_iterations < 1:
            msg = f"qp_max_iterations must be >= 1, got {self.qp_max_iterations}"
            raise ValueError(msg)


def _select_top_k_obstacles(
    ego_state: jax.Array,
    agent_states: jax.Array,
    agent_valid: jax.Array,
    *,
    safe_distance_m: float,
    k1: float,
    max_constraints: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Select the ``K`` valid obstacles with smallest barrier score ``h + h_dot / k1``."""
    dtype = ego_state.dtype
    num_agents = agent_states.shape[0]
    if num_agents == 0:
        return (
            jnp.zeros((1, 2), dtype=dtype),
            jnp.zeros((1, 2), dtype=dtype),
            jnp.zeros((1,), dtype=bool),
        )

    valid = agent_valid.astype(bool)
    zero = jnp.asarray(0.0, dtype=dtype)
    safe_agents = jnp.where(valid[:, None], agent_states, zero)
    ego_p = ego_state[:2]
    ego_v = jnp.stack(
        [ego_state[3] * jnp.cos(ego_state[2]), ego_state[3] * jnp.sin(ego_state[2])],
        axis=0,
    )
    obs_p = safe_agents[:, :2]
    obs_v = jnp.stack(
        [
            safe_agents[:, 3] * jnp.cos(safe_agents[:, 2]),
            safe_agents[:, 3] * jnp.sin(safe_agents[:, 2]),
        ],
        axis=-1,
    )
    dp = ego_p[None, :] - obs_p  # (N, 2)
    dv = ego_v[None, :] - obs_v  # (N, 2)
    h = jnp.sum(dp**2, axis=-1) - jnp.asarray(safe_distance_m**2, dtype=dtype)
    h_dot = 2.0 * jnp.sum(dp * dv, axis=-1)

    scores = jnp.where(valid, h + h_dot / k1, jnp.asarray(_INACTIVE_AGENT_SCORE, dtype=dtype))
    k = min(num_agents, max_constraints)
    _, top_idx = jax.lax.top_k(-scores, k)
    active_k = valid[top_idx]
    return (
        jnp.where(active_k[:, None], dp[top_idx], zero),
        jnp.where(active_k[:, None], dv[top_idx], zero),
        active_k,
    )


def cbf_qp_safety_filter(
    nominal_accel: jax.Array,
    nominal_steer: jax.Array,
    ego_state: jax.Array,
    agent_states: jax.Array,
    agent_valid: jax.Array,
    *,
    config: CBFShieldConfig | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Project nominal ``(a, delta)`` onto the multi-obstacle exact-curvature HOCBF set.

    Solves directly in acceleration ``a`` and path curvature ``kappa = tan(delta) / L``
    so kinematic bicycle acceleration ``a * e_par + v^2 * kappa * e_perp`` is exactly
    affine in the decision vector ``x = [a, kappa, sigma, s_1, ..., s_K]`` with zero
    small-angle linearization error. Steering is recovered via ``atan(L * kappa)``.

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
    dp, dv, active = _select_top_k_obstacles(
        ego_state,
        agent_states,
        agent_valid,
        safe_distance_m=cfg.safe_distance_m,
        k1=cfg.k1,
        max_constraints=cfg.max_constraints,
    )
    k = dp.shape[0]
    wheelbase = jnp.asarray(cfg.bicycle.wheelbase, dtype=dtype)
    heading = ego_state[2]
    speed = ego_state[3]
    e_par = jnp.stack([jnp.cos(heading), jnp.sin(heading)], axis=0)
    e_perp = jnp.stack([-jnp.sin(heading), jnp.cos(heading)], axis=0)

    h = jnp.sum(dp**2, axis=-1) - jnp.asarray(cfg.safe_distance_m**2, dtype=dtype)
    h_dot = 2.0 * jnp.sum(dp * dv, axis=-1)
    c_a_raw = 2.0 * (dp @ e_par)
    c_kappa_raw = 2.0 * (speed * speed) * (dp @ e_perp)
    b_raw = -(2.0 * jnp.sum(dv**2, axis=-1) + cfg.k1 * h_dot + cfg.k0 * h)

    zero = jnp.asarray(0.0, dtype=dtype)
    row_scale = jnp.maximum(jnp.asarray(1.0, dtype=dtype), safe_hypot(c_a_raw, c_kappa_raw))
    c_a = jnp.where(active, c_a_raw / row_scale, zero)
    c_kappa = jnp.where(active, c_kappa_raw / row_scale, zero)
    b_cbf = jnp.where(active, b_raw / row_scale, jnp.asarray(-1.0, dtype=dtype))

    kappa_nom = jnp.tan(jnp.asarray(nominal_steer, dtype=dtype)) / wheelbase
    kappa_max = jnp.tan(jnp.asarray(cfg.bicycle.max_steering_angle, dtype=dtype)) / wheelbase
    kappa_weight = cfg.steer_weight * (cfg.bicycle.wheelbase**2)

    q_diag = jnp.concatenate(
        [
            jnp.array([cfg.accel_weight, kappa_weight, cfg.slack_quad_weight], dtype=dtype),
            jnp.zeros((k,), dtype=dtype),
        ]
    )
    q_mat = jnp.diag(q_diag)
    q_vec = jnp.concatenate(
        [
            jnp.stack(
                [
                    -cfg.accel_weight * jnp.asarray(nominal_accel, dtype=dtype),
                    -kappa_weight * kappa_nom,
                    jnp.asarray(cfg.slack_linear_weight, dtype=dtype),
                ]
            ),
            jnp.zeros((k,), dtype=dtype),
        ]
    )
    eq_matrix = jnp.concatenate(
        [
            c_a[:, None],
            c_kappa[:, None],
            jnp.ones((k, 1), dtype=dtype),
            -jnp.eye(k, dtype=dtype),
        ],
        axis=1,
    )
    lower = jnp.concatenate(
        [
            jnp.stack(
                [
                    jnp.asarray(-cfg.bicycle.max_acceleration, dtype=dtype),
                    -kappa_max,
                    zero,
                ]
            ),
            jnp.zeros((k,), dtype=dtype),
        ]
    )
    upper = jnp.concatenate(
        [
            jnp.stack(
                [
                    jnp.asarray(cfg.bicycle.max_acceleration, dtype=dtype),
                    kappa_max,
                    jnp.asarray(jnp.inf, dtype=dtype),
                ]
            ),
            jnp.full((k,), jnp.inf, dtype=dtype),
        ]
    )

    problem = QuadraticProgram(
        linear=q_vec,
        eq_matrix=eq_matrix,
        eq_rhs=b_cbf,
        lower=lower,
        upper=upper,
        quadratic=q_mat,
    )
    method = PrimalDualQP(max_iterations=cfg.qp_max_iterations, polish=True)
    solution = solve_qp(problem, method=method)
    primal = solution.fields["primal"]
    safe_steer = jnp.arctan(wheelbase * primal[1])
    return primal[0], safe_steer, is_successful(solution.status)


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

    n_eq = 2 * horizon
    a_mat = jnp.zeros((n_eq, n_vars), dtype=dtype)
    a_mat = a_mat.at[0, 0].set(1.0)
    a_mat = a_mat.at[1, horizon].set(1.0)
    idx = jnp.arange(horizon - 1)
    a_mat = a_mat.at[2 + idx, idx + 1].set(1.0)
    a_mat = a_mat.at[2 + idx, idx].set(-1.0)
    a_mat = a_mat.at[2 + idx, horizon + idx].set(-dt)
    a_mat = a_mat.at[2 + idx, 2 * horizon + idx].set(-0.5 * dt * dt)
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
    mrm_deceleration: float = field(default=4.0, metadata={"static": True})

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


def _validate_mrm_calibration_inputs(
    confs_np: np.ndarray,
    losses_np: np.ndarray,
    *,
    alpha: float,
    delta: float,
    method: Literal["rcps", "crc"],
) -> None:
    """Enforce shape, finiteness, ``[0, 1]`` range, and method-specific sample floor."""
    if confs_np.ndim != 1 or losses_np.ndim != 1 or confs_np.shape != losses_np.shape:
        msg = (
            f"calibration_confidences and calibration_losses must be 1-D with matching shape, "
            f"got {confs_np.shape} and {losses_np.shape}"
        )
        raise ValueError(msg)
    if not (np.all(np.isfinite(confs_np)) and np.all(np.isfinite(losses_np))):
        msg = "calibration_confidences and calibration_losses must be finite"
        raise ValueError(msg)
    if np.any((confs_np < 0.0) | (confs_np > 1.0)) or np.any((losses_np < 0.0) | (losses_np > 1.0)):
        msg = "calibration_confidences and calibration_losses must lie in [0, 1]"
        raise ValueError(msg)
    conformal_min = minimum_calibration_size(alpha=alpha)
    if method == "rcps":
        hoeffding_min = math.ceil(math.log(1.0 / delta) / (2.0 * alpha * alpha))
        required_n = max(conformal_min, hoeffding_min)
        floor_label = "minimum_calibration_size / Hoeffding RCPS floor"
    else:
        required_n = conformal_min
        floor_label = "minimum_calibration_size CRC floor"
    if confs_np.shape[0] < required_n:
        msg = (
            f"Calibration set has {confs_np.shape[0]} samples, below required "
            f"{floor_label} = {required_n} (alpha={alpha}, delta={delta})"
        )
        raise ValueError(msg)


def calibrate_mrm_guard(
    *,
    calibration_confidences: jax.Array,
    calibration_losses: jax.Array,
    alpha: float = 0.1,
    delta: float = 0.1,
    num_grid_points: int = 51,
    mrm_deceleration: float = 4.0,
    require_beats_random: bool = False,
    method: Literal["rcps", "crc"] = "rcps",
) -> SelectiveMRMGuard:
    """Calibrate a :class:`SelectiveMRMGuard` via ``opifex`` RCPS or Conformal Risk Control.

    Enforces finite ``[0, 1]`` inputs, the method-appropriate finite-sample floor
    (Hoeffding ``ceil(ln(1 / delta) / (2 * alpha^2))`` for ``"rcps"``; exact
    ``ceil(1 / alpha - 1)`` for ``"crc"``), and fail-closed feasibility checking on
    the returned ``opifex`` :class:`RiskControllerState`.

    Args:
        calibration_confidences: 1-D calibration confidence scores ``(n,)`` in ``[0, 1]``.
        calibration_losses: 1-D bounded calibration losses ``(n,)`` in ``[0, 1]``.
        alpha: Target selective risk bound in ``(0, 1)``.
        delta: Confidence failure probability in ``(0, 1)`` (used by ``"rcps"``).
        num_grid_points: Number of ascending candidate thresholds in ``[0, 1]``.
        mrm_deceleration: Braking deceleration magnitude (m/s^2) during MRM.
        require_beats_random: If ``True``, also require selective AURC to strictly
            beat the uncalibrated mean risk.
        method: Risk-control calibrator: ``"rcps"`` (Bates et al. 2021 high-probability
            Hoeffding bound) or ``"crc"`` (Angelopoulos et al. ICLR 2024 exact
            finite-sample expectation bound).

    Returns:
        Calibrated :class:`SelectiveMRMGuard`.

    Raises:
        ValueError: If calibration inputs are invalid, underfilled, fail to achieve
            the target risk bound at any threshold, or fail the AURC check.
    """
    rcps_config = RiskControlConfig(
        alpha=alpha,
        delta=delta,
        loss_name="mrm_selective_risk",
        monotonic=True,
    )
    validate_positive("mrm_deceleration", mrm_deceleration)

    confs_np = np.asarray(calibration_confidences, dtype=np.float64)
    losses_np = np.asarray(calibration_losses, dtype=np.float64)
    _validate_mrm_calibration_inputs(confs_np, losses_np, alpha=alpha, delta=delta, method=method)

    confs = jnp.asarray(confs_np, dtype=jnp.float32)
    losses = jnp.asarray(losses_np, dtype=jnp.float32)
    if require_beats_random:
        aurc = float(area_under_risk_coverage(confidences=confs, errors=losses))
        mean_risk = float(jnp.mean(losses))
        if not (aurc < mean_risk):
            msg = (
                f"Confidence ordering fails AURC warrant: "
                f"AURC={aurc:.4f} >= mean_risk={mean_risk:.4f}"
            )
            raise ValueError(msg)

    thresholds = jnp.linspace(0.0, 1.0, num_grid_points, dtype=jnp.float32)
    accepted = confs[:, None] >= thresholds[None, :]
    loss_matrix = losses[:, None] * accepted.astype(jnp.float32)

    if method == "crc":
        state = select_threshold_crc(thresholds=thresholds, losses=loss_matrix, config=rcps_config)
    else:
        state = select_threshold_rcps(thresholds=thresholds, losses=loss_matrix, config=rcps_config)
    if not bool(state.feasible):
        msg = f"No {method.upper()} threshold satisfies the target risk bound <= {alpha}"
        raise ValueError(msg)

    return SelectiveMRMGuard(
        confidence_threshold=state.threshold,
        mrm_deceleration=mrm_deceleration,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class MPCShieldPlannerConfig:
    """Configuration for :class:`DifferentiableMPCShieldPlanner`.

    Attributes:
        horizon_steps: Rollout horizon length ``H >= 2``.
        idm: Nominal longitudinal/route IDM parameters.
        cbf: Higher-order multi-obstacle CBF-QP safety filter parameters.
        mrm_guard: Optional calibrated RCPS selective-abstention guard.
        bicycle: Kinematic bicycle model parameters.
    """

    horizon_steps: int = 20
    idm: IDMConfig = field(default_factory=IDMConfig)
    cbf: CBFShieldConfig = field(default_factory=CBFShieldConfig)
    mrm_guard: SelectiveMRMGuard | None = None
    bicycle: BicycleModelConfig = field(default_factory=BicycleModelConfig)

    def __post_init__(self) -> None:
        """Validate horizon length."""
        if self.horizon_steps < 2:
            msg = f"horizon_steps must be >= 2, got {self.horizon_steps}"
            raise ValueError(msg)


def _zero_if_none(tangent: jax.Array | None, primal: jax.Array) -> jax.Array:
    """Materialize a zero tangent when ``filter_custom_jvp`` passes ``None``."""
    return jnp.zeros_like(primal) if tangent is None else tangent


@filter_custom_jvp
def _speed_qp_or_fallback(
    initial_speed: jax.Array,
    target_speed: jax.Array,
    lead_s: jax.Array,
    fallback_accels: jax.Array,
    qp_config: PiecewiseJerkSpeedConfig,
) -> jax.Array:
    """Solve speed QP or fall back to ``fallback_accels`` with exact fallback-branch AD."""
    sol = solve_piecewise_jerk_speed_qp(
        initial_speed=initial_speed,
        target_speed=target_speed,
        lead_positions=lead_s,
        config=qp_config,
    )
    return jnp.where(sol.converged, sol.accelerations, fallback_accels)


def _speed_qp_or_fallback_jvp(
    primals: tuple[Any, ...],
    tangents: tuple[Any, ...],
) -> tuple[jax.Array, jax.Array]:
    """Propagate implicit QP tangents when converged, or fallback tangents without 0*NaN."""
    v0, vt, lead_s, fallback_accels, qp_config = primals
    t_v0 = _zero_if_none(tangents[0], v0)
    t_vt = _zero_if_none(tangents[1], vt)
    t_lead = _zero_if_none(tangents[2], lead_s)
    t_fb = _zero_if_none(tangents[3], fallback_accels)

    def _solve(s: jax.Array, ts: jax.Array, ls: jax.Array) -> PiecewiseJerkSpeedSolution:
        return solve_piecewise_jerk_speed_qp(
            initial_speed=s, target_speed=ts, lead_positions=ls, config=qp_config
        )

    sol, lin_fn = jax.linearize(_solve, v0, vt, lead_s)
    ok = sol.converged
    # Gate input tangents by `ok` so reverse-mode transpose computes where(ok, NaN, 0) = 0.
    sol_t = lin_fn(
        jnp.where(ok, t_v0, jnp.zeros_like(t_v0)),
        jnp.where(ok, t_vt, jnp.zeros_like(t_vt)),
        jnp.where(ok, t_lead, jnp.zeros_like(t_lead)),
    )
    return (
        jnp.where(ok, sol.accelerations, fallback_accels),
        jnp.where(ok, sol_t.accelerations, t_fb),
    )


_speed_qp_or_fallback.def_jvp(_speed_qp_or_fallback_jvp)


@filter_custom_jvp
def _cbf_qp_or_mrm(
    nominal_accel: jax.Array,
    nominal_steer: jax.Array,
    ego_state: jax.Array,
    agent_states: jax.Array,
    agent_valid: jax.Array,
    mrm_a: jax.Array,
    mrm_steer: jax.Array,
    cbf_config: CBFShieldConfig,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Filter control through CBF-QP or fail closed to MRM with exact fallback-branch AD."""
    safe_a, safe_steer, cbf_ok = cbf_qp_safety_filter(
        nominal_accel,
        nominal_steer,
        ego_state,
        agent_states,
        agent_valid,
        config=cbf_config,
    )
    return (
        jnp.where(cbf_ok, safe_a, mrm_a),
        jnp.where(cbf_ok, safe_steer, mrm_steer),
        cbf_ok,
    )


def _cbf_qp_or_mrm_jvp(
    primals: tuple[Any, ...],
    tangents: tuple[Any, ...],
) -> tuple[tuple[jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array, None]]:
    """Propagate CBF-QP tangents when converged, or MRM tangents without 0*NaN."""
    nom_a, nom_s, ego, agents, valid, mrm_a, mrm_s, cbf_cfg = primals
    t_nom_a = _zero_if_none(tangents[0], nom_a)
    t_nom_s = _zero_if_none(tangents[1], nom_s)
    t_ego = _zero_if_none(tangents[2], ego)
    t_agents = _zero_if_none(tangents[3], agents)
    t_mrm_a = _zero_if_none(tangents[5], mrm_a)
    t_mrm_s = _zero_if_none(tangents[6], mrm_s)

    def _solve(
        a: jax.Array, s: jax.Array, e: jax.Array, ag: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return cbf_qp_safety_filter(a, s, e, ag, valid, config=cbf_cfg)

    (safe_a, safe_s, ok), lin_fn = jax.linearize(_solve, nom_a, nom_s, ego, agents)
    t_safe_a, t_safe_s, _ = lin_fn(
        jnp.where(ok, t_nom_a, jnp.zeros_like(t_nom_a)),
        jnp.where(ok, t_nom_s, jnp.zeros_like(t_nom_s)),
        jnp.where(ok, t_ego, jnp.zeros_like(t_ego)),
        jnp.where(ok, t_agents, jnp.zeros_like(t_agents)),
    )
    primals_out = (jnp.where(ok, safe_a, mrm_a), jnp.where(ok, safe_s, mrm_s), ok)
    tangents_out = (jnp.where(ok, t_safe_a, t_mrm_a), jnp.where(ok, t_safe_s, t_mrm_s), None)
    return primals_out, tangents_out


_cbf_qp_or_mrm.def_jvp(_cbf_qp_or_mrm_jvp)


class DifferentiableMPCShieldPlanner:
    """Receding-horizon planner composing piecewise-jerk QP, CBF-QP shield, and RCPS MRM."""

    def __init__(self, config: MPCShieldPlannerConfig | None = None) -> None:
        """Initialize the shielded planner with static configuration."""
        self.config = config or MPCShieldPlannerConfig()
        self._nominal_idm_config = IDMConfig(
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
        self._speed_qp_config = PiecewiseJerkSpeedConfig(
            horizon_steps=self.config.horizon_steps,
            dt=self.config.bicycle.dt,
            max_speed=self.config.bicycle.max_velocity,
            max_accel=self.config.bicycle.max_acceleration,
            safe_distance_m=self.config.cbf.safe_distance_m,
        )

    def _plan_longitudinal_profile(
        self,
        obs: PlannerObservation,
        nominal_accel: jax.Array,
    ) -> jax.Array:
        """Solve receding-horizon speed-QP accelerations along the corridor lead profile."""
        cfg = self.config
        dtype = obs.ego_state.dtype
        gap, lead_speed, has_lead = closest_lead_gap_and_speed(
            obs.ego_state,
            obs.agent_states,
            obs.agent_valid,
            lateral_corridor_m=cfg.idm.lateral_corridor_m,
            vehicle_length_m=DEFAULT_VEHICLE_LENGTH_M,
        )
        steps = jnp.arange(cfg.horizon_steps, dtype=dtype) * cfg.bicycle.dt
        lead_s = jnp.where(
            has_lead,
            gap + jnp.maximum(lead_speed, jnp.asarray(0.0, dtype=dtype)) * steps,
            jnp.full((cfg.horizon_steps,), _FREE_LEAD_HORIZON_M, dtype=dtype),
        )
        fallback_accels = jnp.full((cfg.horizon_steps,), nominal_accel, dtype=dtype)
        return _speed_qp_or_fallback(
            obs.ego_state[3],
            jnp.asarray(cfg.idm.target_speed, dtype=dtype),
            lead_s,
            fallback_accels,
            self._speed_qp_config,
        )

    def plan(self, obs: PlannerObservation) -> PlannerAction:
        """Plan via piecewise-jerk speed QP, filter through CBF-QP, and apply RCPS MRM.

        Args:
            obs: Current scene observation (including optional ``ego_uncertainty``).

        Returns:
            Safe :class:`PlannerAction` with closed-loop Pure-Pursuit horizon rollout.
        """
        cfg = self.config
        dtype = obs.ego_state.dtype
        nominal_accel = idm_acceleration(
            obs.ego_state,
            obs.agent_states,
            obs.agent_valid,
            config=self._nominal_idm_config,
        )
        nominal_steer = pure_pursuit_steering(
            obs.ego_state,
            obs.route_waypoints,
            obs.route_valid,
            wheelbase=cfg.bicycle.wheelbase,
            lookahead_distance=cfg.idm.lookahead_distance,
            max_steering_angle=cfg.bicycle.max_steering_angle,
        )
        planned_accels = self._plan_longitudinal_profile(obs, nominal_accel)

        mrm_decel = (
            cfg.mrm_guard.mrm_deceleration
            if cfg.mrm_guard is not None
            else cfg.bicycle.max_acceleration
        )
        mrm_a = jnp.asarray(-mrm_decel, dtype=dtype)
        mrm_steer = nominal_steer

        # Fail closed on an unconverged CBF-QP by entering controlled MRM braking.
        guarded_a, guarded_steer, cbf_ok = _cbf_qp_or_mrm(
            planned_accels[0],
            nominal_steer,
            obs.ego_state,
            obs.agent_states,
            obs.agent_valid,
            mrm_a,
            mrm_steer,
            cfg.cbf,
        )
        if cfg.mrm_guard is not None and obs.ego_uncertainty is not None:
            abstain_mrm = cfg.mrm_guard.should_abstain(obs.ego_uncertainty)
        else:
            abstain_mrm = jnp.asarray(False)

        is_mrm = abstain_mrm | (~cbf_ok)
        final_a = jnp.where(
            abstain_mrm,
            jnp.minimum(guarded_a, mrm_a),
            guarded_a,
        )
        final_steer = jnp.where(is_mrm, mrm_steer, guarded_steer)
        horizon_accels = jnp.where(
            is_mrm,
            jnp.full((cfg.horizon_steps,), mrm_a, dtype=dtype),
            planned_accels.at[0].set(final_a),
        )

        # Roll out closed-loop Pure-Pursuit steering across the planned speed-QP profile.
        def _closed_loop_step(
            state: jax.Array,
            step_inputs: tuple[jax.Array, jax.Array],
        ) -> tuple[jax.Array, jax.Array]:
            step_idx, accel_k = step_inputs
            pp_steer = pure_pursuit_steering(
                state,
                obs.route_waypoints,
                obs.route_valid,
                wheelbase=cfg.bicycle.wheelbase,
                lookahead_distance=cfg.idm.lookahead_distance,
                max_steering_angle=cfg.bicycle.max_steering_angle,
            )
            steer_k = jnp.where(step_idx == 0, final_steer, pp_steer)
            next_state = bicycle_rollout_step(state, accel_k, steer_k, config=cfg.bicycle)
            return next_state, next_state

        step_indices = jnp.arange(cfg.horizon_steps, dtype=jnp.int32)
        _, traj = jax.lax.scan(_closed_loop_step, obs.ego_state, (step_indices, horizon_accels))
        return PlannerAction(
            acceleration=final_a,
            steering_angle=final_steer,
            planned_trajectory=traj,
            is_fallback_mrm=is_mrm,
        )
