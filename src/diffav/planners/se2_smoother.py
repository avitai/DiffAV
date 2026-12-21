"""Differentiable on-manifold SE(2) trajectory smoother on opifex Lie groups and LM.

Solves a pose-graph nonlinear least-squares problem directly on the planar rigid-body
manifold ``SE(2)^H`` (Barfoot 2017, §7.2; Solà, Deray & Atchuthan 2018) using
``opifex.geometry.algebra.SE2Group`` and ``opifex.solvers.nonlinear_least_squares.
LevenbergMarquardt`` (with thin Householder QR, optional ``blockwise=True`` cost-group
Jacobian assembly, optional Coleman-Li affine-scaling box bounds, and Blondel et al.
2022 ``ImplicitAdjoint`` dual-mode differentiation).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import jax
import jax.numpy as jnp
from opifex.core.solver import solve
from opifex.geometry.algebra import SE2Group
from opifex.solvers.nonlinear_least_squares import (
    LevenbergMarquardt,
    LinearSolverKind,
    NonlinearLeastSquaresProblem,
)
from substrax.solver.status import is_successful, Status

from diffav.core.config import validate_positive


_SE2 = SE2Group()
_POSE_DIM = 3


def _validate_non_negative(name: str, value: float) -> None:
    """Raise ``ValueError`` if ``value`` is negative."""
    if value < 0.0:
        msg = f"{name} must be non-negative, got {value}"
        raise ValueError(msg)


def _validate_optional_positive(name: str, value: float | None) -> None:
    """Validate optional positive scalar bound."""
    if value is not None:
        validate_positive(name, value)


@dataclass(frozen=True, slots=True, kw_only=True)
class SE2SmootherConfig:
    """Static factor weights and bounds for :func:`smooth_se2_trajectory`.

    Attributes:
        position_weight: Unary prior weight on planar ``[x, y]`` fidelity.
        heading_weight: Unary prior weight on heading fidelity.
        lateral_slip_weight: Non-holonomic body-frame lateral displacement penalty.
        curvature_weight: Inter-step yaw-rate / curvature regularization weight.
        velocity_smoothness_weight: Second-difference constant-twist penalty in ``se(2)``.
        anchor_initial_pose: Whether to strongly anchor ``k = 0`` to the initial pose.
        anchor_weight: Unary weight applied to ``k = 0`` when anchored.
        max_position_correction_m: Optional Coleman-Li box bound on tangent ``|vx|, |vy|``.
        max_heading_correction_rad: Optional Coleman-Li box bound on tangent ``|dtheta|``.
        max_iterations: Outer Levenberg-Marquardt iteration budget.
    """

    position_weight: float = 1.0
    heading_weight: float = 1.0
    lateral_slip_weight: float = 4.0
    curvature_weight: float = 0.5
    velocity_smoothness_weight: float = 2.0
    anchor_initial_pose: bool = True
    anchor_weight: float = 100.0
    max_position_correction_m: float | None = None
    max_heading_correction_rad: float | None = None
    max_iterations: int = 30

    def __post_init__(self) -> None:
        """Validate positive weights, non-negative regularizers, and optional bounds."""
        validate_positive("position_weight", self.position_weight)
        validate_positive("heading_weight", self.heading_weight)
        _validate_non_negative("lateral_slip_weight", self.lateral_slip_weight)
        _validate_non_negative("curvature_weight", self.curvature_weight)
        _validate_non_negative("velocity_smoothness_weight", self.velocity_smoothness_weight)
        validate_positive("anchor_weight", self.anchor_weight)
        _validate_optional_positive("max_position_correction_m", self.max_position_correction_m)
        _validate_optional_positive("max_heading_correction_rad", self.max_heading_correction_rad)
        if self.max_iterations < 1:
            msg = f"max_iterations must be >= 1, got {self.max_iterations}"
            raise ValueError(msg)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class SE2SmootherResult:
    """Output of :func:`smooth_se2_trajectory` as a JAX PyTree.

    Attributes:
        poses: Smoothed poses ``(H, 3)`` as ``[x, y, heading]``.
        tangent_deltas: Optimal Lie-algebra perturbations ``(H, 3)`` in ``se(2)``.
        converged: Boolean JAX scalar array indicating solver convergence.
        cost: Final scalar nonlinear least-squares objective value.
        status: ``substrax.solver.Status`` int32 scalar array.
    """

    poses: jax.Array
    tangent_deltas: jax.Array
    converged: jax.Array
    cost: jax.Array
    status: jax.Array


def _build_box_bounds(
    num_steps: int,
    dtype: jnp.dtype,
    cfg: SE2SmootherConfig,
) -> tuple[jax.Array | None, jax.Array | None]:
    """Construct optional symmetric Coleman-Li tangent box bounds."""
    if cfg.max_position_correction_m is None and cfg.max_heading_correction_rad is None:
        return None, None
    pos_b = jnp.inf if cfg.max_position_correction_m is None else cfg.max_position_correction_m
    hdg_b = jnp.inf if cfg.max_heading_correction_rad is None else cfg.max_heading_correction_rad
    bound = jnp.broadcast_to(jnp.array([pos_b, pos_b, hdg_b], dtype=dtype), (num_steps, 3))
    return -bound, bound


def _build_unary_weights(
    num_steps: int,
    dtype: jnp.dtype,
    cfg: SE2SmootherConfig,
) -> jax.Array:
    """Construct per-pose unary prior weights ``(H, 3)``."""
    base = jnp.array([cfg.position_weight, cfg.position_weight, cfg.heading_weight], dtype=dtype)
    weights = jnp.broadcast_to(base, (num_steps, 3))
    if cfg.anchor_initial_pose:
        return weights.at[0].set(cfg.anchor_weight)
    return weights


def _build_blockwise_problem(
    t_ref: jax.Array,
    unary_w: jax.Array,
    zero_delta: jax.Array,
    cfg: SE2SmootherConfig,
    lower: jax.Array | None,
    upper: jax.Array | None,
) -> NonlinearLeastSquaresProblem:
    """Build blockwise cost-group NLLS problem for ``opifex`` Levenberg-Marquardt."""
    num_steps = t_ref.shape[0]
    lat_w = cfg.lateral_slip_weight
    curv_w = cfg.curvature_weight
    smooth_w = cfg.velocity_smoothness_weight

    def _unary_block(delta: jax.Array, block: tuple[jax.Array, jax.Array]) -> jax.Array:
        idx, weight = block
        return weight * delta[idx]

    def _kinematic_block(
        delta: jax.Array,
        block: tuple[jax.Array, jax.Array, jax.Array],
    ) -> jax.Array:
        idx, t_a, t_b = block
        t0 = _SE2.compose(t_a, _SE2.exp_map(delta[idx]))
        t1 = _SE2.compose(t_b, _SE2.exp_map(delta[idx + 1]))
        rel = _SE2.log_map(_SE2.compose(_SE2.inverse(t0), t1))
        return jnp.array([lat_w * rel[1], curv_w * rel[2]], dtype=delta.dtype)

    unary_data = (jnp.arange(num_steps, dtype=jnp.int32), unary_w)
    kin_data = (jnp.arange(num_steps - 1, dtype=jnp.int32), t_ref[:-1], t_ref[1:])

    if num_steps == 2:
        return NonlinearLeastSquaresProblem(
            residual_fn=(_unary_block, _kinematic_block),
            initial_params=zero_delta,
            data=(unary_data, kin_data),
            blockwise=True,
            lower_bounds=lower,
            upper_bounds=upper,
        )

    def _smooth_block(
        delta: jax.Array,
        block: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> jax.Array:
        idx, t_a, t_b, t_c = block
        t0 = _SE2.compose(t_a, _SE2.exp_map(delta[idx]))
        t1 = _SE2.compose(t_b, _SE2.exp_map(delta[idx + 1]))
        t2 = _SE2.compose(t_c, _SE2.exp_map(delta[idx + 2]))
        d01 = _SE2.log_map(_SE2.compose(_SE2.inverse(t0), t1))
        d12 = _SE2.log_map(_SE2.compose(_SE2.inverse(t1), t2))
        return smooth_w * (d12 - d01)

    smooth_data = (
        jnp.arange(num_steps - 2, dtype=jnp.int32),
        t_ref[:-2],
        t_ref[1:-1],
        t_ref[2:],
    )
    return NonlinearLeastSquaresProblem(
        residual_fn=(_unary_block, _kinematic_block, _smooth_block),
        initial_params=zero_delta,
        data=(unary_data, kin_data, smooth_data),
        blockwise=True,
        lower_bounds=lower,
        upper_bounds=upper,
    )


def _build_dense_problem(
    t_ref: jax.Array,
    unary_w: jax.Array,
    zero_delta: jax.Array,
    cfg: SE2SmootherConfig,
    lower: jax.Array | None,
    upper: jax.Array | None,
) -> NonlinearLeastSquaresProblem:
    """Build dense NLLS problem for ``opifex`` Levenberg-Marquardt."""
    num_steps = t_ref.shape[0]
    lat_w = cfg.lateral_slip_weight
    curv_w = cfg.curvature_weight
    smooth_w = cfg.velocity_smoothness_weight

    def _residual(delta: jax.Array, t_r: jax.Array) -> jax.Array:
        transforms = _SE2.compose(t_r, _SE2.exp_map(delta))
        rel = _SE2.log_map(_SE2.compose(_SE2.inverse(transforms[:-1]), transforms[1:]))
        r_unary = (unary_w * delta).reshape(-1)
        r_kin = jnp.stack([lat_w * rel[:, 1], curv_w * rel[:, 2]], axis=-1).reshape(-1)
        if num_steps == 2:
            return jnp.concatenate([r_unary, r_kin])
        r_smooth = (smooth_w * (rel[1:] - rel[:-1])).reshape(-1)
        return jnp.concatenate([r_unary, r_kin, r_smooth])

    return NonlinearLeastSquaresProblem(
        residual_fn=_residual,
        initial_params=zero_delta,
        data=t_ref,
        blockwise=False,
        lower_bounds=lower,
        upper_bounds=upper,
    )


def smooth_se2_trajectory(
    reference_poses: jax.Array,
    config: SE2SmootherConfig | None = None,
    *,
    blockwise: bool = True,
    linear_solver: LinearSolverKind = "qr",
) -> SE2SmootherResult:
    """Smooth a planar pose sequence directly on the ``SE(2)^H`` Lie group manifold.

    Perturbs each reference pose ``T_k^ref`` by ``T_k = T_k^ref @ exp(delta_k)`` and
    minimizes unary prior, body-frame lateral-slip/curvature, and second-difference
    constant-twist residuals via ``opifex`` Levenberg-Marquardt with implicit
    differentiation. Operates intrinsically on ``SE(2)`` so trajectories crossing
    ``+-pi`` experience zero angle-wrapping discontinuities.

    Args:
        reference_poses: Reference poses ``(H, 3)`` as ``[x, y, heading]`` with ``H >= 1``.
        config: Optional static smoothing configuration. Uses defaults when ``None``.
        blockwise: Use ``opifex`` blockwise cost-group Jacobian assembly (faster for
            longer horizons; default ``True``).
        linear_solver: Damped step linear solver (``"qr"``, ``"cholesky"``, or ``"lsmr"``).

    Returns:
        :class:`SE2SmootherResult` PyTree containing smoothed poses, optimal ``se(2)``
        tangent deltas, convergence flag, final cost, and solver status code.

    Raises:
        ValueError: If ``reference_poses`` does not have shape ``(H, 3)`` with ``H >= 1``.
    """
    poses = jnp.asarray(reference_poses)
    if poses.ndim != 2 or poses.shape[1] != _POSE_DIM or poses.shape[0] < 1:
        msg = f"reference_poses must have shape (H, 3) with H >= 1, got {poses.shape}"
        raise ValueError(msg)

    cfg = config or SE2SmootherConfig()
    dtype = poses.dtype
    num_steps = poses.shape[0]
    zero_delta = jnp.zeros((num_steps, _POSE_DIM), dtype=dtype)

    if num_steps == 1:
        return SE2SmootherResult(
            poses=poses,
            tangent_deltas=zero_delta,
            converged=jnp.asarray(True),
            cost=jnp.asarray(0.0, dtype=dtype),
            status=jnp.asarray(int(Status.SUCCESS), dtype=jnp.int32),
        )

    # Center planar coordinates at the initial pose (exact SE(2) translation gauge)
    # to prevent global-coordinate cancellation in float32. Because f(p - c) + c = f(p)
    # identically, stop_gradient(origin_xy) preserves exact derivatives w.r.t. poses.
    origin_xy = jax.lax.stop_gradient(poses[0:1, :2])
    t_ref = _SE2.from_angle_translation(poses[:, 2], poses[:, :2] - origin_xy)
    unary_w = _build_unary_weights(num_steps, dtype, cfg)
    lower, upper = _build_box_bounds(num_steps, dtype, cfg)

    if blockwise:
        problem = _build_blockwise_problem(t_ref, unary_w, zero_delta, cfg, lower, upper)
    else:
        problem = _build_dense_problem(t_ref, unary_w, zero_delta, cfg, lower, upper)

    eps = float(jnp.finfo(dtype).eps)
    tol = max(100.0 * eps, 1e-12)
    method = LevenbergMarquardt(
        max_iterations=cfg.max_iterations,
        gtol=tol,
        xtol=tol,
        ftol=tol,
        linear_solver=linear_solver,
    )
    sol = solve(problem, method)
    delta_opt = cast(jax.Array, sol.fields["params"])
    t_opt = _SE2.compose(t_ref, _SE2.exp_map(delta_opt))
    theta_opt, xy_local_opt = _SE2.to_angle_translation(t_opt)
    smoothed_poses = jnp.concatenate([xy_local_opt + origin_xy, theta_opt[:, None]], axis=-1)

    return SE2SmootherResult(
        poses=smoothed_poses,
        tangent_deltas=delta_opt,
        converged=is_successful(sol.status),
        cost=cast(jax.Array, sol.metrics["cost"]),
        status=sol.status,
    )
