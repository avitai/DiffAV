"""Parallel masked Signal Temporal Logic (STL) quantitative robustness in JAX.

Implements vectorized quantitative STL semantics over finite discrete-time traces
using static triangular interval masks and smooth ``logsumexp`` / ``softmax``
approximations (Leung et al., arXiv:2501.04194). Masked entries use exact
``double-where`` substitution so gradients remain finite across all valid steps.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol

import jax
import jax.numpy as jnp
from substrax.solver import nan_when_false


ApproxMethod = Literal["true", "logsumexp", "softmax"]


def _signed_inf_when(
    condition: jax.Array,
    fallback: jax.Array,
    *,
    sign: float,
) -> jax.Array:
    """Emit ``sign * inf`` where ``condition`` holds without materializing eager ``inf``."""
    dtype = fallback.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    denom = jnp.where(condition, zero, one)
    return jnp.where(condition, jnp.asarray(sign, dtype=dtype) / denom, fallback)


def _strict_lower_floor(values: jax.Array, *, axis: int) -> jax.Array:
    """Return a stop-gradient finite floor strictly below every entry along ``axis``."""
    dtype = values.dtype
    one = jnp.ones((), dtype=dtype)
    min_val = jnp.min(values, axis=axis, keepdims=True)
    margin = jnp.maximum(jnp.abs(min_val) * jnp.asarray(1e-6, dtype=dtype), one)
    return jax.lax.stop_gradient(min_val - margin)


def _validate_interval(interval: tuple[int, int] | None) -> None:
    """Validate discrete-time STL interval bounds ``(a, b)`` with ``0 <= a <= b``."""
    if interval is None:
        return
    start, end = interval
    if start < 0 or end < start:
        msg = f"STL interval must satisfy 0 <= start <= end, got {interval}"
        raise ValueError(msg)


def _interval_mask(num_steps: int, interval: tuple[int, int] | None) -> jax.Array:
    """Boolean ``(num_steps, num_steps)`` mask where entry ``(t, tau)`` is in ``[t+a, t+b]``."""
    idx = jnp.arange(num_steps)
    offset = idx[None, :] - idx[:, None]
    if interval is None:
        return offset >= 0
    start, end = interval
    return (offset >= start) & (offset <= end)


def maxish(
    values: jax.Array,
    *,
    axis: int = -1,
    approx_method: ApproxMethod = "true",
    temperature: float = 10.0,
    mask: jax.Array | None = None,
) -> jax.Array:
    """Exact or smooth masked maximum with ``double-where`` gradient safety.

    Args:
        values: Input array to reduce.
        axis: Axis along which to compute the maximum.
        approx_method: ``"true"`` (exact ``jnp.max``), ``"logsumexp"``, or ``"softmax"``.
        temperature: Positive inverse-smoothing scale for smooth approximations.
        mask: Optional boolean mask broadcastable to ``values``; at least one
            entry along ``axis`` should be ``True`` for valid horizon steps, and
            all-``False`` slices return ``-inf`` cleanly without ``NaN`` gradients.

    Returns:
        Reduced array with ``axis`` removed.
    """
    if temperature <= 0.0:
        msg = f"temperature must be positive, got {temperature}"
        raise ValueError(msg)
    if approx_method not in ("true", "logsumexp", "softmax"):
        msg = f"Unsupported approx_method: {approx_method!r}"
        raise ValueError(msg)

    vals = jnp.asarray(values)
    work_dtype = vals.dtype if jnp.issubdtype(vals.dtype, jnp.floating) else jnp.float32
    vals = vals.astype(work_dtype)

    active = (
        jnp.ones(vals.shape, dtype=bool)
        if mask is None
        else jnp.broadcast_to(mask.astype(bool), vals.shape)
    )
    is_nan = active & jnp.isnan(vals)
    is_finite = active & jnp.isfinite(vals)
    is_pos_inf = active & (~is_finite) & (~is_nan) & (vals > 0.0)
    has_nan = jnp.any(is_nan, axis=axis)
    has_pos_inf = jnp.any(is_pos_inf, axis=axis)
    has_finite = jnp.any(is_finite, axis=axis)
    has_finite_kd = jnp.any(is_finite, axis=axis, keepdims=True)

    # Double-where over finite active entries: masked and non-finite slots are
    # substituted with 0.0 before arithmetic so 0 * (-inf) never produces NaN
    # values or NaN gradients in nested formulas (e.g. Or(Eventually, Always)).
    zero = jnp.zeros((), dtype=work_dtype)
    one = jnp.ones((), dtype=work_dtype)
    safe_vals = jnp.where(is_finite, vals, zero)

    if approx_method == "true":
        floor = _strict_lower_floor(safe_vals, axis=axis)
        safe_for_max = jnp.where(has_finite_kd, jnp.where(is_finite, safe_vals, floor), zero)
        raw = jnp.max(safe_for_max, axis=axis)
        out = _signed_inf_when(
            has_pos_inf,
            _signed_inf_when(~has_finite, raw, sign=-1.0),
            sign=1.0,
        )
        return nan_when_false(~has_nan, out)

    scaled = temperature * safe_vals
    scaled_floor = _strict_lower_floor(scaled, axis=axis)
    shifted_max = jax.lax.stop_gradient(
        jnp.where(
            has_finite_kd,
            jnp.max(jnp.where(is_finite, scaled, scaled_floor), axis=axis, keepdims=True),
            zero,
        )
    )
    exp_terms = jnp.where(
        is_finite,
        jnp.exp(jnp.where(is_finite, scaled - shifted_max, zero)),
        zero,
    )
    denom = jnp.sum(exp_terms, axis=axis)
    safe_denom = jnp.where(has_finite, denom, one)

    if approx_method == "logsumexp":
        reduced = (jnp.squeeze(shifted_max, axis=axis) + jnp.log(safe_denom)) / temperature
    else:
        reduced = jnp.sum(exp_terms * safe_vals, axis=axis) / safe_denom
    out = _signed_inf_when(
        has_pos_inf,
        _signed_inf_when(~has_finite, reduced, sign=-1.0),
        sign=1.0,
    )
    return nan_when_false(~has_nan, out)


def minish(
    values: jax.Array,
    *,
    axis: int = -1,
    approx_method: ApproxMethod = "true",
    temperature: float = 10.0,
    mask: jax.Array | None = None,
) -> jax.Array:
    """Exact or smooth masked minimum via duality ``min(x) = -max(-x)``."""
    return -maxish(
        -values,
        axis=axis,
        approx_method=approx_method,
        temperature=temperature,
        mask=mask,
    )


class STLFormula(Protocol):
    """Protocol for Signal Temporal Logic quantitative robustness formulas."""

    def robustness(
        self,
        signal: jax.Array,
        *,
        approx_method: ApproxMethod = "true",
        temperature: float = 10.0,
    ) -> jax.Array:
        """Evaluate quantitative robustness trace ``(..., num_steps)`` over ``signal``."""
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class Predicate:
    """Atomic STL predicate mapping a signal ``(..., T, D)`` or ``(..., T)`` to ``(..., T)``."""

    fn: Callable[[jax.Array], jax.Array]

    def robustness(
        self,
        signal: jax.Array,
        *,
        approx_method: ApproxMethod = "true",
        temperature: float = 10.0,
    ) -> jax.Array:
        """Evaluate atomic predicate margin at every timestep."""
        del approx_method, temperature
        return self.fn(signal)


@dataclass(frozen=True, slots=True, kw_only=True)
class Negation:
    """Logical negation ``not subformula``."""

    subformula: STLFormula

    def robustness(
        self,
        signal: jax.Array,
        *,
        approx_method: ApproxMethod = "true",
        temperature: float = 10.0,
    ) -> jax.Array:
        """Negate the subformula robustness trace."""
        return -self.subformula.robustness(
            signal, approx_method=approx_method, temperature=temperature
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class And:
    """Logical conjunction ``left and right``."""

    left: STLFormula
    right: STLFormula

    def robustness(
        self,
        signal: jax.Array,
        *,
        approx_method: ApproxMethod = "true",
        temperature: float = 10.0,
    ) -> jax.Array:
        """Pointwise minimum of the two subformula robustness traces."""
        lhs = self.left.robustness(signal, approx_method=approx_method, temperature=temperature)
        rhs = self.right.robustness(signal, approx_method=approx_method, temperature=temperature)
        return minish(
            jnp.stack([lhs, rhs], axis=-1),
            axis=-1,
            approx_method=approx_method,
            temperature=temperature,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class Or:
    """Logical disjunction ``left or right``."""

    left: STLFormula
    right: STLFormula

    def robustness(
        self,
        signal: jax.Array,
        *,
        approx_method: ApproxMethod = "true",
        temperature: float = 10.0,
    ) -> jax.Array:
        """Pointwise maximum of the two subformula robustness traces."""
        lhs = self.left.robustness(signal, approx_method=approx_method, temperature=temperature)
        rhs = self.right.robustness(signal, approx_method=approx_method, temperature=temperature)
        return maxish(
            jnp.stack([lhs, rhs], axis=-1),
            axis=-1,
            approx_method=approx_method,
            temperature=temperature,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class Implies:
    """Logical implication ``antecedent -> consequent`` (``not antecedent or consequent``)."""

    antecedent: STLFormula
    consequent: STLFormula

    def robustness(
        self,
        signal: jax.Array,
        *,
        approx_method: ApproxMethod = "true",
        temperature: float = 10.0,
    ) -> jax.Array:
        """Evaluate ``max(-antecedent, consequent)`` across the trace."""
        return Or(
            left=Negation(subformula=self.antecedent),
            right=self.consequent,
        ).robustness(signal, approx_method=approx_method, temperature=temperature)


@dataclass(frozen=True, slots=True, kw_only=True)
class Always:
    """Temporal ``G_[a, b] subformula`` using a static banded triangular mask."""

    subformula: STLFormula
    interval: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        """Validate interval bounds."""
        _validate_interval(self.interval)

    def robustness(
        self,
        signal: jax.Array,
        *,
        approx_method: ApproxMethod = "true",
        temperature: float = 10.0,
    ) -> jax.Array:
        """Evaluate temporal ``Always`` across all timesteps in parallel."""
        sub = self.subformula.robustness(
            signal, approx_method=approx_method, temperature=temperature
        )
        num_steps = sub.shape[-1]
        mask = _interval_mask(num_steps, self.interval)
        windowed = jnp.broadcast_to(sub[..., None, :], (*sub.shape[:-1], num_steps, num_steps))
        return minish(
            windowed,
            axis=-1,
            approx_method=approx_method,
            temperature=temperature,
            mask=mask,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class Eventually:
    """Temporal ``F_[a, b] subformula`` using a static banded triangular mask."""

    subformula: STLFormula
    interval: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        """Validate interval bounds."""
        _validate_interval(self.interval)

    def robustness(
        self,
        signal: jax.Array,
        *,
        approx_method: ApproxMethod = "true",
        temperature: float = 10.0,
    ) -> jax.Array:
        """Evaluate temporal ``Eventually`` across all timesteps in parallel."""
        sub = self.subformula.robustness(
            signal, approx_method=approx_method, temperature=temperature
        )
        num_steps = sub.shape[-1]
        mask = _interval_mask(num_steps, self.interval)
        windowed = jnp.broadcast_to(sub[..., None, :], (*sub.shape[:-1], num_steps, num_steps))
        return maxish(
            windowed,
            axis=-1,
            approx_method=approx_method,
            temperature=temperature,
            mask=mask,
        )


def _prefix_minish_matrix(
    lhs: jax.Array,
    *,
    approx_method: ApproxMethod,
    temperature: float,
) -> jax.Array:
    """Compute ``prefix[t, tau] = minish(lhs[t : tau+1])`` in ``O(T^2)`` memory.

    Uses ``jax.lax.associative_scan`` over ``tau`` (Blelloch parallel prefix scan
    with the online-softmax monoid for smooth approximations) so ``Until`` avoids
    allocating an ``O(T^3)`` broadcast tensor.
    """
    if temperature <= 0.0:
        msg = f"temperature must be positive, got {temperature}"
        raise ValueError(msg)
    if approx_method not in ("true", "logsumexp", "softmax"):
        msg = f"Unsupported approx_method: {approx_method!r}"
        raise ValueError(msg)

    vals = jnp.asarray(lhs)
    work_dtype = vals.dtype if jnp.issubdtype(vals.dtype, jnp.floating) else jnp.float32
    u = -vals.astype(work_dtype)
    num_steps = u.shape[-1]
    idx = jnp.arange(num_steps)
    tri = idx[None, :] >= idx[:, None]
    u_grid = jnp.broadcast_to(u[..., None, :], (*u.shape[:-1], num_steps, num_steps))
    active = jnp.broadcast_to(tri, u_grid.shape)

    is_nan = active & jnp.isnan(u_grid)
    is_finite = active & jnp.isfinite(u_grid)
    is_pos_inf = active & (~is_finite) & (~is_nan) & (u_grid > 0.0)

    has_nan = jax.lax.associative_scan(jnp.logical_or, is_nan, axis=-1)
    has_pos_inf = jax.lax.associative_scan(jnp.logical_or, is_pos_inf, axis=-1)
    has_finite = jax.lax.associative_scan(jnp.logical_or, is_finite, axis=-1)

    zero = jnp.zeros((), dtype=work_dtype)
    one = jnp.ones((), dtype=work_dtype)
    safe_u = jnp.where(is_finite, u_grid, zero)

    if approx_method == "true":
        floor_u = _strict_lower_floor(safe_u, axis=-1)
        raw = jax.lax.associative_scan(jnp.maximum, jnp.where(is_finite, safe_u, floor_u), axis=-1)
        out = _signed_inf_when(
            has_pos_inf,
            _signed_inf_when(active & (~has_finite), raw, sign=-1.0),
            sign=1.0,
        )
        return -nan_when_false(~has_nan, out)

    scaled = temperature * safe_u
    m0 = jax.lax.stop_gradient(jnp.where(is_finite, scaled, zero))
    w0 = jnp.where(is_finite, jnp.exp(jnp.where(is_finite, scaled - m0, zero)), zero)
    wu0 = w0 * safe_u

    def _combine(
        left: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
        right: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Associative online-softmax monoid over ``(valid, max, sum_w, sum_wu)``."""
        v1, m1, w1, wu1 = left
        v2, m2, w2, wu2 = right
        v = v1 | v2
        m = jnp.where(v1 & v2, jnp.maximum(m1, m2), jnp.where(v1, m1, m2))
        e1 = jnp.where(v1, jnp.exp(jnp.where(v1, m1 - m, zero)), zero)
        e2 = jnp.where(v2, jnp.exp(jnp.where(v2, m2 - m, zero)), zero)
        return v, m, w1 * e1 + w2 * e2, wu1 * e1 + wu2 * e2

    _, m_scan, w_scan, wu_scan = jax.lax.associative_scan(
        _combine, (is_finite, m0, w0, wu0), axis=-1
    )
    safe_w = jnp.where(has_finite, w_scan, one)
    if approx_method == "logsumexp":
        reduced = (jnp.where(has_finite, m_scan, zero) + jnp.log(safe_w)) / temperature
    else:
        reduced = wu_scan / safe_w
    out = _signed_inf_when(
        has_pos_inf,
        _signed_inf_when(active & (~has_finite), reduced, sign=-1.0),
        sign=1.0,
    )
    return -nan_when_false(~has_nan, out)


@dataclass(frozen=True, slots=True, kw_only=True)
class Until:
    """Temporal ``left U_[a, b] right`` evaluated via ``O(T^2)`` associative prefix scan."""

    left: STLFormula
    right: STLFormula
    interval: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        """Validate interval bounds."""
        _validate_interval(self.interval)

    def robustness(
        self,
        signal: jax.Array,
        *,
        approx_method: ApproxMethod = "true",
        temperature: float = 10.0,
    ) -> jax.Array:
        """Evaluate ``max_{tau in [t+a, t+b]} min(right[tau], min_{k in [t, tau]} left[k])``."""
        lhs = self.left.robustness(signal, approx_method=approx_method, temperature=temperature)
        rhs = self.right.robustness(signal, approx_method=approx_method, temperature=temperature)
        num_steps = lhs.shape[-1]
        prefix_lhs = _prefix_minish_matrix(
            lhs, approx_method=approx_method, temperature=temperature
        )
        rhs_grid = jnp.broadcast_to(rhs[..., None, :], (*rhs.shape[:-1], num_steps, num_steps))
        witness = minish(
            jnp.stack([prefix_lhs, rhs_grid], axis=-1),
            axis=-1,
            approx_method=approx_method,
            temperature=temperature,
        )
        tau_mask = _interval_mask(num_steps, self.interval)
        return maxish(
            witness,
            axis=-1,
            approx_method=approx_method,
            temperature=temperature,
            mask=tau_mask,
        )
