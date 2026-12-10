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


ApproxMethod = Literal["true", "logsumexp", "softmax"]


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
    is_pos_inf = active & jnp.isposinf(vals)
    is_finite = active & jnp.isfinite(vals)
    has_nan = jnp.any(is_nan, axis=axis)
    has_pos_inf = jnp.any(is_pos_inf, axis=axis)
    has_finite = jnp.any(is_finite, axis=axis)
    has_finite_kd = jnp.any(is_finite, axis=axis, keepdims=True)

    # Double-where over finite active entries: masked and non-finite slots are
    # substituted with 0.0 before arithmetic so 0 * (-inf) never produces NaN
    # values or NaN gradients in nested formulas (e.g. Or(Eventually, Always)).
    zero = jnp.zeros((), dtype=work_dtype)
    pos_inf = jnp.asarray(jnp.inf, dtype=work_dtype)
    neg_inf = jnp.asarray(-jnp.inf, dtype=work_dtype)
    safe_vals = jnp.where(is_finite, vals, zero)

    if approx_method == "true":
        safe_for_max = jnp.where(has_finite_kd, jnp.where(is_finite, safe_vals, neg_inf), zero)
        raw = jnp.max(safe_for_max, axis=axis)
        out = jnp.where(has_pos_inf, pos_inf, jnp.where(has_finite, raw, neg_inf))
        return jnp.where(has_nan, jnp.asarray(jnp.nan, dtype=work_dtype), out)

    scaled = temperature * safe_vals
    shifted_max = jax.lax.stop_gradient(
        jnp.where(
            has_finite_kd,
            jnp.max(jnp.where(is_finite, scaled, neg_inf), axis=axis, keepdims=True),
            zero,
        )
    )
    exp_terms = jnp.where(is_finite, jnp.exp(scaled - shifted_max), zero)
    denom = jnp.sum(exp_terms, axis=axis)
    safe_denom = jnp.where(has_finite, denom, jnp.ones((), dtype=work_dtype))

    if approx_method == "logsumexp":
        reduced = (jnp.squeeze(shifted_max, axis=axis) + jnp.log(safe_denom)) / temperature
    else:
        reduced = jnp.sum(exp_terms * safe_vals, axis=axis) / safe_denom
    out = jnp.where(has_pos_inf, pos_inf, jnp.where(has_finite, reduced, neg_inf))
    return jnp.where(has_nan, jnp.asarray(jnp.nan, dtype=work_dtype), out)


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


@dataclass(frozen=True, slots=True, kw_only=True)
class Until:
    """Temporal ``left U_[a, b] right`` evaluated via masked 3D triangular tensor reduction."""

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
        idx = jnp.arange(num_steps)
        # (t, tau, k): k in [t, tau]
        between_mask = (idx[None, None, :] >= idx[:, None, None]) & (
            idx[None, None, :] <= idx[None, :, None]
        )
        lhs_grid = jnp.broadcast_to(
            lhs[..., None, None, :], (*lhs.shape[:-1], num_steps, num_steps, num_steps)
        )
        prefix_lhs = minish(
            lhs_grid,
            axis=-1,
            approx_method=approx_method,
            temperature=temperature,
            mask=between_mask,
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
