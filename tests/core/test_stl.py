"""Tests for pure-JAX parallel masked Signal Temporal Logic (STL) quantitative robustness."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.testing.accuracy import assert_forward_error

from diffav.core.stl import (
    Always,
    And,
    ApproxMethod,
    Eventually,
    Implies,
    maxish,
    minish,
    Negation,
    Or,
    Predicate,
    Until,
)


class TestSTLQuantitativeSemantics:
    """Exact and smooth quantitative robustness across temporal and boolean operators."""

    def test_predicate_and_negation(self) -> None:
        signal = jnp.array([1.0, 2.0, -0.5, 3.0])
        pred = Predicate(fn=lambda s: s - 0.5)
        rob = pred.robustness(signal)
        np.testing.assert_array_equal(
            np.asarray(rob), np.array([0.5, 1.5, -1.0, 2.5], dtype=np.float32)
        )
        neg_rob = Negation(subformula=pred).robustness(signal)
        np.testing.assert_array_equal(np.asarray(neg_rob), np.asarray(-rob))

    def test_always_and_eventually_unbounded_and_interval(self) -> None:
        signal = jnp.array([2.0, 1.0, 4.0, -1.0, 3.0])
        atom = Predicate(fn=lambda s: s)

        always_trace = Always(subformula=atom).robustness(signal)
        np.testing.assert_array_equal(
            np.asarray(always_trace),
            np.array([-1.0, -1.0, -1.0, -1.0, 3.0], dtype=np.float32),
        )

        bounded_always = Always(subformula=atom, interval=(0, 2)).robustness(signal)
        np.testing.assert_array_equal(
            np.asarray(bounded_always[:3]),
            np.array([1.0, -1.0, -1.0], dtype=np.float32),
        )

        bounded_ev = Eventually(subformula=atom, interval=(1, 2)).robustness(signal)
        np.testing.assert_array_equal(
            np.asarray(bounded_ev[:3]),
            np.array([4.0, 4.0, 3.0], dtype=np.float32),
        )

    def test_conjunction_disjunction_implication_and_until(self) -> None:
        signal = jnp.array(
            [
                [1.0, -2.0],
                [0.8, -0.5],
                [0.6, 1.5],
                [-1.0, 2.0],
            ]
        )
        p_safe = Predicate(fn=lambda s: s[..., 0])
        p_goal = Predicate(fn=lambda s: s[..., 1])

        both = And(left=p_safe, right=p_goal).robustness(signal)
        either = Or(left=p_safe, right=p_goal).robustness(signal)
        implies = Implies(antecedent=p_safe, consequent=p_goal).robustness(signal)
        np.testing.assert_array_equal(
            np.asarray(both), np.asarray(jnp.minimum(signal[:, 0], signal[:, 1]))
        )
        np.testing.assert_array_equal(
            np.asarray(either), np.asarray(jnp.maximum(signal[:, 0], signal[:, 1]))
        )
        np.testing.assert_array_equal(
            np.asarray(implies), np.asarray(jnp.maximum(-signal[:, 0], signal[:, 1]))
        )

        until_trace = Until(left=p_safe, right=p_goal).robustness(signal)
        np.testing.assert_array_equal(np.asarray(until_trace[0]), np.float32(0.6))

    def test_smooth_logsumexp_gradients_are_finite_and_masked_safe(self) -> None:
        signal = jnp.array([0.4, 0.2, 0.7, 0.9, 0.5])
        spec = Always(
            subformula=Eventually(subformula=Predicate(fn=lambda s: s), interval=(0, 2)),
            interval=(0, 2),
        )

        def eval_smooth(s: jax.Array) -> jax.Array:
            return spec.robustness(s, approx_method="logsumexp", temperature=5.0)[0]

        val, grad = jax.jit(jax.value_and_grad(eval_smooth))(signal)
        assert bool(jnp.isfinite(val))
        assert bool(jnp.all(jnp.isfinite(grad)))
        assert float(jnp.linalg.norm(grad)) > 0.0

    def test_softmax_nested_empty_windows_produce_no_nan_values_or_grads(self) -> None:
        """Or(Eventually(5,10,p), q) and Or(..., Always(...)) avoid 0*(-inf)=NaN."""
        signal = jnp.array([[1.0, 2.0], [0.5, 1.5], [0.2, 3.0]], dtype=jnp.float32)
        p = Predicate(fn=lambda s: s[..., 0])
        q = Predicate(fn=lambda s: s[..., 1])

        # Mixed -inf (empty Eventually(5,10)) and finite q under softmax: equals q with finite grad.
        mixed = Or(left=Eventually(subformula=p, interval=(5, 10)), right=q)
        val_m, grad_m = jax.value_and_grad(
            lambda s: jnp.sum(mixed.robustness(s, approx_method="softmax", temperature=5.0))
        )(signal)
        assert bool(jnp.isfinite(val_m))
        assert bool(jnp.all(jnp.isfinite(grad_m)))
        np.testing.assert_array_equal(np.asarray(grad_m[:, 0]), np.zeros((3,), dtype=np.float32))
        np.testing.assert_array_equal(np.asarray(grad_m[:, 1]), np.ones((3,), dtype=np.float32))

        # Or(-inf, +inf) -> +inf (not NaN) with zero gradient everywhere.
        both_empty = Or(
            left=Eventually(subformula=p, interval=(5, 10)),
            right=Always(subformula=q, interval=(5, 10)),
        )
        rob_empty = both_empty.robustness(signal, approx_method="softmax", temperature=5.0)
        assert bool(jnp.all(jnp.isposinf(rob_empty)))
        assert not bool(jnp.any(jnp.isnan(rob_empty)))

        # Direct maxish([-inf, 2.0], approx_method="softmax") == 2.0 with zero grad on -inf slot.
        v_sm = maxish(jnp.array([-jnp.inf, 2.0]), approx_method="softmax", temperature=5.0)
        np.testing.assert_array_equal(np.asarray(v_sm), np.float32(2.0))

    @pytest.mark.parametrize("method", ["true", "logsumexp", "softmax"])
    def test_until_prefix_scan_matches_3d_reference_and_grad(self, method: ApproxMethod) -> None:
        """O(T^2) associative-scan Until matches the O(T^3) reference in value and gradient."""
        rng = jax.random.key(42)
        k1, k2 = jax.random.split(rng)
        sig = jnp.stack(
            [jax.random.normal(k1, (2, 12)), jax.random.normal(k2, (2, 12))], axis=-1
        )  # (2, 12, 2)
        formula = Until(
            left=Predicate(fn=lambda x: x[..., 0]),
            right=Predicate(fn=lambda x: x[..., 1]),
            interval=(0, 5),
        )

        def ref_until(s: jax.Array) -> jax.Array:
            lhs = s[..., 0]
            rhs = s[..., 1]
            t_len = lhs.shape[-1]
            idx = jnp.arange(t_len)
            between = (idx[None, None, :] >= idx[:, None, None]) & (
                idx[None, None, :] <= idx[None, :, None]
            )
            lhs_3d = jnp.broadcast_to(
                lhs[..., None, None, :], (*lhs.shape[:-1], t_len, t_len, t_len)
            )
            prefix = minish(lhs_3d, axis=-1, approx_method=method, temperature=5.0, mask=between)
            rhs_2d = jnp.broadcast_to(rhs[..., None, :], (*rhs.shape[:-1], t_len, t_len))
            witness = minish(
                jnp.stack([prefix, rhs_2d], axis=-1),
                axis=-1,
                approx_method=method,
                temperature=5.0,
            )
            offset = idx[None, :] - idx[:, None]
            tau_mask = (offset >= 0) & (offset <= 5)
            return maxish(witness, axis=-1, approx_method=method, temperature=5.0, mask=tau_mask)

        actual = formula.robustness(sig, approx_method=method, temperature=5.0)
        expected = ref_until(sig)
        assert_forward_error(
            actual,
            expected,
            condition=1.0,
            what="prefix-scan Until vs 3-D reference robustness",
        )

        grad_actual = jax.grad(
            lambda s: jnp.sum(formula.robustness(s, approx_method=method, temperature=5.0))
        )(sig)
        grad_expected = jax.grad(lambda s: jnp.sum(ref_until(s)))(sig)
        assert bool(jnp.all(jnp.isfinite(grad_actual)))
        assert_forward_error(
            grad_actual,
            grad_expected,
            condition=1.0,
            what="prefix-scan Until vs 3-D reference gradient",
        )

    @pytest.mark.parametrize("method", ["logsumexp", "softmax"])
    def test_maxish_masked_negative_values_keep_grad_nan_free(self, method: ApproxMethod) -> None:
        """Masked lanes never evaluate 0 * exp(+inf) = NaN in reverse-mode AD."""
        vals = jnp.array([-20.0, -20.0, 0.0], dtype=jnp.float32)
        mask = jnp.array([True, True, False])
        with jax.debug_nans(True), jax.debug_infs(True):
            out = maxish(vals, axis=-1, approx_method=method, temperature=10.0, mask=mask)
            grad = jax.grad(
                lambda x: maxish(x, axis=-1, approx_method=method, temperature=10.0, mask=mask)
            )(vals)
        assert bool(jnp.isfinite(out))
        assert bool(jnp.all(jnp.isfinite(grad)))
        assert float(grad[2]) == 0.0

    @pytest.mark.parametrize("method", ["true", "logsumexp", "softmax"])
    def test_stl_operators_run_cleanly_under_debug_nans_and_debug_infs(
        self, method: ApproxMethod
    ) -> None:
        """Finite masked maxish, minish, and Until materialize no eager NaN or Inf."""
        sig = jnp.array([[1.0, -0.5, 0.2, 0.8], [0.3, 0.6, -0.2, 0.9]], dtype=jnp.float32)
        mask = jnp.array([[True, True, True, False], [True, False, True, True]])
        formula = Until(
            left=Predicate(fn=lambda s: s[:, 0]),
            right=Predicate(fn=lambda s: s[:, 1]),
            interval=(0, 2),
        )
        with jax.debug_nans(True), jax.debug_infs(True):
            mx = maxish(sig, axis=-1, approx_method=method, temperature=5.0, mask=mask)
            mn = minish(sig, axis=-1, approx_method=method, temperature=5.0, mask=mask)
            rob = formula.robustness(sig.T, approx_method=method, temperature=5.0)
        assert bool(jnp.all(jnp.isfinite(mx)))
        assert bool(jnp.all(jnp.isfinite(mn)))
        assert bool(jnp.all(jnp.isfinite(rob)))

    def test_stl_operators_strict_float32_promotion(self) -> None:
        """STL operators preserve float32 under jax.numpy_dtype_promotion('strict')."""
        sig = jnp.array([[1.0, -0.5, 0.2, 0.8], [0.3, 0.6, -0.2, 0.9]], dtype=jnp.float32)
        mask = jnp.array([[True, True, True, False], [True, False, True, True]])
        formula = Until(
            left=Predicate(fn=lambda s: s[:, 0]),
            right=Predicate(fn=lambda s: s[:, 1]),
            interval=(0, 2),
        )
        with jax.numpy_dtype_promotion("strict"):
            mx = maxish(sig, axis=-1, approx_method="logsumexp", temperature=5.0, mask=mask)
            mn = minish(sig, axis=-1, approx_method="softmax", temperature=5.0, mask=mask)
            rob = formula.robustness(sig.T, approx_method="logsumexp", temperature=5.0)
        assert mx.dtype == jnp.float32 and bool(jnp.all(jnp.isfinite(mx)))
        assert mn.dtype == jnp.float32 and bool(jnp.all(jnp.isfinite(mn)))
        assert rob.dtype == jnp.float32 and bool(jnp.all(jnp.isfinite(rob)))
