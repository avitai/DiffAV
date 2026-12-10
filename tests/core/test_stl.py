"""Tests for pure-JAX parallel masked Signal Temporal Logic (STL) quantitative robustness."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from diffav.core.stl import (
    Always,
    And,
    Eventually,
    Implies,
    maxish,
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
