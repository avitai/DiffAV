"""Tests for calibrax-backed candidate promotion gates and N-objective Pareto selection."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from calibrax.analysis import pareto_nondominated_indices
from calibrax.statistics.bootstrap import bootstrap_p_value
from calibrax.statistics.noninferiority import PromotionDecision
from substrax.testing.accuracy import assert_forward_error

from diffav.evaluation.promotion import (
    BinaryGuardrailSpec,
    ContinuousMetricSpec,
    evaluate_candidate_promotion,
)


class TestEvaluateCandidatePromotion:
    """Berger IUT promotion + Holm FWER rollback over binary and continuous metrics."""

    def test_promotes_when_binary_and_continuous_pass_noninferiority(self) -> None:
        """Candidate tying/improving on safety and realism returns PROMOTE."""
        n = 120
        base_safe = np.ones(n, dtype=bool)
        cand_safe = np.ones(n, dtype=bool)
        base_realism = np.linspace(0.70, 0.80, n, dtype=np.float32)
        cand_realism = base_realism + 0.02

        report = evaluate_candidate_promotion(
            binary_metrics={
                "collision_free": (
                    BinaryGuardrailSpec(name="collision_free", margin=0.05),
                    cand_safe,
                    base_safe,
                ),
            },
            continuous_metrics={
                "wosac_metametric": (
                    ContinuousMetricSpec(
                        name="wosac_metametric",
                        margin=0.01,
                        higher_is_better=True,
                        num_resamples=500,
                    ),
                    cand_realism,
                    base_realism,
                ),
            },
            key=jax.random.key(0),
        )
        assert report.policy.decision == PromotionDecision.PROMOTE
        assert report.policy.failed_populations == ()
        assert report.policy.rollback_populations == ()
        assert report.binary_results["collision_free"].tango.is_noninferior is True
        assert report.continuous_results["wosac_metametric"].passed_noninferiority is True

    def test_triggers_rollback_on_significant_binary_safety_regression(self) -> None:
        """Significant regression on a binary safety guardrail triggers Holm ROLLBACK."""
        n = 100
        base_safe = np.ones(n, dtype=bool)
        cand_safe = np.ones(n, dtype=bool)
        cand_safe[:15] = False  # 15% safety regression

        report = evaluate_candidate_promotion(
            binary_metrics={
                "collision_free": (
                    BinaryGuardrailSpec(name="collision_free", margin=0.02),
                    cand_safe,
                    base_safe,
                ),
            },
            continuous_metrics={},
            key=jax.random.key(1),
        )
        assert report.policy.decision == PromotionDecision.ROLLBACK
        assert "collision_free" in report.policy.rollback_populations

    def test_triggers_rollback_on_lower_is_better_continuous_regression(self) -> None:
        """Higher ADE (lower_is_better) triggers ROLLBACK via block bootstrap."""
        n = 80
        base_ade = np.linspace(0.5, 1.0, n, dtype=np.float32)
        cand_ade = base_ade + 0.25  # worse ADE across all scenarios

        report = evaluate_candidate_promotion(
            binary_metrics={},
            continuous_metrics={
                "min_ade": (
                    ContinuousMetricSpec(
                        name="min_ade",
                        margin=0.05,
                        higher_is_better=False,
                        num_resamples=500,
                        block_length=4,
                    ),
                    cand_ade,
                    base_ade,
                ),
            },
            key=jax.random.key(2),
        )
        assert report.policy.decision == PromotionDecision.ROLLBACK
        assert "min_ade" in report.policy.rollback_populations
        assert report.continuous_results["min_ade"].mean_improvement < 0.0

    def test_holds_when_inconclusive_without_significant_regression(self) -> None:
        """Small noisy sample neither proves non-inferiority nor triggers rollback -> HOLD."""
        base_score = np.array([0.80, 0.70, 0.85, 0.65, 0.75, 0.78], dtype=np.float32)
        cand_score = np.array([0.79, 0.71, 0.82, 0.66, 0.74, 0.77], dtype=np.float32)

        report = evaluate_candidate_promotion(
            binary_metrics={},
            continuous_metrics={
                "metametric": (
                    ContinuousMetricSpec(
                        name="metametric",
                        margin=0.001,
                        higher_is_better=True,
                        num_resamples=500,
                    ),
                    cand_score,
                    base_score,
                ),
            },
            key=jax.random.key(3),
        )
        assert report.policy.decision == PromotionDecision.HOLD
        assert "metametric" in report.policy.failed_populations
        assert report.policy.rollback_populations == ()

    def test_validation_errors(self) -> None:
        """Empty metric sets, invalid spec bounds, and mismatched arrays raise ValueError."""
        with pytest.raises(ValueError, match="margin"):
            BinaryGuardrailSpec(name="bad", margin=-0.1)
        with pytest.raises(ValueError, match="alpha"):
            BinaryGuardrailSpec(name="bad", margin=0.05, alpha=1.0)
        with pytest.raises(ValueError, match="margin"):
            ContinuousMetricSpec(name="bad", margin=-0.1)
        with pytest.raises(ValueError, match="alpha"):
            ContinuousMetricSpec(name="bad", margin=0.05, alpha=0.5)
        with pytest.raises(ValueError, match="num_resamples"):
            ContinuousMetricSpec(name="bad", margin=0.05, num_resamples=0)
        with pytest.raises(ValueError, match="block_length"):
            ContinuousMetricSpec(name="bad", margin=0.05, block_length=0)
        with pytest.raises(ValueError, match="at least one"):
            evaluate_candidate_promotion(
                binary_metrics={},
                continuous_metrics={},
                key=jax.random.key(0),
            )
        with pytest.raises(ValueError, match="1-D"):
            evaluate_candidate_promotion(
                binary_metrics={
                    "safe": (
                        BinaryGuardrailSpec(name="safe", margin=0.05),
                        np.ones((2, 2), dtype=bool),
                        np.ones((2, 2), dtype=bool),
                    )
                },
                continuous_metrics={},
                key=jax.random.key(0),
            )
        with pytest.raises(ValueError, match="equal length"):
            evaluate_candidate_promotion(
                binary_metrics={
                    "safe": (
                        BinaryGuardrailSpec(name="safe", margin=0.05),
                        np.ones(4, dtype=bool),
                        np.ones(5, dtype=bool),
                    )
                },
                continuous_metrics={},
                key=jax.random.key(0),
            )
        with pytest.raises(ValueError, match="finite"):
            evaluate_candidate_promotion(
                binary_metrics={},
                continuous_metrics={
                    "m": (
                        ContinuousMetricSpec(name="m", margin=0.05, num_resamples=100),
                        np.array([np.nan, 1.0, 2.0], dtype=np.float32),
                        np.zeros(3, dtype=np.float32),
                    )
                },
                key=jax.random.key(0),
            )
        with pytest.raises(ValueError, match="match spec.name"):
            evaluate_candidate_promotion(
                binary_metrics={
                    "wrong_key": (
                        BinaryGuardrailSpec(name="safe", margin=0.05),
                        np.ones(4, dtype=bool),
                        np.ones(4, dtype=bool),
                    )
                },
                continuous_metrics={},
                key=jax.random.key(0),
            )
        with pytest.raises(ValueError, match="block_length"):
            evaluate_candidate_promotion(
                binary_metrics={},
                continuous_metrics={
                    "m": (
                        ContinuousMetricSpec(
                            name="m", margin=0.05, num_resamples=100, block_length=5
                        ),
                        np.ones(4, dtype=np.float32),
                        np.zeros(4, dtype=np.float32),
                    )
                },
                key=jax.random.key(0),
            )

    def test_bca_bootstrap_mode_supported_for_iid_continuous_metrics(self) -> None:
        """BCa bootstrap runs cleanly for i.i.d. continuous metrics (block_length == 1)."""
        n = 60
        base = np.linspace(0.5, 0.7, n, dtype=np.float32)
        cand = base + np.linspace(0.01, 0.04, n, dtype=np.float32)
        report = evaluate_candidate_promotion(
            binary_metrics={},
            continuous_metrics={
                "realism": (
                    ContinuousMetricSpec(
                        name="realism",
                        margin=0.01,
                        higher_is_better=True,
                        num_resamples=300,
                        bootstrap_method="bca",
                    ),
                    cand,
                    base,
                )
            },
            key=jax.random.key(4),
        )
        assert report.policy.decision == PromotionDecision.PROMOTE

    def test_preserves_small_float64_differences_on_large_baseline_values(self) -> None:
        """Paired subtraction happens in float64 before device float32 conversion."""
        n = 40
        base = np.full(n, 1e7, dtype=np.float64)
        # 1e-3 is far below float32 ulp(1e7) == 1.0, so casting before subtracting yields 0.0.
        cand = base + 1e-3
        report = evaluate_candidate_promotion(
            binary_metrics={},
            continuous_metrics={
                "large_scale_score": (
                    ContinuousMetricSpec(
                        name="large_scale_score",
                        margin=1e-4,
                        higher_is_better=True,
                        num_resamples=200,
                    ),
                    cand,
                    base,
                )
            },
            key=jax.random.key(5),
        )
        assert report.continuous_results["large_scale_score"].mean_improvement == pytest.approx(
            1e-3, rel=1e-5
        )
        assert report.policy.decision == PromotionDecision.PROMOTE

    def test_bca_p_values_delegate_to_calibrax_bca_inversion(self) -> None:
        """BCa promotion p-values invert the BCa CI directly via calibrax.bootstrap_p_value."""
        rng = np.random.default_rng(7)
        base = np.zeros(80, dtype=np.float64)
        # Right-skewed positive differences so BCa bias/acceleration differs from raw percentile.
        diffs_64 = rng.exponential(scale=0.1, size=80) - 0.03
        cand = base + diffs_64
        key = jax.random.key(17)
        margin = 0.01
        alpha = 0.05
        report = evaluate_candidate_promotion(
            binary_metrics={},
            continuous_metrics={
                "skewed_score": (
                    ContinuousMetricSpec(
                        name="skewed_score",
                        margin=margin,
                        alpha=alpha,
                        higher_is_better=True,
                        num_resamples=600,
                        bootstrap_method="bca",
                    ),
                    cand,
                    base,
                )
            },
            key=key,
            alpha_promote=alpha,
        )
        res = report.continuous_results["skewed_score"]
        diffs_f32 = jnp.asarray(diffs_64, dtype=jnp.float32)
        step_key = jax.random.fold_in(key, 0)
        expected_ni = bootstrap_p_value(
            jnp.mean,
            diffs_f32,
            null_value=-margin,
            key=step_key,
            alternative="greater",
            num_resamples=600,
            method="bca",
        )
        expected_reg = bootstrap_p_value(
            jnp.mean,
            diffs_f32,
            null_value=0.0,
            key=step_key,
            alternative="less",
            num_resamples=600,
            method="bca",
        )
        assert_forward_error(
            jnp.asarray(res.p_value, dtype=jnp.float32),
            expected_ni,
            condition=1.0,
            what="BCa non-inferiority p-value matches calibrax bootstrap_p_value",
        )
        assert_forward_error(
            jnp.asarray(res.regression_p_value, dtype=jnp.float32),
            expected_reg,
            condition=1.0,
            what="BCa regression p-value matches calibrax bootstrap_p_value",
        )
        assert (float(res.interval.lower) > -margin) == (res.p_value <= alpha)

    def test_continuous_metric_runs_single_bootstrap_pass_per_metric(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Non-inferiority and regression p-values reuse one bootstrap_interval pass."""
        import diffav.evaluation.promotion as promotion_mod

        calls = 0
        orig_interval = promotion_mod.bootstrap_interval

        def counted_interval(*args: object, **kwargs: object) -> object:
            nonlocal calls
            calls += 1
            return orig_interval(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(promotion_mod, "bootstrap_interval", counted_interval)
        rng = np.random.default_rng(19)
        base = np.zeros(40, dtype=np.float64)
        cand = base + rng.normal(loc=0.05, scale=0.02, size=40)
        report = evaluate_candidate_promotion(
            binary_metrics={},
            continuous_metrics={
                "bca_metric": (
                    ContinuousMetricSpec(
                        name="bca_metric",
                        margin=0.01,
                        num_resamples=300,
                        bootstrap_method="bca",
                    ),
                    cand,
                    base,
                ),
                "pct_metric": (
                    ContinuousMetricSpec(
                        name="pct_metric",
                        margin=0.01,
                        num_resamples=300,
                        bootstrap_method="percentile",
                    ),
                    cand,
                    base,
                ),
            },
            key=jax.random.key(23),
        )
        assert calls == 2
        assert report.continuous_results["bca_metric"].passed_noninferiority
        assert report.continuous_results["pct_metric"].passed_noninferiority


class TestParetoNondominatedIndices:
    """General M-objective Pareto skyline filtering."""

    def test_three_objective_mixed_direction_skyline(self) -> None:
        """Filters dominated points across 3 objectives with mixed directions."""
        # Objectives: (realism [max], criticality [max], comfort_violation [min])
        objectives = np.array(
            [
                [0.90, 0.20, 0.05],  # 0: best realism, low violation -> non-dominated
                [0.70, 0.80, 0.10],  # 1: high criticality -> non-dominated
                [0.80, 0.50, 0.02],  # 2: lowest comfort violation -> non-dominated
                [0.75, 0.40, 0.06],  # 3: strictly dominated by 2 (0.80>0.75, 0.50>0.40, 0.02<0.06)
                [0.70, 0.80, 0.15],  # 4: dominated by 1 (worse comfort violation)
            ],
            dtype=np.float32,
        )
        front = pareto_nondominated_indices(objectives, higher_is_better=(True, True, False))
        assert front == (0, 1, 2)

    def test_identical_nondominated_points_are_both_retained(self) -> None:
        """Exact ties do not strictly dominate one another."""
        objectives = np.array([[0.8, 0.8], [0.8, 0.8], [0.5, 0.5]], dtype=np.float32)
        front = pareto_nondominated_indices(objectives, higher_is_better=(True, True))
        assert front == (0, 1)

    def test_validation_rejects_bad_shapes(self) -> None:
        with pytest.raises(ValueError, match="2-D"):
            pareto_nondominated_indices(np.array([1.0, 2.0]), higher_is_better=(True,))
        with pytest.raises(ValueError, match="higher_is_better"):
            pareto_nondominated_indices(np.ones((2, 3)), higher_is_better=(True, False))
        with pytest.raises(ValueError, match="finite"):
            pareto_nondominated_indices(
                np.array([[np.nan, 1.0], [0.5, 0.5]]),
                higher_is_better=(True, True),
            )
        assert pareto_nondominated_indices(np.empty((0, 2)), higher_is_better=(True, True)) == ()
