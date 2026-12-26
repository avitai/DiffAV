"""Tests for the WOSAC probability estimators.

Golden values verify the JAX probability estimators against the Waymo Sim
Agents Challenge specification (Montali et al., NeurIPS 2023).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from substrax.testing.accuracy import assert_forward_error

from diffav.core.constants import (
    FeatureEstimateConfig,
    HistogramEstimateConfig,
)
from diffav.evaluation.estimators import (
    bernoulli_log_likelihood,
    histogram_log_likelihood,
    log_likelihood_estimate_scenario_level,
    log_likelihood_estimate_timeseries,
)


_HIST_CONFIG = HistogramEstimateConfig(
    min_val=0.0, max_val=4.0, num_bins=4, additive_smoothing_pseudocount=0.1
)


class TestHistogramLogLikelihood:
    """Reference-golden tests for the histogram estimator."""

    def test_basic_counts_match_reference(self) -> None:
        """Known bin counts with pseudocount smoothing."""
        sim = jnp.array([[0.5, 1.5, 1.7, 2.5, 3.5, 3.9]])
        log = jnp.array([[0.5, 1.2, 2.9, 3.1]])
        result = histogram_log_likelihood(_HIST_CONFIG, log, sim)
        expected = jnp.array([[-1.7609878, -1.1143607, -1.7609878, -1.1143607]])
        assert jnp.allclose(result, expected, atol=1e-5)

    def test_clipping_at_both_edges_matches_reference(self) -> None:
        """Out-of-range samples clip into the boundary bins."""
        sim = jnp.array([[-1.0, 0.2, 5.0, 4.0]])
        log = jnp.array([[-3.0, 9.0]])
        result = histogram_log_likelihood(_HIST_CONFIG, log, sim)
        expected = jnp.array([[-0.73966724, -0.73966724]])
        assert jnp.allclose(result, expected, atol=1e-5)

    def test_nan_sim_samples_land_in_last_bin(self) -> None:
        """NaN sim samples are bucketed into the last bin, as the reference does."""
        sim = jnp.array([[0.5, jnp.nan, 1.7, 2.5, jnp.nan, 3.9]])
        log = jnp.array([[0.5, 1.2, 2.9, 3.1]])
        result = histogram_log_likelihood(_HIST_CONFIG, log, sim)
        expected = jnp.array([[-1.7609878, -1.7609878, -1.7609878, -0.72489595]])
        assert jnp.allclose(result, expected, atol=1e-5)

    def test_jit_and_vmap_compatible(self) -> None:
        """The estimator traces under jit and vmaps over a scenario axis."""
        sim = jnp.array([[0.5, 1.5, 1.7, 2.5, 3.5, 3.9]])
        log = jnp.array([[0.5, 1.2, 2.9, 3.1]])
        jitted = jax.jit(lambda lo, si: histogram_log_likelihood(_HIST_CONFIG, lo, si))
        assert_forward_error(
            jitted(log, sim),
            histogram_log_likelihood(_HIST_CONFIG, log, sim),
            condition=1.0,
            what="jitted vs eager histogram_log_likelihood",
        )

        batched_log = jnp.stack([log, log + 1.0])
        batched_sim = jnp.stack([sim, sim])
        batched = jax.vmap(lambda lo, si: histogram_log_likelihood(_HIST_CONFIG, lo, si))(
            batched_log, batched_sim
        )
        assert batched.shape == (2, 1, 4)
        assert_forward_error(
            batched[0],
            histogram_log_likelihood(_HIST_CONFIG, log, sim),
            condition=1.0,
            what="vmapped vs eager histogram_log_likelihood",
        )

    @pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
    def test_bincount_matches_one_hot_and_strict_promotion(self, dtype: jnp.dtype) -> None:
        """Per-row bincount matches dense one-hot counts under strict promotion."""
        cfg = HistogramEstimateConfig(
            min_val=-2.0, max_val=6.0, num_bins=32, additive_smoothing_pseudocount=0.25
        )
        sim = jnp.array(
            [
                [-3.0, -2.0, 0.0, 1.25, 1.25, 6.0, 9.0, jnp.nan],
                [0.5, 0.5, 0.5, 2.0, 4.0, 5.9, -1.5, 3.3],
            ],
            dtype=dtype,
        )
        log = jnp.array([[-2.0, 1.25, 6.0, jnp.nan], [0.5, 3.3, 5.9, -1.5]], dtype=dtype)

        with jax.numpy_dtype_promotion("strict"):
            actual = histogram_log_likelihood(cfg, log, sim)

        assert actual.dtype == dtype
        assert bool(jnp.all(jnp.isfinite(actual)))

        # Compare against float32 dense one-hot reference on the same bins.
        sim_f32 = sim.astype(jnp.float32)
        log_f32 = log.astype(jnp.float32)
        edges = jnp.linspace(cfg.min_val, cfg.max_val, cfg.num_bins + 1, dtype=jnp.float32)
        sim_bins = jnp.clip(
            jnp.searchsorted(edges, jnp.clip(sim_f32, cfg.min_val, cfg.max_val), side="right") - 1,
            0,
            cfg.num_bins - 1,
        )
        log_bins = jnp.clip(
            jnp.searchsorted(edges, jnp.clip(log_f32, cfg.min_val, cfg.max_val), side="right") - 1,
            0,
            cfg.num_bins - 1,
        )
        ref_counts = jnp.sum(jax.nn.one_hot(sim_bins, cfg.num_bins), axis=1)
        ref_smoothed = ref_counts + cfg.additive_smoothing_pseudocount
        ref_log_probs = jnp.log(ref_smoothed / jnp.sum(ref_smoothed, axis=-1, keepdims=True))
        expected = jnp.take_along_axis(ref_log_probs, log_bins, axis=-1)
        assert_forward_error(
            actual,
            expected,
            condition=2.0,
            what=f"bincount vs one-hot histogram_log_likelihood ({dtype})",
        )


class TestBernoulliLogLikelihood:
    """Reference-golden tests for the bernoulli estimator."""

    def test_mixed_booleans_match_reference(self) -> None:
        """Bernoulli scoring via two unit bins with smoothing."""
        log = jnp.array([[True, False]])
        sim = jnp.array([[True, True, False, True]])
        result = bernoulli_log_likelihood(0.1, log, sim)
        expected = jnp.array([[-0.30368242, -1.3397743]])
        assert jnp.allclose(result, expected, atol=1e-5)


class TestLogLikelihoodEstimateTimeseries:
    """Reference-golden tests for the time-series estimation flow."""

    def _inputs(self) -> tuple[jax.Array, jax.Array]:
        log = jnp.array([[1.0, 3.0, 5.0], [2.0, 2.0, 9.0]])  # (N=2, T=3)
        sim = jnp.array(
            [
                [[1.0, 1.5, 3.0], [2.0, 2.5, 8.5]],
                [[0.5, 3.5, 5.5], [1.5, 2.2, 9.5]],
            ]
        )  # (K=2, N=2, T=3)
        return log, sim

    def test_independent_timesteps_pools_rollouts_and_steps(self) -> None:
        """With independent timesteps, sim pools to one distribution per agent."""
        config = FeatureEstimateConfig(
            histogram=HistogramEstimateConfig(
                min_val=0.0, max_val=10.0, num_bins=5, additive_smoothing_pseudocount=0.1
            ),
            independent_timesteps=True,
            metametric_weight=0.05,
        )
        log, sim = self._inputs()
        result = log_likelihood_estimate_timeseries(config, log, sim)
        expected = jnp.array(
            [
                [-0.74040014, -1.1298649, -1.7764919],
                [-0.7404, -0.7404, -1.1298647],
            ]
        )
        assert jnp.allclose(result, expected, atol=1e-5)

    def test_per_step_branch_matches_reference(self) -> None:
        """Without independent timesteps, each step is scored per-step."""
        config = FeatureEstimateConfig(
            histogram=HistogramEstimateConfig(
                min_val=0.0, max_val=10.0, num_bins=5, additive_smoothing_pseudocount=0.1
            ),
            independent_timesteps=False,
            metametric_weight=0.05,
        )
        log, sim = self._inputs()
        result = log_likelihood_estimate_timeseries(config, log, sim)
        expected = jnp.array(
            [
                [-0.17435358, -0.8209804, -0.8209804],
                [-0.8209804, -0.17435358, -0.17435338],
            ]
        )
        assert jnp.allclose(result, expected, atol=1e-5)


class TestLogLikelihoodEstimateScenarioLevel:
    """Reference-golden test for time-aggregated (indication) features."""

    def test_bernoulli_indications_match_reference(self) -> None:
        """Scenario-level bernoulli via the dummy-time-axis path."""
        config = FeatureEstimateConfig(
            bernoulli_pseudocount=0.1,
            metametric_weight=0.25,
        )
        log = jnp.array([False, True])  # (N=2,)
        sim = jnp.array([[False, True], [False, False], [True, True]])  # (K=3, N=2)
        result = log_likelihood_estimate_scenario_level(config, log, sim)
        expected = jnp.array([-0.42121348, -0.42121348])
        assert jnp.allclose(result, expected, atol=1e-5)

    def test_perfect_agreement_scores_higher_than_disagreement(self) -> None:
        """Log values matching the sim majority score higher."""
        config = FeatureEstimateConfig(bernoulli_pseudocount=0.1, metametric_weight=0.25)
        sim = jnp.array([[False, False], [False, False], [False, False]])
        agree = log_likelihood_estimate_scenario_level(config, jnp.array([False, False]), sim)
        disagree = log_likelihood_estimate_scenario_level(config, jnp.array([True, True]), sim)
        assert float(jnp.sum(agree)) > float(jnp.sum(disagree))


class TestFeatureEstimateConfigValidation:
    """Config-shape validation for the estimator dispatch."""

    def test_histogram_config_is_histogram_estimator(self) -> None:
        """A histogram-bearing config dispatches to the histogram estimator."""
        config = FeatureEstimateConfig(
            histogram=HistogramEstimateConfig(
                min_val=0.0, max_val=1.0, num_bins=2, additive_smoothing_pseudocount=0.1
            ),
            metametric_weight=0.1,
        )
        assert config.histogram is not None

    def test_bernoulli_config_has_no_histogram(self) -> None:
        """A bernoulli config carries no histogram spec."""
        config = FeatureEstimateConfig(bernoulli_pseudocount=0.1, metametric_weight=0.25)
        assert config.histogram is None

    def test_configs_are_frozen(self) -> None:
        """Estimate configs are immutable value objects."""
        with pytest.raises(AttributeError):
            _HIST_CONFIG.num_bins = 5  # type: ignore[misc]
