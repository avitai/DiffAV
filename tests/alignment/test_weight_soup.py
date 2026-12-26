"""Tests for weight-soup parameter interpolation between steering experts."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from diffav.alignment.weight_soup import make_rewarded_soup, make_weight_soup, simplex_grid
from diffav.models.trajectory_diffusion import (
    TrajectoryDiffusionModel,
)
from tests import support
from tests.alignment.helpers import CONTEXT_DIM, FUTURE_STEPS, NUM_AGENTS


def _make_model(seed: int) -> TrajectoryDiffusionModel:
    cfg = support.make_diffusion_config(
        future_steps=FUTURE_STEPS,
        num_agents_max=NUM_AGENTS + 1,
        context_dim=CONTEXT_DIM,
    )
    return support.make_diffusion_model(cfg, seed=seed)


def _param_leaves(model: TrajectoryDiffusionModel) -> list[jax.Array]:
    return jax.tree_util.tree_leaves(nnx.state(model, nnx.Param))


def _linear_combination_condition(
    weights: tuple[float, ...],
    leaves: tuple[jax.Array, ...],
    reference: np.ndarray,
) -> float:
    """Exact O(N) Gohberg-Koltracht mixed condition number for ``sum(w_k * x_k)``."""
    ref_norm = float(np.max(np.abs(reference)))
    if ref_norm == 0.0:
        return 1.0
    sensitivity = np.zeros(reference.shape, dtype=np.float64)
    for weight, leaf in zip(weights, leaves, strict=True):
        sensitivity += abs(float(weight)) * np.abs(np.asarray(leaf, dtype=np.float64))
    return max(1.0, float(np.max(sensitivity)) / ref_norm)


def _assert_soup_matches_linear_combination(
    soup_leaves: list[jax.Array],
    model_leaf_lists: tuple[list[jax.Array], ...],
    weights: tuple[float, ...],
    *,
    what: str,
) -> None:
    """Verify every parameter leaf against its float64 linear combination."""
    for s, *inputs in zip(soup_leaves, *model_leaf_lists, strict=True):
        inputs_tuple = tuple(inputs)
        ref = np.zeros(np.asarray(s).shape, dtype=np.float64)
        for weight, leaf in zip(weights, inputs_tuple, strict=True):
            ref += float(weight) * np.asarray(leaf, dtype=np.float64)
        if float(np.max(np.abs(ref))) == 0.0:
            np.testing.assert_array_equal(np.asarray(s), np.zeros_like(np.asarray(s)))
        else:
            cond = _linear_combination_condition(weights, inputs_tuple, ref)
            assert_forward_error(s, ref, condition=cond, what=what)


class TestMakeWeightSoup:
    def test_lambda_zero_equals_base(self) -> None:
        base, target = _make_model(0), _make_model(1)
        soup = make_weight_soup(base, target, 0.0)
        for a, b in zip(_param_leaves(soup), _param_leaves(base), strict=True):
            assert jnp.array_equal(a, b)

    def test_lambda_one_equals_target(self) -> None:
        base, target = _make_model(0), _make_model(1)
        soup = make_weight_soup(base, target, 1.0)
        for a, b in zip(_param_leaves(soup), _param_leaves(target), strict=True):
            assert jnp.array_equal(a, b)

    def test_lambda_half_is_exact_mean(self) -> None:
        base, target = _make_model(0), _make_model(1)
        soup = make_weight_soup(base, target, 0.5)
        _assert_soup_matches_linear_combination(
            _param_leaves(soup),
            (_param_leaves(base), _param_leaves(target)),
            (0.5, 0.5),
            what="midpoint weight soup",
        )

    def test_invalid_lambda_raises(self) -> None:
        base, target = _make_model(0), _make_model(1)
        with pytest.raises(ValueError, match="interpolation_weight"):
            make_weight_soup(base, target, -0.1)
        with pytest.raises(ValueError, match="interpolation_weight"):
            make_weight_soup(base, target, 1.5)

    def test_inputs_untouched(self) -> None:
        base, target = _make_model(0), _make_model(1)
        base_before = [p.copy() for p in _param_leaves(base)]
        target_before = [p.copy() for p in _param_leaves(target)]
        make_weight_soup(base, target, 0.3)
        assert all(
            jnp.array_equal(a, b) for a, b in zip(_param_leaves(base), base_before, strict=True)
        )
        assert all(
            jnp.array_equal(a, b) for a, b in zip(_param_leaves(target), target_before, strict=True)
        )

    def test_soup_can_sample(self) -> None:
        base, target = _make_model(0), _make_model(1)
        soup = make_weight_soup(base, target, 0.5)
        prediction = soup.sample(jnp.ones((NUM_AGENTS, CONTEXT_DIM)), key=jax.random.key(0))
        assert prediction.trajectories.shape == (NUM_AGENTS, FUTURE_STEPS, 4)
        assert bool(jnp.all(jnp.isfinite(prediction.trajectories)))

    def test_non_param_buffers_are_isolated_from_base(self) -> None:
        """Returned soup copies non-Param buffers so mutations never alias base_model."""
        base, target = _make_model(0), _make_model(1)
        soup = make_weight_soup(base, target, 0.5)
        assert soup.noise_schedule.alphas_cumprod is not base.noise_schedule.alphas_cumprod


class TestMakeRewardedSoup:
    """Multi-expert Rewarded Soups (Rame et al., NeurIPS 2023) over arbitrary nnx.Module."""

    def test_three_model_barycentric_soup_matches_float64_reference(self) -> None:
        """3-model convex combination agrees with float64 arithmetic within LAPACK bounds."""
        models = (_make_model(0), _make_model(1), _make_model(2))
        weights = (0.2, 0.5, 0.3)
        soup = make_rewarded_soup(models, weights)
        _assert_soup_matches_linear_combination(
            _param_leaves(soup),
            tuple(_param_leaves(m) for m in models),
            weights,
            what="3-model barycentric soup",
        )

    def test_linear_combination_condition_matches_mixed_condition_number(self) -> None:
        """Positive control: analytical O(N) helper matches dense mixed_condition_number."""
        rng = np.random.default_rng(42)
        a = jnp.asarray(rng.standard_normal((4, 4)), dtype=jnp.float32)
        b = jnp.asarray(rng.standard_normal((4, 4)), dtype=jnp.float32)
        c = jnp.asarray(rng.standard_normal((4, 4)), dtype=jnp.float32)

        convex_ref = (
            0.2 * np.asarray(a, dtype=np.float64)
            + 0.5 * np.asarray(b, dtype=np.float64)
            + 0.3 * np.asarray(c, dtype=np.float64)
        )
        assert _linear_combination_condition(
            (0.2, 0.5, 0.3), (a, b, c), convex_ref
        ) == pytest.approx(
            mixed_condition_number(lambda x, y, z: 0.2 * x + 0.5 * y + 0.3 * z, a, b, c),
            rel=1e-14,
        )

        # Near-cancelling affine combination exercises kappa > 1.
        b_near = a + jnp.asarray(1e-3, dtype=jnp.float32) * b
        affine_ref = -0.5 * np.asarray(a, dtype=np.float64) + 1.5 * np.asarray(
            b_near, dtype=np.float64
        )
        assert _linear_combination_condition((-0.5, 1.5), (a, b_near), affine_ref) == pytest.approx(
            mixed_condition_number(lambda x, y: -0.5 * x + 1.5 * y, a, b_near),
            rel=1e-14,
        )

    def test_supports_arbitrary_nnx_module_hierarchy(self) -> None:
        """Works generically on composite NNX modules (e.g., tokenizer + backbone)."""

        class _CompositeModule(nnx.Module):
            def __init__(self, *, rngs: nnx.Rngs) -> None:
                self.encoder = nnx.Linear(4, 4, rngs=rngs)
                self.head = nnx.Linear(4, 2, rngs=rngs)

            def __call__(self, x: jax.Array) -> jax.Array:
                return self.head(self.encoder(x))

        m0 = _CompositeModule(rngs=nnx.Rngs(params=jax.random.key(0)))
        m1 = _CompositeModule(rngs=nnx.Rngs(params=jax.random.key(1)))
        m2 = _CompositeModule(rngs=nnx.Rngs(params=jax.random.key(2)))
        soup = make_rewarded_soup((m0, m1, m2), (0.25, 0.25, 0.5))
        out = soup(jnp.ones((3, 4)))
        assert out.shape == (3, 2)
        assert bool(jnp.all(jnp.isfinite(out)))

    def test_validation_rejects_bad_inputs(self) -> None:
        """Empty models, length mismatch, non-simplex, and structural mismatch all raise."""
        m0, m1 = _make_model(0), _make_model(1)
        with pytest.raises(ValueError, match="at least one"):
            make_rewarded_soup((), ())
        with pytest.raises(ValueError, match="same length"):
            make_rewarded_soup((m0, m1), (1.0,))
        with pytest.raises(ValueError, match="non-negative"):
            make_rewarded_soup((m0, m1), (-0.2, 1.2))
        with pytest.raises(ValueError, match="sum to 1"):
            make_rewarded_soup((m0, m1), (0.4, 0.4))
        with pytest.raises(ValueError, match="finite"):
            make_rewarded_soup((m0, m1), (float("nan"), 1.0))

        other = nnx.Linear(4, 2, rngs=nnx.Rngs(params=jax.random.key(3)))
        with pytest.raises(ValueError, match="identical"):
            make_rewarded_soup((m0, other), (0.5, 0.5))  # type: ignore[arg-type]

    def test_allow_unconstrained_weights_when_simplex_disabled(self) -> None:
        """Setting validate_simplex=False permits affine extrapolation weights."""
        m0, m1 = _make_model(0), _make_model(1)
        extrap = make_rewarded_soup((m0, m1), (-0.5, 1.5), validate_simplex=False)
        _assert_soup_matches_linear_combination(
            _param_leaves(extrap),
            (_param_leaves(m0), _param_leaves(m1)),
            (-0.5, 1.5),
            what="affine extrapolated soup",
        )

    def test_map_conditioned_trajectory_model_rewarded_soup(self) -> None:
        """Three-expert Rewarded Soup interpolates a full MapConditionedTrajectoryModel."""
        from diffav.api.map_conditioned import (
            MapConditionedTrajectoryConfig,
            MapConditionedTrajectoryModel,
        )
        from diffav.core.types import FusionStrategy, ModalityMode
        from diffav.data.tokenizer import ModalitySelectionConfig, TokenizerConfig

        cfg = MapConditionedTrajectoryConfig(
            tokenizer=TokenizerConfig(
                embed_dim=16,
                num_heads=2,
                num_egnn_layers=1,
                fusion_strategy=FusionStrategy.ADDITIVE,
                modalities=ModalitySelectionConfig(
                    lidar=ModalityMode.OFF,
                    camera=ModalityMode.OFF,
                ),
            ),
            diffusion=support.make_diffusion_config(
                future_steps=FUTURE_STEPS,
                num_agents_max=NUM_AGENTS + 1,
                context_dim=16,
                use_map_cross_attention=True,
                scene_token_dim=16,
            ),
        )
        models = tuple(
            MapConditionedTrajectoryModel(cfg, rngs=nnx.Rngs(params=jax.random.key(i)))
            for i in range(3)
        )
        soup = make_rewarded_soup(models, (0.2, 0.5, 0.3))
        assert isinstance(soup, MapConditionedTrajectoryModel)
        assert (
            soup.diffusion.noise_schedule.alphas_cumprod
            is not models[0].diffusion.noise_schedule.alphas_cumprod
        )
        # Verify parameter leaves match convex combination.
        s_leaves = jax.tree_util.tree_leaves(nnx.state(soup, nnx.Param))
        p_lists = tuple(jax.tree_util.tree_leaves(nnx.state(m, nnx.Param)) for m in models)
        _assert_soup_matches_linear_combination(
            s_leaves,
            p_lists,
            (0.2, 0.5, 0.3),
            what="MapConditionedTrajectoryModel soup",
        )

    def test_jax_array_weights_transfer_in_single_device_get(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Passing a jax.Array of weights performs one device_get instead of K scalar syncs."""
        models = [_make_model(seed=40), _make_model(seed=41)]
        weights = jnp.array([0.25, 0.75], dtype=jnp.float32)
        calls: list[int] = []
        real_device_get = jax.device_get

        def counting_device_get(x: object) -> object:
            calls.append(1)
            return real_device_get(x)

        monkeypatch.setattr(jax, "device_get", counting_device_get)
        soup = make_rewarded_soup(models, weights)
        assert len(calls) == 1
        _assert_soup_matches_linear_combination(
            _param_leaves(soup),
            tuple(_param_leaves(m) for m in models),
            (0.25, 0.75),
            what="jax.Array weights soup",
        )


class TestSimplexGrid:
    """Simplex lattice generation for Pareto-front sweeps."""

    def test_two_model_grid(self) -> None:
        grid = simplex_grid(num_models=2, steps=4)
        assert grid == (
            (1.0, 0.0),
            (0.75, 0.25),
            (0.5, 0.5),
            (0.25, 0.75),
            (0.0, 1.0),
        )

    def test_three_model_grid_cardinality_and_simplex(self) -> None:
        # C(steps + K - 1, K - 1) = C(4 + 2, 2) = 15 points on 2-simplex.
        grid = simplex_grid(num_models=3, steps=4)
        assert len(grid) == 15
        for point in grid:
            assert len(point) == 3
            assert all(0.0 <= w <= 1.0 for w in point)
            assert sum(point) == pytest.approx(1.0, abs=1e-12)

    def test_invalid_grid_args_raise(self) -> None:
        with pytest.raises(ValueError, match="num_models"):
            simplex_grid(num_models=0, steps=2)
        with pytest.raises(ValueError, match="steps"):
            simplex_grid(num_models=2, steps=0)
