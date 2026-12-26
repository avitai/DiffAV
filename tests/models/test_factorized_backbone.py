"""Tests for the factorized temporal + social scene backbone.

The behavioral contract is what matters here: each agent is conditioned on its
own context row (locality), agents influence one another only through the
social attention axis (inter-agent coupling), and disabling that axis restores
strict per-agent independence.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from diffav.models.factorized_backbone import (
    FactorizedSceneBackbone,
    FactorizedSceneBackboneConfig,
)
from tests import support


_AGENTS = 3
_STEPS = 6
_STATE = 4
_CONTEXT = 8
_HIDDEN = 32
_SCENE_TOKENS = 5
_TOKEN_DIM = 16


def _make_backbone(
    *,
    use_social_interaction: bool = True,
    use_map_cross_attention: bool = False,
    scene_token_dim: int | None = None,
    gradient_checkpointing: bool = False,
    seed: int = 0,
) -> FactorizedSceneBackbone:
    """Build a small backbone for fast tests."""
    config = FactorizedSceneBackboneConfig(
        hidden_dim=_HIDDEN,
        num_heads=4,
        state_dim=_STATE,
        num_agents_max=8,
        future_steps=_STEPS,
        context_dim=_CONTEXT,
        num_blocks=2,
        num_temporal_layers=2,
        num_social_layers=1,
        use_social_interaction=use_social_interaction,
        use_map_cross_attention=use_map_cross_attention,
        scene_token_dim=scene_token_dim,
        gradient_checkpointing=gradient_checkpointing,
    )
    return FactorizedSceneBackbone(config, rngs=nnx.Rngs(params=jax.random.key(seed)))


def _conditioned_backbone(
    *,
    use_social_interaction: bool = True,
    use_map_cross_attention: bool = False,
    scene_token_dim: int | None = None,
    gradient_checkpointing: bool = False,
    seed: int = 0,
) -> FactorizedSceneBackbone:
    """A backbone whose adaLN projections carry signal (see randomize_adaln)."""
    backbone = _make_backbone(
        use_social_interaction=use_social_interaction,
        use_map_cross_attention=use_map_cross_attention,
        scene_token_dim=scene_token_dim,
        gradient_checkpointing=gradient_checkpointing,
        seed=seed,
    )
    support.randomize_adaln(backbone, seed=seed)
    return backbone


def _scene_tokens(seed: int = 7) -> jax.Array:
    """A fused scene-token set ``(num_tokens, token_dim)`` for cross-attention."""
    return jax.random.normal(jax.random.key(seed), (_SCENE_TOKENS, _TOKEN_DIM))


def _inputs(seed: int = 1) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return (noisy_trajectories, timestep, scene_context)."""
    k1, k2 = jax.random.split(jax.random.key(seed))
    traj = jax.random.normal(k1, (_AGENTS, _STEPS, _STATE))
    context = jax.random.normal(k2, (_AGENTS, _CONTEXT))
    return traj, jnp.asarray(5), context


class TestConfig:
    """FactorizedSceneBackboneConfig validation."""

    def test_defaults(self) -> None:
        """Defaults match the CTG++ factorization and enable interaction."""
        cfg = FactorizedSceneBackboneConfig()
        assert cfg.num_blocks == 2
        assert cfg.num_temporal_layers == 2
        assert cfg.num_social_layers == 1
        assert cfg.use_social_interaction is True

    @pytest.mark.parametrize(
        "field",
        ["hidden_dim", "num_heads", "num_blocks", "num_temporal_layers", "num_social_layers"],
    )
    def test_positive_fields(self, field: str) -> None:
        """Zero-valued positive fields raise."""
        override: dict[str, Any] = {field: 0}
        with pytest.raises(ValueError, match="must be positive"):
            FactorizedSceneBackboneConfig(**override)

    def test_head_divisibility(self) -> None:
        """hidden_dim must be divisible by num_heads."""
        with pytest.raises(ValueError, match="divisible"):
            FactorizedSceneBackboneConfig(hidden_dim=30, num_heads=4)


class TestOutputShape:
    """The denoiser is shape-preserving."""

    def test_output_matches_input_shape(self) -> None:
        """Output shape equals the noisy-trajectory shape."""
        backbone = _make_backbone()
        traj, t, ctx = _inputs()
        out = backbone(traj, t, ctx)
        assert out.shape == traj.shape


class TestGradientCheckpointing:
    """Rematerializing the blocks preserves the forward and the gradients.

    Checkpointing only recomputes activations in the backward pass, so both the
    output and every parameter gradient must match the standard forward.
    """

    def test_forward_matches_standard(self) -> None:
        """The checkpointed forward equals the standard forward exactly."""
        traj, t, ctx = _inputs()
        standard = _conditioned_backbone(seed=0, gradient_checkpointing=False)
        remat = _conditioned_backbone(seed=0, gradient_checkpointing=True)
        assert_forward_error(
            remat(traj, t, ctx),
            standard(traj, t, ctx),
            condition=1.0,
            what="gradient-checkpointed vs standard backbone forward",
        )

    def test_gradients_match_standard(self) -> None:
        """Checkpointing recomputes the same parameter gradients (including SE(2) social bias)."""
        traj, t, ctx = _inputs()
        agent_pose = jax.random.normal(jax.random.key(33), (_AGENTS, 3)) * 5.0

        def loss(backbone: FactorizedSceneBackbone) -> jax.Array:
            return jnp.sum(backbone(traj, t, ctx, agent_pose=agent_pose) ** 2)

        grad_standard = nnx.grad(loss)(_conditioned_backbone(seed=0, gradient_checkpointing=False))
        grad_remat = nnx.grad(loss)(_conditioned_backbone(seed=0, gradient_checkpointing=True))
        leaves_standard = jax.tree_util.tree_leaves(grad_standard)
        leaves_remat = jax.tree_util.tree_leaves(grad_remat)
        assert len(leaves_standard) == len(leaves_remat)
        for leaf_std, leaf_remat in zip(leaves_standard, leaves_remat, strict=True):
            assert_forward_error(
                leaf_remat,
                leaf_std,
                condition=1.0,
                what="gradient-checkpointed vs standard backbone parameter gradient",
            )

    def test_map_cross_gradients_match_standard_in_x64(self) -> None:
        """Full map-cross + SE(2) pair-bias remat matches standard backward to float64 ULP."""
        with jax.enable_x64(True):
            traj, t, ctx = _inputs()
            tokens = _scene_tokens()
            agent_pose = jax.random.normal(jax.random.key(33), (_AGENTS, 3)) * 5.0
            scene_pose = jax.random.normal(jax.random.key(34), (_SCENE_TOKENS, 3)) * 5.0

            def _make64(*, gradient_checkpointing: bool) -> FactorizedSceneBackbone:
                model = _conditioned_backbone(
                    seed=0,
                    use_map_cross_attention=True,
                    scene_token_dim=_TOKEN_DIM,
                    gradient_checkpointing=gradient_checkpointing,
                )
                graphdef, state = nnx.split(model)
                state64 = jax.tree.map(
                    lambda leaf: (
                        leaf.astype(jnp.float64)
                        if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.floating)
                        else leaf
                    ),
                    state,
                )
                return nnx.merge(graphdef, state64)

            def loss(backbone: FactorizedSceneBackbone) -> jax.Array:
                return jnp.sum(
                    backbone(
                        traj.astype(jnp.float64),
                        t,
                        ctx.astype(jnp.float64),
                        scene_tokens=tokens.astype(jnp.float64),
                        agent_pose=agent_pose.astype(jnp.float64),
                        scene_token_pose=scene_pose.astype(jnp.float64),
                    )
                    ** 2
                )

            grad_standard = nnx.grad(loss)(_make64(gradient_checkpointing=False))
            grad_remat = nnx.grad(loss)(_make64(gradient_checkpointing=True))
            for leaf_std, leaf_remat in zip(
                jax.tree_util.tree_leaves(grad_standard),
                jax.tree_util.tree_leaves(grad_remat),
                strict=True,
            ):
                assert_forward_error(
                    leaf_remat,
                    leaf_std,
                    condition=1.0,
                    what="gradient-checkpointed vs standard map-cross parameter gradient (float64)",
                )


class TestPerAgentConditioning:
    """Per-agent conditioning locality and inter-agent coupling."""

    def test_context_locality_under_independence(self) -> None:
        """With social off, perturbing ctx row j changes only agent j."""
        backbone = _conditioned_backbone(use_social_interaction=False)
        traj, t, ctx = _inputs()
        base = backbone(traj, t, ctx)

        ctx_perturbed = ctx.at[1].add(1.0)
        perturbed = backbone(traj, t, ctx_perturbed)

        assert not jnp.allclose(base[1], perturbed[1])  # agent 1 changed
        assert jnp.array_equal(base[0], perturbed[0])  # agent 0 untouched
        assert jnp.array_equal(base[2], perturbed[2])  # agent 2 untouched

    def test_social_attention_couples_agents(self) -> None:
        """With social on, perturbing agent j's input changes agent i."""
        backbone = _conditioned_backbone(use_social_interaction=True)
        traj, t, ctx = _inputs()
        base = backbone(traj, t, ctx)

        traj_perturbed = traj.at[1].add(1.0)
        perturbed = backbone(traj_perturbed, t, ctx)

        assert not jnp.allclose(base[0], perturbed[0])  # agent 0 feels agent 1

    def test_independence_control_isolates_social(self) -> None:
        """With social off, perturbing agent j's input leaves agent i exact."""
        backbone = _conditioned_backbone(use_social_interaction=False)
        traj, t, ctx = _inputs()
        base = backbone(traj, t, ctx)

        traj_perturbed = traj.at[1].add(1.0)
        perturbed = backbone(traj_perturbed, t, ctx)

        assert jnp.array_equal(base[0], perturbed[0])
        assert jnp.array_equal(base[2], perturbed[2])


class TestTimestepConditioning:
    """The diffusion timestep actually conditions the output."""

    def test_different_timesteps_differ(self) -> None:
        """Two timesteps on identical inputs give different outputs."""
        backbone = _conditioned_backbone()
        traj, _, ctx = _inputs()
        out_a = backbone(traj, jnp.asarray(0), ctx)
        out_b = backbone(traj, jnp.asarray(9), ctx)
        assert not jnp.allclose(out_a, out_b)


class TestPaddingMask:
    """Padded agents are excluded from social attention and never NaN."""

    def test_padded_agent_does_not_leak(self) -> None:
        """A padded agent's tokens do not affect any real agent's output."""
        backbone = _conditioned_backbone(use_social_interaction=True)
        traj, t, ctx = _inputs()
        valid = jnp.array([True, True, False])  # agent 2 padded

        base = backbone(traj, t, ctx, agent_valid_mask=valid)
        traj_perturbed = traj.at[2].add(5.0)  # perturb the padded agent
        perturbed = backbone(traj_perturbed, t, ctx, agent_valid_mask=valid)

        assert jnp.array_equal(base[0], perturbed[0])
        assert jnp.array_equal(base[1], perturbed[1])
        assert bool(jnp.all(jnp.isfinite(base)))

    def test_all_but_one_padded_is_finite(self) -> None:
        """A single real agent among padded ones still produces finite output."""
        backbone = _conditioned_backbone(use_social_interaction=True)
        traj, t, ctx = _inputs()
        valid = jnp.array([True, False, False])
        out = backbone(traj, t, ctx, agent_valid_mask=valid)
        assert bool(jnp.all(jnp.isfinite(out)))

    def test_masked_nan_time_or_agent_input_does_not_poison_valid_outputs(self) -> None:
        """NaNs at masked time steps or padded agents stay isolated from valid outputs."""
        backbone = _conditioned_backbone(use_social_interaction=True)
        traj, t, ctx = _inputs()
        bad_traj = traj.at[0, 0, :].set(jnp.nan)
        t_mask = jnp.ones((traj.shape[0], traj.shape[1]), dtype=bool).at[0, 0].set(False)
        out = backbone(bad_traj, t, ctx, time_valid_mask=t_mask)
        assert bool(jnp.all(jnp.isfinite(out[0, 1:])))
        assert bool(jnp.all(jnp.isfinite(out[1:])))


class TestPermutationEquivariance:
    """Agent ordering is carried by row alignment, not a positional embedding."""

    def test_permuting_rows_permutes_outputs(self) -> None:
        """Permuting traj and ctx rows together permutes the outputs."""
        backbone = _conditioned_backbone(use_social_interaction=True)
        traj, t, ctx = _inputs()
        base = backbone(traj, t, ctx)

        perm = jnp.array([2, 0, 1])
        permuted = backbone(traj[perm], t, ctx[perm])

        assert_forward_error(
            permuted,
            base[perm],
            condition=1.0,
            what="agent-row permutation equivariance",
        )

    def test_permuting_only_context_changes_outputs(self) -> None:
        """Misaligning ctx rows re-binds conditioning and changes outputs."""
        backbone = _conditioned_backbone(use_social_interaction=False)
        traj, t, ctx = _inputs()
        base = backbone(traj, t, ctx)

        perm = jnp.array([2, 0, 1])
        misaligned = backbone(traj, t, ctx[perm])

        assert not jnp.allclose(misaligned, base)


class TestFailFast:
    """The per-agent context contract is enforced fail-fast."""

    def test_wrong_row_count_raises(self) -> None:
        """A context with a row count != num_agents raises."""
        backbone = _make_backbone()
        traj, t, _ = _inputs()
        bad_ctx = jnp.ones((_AGENTS + 1, _CONTEXT))
        with pytest.raises(ValueError, match="one context row per agent"):
            backbone(traj, t, bad_ctx)

    def test_wrong_ndim_raises(self) -> None:
        """A non-2-D context raises."""
        backbone = _make_backbone()
        traj, t, _ = _inputs()
        with pytest.raises(ValueError, match="2-D"):
            backbone(traj, t, jnp.ones((_AGENTS, 1, _CONTEXT)))

    def test_wrong_context_dim_raises(self) -> None:
        """A context whose width != context_dim raises."""
        backbone = _make_backbone()
        traj, t, _ = _inputs()
        with pytest.raises(ValueError, match="context_dim"):
            backbone(traj, t, jnp.ones((_AGENTS, _CONTEXT + 1)))


class TestTransformCompat:
    """The backbone composes with grad, jit, vmap, and is deterministic."""

    def test_grad_finite_wrt_params_and_context(self) -> None:
        """nnx.grad and jax.grad give finite, nonzero gradients."""
        backbone = _conditioned_backbone()
        traj, t, ctx = _inputs()

        def param_loss(m: FactorizedSceneBackbone) -> jax.Array:
            return jnp.mean(m(traj, t, ctx) ** 2)

        grads = nnx.grad(param_loss)(backbone)
        leaves = [g for g in jax.tree_util.tree_leaves(grads) if hasattr(g, "shape")]
        assert leaves
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in leaves)

        ctx_grad = jax.grad(lambda c: jnp.mean(backbone(traj, t, c) ** 2))(ctx)
        assert bool(jnp.all(jnp.isfinite(ctx_grad)))
        assert float(jnp.max(jnp.abs(ctx_grad))) > 0.0

    def test_jit_matches_eager(self) -> None:
        """jitted forward matches the eager forward."""
        backbone = _make_backbone()
        traj, t, ctx = _inputs()

        @nnx.jit
        def run(m: FactorizedSceneBackbone, tr: jax.Array, c: jax.Array) -> jax.Array:
            return m(tr, jnp.asarray(5), c)

        assert_forward_error(
            run(backbone, traj, ctx),
            backbone(traj, t, ctx),
            condition=1.0,
            what="jitted factorized backbone vs eager",
        )

    def test_vmap_matches_loop(self) -> None:
        """vmap over a scene batch equals a per-scene python loop."""
        backbone = _make_backbone()
        k1, k2 = jax.random.split(jax.random.key(3))
        traj_batch = jax.random.normal(k1, (4, _AGENTS, _STEPS, _STATE))
        ctx_batch = jax.random.normal(k2, (4, _AGENTS, _CONTEXT))
        t = jnp.asarray(5)

        batched = jax.vmap(lambda tr, c: backbone(tr, t, c))(traj_batch, ctx_batch)
        looped = jnp.stack([backbone(traj_batch[i], t, ctx_batch[i]) for i in range(4)])
        assert_forward_error(
            batched,
            looped,
            condition=1.0,
            what="vmapped factorized backbone vs scene loop",
        )

    def test_deterministic(self) -> None:
        """Two identical calls produce identical output."""
        backbone = _make_backbone()
        traj, t, ctx = _inputs()
        assert jnp.array_equal(backbone(traj, t, ctx), backbone(traj, t, ctx))


class TestMapCrossAttentionConfig:
    """Configuration of the optional map cross-attention sublayer."""

    def test_disabled_by_default(self) -> None:
        """Map cross-attention is off unless explicitly enabled."""
        assert FactorizedSceneBackboneConfig().use_map_cross_attention is False

    def test_scene_token_dim_defaults_to_hidden_dim(self) -> None:
        """An unset scene_token_dim mirrors hidden_dim."""
        cfg = FactorizedSceneBackboneConfig(
            hidden_dim=64, num_heads=4, use_map_cross_attention=True
        )
        assert cfg.resolved_scene_token_dim == 64

    def test_scene_token_dim_positive_when_set(self) -> None:
        """A non-positive scene_token_dim raises."""
        with pytest.raises(ValueError, match="scene_token_dim"):
            FactorizedSceneBackboneConfig(use_map_cross_attention=True, scene_token_dim=0)


class TestMapCrossAttention:
    """The map cross-attention conditions denoising on a scene-token set.

    The denoiser follows the CTG++/MotionDiffuser pattern: each trajectory
    token cross-attends to a persistent set of fused scene (map + agent +
    ego) tokens, rather than a single pooled context vector.
    """

    def test_output_shape_preserved(self) -> None:
        """Map conditioning leaves the output shape unchanged."""
        backbone = _make_backbone(use_map_cross_attention=True, scene_token_dim=_TOKEN_DIM)
        traj, t, ctx = _inputs()
        out = backbone(traj, t, ctx, scene_tokens=_scene_tokens())
        assert out.shape == traj.shape

    def test_map_perturbation_changes_output(self) -> None:
        """Perturbing a scene token changes the denoised output (map-sensitivity)."""
        backbone = _conditioned_backbone(use_map_cross_attention=True, scene_token_dim=_TOKEN_DIM)
        traj, t, ctx = _inputs()
        tokens = _scene_tokens()
        base = backbone(traj, t, ctx, scene_tokens=tokens)
        perturbed = backbone(traj, t, ctx, scene_tokens=tokens.at[0].add(1.0))
        assert not jnp.allclose(base, perturbed)

    def test_masked_token_does_not_leak(self) -> None:
        """A token marked invalid never influences the output."""
        backbone = _conditioned_backbone(use_map_cross_attention=True, scene_token_dim=_TOKEN_DIM)
        traj, t, ctx = _inputs()
        tokens = _scene_tokens()
        valid = jnp.array([True, True, True, True, False])  # last token invalid
        base = backbone(traj, t, ctx, scene_tokens=tokens, scene_token_valid=valid)
        bumped = backbone(traj, t, ctx, scene_tokens=tokens.at[4].add(9.0), scene_token_valid=valid)
        assert jnp.array_equal(base, bumped)

    def test_all_tokens_masked_stays_finite(self) -> None:
        """All-invalid scene tokens still yield finite output (NaN-safe softmax)."""
        backbone = _conditioned_backbone(use_map_cross_attention=True, scene_token_dim=_TOKEN_DIM)
        traj, t, ctx = _inputs()
        valid = jnp.zeros((_SCENE_TOKENS,), dtype=bool)
        out = backbone(traj, t, ctx, scene_tokens=_scene_tokens(), scene_token_valid=valid)
        assert bool(jnp.all(jnp.isfinite(out)))

    def test_gradient_flows_to_params_and_tokens(self) -> None:
        """nnx.grad reaches the cross-attention params; tokens get finite grad."""
        backbone = _conditioned_backbone(use_map_cross_attention=True, scene_token_dim=_TOKEN_DIM)
        traj, t, ctx = _inputs()
        tokens = _scene_tokens()

        def param_loss(m: FactorizedSceneBackbone) -> jax.Array:
            return jnp.mean(m(traj, t, ctx, scene_tokens=tokens) ** 2)

        grads = nnx.grad(param_loss)(backbone)
        leaves = [g for g in jax.tree_util.tree_leaves(grads) if hasattr(g, "shape")]
        assert leaves
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in leaves)

        token_grad = jax.grad(lambda tk: jnp.mean(backbone(traj, t, ctx, scene_tokens=tk) ** 2))(
            tokens
        )
        assert bool(jnp.all(jnp.isfinite(token_grad)))
        assert float(jnp.max(jnp.abs(token_grad))) > 0.0

    def test_jit_matches_eager(self) -> None:
        """jitted map-conditioned forward matches eager."""
        backbone = _make_backbone(use_map_cross_attention=True, scene_token_dim=_TOKEN_DIM)
        traj, t, ctx = _inputs()
        tokens = _scene_tokens()

        @nnx.jit
        def run(
            m: FactorizedSceneBackbone, tr: jax.Array, c: jax.Array, tk: jax.Array
        ) -> jax.Array:
            return m(tr, jnp.asarray(5), c, scene_tokens=tk)

        assert_forward_error(
            run(backbone, traj, ctx, tokens),
            backbone(traj, t, ctx, scene_tokens=tokens),
            condition=1.0,
            what="jitted map-conditioned backbone vs eager",
        )

    def test_vmap_over_scene_batch(self) -> None:
        """vmap over a scene batch equals a per-scene python loop."""
        backbone = _make_backbone(use_map_cross_attention=True, scene_token_dim=_TOKEN_DIM)
        k1, k2, k3 = jax.random.split(jax.random.key(3), 3)
        traj_batch = jax.random.normal(k1, (4, _AGENTS, _STEPS, _STATE))
        ctx_batch = jax.random.normal(k2, (4, _AGENTS, _CONTEXT))
        tok_batch = jax.random.normal(k3, (4, _SCENE_TOKENS, _TOKEN_DIM))
        t = jnp.asarray(5)

        batched = jax.vmap(lambda tr, c, tk: backbone(tr, t, c, scene_tokens=tk))(
            traj_batch, ctx_batch, tok_batch
        )
        looped = jnp.stack(
            [backbone(traj_batch[i], t, ctx_batch[i], scene_tokens=tok_batch[i]) for i in range(4)]
        )
        assert_forward_error(
            batched,
            looped,
            condition=1.0,
            what="vmapped map-conditioned backbone vs scene loop",
        )

    def test_deterministic(self) -> None:
        """Two identical map-conditioned calls produce identical output."""
        backbone = _make_backbone(use_map_cross_attention=True, scene_token_dim=_TOKEN_DIM)
        traj, t, ctx = _inputs()
        tokens = _scene_tokens()
        assert jnp.array_equal(
            backbone(traj, t, ctx, scene_tokens=tokens),
            backbone(traj, t, ctx, scene_tokens=tokens),
        )

    def test_requires_scene_tokens_when_enabled(self) -> None:
        """With the sublayer enabled, omitting scene_tokens raises fail-fast."""
        backbone = _make_backbone(use_map_cross_attention=True, scene_token_dim=_TOKEN_DIM)
        traj, t, ctx = _inputs()
        with pytest.raises(ValueError, match="scene_tokens"):
            backbone(traj, t, ctx)

    def test_scene_tokens_without_flag_raises(self) -> None:
        """Passing scene_tokens when the sublayer is disabled raises fail-fast."""
        backbone = _make_backbone()
        traj, t, ctx = _inputs()
        with pytest.raises(ValueError, match="map cross-attention"):
            backbone(traj, t, ctx, scene_tokens=_scene_tokens())

    def test_wrong_token_dim_raises(self) -> None:
        """scene_tokens whose width != scene_token_dim raises."""
        backbone = _make_backbone(use_map_cross_attention=True, scene_token_dim=_TOKEN_DIM)
        traj, t, ctx = _inputs()
        with pytest.raises(ValueError, match="scene_token_dim"):
            backbone(traj, t, ctx, scene_tokens=jnp.ones((_SCENE_TOKENS, _TOKEN_DIM + 1)))

    def test_wrong_token_ndim_raises(self) -> None:
        """A non-2-D scene_tokens raises."""
        backbone = _make_backbone(use_map_cross_attention=True, scene_token_dim=_TOKEN_DIM)
        traj, t, ctx = _inputs()
        with pytest.raises(ValueError, match="2-D"):
            backbone(traj, t, ctx, scene_tokens=jnp.ones((1, _SCENE_TOKENS, _TOKEN_DIM)))

    def test_adaln_uses_silu_before_linear_and_wires_flash_attention(self) -> None:
        """adaLN outputs are unrestricted (SiLU -> Linear) and use flash attention."""
        from artifex.generative_models.core.layers.conditioning import AdaptiveLayerNormModulation
        from artifex.generative_models.core.layers.flash_attention import (
            flash_dot_product_attention,
        )

        backbone = _make_backbone(use_map_cross_attention=True, scene_token_dim=_TOKEN_DIM)
        assert isinstance(backbone.output_adaln, AdaptiveLayerNormModulation)
        assert isinstance(backbone.blocks.adaln, AdaptiveLayerNormModulation)
        for layer in (*backbone.blocks.temporal, *backbone.blocks.social):
            assert layer.attn.attention_fn is flash_dot_product_attention
        assert backbone.blocks.map_cross is not None
        assert backbone.blocks.map_cross.attn.attention_fn is flash_dot_product_attention

        # Setting negative biases must produce values well below SiLU's -0.27846 minimum.
        block_bias = backbone.blocks.adaln.proj.bias
        out_bias = backbone.output_adaln.proj.bias
        assert block_bias is not None and out_bias is not None
        block_bias[...] = jnp.full_like(block_bias[...], -2.0)
        out_bias[...] = jnp.full_like(out_bias[...], -2.0)
        cond = jnp.zeros((2, backbone.config.hidden_dim), dtype=jnp.float32)
        graphdef, blocks_state = nnx.split(backbone.blocks)
        block0_state = jax.tree.map(lambda leaf: leaf[0], blocks_state)
        block0 = nnx.merge(graphdef, block0_state)
        block_chunks = block0.adaln(cond)
        out_chunks = backbone.output_adaln(cond)
        assert all(float(jnp.max(chunk)) < -1.5 for chunk in (*block_chunks, *out_chunks))

    def test_all_layernorms_disable_fast_variance_and_avoid_shifted_cancellation(self) -> None:
        """All DiffAV nnx.LayerNorm layers use two-pass variance and pass shifted-input accuracy."""
        from diffav.core.types import FusionStrategy
        from diffav.data.encoders.agent import AgentEncoder, AgentEncoderConfig
        from diffav.data.encoders.ego import EgoEncoder, EgoEncoderConfig
        from diffav.data.encoders.fusion import SceneFusionConfig, SceneFusionOperator
        from diffav.data.encoders.lidar import LiDAREncoder, LiDAREncoderConfig

        backbone = _make_backbone(use_map_cross_attention=True, scene_token_dim=_TOKEN_DIM)
        rngs = nnx.Rngs(params=jax.random.key(7))
        modules: tuple[nnx.Module, ...] = (
            backbone,
            AgentEncoder(AgentEncoderConfig(embed_dim=16, num_heads=2), rngs=rngs),
            EgoEncoder(EgoEncoderConfig(embed_dim=16), rngs=rngs),
            SceneFusionOperator(
                SceneFusionConfig(
                    embed_dim=16,
                    num_heads=2,
                    fusion_strategy=FusionStrategy.ADDITIVE,
                    input_fields=("ego_emb", "agent_emb"),
                    output_fields=("scene_tokens",),
                ),
                rngs=rngs,
            ),
            LiDAREncoder(LiDAREncoderConfig(embed_dim=16, num_heads=2, num_layers=1), rngs=rngs),
        )
        layer_norms = [
            module
            for root in modules
            for _, module in nnx.iter_modules(root)
            if isinstance(module, nnx.LayerNorm)
        ]
        # Positive control: backbone (4+ norms) + 4 encoders must yield >= 8 LayerNorms.
        assert len(layer_norms) >= 8
        assert all(not ln.use_fast_variance for ln in layer_norms)

        # Derived-condition shifted-input check (|mean| >> std): naive E[x^2] - E[x]^2 cancels to
        # ~1e3 error, while two-pass variance tracks float64 within LAPACK forward bounds.
        x32 = jnp.asarray(1e4 + np.linspace(-1.0, 1.0, _HIDDEN), dtype=jnp.float32)[None, :]

        def _two_pass_layer_norm(arr: jax.Array) -> jax.Array:
            mean = jnp.mean(arr, axis=-1, keepdims=True)
            var = jnp.mean(jnp.square(arr - mean), axis=-1, keepdims=True)
            return (arr - mean) / jnp.sqrt(var + jnp.asarray(1e-6, dtype=arr.dtype))

        with jax.enable_x64(True):
            ref64 = _two_pass_layer_norm(jnp.asarray(np.asarray(x32, dtype=np.float64)))
        cond = mixed_condition_number(_two_pass_layer_norm, x32)
        assert cond > 1e3
        assert_forward_error(
            backbone.output_norm(x32),
            ref64,
            condition=cond,
            what="two-pass LayerNorm on shifted float32",
        )

    def test_strict_dtype_promotion_float32_backbone_and_models(self) -> None:
        """Core float32 backbone, diffusion, and flow paths run under strict dtype promotion."""
        from diffav.models.trajectory_flow import (
            FlowScheduleConfig,
            TrajectoryFlowConfig,
            TrajectoryFlowModel,
        )

        backbone = _make_backbone(use_map_cross_attention=True, scene_token_dim=_TOKEN_DIM)
        traj, t, ctx = _inputs()
        tokens = _scene_tokens()
        valid = jnp.ones((_SCENE_TOKENS,), dtype=jnp.bool_)

        diff_cfg = support.make_diffusion_config(
            future_steps=_STEPS,
            num_agents_max=_AGENTS + 1,
            context_dim=_CONTEXT,
            hidden_dim=_HIDDEN,
            num_heads=4,
            num_blocks=1,
            num_timesteps=4,
        )
        diff_model = support.make_diffusion_model(diff_cfg, seed=11)

        flow_cfg = TrajectoryFlowConfig(
            hidden_dim=_HIDDEN,
            num_heads=4,
            num_blocks=1,
            future_steps=_STEPS,
            num_agents_max=_AGENTS + 1,
            state_dim=_STATE,
            context_dim=_CONTEXT,
            schedule=FlowScheduleConfig(num_steps=2),
        )
        flow_model = TrajectoryFlowModel(flow_cfg, rngs=nnx.Rngs(params=jax.random.key(12)))

        bool_valid_mask = jnp.ones((_AGENTS, _STEPS), dtype=bool)
        agent_pose = jax.random.normal(jax.random.key(30), (_AGENTS, 3), dtype=jnp.float32)
        scene_pose = jax.random.normal(jax.random.key(31), (_SCENE_TOKENS, 3), dtype=jnp.float32)
        with jax.numpy_dtype_promotion("strict"):
            bb_out = backbone(
                traj,
                t,
                ctx,
                scene_tokens=tokens,
                scene_token_valid=valid,
                agent_pose=agent_pose,
                scene_token_pose=scene_pose,
            )
            diff_loss = diff_model.compute_loss(
                traj, ctx, key=jax.random.key(1), valid_mask=bool_valid_mask
            )
            diff_sample = diff_model.sample(ctx, key=jax.random.key(2))
            flow_loss, _ = flow_model.compute_loss(
                traj, ctx, key=jax.random.key(3), valid_mask=bool_valid_mask
            )
            flow_sample = flow_model.sample(ctx, key=jax.random.key(4))

        assert bb_out.dtype == jnp.float32 and bool(jnp.all(jnp.isfinite(bb_out)))
        assert diff_loss.dtype == jnp.float32 and bool(jnp.isfinite(diff_loss))
        assert diff_sample.trajectories.dtype == jnp.float32 and bool(
            jnp.all(jnp.isfinite(diff_sample.trajectories))
        )
        assert flow_loss.dtype == jnp.float32 and bool(jnp.isfinite(flow_loss))
        assert flow_sample.trajectories.dtype == jnp.float32 and bool(
            jnp.all(jnp.isfinite(flow_sample.trajectories))
        )

    def test_se2_pair_bias_is_invariant_under_global_rigid_transform_and_differentiable(
        self,
    ) -> None:
        """Rigidly rotating/translating all poses leaves SE(2)-biased backbone output invariant."""
        backbone = _make_backbone(
            use_map_cross_attention=True,
            scene_token_dim=_TOKEN_DIM,
        )
        support.randomize_adaln(backbone, seed=7)
        backbone.eval()

        traj, t, ctx = _inputs()
        tokens = _scene_tokens()
        valid = jnp.ones((_SCENE_TOKENS,), dtype=jnp.bool_)
        agent_pose = jnp.array([[0.0, 0.0, 0.2], [6.0, -3.0, -0.5], [-4.0, 5.0, 1.1]])
        scene_pose = jax.random.normal(jax.random.key(42), (_SCENE_TOKENS, 3)) * 5.0

        theta = jnp.array(0.85, dtype=jnp.float32)
        shift = jnp.array([12.5, -7.25], dtype=jnp.float32)
        cos_t, sin_t = jnp.cos(theta), jnp.sin(theta)

        def _rigid(poses: jax.Array) -> jax.Array:
            rx = cos_t * poses[:, 0] - sin_t * poses[:, 1] + shift[0]
            ry = sin_t * poses[:, 0] + cos_t * poses[:, 1] + shift[1]
            ryaw = poses[:, 2] + theta
            return jnp.stack([rx, ry, ryaw], axis=-1)

        out_orig = backbone(
            traj,
            t,
            ctx,
            scene_tokens=tokens,
            scene_token_valid=valid,
            agent_pose=agent_pose,
            scene_token_pose=scene_pose,
        )
        out_rot = backbone(
            traj,
            t,
            ctx,
            scene_tokens=tokens,
            scene_token_valid=valid,
            agent_pose=_rigid(agent_pose),
            scene_token_pose=_rigid(scene_pose),
        )
        out_no_pose = backbone(traj, t, ctx, scene_tokens=tokens, scene_token_valid=valid)

        # Rigid transform invariance of SE(2) relative pair bias.
        assert_forward_error(
            out_rot,
            out_orig,
            condition=20.0,
            what="SE(2)-biased backbone rigid transform invariance",
        )
        # Pair bias actually modulates the output when poses are supplied.
        assert float(jnp.max(jnp.abs(out_orig - out_no_pose))) > 1e-4

        # Gradients flow into both social and map pair_proj weights through the scanned stack.
        def loss_fn(model: FactorizedSceneBackbone) -> jax.Array:
            return jnp.mean(
                model(
                    traj,
                    t,
                    ctx,
                    scene_tokens=tokens,
                    scene_token_valid=valid,
                    agent_pose=agent_pose,
                    scene_token_pose=scene_pose,
                )
                ** 2
            )

        grads = nnx.grad(loss_fn)(backbone)
        assert grads.blocks.map_cross is not None
        map_pair_grad = grads.blocks.map_cross.pair_proj.kernel[...]
        social_pair_grad = grads.blocks.social[0].pair_proj.kernel[...]
        assert bool(jnp.all(jnp.isfinite(map_pair_grad)))
        assert bool(jnp.all(jnp.isfinite(social_pair_grad)))
        assert float(jnp.max(jnp.abs(map_pair_grad))) > 0.0
        assert float(jnp.max(jnp.abs(social_pair_grad))) > 0.0
