"""Tests for SE(2)-invariant pairwise attention bias primitive."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from artifex.generative_models.core.sampling.inference import inference_view
from flax import nnx
from opifex.neural.equivariant.radial import GaussianBasis

from diffav.core.se2_attention import (
    compute_se2_relative_features,
    SE2PairBiasAttention,
    SE2PairBiasAttentionConfig,
    strict_cosine_cutoff,
)


def _apply_rigid_se2(poses: jax.Array, angle: float, shift: jax.Array) -> jax.Array:
    """Apply a global SE(2) rotation and translation to ``(N, 3)`` poses."""
    c, s = jnp.cos(angle), jnp.sin(angle)
    x = c * poses[:, 0] - s * poses[:, 1] + shift[0]
    y = s * poses[:, 0] + c * poses[:, 1] + shift[1]
    theta = poses[:, 2] + angle
    return jnp.stack([x, y, theta], axis=-1)


class TestSE2RelativeFeatures:
    """Roto-translation invariance, r=0 smoothness, and strict dtype safety."""

    def test_roto_translation_invariance(self) -> None:
        """Global SE(2) rigid transform leaves relative pose features invariant."""
        rbf = GaussianBasis(num_basis=8, cutoff=50.0)
        q_pose = jnp.array(
            [[1.0, 2.0, 0.3], [-4.0, 5.0, -1.2], [8.0, -3.0, 2.5]], dtype=jnp.float32
        )
        k_pose = jnp.array([[0.0, 0.0, 0.0], [10.0, 12.0, 1.1]], dtype=jnp.float32)

        base = compute_se2_relative_features(q_pose, k_pose, rbf=rbf, cutoff=50.0)
        shift = jnp.array([17.5, -23.0], dtype=jnp.float32)
        transformed = compute_se2_relative_features(
            _apply_rigid_se2(q_pose, 1.37, shift),
            _apply_rigid_se2(k_pose, 1.37, shift),
            rbf=rbf,
            cutoff=50.0,
        )
        np.testing.assert_allclose(np.asarray(transformed), np.asarray(base), rtol=1e-4, atol=1e-4)

    def test_self_pair_zero_distance_is_finite_with_finite_grad(self) -> None:
        """Identical query/key poses (r = 0) yield finite features and gradients."""
        rbf = GaussianBasis(num_basis=8, cutoff=50.0)
        poses = jnp.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.5]], dtype=jnp.float32)

        def loss_fn(p: jax.Array) -> jax.Array:
            return jnp.sum(compute_se2_relative_features(p, p, rbf=rbf, cutoff=50.0))

        val, grad = jax.value_and_grad(loss_fn)(poses)
        assert bool(jnp.isfinite(val))
        assert bool(jnp.all(jnp.isfinite(grad)))

    def test_strict_dtype_promotion_safe(self) -> None:
        """Cosine cutoff and SE(2) attention pass under strict numpy dtype promotion."""
        with jax.numpy_dtype_promotion("strict"):
            env = strict_cosine_cutoff(jnp.array([0.0, 25.0, 60.0], dtype=jnp.float32), 50.0)
            assert env.dtype == jnp.float32
            assert float(env[0]) == pytest.approx(1.0)
            assert float(env[2]) == pytest.approx(0.0)

            cfg = SE2PairBiasAttentionConfig(embed_dim=16, num_heads=4, num_rbf=8, cutoff=50.0)
            attn = SE2PairBiasAttention(cfg, rngs=nnx.Rngs(0))
            tokens = jnp.ones((1, 4, 16), dtype=jnp.float32)
            poses = jnp.zeros((4, 3), dtype=jnp.float32)
            out = attn(tokens, query_pose=poses)
            assert out.shape == (1, 4, 16)
            assert out.dtype == jnp.float32


class TestSE2PairBiasAttention:
    """Attention forward, zero-init, jit/vmap/grad, and inference_view determinism."""

    def test_zero_init_output_starts_at_zero_and_trains_under_grad(self) -> None:
        """Zero-initialized output projection starts neutral while gradients flow."""
        cfg = SE2PairBiasAttentionConfig(
            embed_dim=16, num_heads=4, num_rbf=8, cutoff=50.0, zero_init_output=True
        )
        attn = SE2PairBiasAttention(cfg, rngs=nnx.Rngs(0))
        q = jax.random.normal(jax.random.key(0), (1, 4, 16))
        poses = jax.random.normal(jax.random.key(1), (4, 3))

        init_out = attn(q, query_pose=poses)
        np.testing.assert_array_equal(np.asarray(init_out), np.zeros((1, 4, 16), dtype=np.float32))

        # Nonzero output projection -> non-zero gradients into pair_proj and q/k/v.
        attn.attn.out.kernel[...] = jnp.ones_like(attn.attn.out.kernel[...]) * 0.1

        def loss_fn(module: SE2PairBiasAttention) -> jax.Array:
            return jnp.sum(module(q, query_pose=poses) ** 2)

        grads = nnx.grad(loss_fn)(attn)
        assert float(jnp.max(jnp.abs(grads.pair_proj.kernel[...]))) > 0.0

    def test_jit_vmap_and_inference_view_determinism(self) -> None:
        """SE2PairBiasAttention composes with jit, vmap, and inference_view."""
        cfg = SE2PairBiasAttentionConfig(
            embed_dim=16,
            num_heads=4,
            num_rbf=8,
            cutoff=50.0,
            dropout_rate=0.2,
            zero_init_output=False,
        )
        attn = SE2PairBiasAttention(cfg, rngs=nnx.Rngs(2))
        q = jax.random.normal(jax.random.key(3), (1, 4, 16))
        poses = jax.random.normal(jax.random.key(4), (4, 3))

        eval_attn = inference_view(attn)
        out_a = jax.jit(lambda x, p: eval_attn(x, query_pose=p))(q, poses)
        out_b = jax.jit(lambda x, p: eval_attn(x, query_pose=p))(q, poses)
        np.testing.assert_array_equal(np.asarray(out_a), np.asarray(out_b))
        assert bool(jnp.all(jnp.isfinite(out_a)))

        batched_q = jnp.stack([q, q + 0.5], axis=0)
        batched_p = jnp.stack([poses, poses + 1.0], axis=0)
        batched_out = jax.vmap(lambda x, p: eval_attn(x, query_pose=p))(batched_q, batched_p)
        assert batched_out.shape == (2, 1, 4, 16)
