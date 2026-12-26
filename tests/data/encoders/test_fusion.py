"""Tests for cross-modal scene fusion."""

from __future__ import annotations

from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from datarax.core import batch_ops
from datarax.core.element_batch import Element
from flax import nnx

from diffav.core.types import FusionStrategy
from diffav.data.encoders import (
    SceneFusionConfig,
    SceneFusionOperator,
)


class TestSceneFusionOperator:
    """Tests for cross-modal scene fusion."""

    @pytest.fixture()
    def sample_data(self) -> dict[str, Any]:
        """Multi-modality embeddings as fusion input."""
        return {
            "agent_emb": jnp.ones((8, 64)),
            "ego_emb": jnp.ones((64,)),
            "map_emb": jnp.ones((16, 64)),
        }

    def _make_operator(
        self,
        strategy: FusionStrategy = FusionStrategy.CROSS_ATTENTION,
    ) -> SceneFusionOperator:
        """Create fusion operator with given strategy."""
        config = SceneFusionConfig(
            input_fields=["agent_emb", "ego_emb", "map_emb"],
            output_fields=["scene_embedding"],
            embed_dim=64,
            fusion_strategy=strategy,
            num_heads=4,
        )
        return SceneFusionOperator(config, rngs=nnx.Rngs(0))

    def test_cross_attention_output_shape(self, sample_data: dict[str, Any]) -> None:
        """Cross-attention produces scene_embedding with correct total tokens."""
        op = self._make_operator(FusionStrategy.CROSS_ATTENTION)
        result = op.apply(Element(data=sample_data)).data
        assert "scene_embedding" in result
        # 8 agents + 1 ego + 16 map = 25 tokens
        assert result["scene_embedding"].shape == (25, 64)

    def test_early_fusion_output_shape(self, sample_data: dict[str, Any]) -> None:
        """Early fusion produces scene_embedding with correct total tokens."""
        op = self._make_operator(FusionStrategy.EARLY)
        result = op.apply(Element(data=sample_data)).data
        assert "scene_embedding" in result
        assert result["scene_embedding"].shape == (25, 64)

    def test_additive_fusion_output_shape(self, sample_data: dict[str, Any]) -> None:
        """Additive fusion produces scene_embedding with correct total tokens."""
        op = self._make_operator(FusionStrategy.ADDITIVE)
        result = op.apply(Element(data=sample_data)).data
        assert "scene_embedding" in result
        assert result["scene_embedding"].shape == (25, 64)

    def test_invalid_strategy_raises(self) -> None:
        """Invalid fusion strategy raises ValueError."""
        with pytest.raises(ValueError, match="is not a valid FusionStrategy"):
            SceneFusionConfig(
                input_fields=["a"],
                output_fields=["b"],
                fusion_strategy=cast(Any, "invalid"),
            )

    def test_validity_fields_must_be_parallel_to_input_fields(self) -> None:
        """A validity_fields list shorter than input_fields raises."""
        with pytest.raises(ValueError, match="validity_fields"):
            SceneFusionConfig(
                input_fields=["agent_emb", "map_emb"],
                output_fields=["scene_embedding"],
                validity_fields=("agent_token_valid",),
            )

    def test_gradient_flows_cross_attention(self, sample_data: dict[str, Any]) -> None:
        """Verify differentiability through cross-attention fusion."""
        op = self._make_operator(FusionStrategy.CROSS_ATTENTION)

        def loss_fn(model: SceneFusionOperator) -> jax.Array:
            result = model.apply(Element(data=sample_data)).data
            return jnp.sum(result["scene_embedding"])

        grads = nnx.grad(loss_fn)(op)
        has_nonzero = any(jnp.any(jnp.abs(g) > 0).item() for g in jax.tree.leaves(grads))
        assert has_nonzero

    def test_gradient_flows_early(self, sample_data: dict[str, Any]) -> None:
        """Verify differentiability through early fusion."""
        op = self._make_operator(FusionStrategy.EARLY)

        def loss_fn(model: SceneFusionOperator) -> jax.Array:
            result = model.apply(Element(data=sample_data)).data
            return jnp.sum(result["scene_embedding"])

        grads = nnx.grad(loss_fn)(op)
        has_nonzero = any(jnp.any(jnp.abs(g) > 0).item() for g in jax.tree.leaves(grads))
        assert has_nonzero

    def test_jit_compatible(self, sample_data: dict[str, Any]) -> None:
        """Fusion operator works under nnx.jit compilation."""
        op = self._make_operator(FusionStrategy.CROSS_ATTENTION)

        @nnx.jit
        def jit_apply(model: SceneFusionOperator) -> dict[str, Any]:
            return model.apply(Element(data=sample_data)).data

        result = jit_apply(op)
        assert result["scene_embedding"].shape == (25, 64)
        assert jnp.isfinite(result["scene_embedding"]).all()

    def test_deterministic_output(self, sample_data: dict[str, Any]) -> None:
        """Same input produces identical output across calls."""
        op = self._make_operator(FusionStrategy.CROSS_ATTENTION)
        result1 = op.apply(Element(data=sample_data)).data
        result2 = op.apply(Element(data=sample_data)).data
        np.testing.assert_array_equal(
            np.asarray(result1["scene_embedding"]),
            np.asarray(result2["scene_embedding"]),
        )

    def test_state_passthrough(self, sample_data: dict[str, Any]) -> None:
        """Element state is passed through unchanged."""
        op = self._make_operator(FusionStrategy.EARLY)
        state = {"counter": 42}
        out = op.apply(Element(data=sample_data, state=state))
        assert out.state == state

    def test_preserves_input_fields(self, sample_data: dict[str, Any]) -> None:
        """Original modality embeddings are preserved in output."""
        op = self._make_operator(FusionStrategy.ADDITIVE)
        result = op.apply(Element(data=sample_data)).data
        assert jnp.array_equal(result["agent_emb"], sample_data["agent_emb"])
        assert jnp.array_equal(result["ego_emb"], sample_data["ego_emb"])
        assert jnp.array_equal(result["map_emb"], sample_data["map_emb"])

    def test_batch_call(self, sample_data: dict[str, Any]) -> None:
        """Operator __call__ works with datarax Batch."""
        op = self._make_operator(FusionStrategy.CROSS_ATTENTION)
        batch = batch_ops.from_arrays({k: jnp.stack([v, v]) for k, v in sample_data.items()})
        result = op(batch)
        assert result.batch_size == 2
        assert result.data["scene_embedding"].shape == (2, 25, 64)
        assert jnp.isfinite(result.data["scene_embedding"]).all()

    def test_batch_call_all_strategies(self, sample_data: dict[str, Any]) -> None:
        """Batch __call__ works for all fusion strategies."""
        batch = batch_ops.from_arrays({k: jnp.stack([v, v]) for k, v in sample_data.items()})
        for strategy in (
            FusionStrategy.CROSS_ATTENTION,
            FusionStrategy.EARLY,
            FusionStrategy.ADDITIVE,
        ):
            op = self._make_operator(strategy)
            result = op(batch)
            assert result.batch_size == 2
            assert result.data["scene_embedding"].shape == (2, 25, 64)

    def test_pad_to_even_and_se2_pose_fields(self, sample_data: dict[str, Any]) -> None:
        """pad_to_even turns odd 25 tokens into 26 with zero-masked tail and emits poses."""
        config = SceneFusionConfig(
            input_fields=["agent_emb", "ego_emb", "map_emb"],
            output_fields=["scene_embedding"],
            validity_fields=("agent_token_valid", "ego_token_valid", "map_token_valid"),
            pose_fields=("agent_token_pose", "ego_token_pose", "map_token_pose"),
            embed_dim=64,
            fusion_strategy=FusionStrategy.CROSS_ATTENTION,
            num_heads=4,
            pad_to_even=True,
        )
        op = SceneFusionOperator(config, rngs=nnx.Rngs(0))
        data = {
            **sample_data,
            "agent_token_valid": jnp.ones((8,), dtype=bool),
            "ego_token_valid": jnp.ones((1,), dtype=bool),
            "map_token_valid": jnp.ones((16,), dtype=bool),
            "agent_token_pose": jnp.zeros((8, 3), dtype=jnp.float32),
            "ego_token_pose": jnp.zeros((1, 3), dtype=jnp.float32),
            "map_token_pose": jnp.ones((16, 3), dtype=jnp.float32),
        }
        out = op.apply(Element(data=data)).data
        assert out["scene_embedding"].shape == (26, 64)
        assert out["scene_token_valid"].shape == (26,)
        assert out["scene_token_pose"].shape == (26, 3)
        assert not bool(out["scene_token_valid"][-1])
        np.testing.assert_array_equal(
            np.asarray(out["scene_embedding"][-1]), np.zeros((64,), dtype=np.float32)
        )
