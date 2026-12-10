"""Tests for the ego state encoder."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from datarax.core import batch_ops
from datarax.core.element_batch import Element
from flax import nnx

from diffav.data.encoders import (
    EgoEncoder,
    EgoEncoderConfig,
)
from tests import support


class TestEgoEncoder:
    """Tests for ego state encoding."""

    @pytest.fixture()
    def encoder(self) -> EgoEncoder:
        """Create default ego encoder."""
        config = EgoEncoderConfig(embed_dim=64, mlp_hidden=128)
        return EgoEncoder(config, rngs=nnx.Rngs(0))

    @pytest.fixture()
    def sample_data(self) -> dict[str, Any]:
        """Sample data with 4 agents, first is SDC."""
        return {
            "stacked_history": support.seeded_normal(4, 128).astype(np.float32),
            "state/is_sdc": np.array([1, 0, 0, 0]),
            "state/all/valid": np.ones((4, 11), dtype=np.int64),
        }

    def test_output_shape(self, encoder: EgoEncoder, sample_data: dict[str, Any]) -> None:
        """Ego embedding is a 1D vector of embed_dim."""
        result = encoder.apply(Element(data=sample_data)).data
        assert "ego_emb" in result
        assert result["ego_emb"].shape == (64,)

    def test_gradient_flows(self, encoder: EgoEncoder, sample_data: dict[str, Any]) -> None:
        """Verify differentiability through EgoEncoder."""
        jnp_data = {k: jnp.array(v) for k, v in sample_data.items()}

        def loss_fn(model: EgoEncoder) -> jax.Array:
            result = model.apply(Element(data=jnp_data)).data
            return jnp.sum(result["ego_emb"])

        grads = nnx.grad(loss_fn)(encoder)
        has_nonzero = any(jnp.any(jnp.abs(g) > 0).item() for g in jax.tree.leaves(grads))
        assert has_nonzero

    def test_jit_compatible(self, encoder: EgoEncoder, sample_data: dict[str, Any]) -> None:
        """Encoder works under nnx.jit compilation."""
        jnp_data = {k: jnp.array(v) for k, v in sample_data.items()}

        @nnx.jit
        def jit_apply(model: EgoEncoder) -> dict[str, Any]:
            return model.apply(Element(data=jnp_data)).data

        result = jit_apply(encoder)
        assert result["ego_emb"].shape == (64,)
        assert jnp.isfinite(result["ego_emb"]).all()

    def test_deterministic_output(self, encoder: EgoEncoder, sample_data: dict[str, Any]) -> None:
        """Same input produces identical output across calls."""
        jnp_data = {k: jnp.array(v) for k, v in sample_data.items()}
        result1 = encoder.apply(Element(data=jnp_data)).data
        result2 = encoder.apply(Element(data=jnp_data)).data
        np.testing.assert_array_equal(
            np.asarray(result1["ego_emb"]),
            np.asarray(result2["ego_emb"]),
        )

    def test_state_passthrough(self, encoder: EgoEncoder, sample_data: dict[str, Any]) -> None:
        """Element state is passed through unchanged."""
        state = {"counter": 42}
        out = encoder.apply(Element(data=sample_data, state=state))
        assert out.state == state

    def test_batch_call(self, encoder: EgoEncoder) -> None:
        """Operator __call__ works with datarax Batch."""
        data = {
            "stacked_history": jnp.ones((2, 4, 128)),
            "state/is_sdc": jnp.broadcast_to(jnp.array([1, 0, 0, 0]), (2, 4)),
            "state/all/valid": jnp.ones((2, 4, 11), dtype=jnp.int64),
        }
        batch = batch_ops.from_arrays(data)
        result = encoder(batch)
        assert result.batch_size == 2
        assert result.data["ego_emb"].shape == (2, 64)
        assert jnp.isfinite(result.data["ego_emb"]).all()
