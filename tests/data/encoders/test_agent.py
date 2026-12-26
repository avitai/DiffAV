"""Tests for the agent state encoder."""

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
    AgentEncoder,
    AgentEncoderConfig,
)
from tests import support


class TestAgentEncoder:
    """Tests for agent state encoding."""

    @pytest.fixture()
    def encoder(self) -> AgentEncoder:
        """Create default agent encoder."""
        config = AgentEncoderConfig(embed_dim=64, num_heads=4, mlp_hidden=128)
        return AgentEncoder(config, rngs=nnx.Rngs(0))

    @pytest.fixture()
    def sample_data(self) -> dict[str, Any]:
        """Sample data with 8 agents, all valid."""
        num_agents = 8
        history = 11
        return {
            "stacked_history": support.seeded_normal(num_agents, 128).astype(np.float32),
            "state/all/valid": np.ones((num_agents, history), dtype=np.int64),
        }

    def test_output_shape(self, encoder: AgentEncoder, sample_data: dict[str, Any]) -> None:
        """Agent embeddings have correct shape [num_agents, embed_dim]."""
        result = encoder.apply(Element(data=sample_data)).data
        assert "agent_emb" in result
        assert result["agent_emb"].shape == (8, 64)

    def test_gradient_flows(self, encoder: AgentEncoder, sample_data: dict[str, Any]) -> None:
        """Verify differentiability through AgentEncoder."""
        jnp_data = {k: jnp.array(v) for k, v in sample_data.items()}

        def loss_fn(model: AgentEncoder) -> jax.Array:
            result = model.apply(Element(data=jnp_data)).data
            return jnp.sum(result["agent_emb"])

        grads = nnx.grad(loss_fn)(encoder)
        has_nonzero = any(jnp.any(jnp.abs(g) > 0).item() for g in jax.tree.leaves(grads))
        assert has_nonzero

    def test_masked_agents_zero(self, encoder: AgentEncoder, sample_data: dict[str, Any]) -> None:
        """Invalid agents should produce zero embeddings."""
        sample_data["state/all/valid"] = np.zeros_like(sample_data["state/all/valid"])
        result = encoder.apply(Element(data=sample_data)).data
        assert np.allclose(result["agent_emb"], 0.0, atol=1e-6)

    def test_padded_agent_slots_do_not_leak_into_valid_agents(self, encoder: AgentEncoder) -> None:
        """Perturbing padded agent rows produces 0.0 shift on valid agent embeddings."""
        encoder.eval()
        num_agents, history = 4, 11
        valid = np.zeros((num_agents, history), dtype=np.int64)
        valid[0, :] = 1
        base_hist = support.seeded_normal(num_agents, 128).astype(np.float32)
        base_hist[1:] = 0.0
        perturbed_hist = base_hist.copy()
        perturbed_hist[1:] = 50.0

        out_base = encoder.apply_deterministic(
            Element(
                data={"stacked_history": jnp.array(base_hist), "state/all/valid": jnp.array(valid)}
            )
        ).data["agent_emb"]
        out_pert = encoder.apply_deterministic(
            Element(
                data={
                    "stacked_history": jnp.array(perturbed_hist),
                    "state/all/valid": jnp.array(valid),
                }
            )
        ).data["agent_emb"]
        np.testing.assert_array_equal(np.asarray(out_base[0]), np.asarray(out_pert[0]))
        np.testing.assert_array_equal(np.asarray(out_pert[1:]), np.zeros((3, 64), dtype=np.float32))

    def test_jit_compatible(self, encoder: AgentEncoder, sample_data: dict[str, Any]) -> None:
        """Encoder works under nnx.jit compilation."""
        jnp_data = {k: jnp.array(v) for k, v in sample_data.items()}

        @nnx.jit
        def jit_apply(model: AgentEncoder) -> dict[str, Any]:
            return model.apply(Element(data=jnp_data)).data

        result = jit_apply(encoder)
        assert result["agent_emb"].shape == (8, 64)
        assert jnp.isfinite(result["agent_emb"]).all()

    def test_deterministic_output(self, encoder: AgentEncoder, sample_data: dict[str, Any]) -> None:
        """Same input produces identical output across calls."""
        jnp_data = {k: jnp.array(v) for k, v in sample_data.items()}
        result1 = encoder.apply(Element(data=jnp_data)).data
        result2 = encoder.apply(Element(data=jnp_data)).data
        np.testing.assert_array_equal(
            np.asarray(result1["agent_emb"]),
            np.asarray(result2["agent_emb"]),
        )

    def test_deterministic_attribute_toggles(self, encoder: AgentEncoder) -> None:
        """``train()``/``eval()`` flip the inner attention block's ``deterministic`` flag."""
        assert encoder.temporal_attn.attention.deterministic is False
        encoder.eval()
        assert encoder.temporal_attn.attention.deterministic is True
        encoder.train()
        assert encoder.temporal_attn.attention.deterministic is False

    def test_dropout_noop_at_zero_rate(self, sample_data: dict[str, Any]) -> None:
        """At the default rate 0.0, train and eval modes are identical."""
        enc = AgentEncoder(
            AgentEncoderConfig(embed_dim=64, num_heads=4, mlp_hidden=128, dropout_rate=0.0),
            rngs=nnx.Rngs(0),
        )
        jnp_data = {k: jnp.array(v) for k, v in sample_data.items()}
        enc.train()
        train_out = enc.apply(Element(data=jnp_data)).data
        enc.eval()
        eval_out = enc.apply_deterministic(Element(data=jnp_data)).data
        np.testing.assert_array_equal(
            np.asarray(train_out["agent_emb"]),
            np.asarray(eval_out["agent_emb"]),
        )

    def test_dropout_active_in_train_mode_and_requires_key(
        self, sample_data: dict[str, Any]
    ) -> None:
        """With rate > 0, train mode needs an explicit key; eval mode is deterministic."""
        enc = AgentEncoder(
            AgentEncoderConfig(embed_dim=64, num_heads=4, mlp_hidden=128, dropout_rate=0.5),
            rngs=nnx.Rngs(0),
        )
        jnp_data = {k: jnp.array(v) for k, v in sample_data.items()}
        enc.train()
        with pytest.raises(ValueError, match="AgentEncoder"):
            enc.apply(Element(data=jnp_data))
        first = enc.apply(Element(data=jnp_data), key=jax.random.key(0)).data
        second = enc.apply(Element(data=jnp_data), key=jax.random.key(1)).data
        enc.eval()
        det_a = enc.apply_deterministic(Element(data=jnp_data)).data
        det_b = enc.apply_deterministic(Element(data=jnp_data)).data
        assert not jnp.allclose(first["agent_emb"], second["agent_emb"])
        assert not jnp.allclose(first["agent_emb"], det_a["agent_emb"])
        np.testing.assert_array_equal(
            np.asarray(det_a["agent_emb"]), np.asarray(det_b["agent_emb"])
        )

    def test_partial_valid_step_nan_does_not_poison_agent_embeddings(self) -> None:
        """An invalid history step containing NaN never poisons valid agents' embeddings."""
        enc = AgentEncoder(
            AgentEncoderConfig(embed_dim=16, num_heads=2, mlp_hidden=28, dropout_rate=0.0),
            rngs=nnx.Rngs(0),
        )
        history = jnp.zeros((2, 28), dtype=jnp.float32).at[0, 0].set(jnp.nan)
        valid = jnp.array([[0.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]], dtype=jnp.float32)
        out = enc.apply(Element(data={"stacked_history": history, "state/all/valid": valid})).data
        assert bool(jnp.all(jnp.isfinite(out["agent_emb"])))

    def test_dropout_train_mode_differentiable_under_jit(self, sample_data: dict[str, Any]) -> None:
        """Gradients flow through the encoder in train mode under ``nnx.jit`` with explicit key."""
        enc = AgentEncoder(
            AgentEncoderConfig(embed_dim=64, num_heads=4, mlp_hidden=128, dropout_rate=0.5),
            rngs=nnx.Rngs(0),
        )
        enc.train()
        jnp_data = {k: jnp.array(v) for k, v in sample_data.items()}

        @nnx.jit
        def loss_fn(model: AgentEncoder, key: jax.Array) -> jax.Array:
            result = model.apply(Element(data=jnp_data), key=key).data
            return jnp.sum(result["agent_emb"])

        grads = nnx.grad(loss_fn)(enc, jax.random.key(7))
        assert any(jnp.any(jnp.abs(g) > 0).item() for g in jax.tree.leaves(grads))

    def test_state_passthrough(self, encoder: AgentEncoder, sample_data: dict[str, Any]) -> None:
        """Element state is passed through unchanged."""
        state = {"counter": 42}
        out = encoder.apply(Element(data=sample_data, state=state))
        assert out.state == state

    def test_batch_call(self, encoder: AgentEncoder) -> None:
        """Operator __call__ works with datarax Batch."""
        num_agents = 4
        data = {
            "stacked_history": jnp.ones((2, num_agents, 128)),
            "state/all/valid": jnp.ones((2, num_agents, 11), dtype=jnp.int32),
        }
        batch = batch_ops.from_arrays(data)
        result = encoder(batch)
        assert result.batch_size == 2
        assert result.data["agent_emb"].shape == (2, num_agents, 64)
        assert jnp.isfinite(result.data["agent_emb"]).all()

    def test_future_only_agent_not_marked_valid_from_future_steps(self) -> None:
        """An agent invalid across all 11 history steps is masked out even if valid in future."""
        enc = AgentEncoder(
            AgentEncoderConfig(embed_dim=16, num_heads=2, mlp_hidden=22, dropout_rate=0.0),
            rngs=nnx.Rngs(0),
        )
        valid = np.zeros((2, 91), dtype=np.int64)
        valid[0, :11] = 1  # valid in history
        valid[1, 20:40] = 1  # future-only: must NOT leak into agent_token_valid
        data = {
            "stacked_history": jnp.ones((2, 22), dtype=jnp.float32),
            "state/all/valid": jnp.asarray(valid),
        }
        out = enc.apply(Element(data=data)).data
        assert bool(out["agent_token_valid"][0])
        assert not bool(out["agent_token_valid"][1])
        assert bool(jnp.all(out["agent_emb"][1] == 0.0))

    def test_rich_kinematic_type_and_pose_emission(self) -> None:
        """Rich velocity/yaw/dims/type features affect valid embeddings and emit poses."""
        enc = AgentEncoder(
            AgentEncoderConfig(embed_dim=16, num_heads=2, mlp_hidden=22, dropout_rate=0.0),
            rngs=nnx.Rngs(3),
        )
        base: dict[str, Any] = {
            "stacked_history": jnp.ones((2, 22), dtype=jnp.float32),
            "state/all/valid": jnp.ones((2, 11), dtype=jnp.int32),
            "state/all/x": jnp.full((2, 11), 5.0, dtype=jnp.float32),
            "state/all/y": jnp.full((2, 11), -2.0, dtype=jnp.float32),
            "state/all/bbox_yaw": jnp.full((2, 11), 0.4, dtype=jnp.float32),
            "state/all/velocity_x": jnp.full((2, 11), 8.0, dtype=jnp.float32),
            "state/all/velocity_y": jnp.zeros((2, 11), dtype=jnp.float32),
            "state/all/length": jnp.full((2, 11), 4.5, dtype=jnp.float32),
            "state/all/width": jnp.full((2, 11), 2.0, dtype=jnp.float32),
            "state/type": jnp.array([1, 2], dtype=jnp.int32),
        }
        out_a = enc.apply(Element(data=base)).data
        assert out_a["agent_token_pose"].shape == (2, 3)
        np.testing.assert_allclose(
            np.asarray(out_a["agent_token_pose"][0]),
            np.array([5.0, -2.0, 0.4], dtype=jnp.float32),
            atol=1e-5,
        )
        # Changing agent type changes embedding cleanly.
        alt = {**base, "state/type": jnp.array([3, 2], dtype=jnp.int32)}
        out_b = enc.apply(Element(data=alt)).data
        assert not bool(jnp.allclose(out_a["agent_emb"][0], out_b["agent_emb"][0]))
