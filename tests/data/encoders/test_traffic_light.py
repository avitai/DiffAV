"""Tests for the WOD traffic-light state encoder."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from datarax.core import batch_ops
from datarax.core.element_batch import Element
from flax import nnx

from diffav.core.constants import (
    TRAFFIC_LIGHT_EMBEDDING,
    TRAFFIC_LIGHT_STATE,
    TRAFFIC_LIGHT_TOKEN_POSE,
    TRAFFIC_LIGHT_TOKEN_VALID,
    TRAFFIC_LIGHT_VALID,
    TRAFFIC_LIGHT_X,
    TRAFFIC_LIGHT_Y,
)
from diffav.data.encoders.traffic_light import (
    TrafficLightEncoder,
    TrafficLightEncoderConfig,
)


def _tl_data() -> dict[str, np.ndarray]:
    """Synthetic 91-step traffic-light dict with 3 valid signals at step 10."""
    valid = np.zeros((91, 16), dtype=np.int64)
    valid[10, :3] = 1
    state = np.zeros((91, 16), dtype=np.int64)
    state[10, :3] = np.array([1, 4, 6])
    x = np.zeros((91, 16), dtype=np.float32)
    y = np.zeros((91, 16), dtype=np.float32)
    x[10, :3] = np.array([10.0, 25.0, -5.0])
    y[10, :3] = np.array([2.0, -1.5, 4.0])
    return {
        TRAFFIC_LIGHT_X: x,
        TRAFFIC_LIGHT_Y: y,
        TRAFFIC_LIGHT_STATE: state,
        TRAFFIC_LIGHT_VALID: valid,
    }


class TestTrafficLightEncoder:
    """Traffic-light tokenization, padding isolation, missing-key fallback, and jit/grad."""

    def test_output_shapes_validity_and_padding_zeroed(self) -> None:
        """Valid signals produce non-zero embeddings and poses; invalid slots stay zero."""
        encoder = TrafficLightEncoder(
            TrafficLightEncoderConfig(embed_dim=32, max_signals=16), rngs=nnx.Rngs(0)
        )
        out = encoder.apply(Element(data=_tl_data())).data
        assert out[TRAFFIC_LIGHT_EMBEDDING].shape == (16, 32)
        assert out[TRAFFIC_LIGHT_TOKEN_VALID].shape == (16,)
        assert out[TRAFFIC_LIGHT_TOKEN_POSE].shape == (16, 3)
        assert np.array_equal(
            np.asarray(out[TRAFFIC_LIGHT_TOKEN_VALID][:3]), np.array([True, True, True])
        )
        assert not bool(jnp.any(out[TRAFFIC_LIGHT_TOKEN_VALID][3:]))
        np.testing.assert_array_equal(
            np.asarray(out[TRAFFIC_LIGHT_EMBEDDING][3:]),
            np.zeros((13, 32), dtype=np.float32),
        )
        np.testing.assert_allclose(
            np.asarray(out[TRAFFIC_LIGHT_TOKEN_POSE][0]),
            np.array([10.0, 2.0, 0.0], dtype=np.float32),
        )

    def test_missing_keys_emit_all_invalid_zeros(self) -> None:
        """Synthetic records without traffic-light keys emit all-invalid zero tokens."""
        encoder = TrafficLightEncoder(
            TrafficLightEncoderConfig(embed_dim=16, max_signals=8), rngs=nnx.Rngs(0)
        )
        out = encoder.apply(Element(data={})).data
        assert out[TRAFFIC_LIGHT_EMBEDDING].shape == (8, 16)
        assert not bool(jnp.any(out[TRAFFIC_LIGHT_TOKEN_VALID]))
        np.testing.assert_array_equal(
            np.asarray(out[TRAFFIC_LIGHT_EMBEDDING]), np.zeros((8, 16), dtype=np.float32)
        )

    def test_jit_grad_and_batch_compatible(self) -> None:
        """Encoder composes with nnx.jit, nnx.grad, and datarax Batch."""
        encoder = TrafficLightEncoder(
            TrafficLightEncoderConfig(embed_dim=16, max_signals=16), rngs=nnx.Rngs(1)
        )
        jnp_data = {k: jnp.asarray(v) for k, v in _tl_data().items()}

        @nnx.jit
        def forward(mod: TrafficLightEncoder) -> jax.Array:
            return mod.apply(Element(data=jnp_data)).data[TRAFFIC_LIGHT_EMBEDDING]

        emb = forward(encoder)
        assert bool(jnp.all(jnp.isfinite(emb)))

        grads = nnx.grad(lambda mod: jnp.sum(forward(mod) ** 2))(encoder)
        assert any(bool(jnp.any(jnp.abs(g) > 0)) for g in jax.tree.leaves(grads))

        batched = jax.tree.map(lambda x: jnp.stack([x, x], axis=0), jnp_data)
        res = encoder(batch_ops.from_arrays(batched))
        assert res.data[TRAFFIC_LIGHT_EMBEDDING].shape == (2, 16, 16)
