"""Tests for the VectorNet-style map encoder."""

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
    MapEncoder,
    MapEncoderConfig,
)
from tests import support


@pytest.mark.slow
class TestMapEncoder:
    """Tests for VectorNet-style map encoding."""

    @pytest.fixture()
    def encoder(self) -> MapEncoder:
        """Create map encoder with small dimensions for testing."""
        config = MapEncoderConfig(
            embed_dim=64,
            num_egnn_layers=2,
            max_polylines=16,
        )
        return MapEncoder(config, rngs=nnx.Rngs(0))

    @pytest.fixture()
    def sample_data(self) -> dict[str, Any]:
        """Roadgraph with 100 points across 10 polylines."""
        n_points = 100
        return {
            "roadgraph_samples/xyz": support.seeded_normal(n_points, 3).astype(np.float32),
            "roadgraph_samples/type": np.ones((n_points, 1), dtype=np.int64),
            "roadgraph_samples/id": np.repeat(np.arange(10), 10).reshape(-1, 1),
            "roadgraph_samples/valid": np.ones((n_points, 1), dtype=np.int64),
            "roadgraph_samples/dir": support.seeded_normal(n_points, 3).astype(np.float32),
        }

    def test_output_shape(self, encoder: MapEncoder, sample_data: dict[str, Any]) -> None:
        """Map embeddings have shape [max_polylines, embed_dim] and emit poses."""
        result = encoder.apply(Element(data=sample_data)).data
        assert "map_emb" in result
        assert result["map_emb"].shape == (16, 64)
        assert result["map_token_pose"].shape == (16, 3)
        assert bool(jnp.all(jnp.isfinite(result["map_token_pose"])))

    def test_gradient_flows(self, encoder: MapEncoder, sample_data: dict[str, Any]) -> None:
        """Verify differentiability through MapEncoder."""
        jnp_data = {k: jnp.array(v) for k, v in sample_data.items()}

        def loss_fn(model: MapEncoder) -> jax.Array:
            result = model.apply(Element(data=jnp_data)).data
            return jnp.sum(result["map_emb"])

        grads = nnx.grad(loss_fn)(encoder)
        has_nonzero = any(jnp.any(jnp.abs(g) > 0).item() for g in jax.tree.leaves(grads))
        assert has_nonzero

    def test_invalid_points_masked(self, encoder: MapEncoder, sample_data: dict[str, Any]) -> None:
        """Invalid roadgraph points should not contribute."""
        sample_data["roadgraph_samples/valid"] = np.zeros_like(
            sample_data["roadgraph_samples/valid"]
        )
        result = encoder.apply(Element(data=sample_data)).data
        assert "map_emb" in result
        assert result["map_emb"].shape == (16, 64)

    def test_jit_compatible(self, encoder: MapEncoder, sample_data: dict[str, Any]) -> None:
        """Encoder works under nnx.jit compilation."""
        jnp_data = {k: jnp.array(v) for k, v in sample_data.items()}

        @nnx.jit
        def jit_apply(model: MapEncoder) -> dict[str, Any]:
            return model.apply(Element(data=jnp_data)).data

        result = jit_apply(encoder)
        assert result["map_emb"].shape == (16, 64)
        assert jnp.isfinite(result["map_emb"]).all()

    def test_deterministic_output(self, encoder: MapEncoder, sample_data: dict[str, Any]) -> None:
        """Same input produces identical output across calls."""
        jnp_data = {k: jnp.array(v) for k, v in sample_data.items()}
        result1 = encoder.apply(Element(data=jnp_data)).data
        result2 = encoder.apply(Element(data=jnp_data)).data
        np.testing.assert_array_equal(
            np.asarray(result1["map_emb"]),
            np.asarray(result2["map_emb"]),
        )

    def test_state_passthrough(self, encoder: MapEncoder, sample_data: dict[str, Any]) -> None:
        """Element state is passed through unchanged."""
        state = {"counter": 42}
        out = encoder.apply(Element(data=sample_data, state=state))
        assert out.state == state

    def test_batch_call(self, encoder: MapEncoder) -> None:
        """Operator __call__ works with datarax Batch."""
        n_points = 100
        data = {
            "roadgraph_samples/xyz": jnp.zeros((2, n_points, 3)),
            "roadgraph_samples/type": jnp.ones((2, n_points, 1), dtype=jnp.int32),
            "roadgraph_samples/id": jnp.broadcast_to(
                jnp.repeat(jnp.arange(10), 10).reshape(1, -1, 1), (2, n_points, 1)
            ),
            "roadgraph_samples/valid": jnp.ones((2, n_points, 1), dtype=jnp.int32),
            "roadgraph_samples/dir": jnp.zeros((2, n_points, 3)),
        }
        batch = batch_ops.from_arrays(data)
        result = encoder(batch)
        assert result.batch_size == 2
        assert result.data["map_emb"].shape == (2, 16, 64)

    @staticmethod
    def _roadgraph_with_ids(ids: np.ndarray, valid: np.ndarray | None = None) -> dict[str, Any]:
        """Build a deterministic roadgraph dict for the given per-point polyline IDs."""
        n_points = ids.shape[0]
        rng = np.random.default_rng(42)
        if valid is None:
            valid = np.ones((n_points, 1), dtype=np.int64)
        return {
            "roadgraph_samples/xyz": rng.normal(size=(n_points, 3)).astype(np.float32),
            "roadgraph_samples/type": np.ones((n_points, 1), dtype=np.int64),
            "roadgraph_samples/id": ids.reshape(-1, 1).astype(np.int64),
            "roadgraph_samples/valid": valid,
            "roadgraph_samples/dir": rng.normal(size=(n_points, 3)).astype(np.float32),
        }

    def test_sparse_wod_ids_match_dense_relabeling(self, encoder: MapEncoder) -> None:
        """Arbitrary WOD polyline IDs pool identically to their dense relabeling."""
        sparse_ids = np.repeat(np.array([7, 1234, 20905, 99999, 1500011, 2000000]), 10)
        dense_ids = np.repeat(np.arange(6), 10)
        sparse_data = self._roadgraph_with_ids(sparse_ids)
        dense_data = self._roadgraph_with_ids(dense_ids)
        sparse_result = encoder.apply(Element(data=sparse_data)).data
        dense_result = encoder.apply(Element(data=dense_data)).data
        np.testing.assert_allclose(
            sparse_result["map_emb"],
            dense_result["map_emb"],
            rtol=1e-6,
            atol=1e-6,
        )

    def test_excess_polylines_keep_nearest_to_ego(self) -> None:
        """More unique polylines than slots keeps the nearest polylines to ego."""
        config = MapEncoderConfig(embed_dim=64, num_egnn_layers=2, max_polylines=4)
        encoder = MapEncoder(config, rngs=nnx.Rngs(0))
        # Polylines 0, 1 are far away (100 m, 200 m); polylines 2..5 are near origin (1..4 m).
        ids = np.repeat(np.arange(6), 10)
        full_data = self._roadgraph_with_ids(ids)
        radii = np.repeat(np.array([100.0, 200.0, 4.0, 3.0, 2.0, 1.0], dtype=np.float32), 10)
        xyz = np.zeros((60, 3), dtype=np.float32)
        xyz[:, 0] = radii
        full_data["roadgraph_samples/xyz"] = xyz

        kept_valid = (ids >= 2).astype(np.int64).reshape(-1, 1)
        kept_data = {**full_data, "roadgraph_samples/valid": kept_valid}
        full_result = encoder.apply(Element(data=full_data)).data
        kept_result = encoder.apply(Element(data=kept_data)).data
        np.testing.assert_allclose(
            full_result["map_emb"],
            kept_result["map_emb"],
            rtol=1e-5,
            atol=1e-5,
        )
        # Nearest 4 polylines have x-centroids 1, 2, 3, 4 m (far 100 m / 200 m dropped).
        np.testing.assert_allclose(
            np.asarray(full_result["map_token_pose"][:, 0]),
            np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
            atol=1e-5,
        )

    def test_padding_rows_do_not_affect_embeddings(self, encoder: MapEncoder) -> None:
        """WOD padding rows (valid=0, id=-1) contribute nothing, whatever they hold."""
        ids = np.concatenate([np.repeat(np.arange(3), 10), np.full(20, -1)])
        valid = (ids >= 0).astype(np.int64).reshape(-1, 1)
        clean_data = self._roadgraph_with_ids(ids, valid=valid)
        garbage_ids = ids.copy()
        garbage_ids[30:] = np.array([2] * 10 + [12345] * 10)
        garbage_data = {
            **self._roadgraph_with_ids(garbage_ids, valid=valid),
            "roadgraph_samples/xyz": clean_data["roadgraph_samples/xyz"],
            "roadgraph_samples/dir": clean_data["roadgraph_samples/dir"],
        }
        clean_result = encoder.apply(Element(data=clean_data)).data
        garbage_result = encoder.apply(Element(data=garbage_data)).data
        np.testing.assert_allclose(
            clean_result["map_emb"],
            garbage_result["map_emb"],
            rtol=1e-6,
            atol=1e-6,
        )
