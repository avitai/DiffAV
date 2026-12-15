"""VectorNet-style hierarchical map encoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from artifex.generative_models.core.layers.egnn import EGNNLayer
from datarax.core.config import OperatorConfig
from datarax.core.element_batch import Element
from datarax.core.operator import OperatorModule
from flax import nnx
from substrax.math import safe_norm

from diffav.core.constants import (
    MAP_EMBEDDING,
    MAP_TOKEN_VALID,
    ROADGRAPH_DIR,
    ROADGRAPH_ID,
    ROADGRAPH_TYPE,
    ROADGRAPH_VALID,
    ROADGRAPH_XYZ,
)
from diffav.data.encoders._dropout import (
    enable_dropout_stream_if_needed,
    resolve_dropout_key,
)


_POINT_FEATURE_DIM = 7


@dataclass(frozen=True, slots=True, kw_only=True)
class MapEncoderConfig(OperatorConfig):
    """Configuration for VectorNet-style map encoding.

    Attributes:
        embed_dim: Output embedding dimension.
        num_egnn_layers: Number of EGNN message-passing layers.
        polyline_mlp_hidden: Hidden dim for polyline subgraph MLP.
        max_polylines: Fixed number of polyline slots (for JIT).
        edge_radius: Max distance for EGNN edge construction (meters).
        dropout_rate: Dropout rate.
    """

    embed_dim: int = 256
    num_egnn_layers: int = 3
    polyline_mlp_hidden: int = 128
    max_polylines: int = 256
    edge_radius: float = 50.0
    dropout_rate: float = 0.0

    def __post_init__(self) -> None:
        """Configure the datarax dropout stream when ``dropout_rate > 0``."""
        enable_dropout_stream_if_needed(self, self.dropout_rate)
        super(MapEncoderConfig, self).__post_init__()


class MapEncoder(OperatorModule):
    """VectorNet-style hierarchical map encoding.

    Stage 1 (subgraph): Groups roadgraph points by polyline ID, encodes
    each via MLP, and mean-pools per polyline. Raw WOD polyline IDs are
    arbitrary, so they are densely re-indexed by rank; pooling uses a
    one-hot matmul (JIT-compatible and deterministic on GPU). When a scene
    has more unique polylines than ``max_polylines``, the smallest IDs are
    kept.

    Stage 2 (global): Builds proximity graph over polyline centroids
    and runs EGNNLayer for equivariant message passing.

    Output: Per-polyline embeddings ``[max_polylines, embed_dim]``.
    """

    def __init__(
        self,
        config: MapEncoderConfig,
        *,
        rngs: nnx.Rngs,
        name: str | None = None,
    ) -> None:
        """Initialize map encoder.

        Args:
            config: Encoder configuration.
            rngs: Flax NNX RNGs.
            name: Module name.
        """
        super().__init__(config, rngs=rngs, name=name)
        self._cfg = config

        self.polyline_proj = nnx.Linear(
            _POINT_FEATURE_DIM,
            config.polyline_mlp_hidden,
            rngs=rngs,
        )
        self.polyline_out = nnx.Linear(
            config.polyline_mlp_hidden,
            config.embed_dim,
            rngs=rngs,
        )

        self.egnn_layers = nnx.List(
            [
                EGNNLayer(
                    edge_dim=1,
                    hidden_dim=config.embed_dim,
                    dropout_rate=config.dropout_rate,
                    rngs=rngs,
                )
                for _ in range(config.num_egnn_layers)
            ]
        )

    def _encode(self, element: Element, dropout_key: jax.Array | None) -> Element:
        """Encode map features with optional dropout."""
        data = element.data
        max_poly = self._cfg.max_polylines

        xyz = jnp.asarray(data[ROADGRAPH_XYZ])
        dirs = jnp.asarray(data[ROADGRAPH_DIR])
        types = jnp.asarray(data[ROADGRAPH_TYPE])
        ids = jnp.asarray(data[ROADGRAPH_ID])
        valid = jnp.asarray(data[ROADGRAPH_VALID])

        point_feats = jnp.concatenate(
            [xyz, dirs, types.astype(jnp.float32)],
            axis=-1,
        )
        valid_bool = valid.astype(bool)
        point_feats = jnp.where(valid_bool, point_feats, jnp.asarray(0.0, dtype=point_feats.dtype))

        encoded = nnx.relu(self.polyline_proj(point_feats))
        encoded = self.polyline_out(encoded)
        encoded = jnp.where(valid_bool, encoded, jnp.asarray(0.0, dtype=encoded.dtype))

        flat_ids = ids.flatten().astype(jnp.int32)
        valid_flat = valid_bool.reshape(-1)
        valid_flat_f = valid_flat.astype(jnp.float32)
        sentinel = jnp.iinfo(jnp.int32).max
        masked_ids = jnp.where(valid_flat, flat_ids, sentinel)
        _, dense_ids = jnp.unique(
            masked_ids,
            size=max_poly,
            fill_value=sentinel,
            return_inverse=True,
        )

        # Route invalid points to a discard bucket at index max_poly so
        # segment_sum aggregates in O(num_points + max_poly * D) memory instead
        # of materializing a dense (num_points, max_poly) one-hot matrix.
        seg_ids = jnp.where(valid_flat, dense_ids, max_poly)
        num_buckets = max_poly + 1
        poly_count = jax.ops.segment_sum(valid_flat_f, seg_ids, num_segments=num_buckets)[
            :max_poly, jnp.newaxis
        ]
        poly_sum = jax.ops.segment_sum(encoded, seg_ids, num_segments=num_buckets)[:max_poly]
        poly_embs = poly_sum / jnp.maximum(poly_count, 1.0)

        safe_xy = jnp.where(
            valid_flat[:, jnp.newaxis], xyz[:, :2], jnp.asarray(0.0, dtype=xyz.dtype)
        )
        centroid_sum = jax.ops.segment_sum(safe_xy, seg_ids, num_segments=num_buckets)[:max_poly]
        centroids = centroid_sum / jnp.maximum(poly_count, 1.0)

        coords_3d = jnp.concatenate(
            [centroids, jnp.zeros((max_poly, 1))],
            axis=-1,
        )
        poly_valid = poly_count[:, 0] > 0
        adj_matrix = self._build_adjacency(centroids, valid=poly_valid)

        node_feats = poly_embs[jnp.newaxis, ...]
        coords_3d = coords_3d[jnp.newaxis, ...]
        adj_matrix = adj_matrix[jnp.newaxis, ...]
        edge_features = adj_matrix[:, :, :, jnp.newaxis]

        for idx, egnn_layer in enumerate(self.egnn_layers):
            layer_rngs = (
                nnx.Rngs(dropout=jax.random.fold_in(dropout_key, idx))
                if dropout_key is not None
                else None
            )
            node_feats, coords_3d, _ = egnn_layer(
                node_feats,
                coords_3d,
                adj_matrix,
                edge_features,
                rngs=layer_rngs,
            )

        return element.update_data(
            {
                MAP_EMBEDDING: jnp.where(poly_valid[:, jnp.newaxis], node_feats[0], 0.0),
                MAP_TOKEN_VALID: poly_valid,
            }
        )

    def apply(
        self,
        element: Element,
        key: jax.Array | None = None,
        stats: dict[str, Any] | None = None,
    ) -> Element:
        """Encode map features via VectorNet-style hierarchy.

        Args:
            element: Record carrying ``roadgraph_samples/*`` arrays.
            key: Optional PRNG key supplying call-time dropout in train mode.
            stats: Unused.

        Returns:
            Updated element with ``map_emb`` and ``map_token_valid``.
        """
        del stats
        dropout_key = resolve_dropout_key(self, self._cfg.dropout_rate, key)
        return self._encode(element, dropout_key)

    def apply_deterministic(
        self,
        element: Element,
        stats: dict[str, Any] | None = None,
    ) -> Element:
        """Encode map features deterministically in eval mode."""
        del stats
        return self._encode(element, dropout_key=None)

    def _build_adjacency(
        self,
        centroids: jnp.ndarray,
        *,
        valid: jnp.ndarray | None = None,
    ) -> jnp.ndarray:
        """Build proximity-based adjacency matrix for EGNN over valid polylines.

        Args:
            centroids: Polyline centroids ``[num_polylines, 2]``.
            valid: Optional per-polyline boolean validity ``[num_polylines]``.

        Returns:
            Adjacency matrix ``[num_polylines, num_polylines]``.
        """
        n = centroids.shape[0]
        radius = self._cfg.edge_radius

        diff = centroids[:, jnp.newaxis, :] - centroids[jnp.newaxis, :, :]
        dists = safe_norm(diff, axis=-1)
        connected = (dists < radius) & (~jnp.eye(n, dtype=bool))
        if valid is not None:
            valid_bool = jnp.asarray(valid).astype(bool)
            connected = connected & valid_bool[:, jnp.newaxis] & valid_bool[jnp.newaxis, :]
        return connected.astype(jnp.float32)
