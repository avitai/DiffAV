"""Transformer-based LiDAR point cloud encoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from artifex.generative_models.core.layers.transformers import TransformerEncoderBlock
from datarax.core.config import OperatorConfig
from datarax.core.element_batch import Element
from datarax.core.operator import OperatorModule
from flax import nnx

from diffav.core.constants import (
    LIDAR_EMBEDDING,
    LIDAR_POINTS,
)
from diffav.data.encoders._dropout import (
    enable_dropout_stream_if_needed,
    resolve_dropout_key,
)


_POINT_COORDINATE_DIM = 3


@dataclass(frozen=True, slots=True, kw_only=True)
class LiDAREncoderConfig(OperatorConfig):
    """Configuration for LiDAR point cloud encoding.

    Attributes:
        embed_dim: Output embedding dimension.
        num_points: Number of points to subsample to.
        num_layers: Transformer layers for point processing.
        num_heads: Attention heads.
        dropout_rate: Dropout rate.
    """

    embed_dim: int = 256
    num_points: int = 1024
    num_layers: int = 2
    num_heads: int = 4
    dropout_rate: float = 0.0

    def __post_init__(self) -> None:
        """Configure the datarax dropout stream when ``dropout_rate > 0``."""
        enable_dropout_stream_if_needed(self, self.dropout_rate)
        super(LiDAREncoderConfig, self).__post_init__()


class LiDAREncoder(OperatorModule):
    """Encode LiDAR point clouds via transformer self-attention.

    Subsamples to a fixed count using linear indexing, projects point
    coordinates through an MLP, then processes with TransformerEncoderBlock
    layers to produce per-point embeddings.
    """

    def __init__(
        self,
        config: LiDAREncoderConfig,
        *,
        rngs: nnx.Rngs,
        name: str | None = None,
    ) -> None:
        """Initialize LiDAR encoder.

        Args:
            config: Encoder configuration.
            rngs: Flax NNX RNGs.
            name: Module name.
        """
        super().__init__(config, rngs=rngs, name=name)
        self._cfg = config

        self.point_proj = nnx.Linear(_POINT_COORDINATE_DIM, config.embed_dim, rngs=rngs)
        self.point_norm = nnx.LayerNorm(config.embed_dim, use_fast_variance=False, rngs=rngs)

        self.transformer_layers = nnx.List(
            [
                TransformerEncoderBlock(
                    hidden_dim=config.embed_dim,
                    num_heads=config.num_heads,
                    dropout_rate=config.dropout_rate,
                    rngs=rngs,
                )
                for _ in range(config.num_layers)
            ]
        )

        self.output_proj = nnx.Linear(config.embed_dim, config.embed_dim, rngs=rngs)

    def _encode(self, element: Element, dropout_key: jax.Array | None) -> Element:
        """Encode LiDAR point cloud with optional dropout."""
        points = jnp.asarray(element.data[LIDAR_POINTS])

        n = points.shape[0]
        target = self._cfg.num_points
        indices = jnp.linspace(0, n - 1, target).astype(jnp.int32)
        points = points[indices]

        tokens = self.point_proj(points)
        tokens = self.point_norm(tokens)
        tokens = nnx.relu(tokens)

        tokens = tokens[jnp.newaxis, ...]
        for idx, layer in enumerate(self.transformer_layers):
            layer_rngs = (
                nnx.Rngs(dropout=jax.random.fold_in(dropout_key, idx))
                if dropout_key is not None
                else None
            )
            tokens = layer(tokens, rngs=layer_rngs)
        tokens = tokens[0]

        lidar_emb = self.output_proj(tokens)
        return element.update_data({LIDAR_EMBEDDING: lidar_emb})

    def apply(
        self,
        element: Element,
        key: jax.Array | None = None,
        stats: dict[str, Any] | None = None,
    ) -> Element:
        """Encode LiDAR point cloud.

        Reads ``lidar/points``, subsamples, and produces ``lidar_emb``.

        Args:
            element: Record carrying ``lidar/points`` ``[N, 3]``.
            key: Optional PRNG key supplying call-time dropout in train mode.
            stats: Unused.

        Returns:
            Updated element with ``lidar_emb``.
        """
        del stats
        dropout_key = resolve_dropout_key(self, self._cfg.dropout_rate, key)
        return self._encode(element, dropout_key)

    def apply_deterministic(
        self,
        element: Element,
        stats: dict[str, Any] | None = None,
    ) -> Element:
        """Encode LiDAR point cloud deterministically in eval mode."""
        del stats
        return self._encode(element, dropout_key=None)
