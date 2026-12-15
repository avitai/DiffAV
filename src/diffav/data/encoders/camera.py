"""CNN-based multi-view camera image encoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from datarax.core.config import OperatorConfig
from datarax.core.element_batch import Element
from datarax.core.operator import OperatorModule
from flax import nnx

from diffav.core.constants import (
    CAMERA_EMBEDDING,
    CAMERA_IMAGES,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class CameraEncoderConfig(OperatorConfig):
    """Configuration for camera image encoding.

    Attributes:
        embed_dim: Output embedding dimension.
        channels: Input channels (3 for RGB).
    """

    embed_dim: int = 256
    channels: int = 3


class CameraEncoder(OperatorModule):
    """Encode multi-view camera images into embeddings.

    Uses a 3-layer Conv -> ReLU -> stride-2 stack to downsample,
    followed by global average pooling and a linear projection.
    Each camera view is encoded independently via ``jax.vmap``.
    """

    def __init__(
        self,
        config: CameraEncoderConfig,
        *,
        rngs: nnx.Rngs,
        name: str | None = None,
    ) -> None:
        """Initialize camera encoder.

        Args:
            config: Encoder configuration.
            rngs: Flax NNX RNGs.
            name: Module name.
        """
        super().__init__(config, rngs=rngs, name=name)
        self._cfg = config

        hidden = config.embed_dim // 2
        self.conv1 = nnx.Conv(
            config.channels,
            hidden,
            kernel_size=(3, 3),
            strides=(2, 2),
            padding="SAME",
            rngs=rngs,
        )
        self.conv2 = nnx.Conv(
            hidden,
            hidden,
            kernel_size=(3, 3),
            strides=(2, 2),
            padding="SAME",
            rngs=rngs,
        )
        self.conv3 = nnx.Conv(
            hidden,
            config.embed_dim,
            kernel_size=(3, 3),
            strides=(2, 2),
            padding="SAME",
            rngs=rngs,
        )
        self.pool_proj = nnx.Linear(config.embed_dim, config.embed_dim, rngs=rngs)

    def _encode_batch(self, images: jnp.ndarray) -> jnp.ndarray:
        """Encode a batch of camera images natively through ``nnx.Conv``.

        Args:
            images: Image tensor ``[num_cams, H, W, C]``.

        Returns:
            Embedding tensor ``[num_cams, embed_dim]``.
        """
        x = nnx.relu(self.conv1(images))
        x = nnx.relu(self.conv2(x))
        x = nnx.relu(self.conv3(x))
        x = jnp.mean(x, axis=(1, 2))
        return self.pool_proj(x)

    def apply(
        self,
        element: Element,
        key: jax.Array | None = None,
        stats: dict[str, Any] | None = None,
    ) -> Element:
        """Encode camera images.

        Reads ``camera/images`` ``[num_cams, H, W, C]``, produces
        ``camera_emb`` ``[num_cams, embed_dim]``.

        Args:
            element: Record carrying ``camera/images``.
            key: Unused; the operator is deterministic.
            stats: Unused.

        Returns:
            Updated element with ``camera_emb``.
        """
        del key, stats
        images = jnp.asarray(element.data[CAMERA_IMAGES])
        cam_embs = self._encode_batch(images)
        return element.update_data({CAMERA_EMBEDDING: cam_embs})
