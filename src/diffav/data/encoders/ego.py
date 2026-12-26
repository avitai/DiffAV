"""MLP-based ego (SDC) state encoder."""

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
    EGO_EMBEDDING,
    EGO_TOKEN_POSE,
    EGO_TOKEN_VALID,
    STACKED_HISTORY,
    STATE_BBOX_YAW,
    STATE_IS_SDC,
    STATE_X,
    STATE_Y,
    WOD_CURRENT_TIME_INDEX,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class EgoEncoderConfig(OperatorConfig):
    """Configuration for ego state encoding.

    Attributes:
        embed_dim: Output embedding dimension.
        mlp_hidden: Expected input feature dimension (must match stacked_history width).
    """

    embed_dim: int = 256
    mlp_hidden: int = 128


class EgoEncoder(OperatorModule):
    """Encode ego vehicle state into an embedding.

    Extracts the SDC agent from stacked history and encodes through
    a 2-layer MLP to produce an embedding of shape ``[embed_dim]``.
    """

    def __init__(
        self,
        config: EgoEncoderConfig,
        *,
        rngs: nnx.Rngs,
        name: str | None = None,
    ) -> None:
        """Initialize ego encoder.

        Args:
            config: Encoder configuration.
            rngs: Flax NNX RNGs.
            name: Module name.
        """
        super().__init__(config, rngs=rngs, name=name)
        self._cfg = config

        self.mlp1 = nnx.Linear(config.mlp_hidden, config.mlp_hidden, rngs=rngs)
        self.mlp2 = nnx.Linear(config.mlp_hidden, config.embed_dim, rngs=rngs)
        self.norm = nnx.LayerNorm(config.embed_dim, use_fast_variance=False, rngs=rngs)

    def apply(
        self,
        element: Element,
        key: jax.Array | None = None,
        stats: dict[str, Any] | None = None,
    ) -> Element:
        """Encode ego state into embedding.

        Reads ``stacked_history`` and ``state/is_sdc``, produces
        ``ego_emb`` of shape ``[embed_dim]``.

        Args:
            element: Record carrying ``stacked_history`` and ``state/is_sdc``.
            key: Unused; the operator is deterministic.
            stats: Unused.

        Returns:
            Updated element with ``ego_emb``.
        """
        del key, stats
        data = element.data
        sdc_mask = jnp.asarray(data[STATE_IS_SDC])
        sdc_idx = jnp.argmax(sdc_mask)

        ego_history = jnp.asarray(data[STACKED_HISTORY])[sdc_idx]

        x = self.mlp1(ego_history)
        x = nnx.relu(x)
        x = self.mlp2(x)
        x = self.norm(x)

        if STATE_X in data and STATE_Y in data and STATE_BBOX_YAW in data:
            sx = jnp.asarray(data[STATE_X], dtype=x.dtype)
            sy = jnp.asarray(data[STATE_Y], dtype=x.dtype)
            syaw = jnp.asarray(data[STATE_BBOX_YAW], dtype=x.dtype)
            cur = min(WOD_CURRENT_TIME_INDEX, sx.shape[-1] - 1)
            ego_pose = jnp.stack([sx[sdc_idx, cur], sy[sdc_idx, cur], syaw[sdc_idx, cur]])[
                jnp.newaxis, :
            ]
        else:
            ego_pose = jnp.zeros((1, 3), dtype=x.dtype)

        return element.update_data(
            {
                EGO_EMBEDDING: x,
                EGO_TOKEN_VALID: jnp.ones((1,), dtype=bool),
                EGO_TOKEN_POSE: ego_pose,
            }
        )
