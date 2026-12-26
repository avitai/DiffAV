"""Transformer-based agent state encoder."""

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
    AGENT_EMBEDDING,
    AGENT_TOKEN_VALID,
    STACKED_HISTORY,
    STATE_VALID,
    WOD_HISTORY_STEPS,
)
from diffav.core.masks import to_bool_mask
from diffav.data.encoders._dropout import (
    enable_dropout_stream_if_needed,
    resolve_dropout_key,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class AgentEncoderConfig(OperatorConfig):
    """Configuration for agent state encoding.

    Attributes:
        embed_dim: Output embedding dimension.
        num_heads: Attention heads for temporal transformer.
        mlp_hidden: Expected input feature dimension (must match stacked_history width).
        dropout_rate: Dropout rate.
    """

    embed_dim: int = 256
    num_heads: int = 8
    mlp_hidden: int = 128
    dropout_rate: float = 0.0

    def __post_init__(self) -> None:
        """Configure the datarax dropout stream when ``dropout_rate > 0``."""
        enable_dropout_stream_if_needed(self, self.dropout_rate)
        super(AgentEncoderConfig, self).__post_init__()


class AgentEncoder(OperatorModule):
    """Encode agent states into learned embeddings.

    Projects stacked history features through an MLP, applies
    self-attention via TransformerEncoderBlock, and masks invalid agents
    to produce per-agent embeddings of shape ``[num_agents, embed_dim]``.
    """

    def __init__(
        self,
        config: AgentEncoderConfig,
        *,
        rngs: nnx.Rngs,
        name: str | None = None,
    ) -> None:
        """Initialize agent encoder.

        Args:
            config: Encoder configuration.
            rngs: Flax NNX RNGs.
            name: Module name.
        """
        super().__init__(config, rngs=rngs, name=name)
        self._cfg = config

        self.input_proj = nnx.Linear(config.mlp_hidden, config.embed_dim, rngs=rngs)
        self.input_norm = nnx.LayerNorm(config.embed_dim, use_fast_variance=False, rngs=rngs)

        self.temporal_attn = TransformerEncoderBlock(
            hidden_dim=config.embed_dim,
            num_heads=config.num_heads,
            dropout_rate=config.dropout_rate,
            rngs=rngs,
        )

    def _encode(self, element: Element, dropout_key: jax.Array | None) -> Element:
        """Encode agent states with padded-agent exclusion and optional dropout."""
        data = element.data
        history = jnp.asarray(data[STACKED_HISTORY])
        valid = jnp.asarray(data[STATE_VALID])
        valid_bool = to_bool_mask(valid)

        num_agents = history.shape[0]
        valid_steps = valid.shape[-1] if valid.ndim >= 2 else 0
        if valid_steps > 0 and history.shape[-1] % valid_steps == 0:
            hist_steps = valid_steps
        elif valid_steps >= WOD_HISTORY_STEPS and history.shape[-1] % WOD_HISTORY_STEPS == 0:
            hist_steps = WOD_HISTORY_STEPS
        else:
            hist_steps = 0
        if hist_steps > 0:
            step_valid = valid_bool[:, :hist_steps]
            agent_valid = jnp.any(step_valid, axis=-1)
            num_fields = history.shape[-1] // hist_steps
            safe_history = jnp.where(
                step_valid[:, jnp.newaxis, :],
                history.reshape(num_agents, num_fields, hist_steps),
                0.0,
            ).reshape(num_agents, -1)
        else:
            agent_valid = jnp.any(valid_bool, axis=-1)
            safe_history = history
        safe_history = jnp.where(agent_valid[:, jnp.newaxis], safe_history, 0.0)

        projected = self.input_proj(safe_history)
        projected = self.input_norm(projected)
        projected = nnx.relu(projected)
        projected = jnp.where(agent_valid[:, jnp.newaxis], projected, 0.0)

        num_agents = projected.shape[0]
        attn_mask_3d = (
            jnp.broadcast_to(agent_valid[jnp.newaxis, jnp.newaxis, :], (1, num_agents, num_agents))
            | jnp.eye(num_agents, dtype=bool)[jnp.newaxis, :, :]
        )
        call_rngs = nnx.Rngs(dropout=dropout_key) if dropout_key is not None else None
        encoded = self.temporal_attn(
            projected[jnp.newaxis, ...],
            mask=attn_mask_3d,
            rngs=call_rngs,
        )[0]

        return element.update_data(
            {
                AGENT_EMBEDDING: jnp.where(agent_valid[:, jnp.newaxis], encoded, 0.0),
                AGENT_TOKEN_VALID: agent_valid,
            }
        )

    def apply(
        self,
        element: Element,
        key: jax.Array | None = None,
        stats: dict[str, Any] | None = None,
    ) -> Element:
        """Encode agent states into embeddings.

        Reads ``stacked_history`` and ``state/all/valid`` from ``element.data``,
        producing ``agent_emb`` of shape ``[num_agents, embed_dim]`` with
        padded agents excluded from both projection and attention keys.

        Args:
            element: Record carrying ``stacked_history`` and ``state/all/valid``.
            key: Optional PRNG key supplying call-time dropout in train mode.
            stats: Unused.

        Returns:
            Updated element with ``agent_emb`` and ``agent_token_valid``.
        """
        del stats
        dropout_key = resolve_dropout_key(self, self._cfg.dropout_rate, key)
        return self._encode(element, dropout_key)

    def apply_deterministic(
        self,
        element: Element,
        stats: dict[str, Any] | None = None,
    ) -> Element:
        """Encode agent states deterministically in eval mode."""
        del stats
        return self._encode(element, dropout_key=None)
