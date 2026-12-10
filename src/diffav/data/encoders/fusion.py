"""Cross-modal fusion of scene modality embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from artifex.generative_models.core.layers.transformers import TransformerEncoderBlock
from artifex.generative_models.modalities.multi_modal.representations import (
    CrossModalAttention,
)
from datarax.core.cross_modal import CrossModalOperator, CrossModalOperatorConfig
from datarax.core.element_batch import Element
from flax import nnx

from diffav.core.constants import SCENE_TOKEN_VALID
from diffav.core.types import FusionStrategy
from diffav.data.encoders._dropout import (
    enable_dropout_stream_if_needed,
    resolve_dropout_key,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class SceneFusionConfig(CrossModalOperatorConfig):
    """Configuration for cross-modal scene fusion.

    Attributes:
        embed_dim: Embedding dimension for all modalities.
        fusion_strategy: Fusion method ("cross_attention", "early", "additive").
        num_heads: Attention heads for fusion.
        dropout_rate: Dropout rate.
        validity_fields: Optional per-modality token-validity keys, parallel to
            ``input_fields``. When set, the operator also emits
            ``scene_token_valid`` — the per-token validity concatenated in
            token order — so a downstream consumer can mask padded tokens. A
            modality without a validity key is treated as fully valid.
    """

    embed_dim: int = 256
    fusion_strategy: FusionStrategy = FusionStrategy.CROSS_ATTENTION
    num_heads: int = 8
    dropout_rate: float = 0.0
    validity_fields: list[str] | None = None

    def __post_init__(self) -> None:
        """Validate fusion strategy and the validity-field alignment."""
        FusionStrategy(self.fusion_strategy)
        if self.fusion_strategy in (FusionStrategy.CROSS_ATTENTION, FusionStrategy.EARLY):
            enable_dropout_stream_if_needed(self, self.dropout_rate)
        super(SceneFusionConfig, self).__post_init__()
        if self.validity_fields is not None and len(self.validity_fields) != len(self.input_fields):
            msg = (
                f"validity_fields ({len(self.validity_fields)}) must be parallel to "
                f"input_fields ({len(self.input_fields)})"
            )
            raise ValueError(msg)


class SceneFusionOperator(CrossModalOperator):
    """Cross-modal fusion of scene modality embeddings.

    Supports three fusion strategies:
    - cross_attention: Each modality token attends to all others via
      CrossModalAttention.
    - early: Concatenate all tokens, run joint self-attention via
      TransformerEncoderBlock.
    - additive: Mean-pool across all tokens, broadcast back.

    Output: ``scene_embedding`` of shape ``[total_tokens, embed_dim]``.
    """

    def __init__(
        self,
        config: SceneFusionConfig,
        *,
        rngs: nnx.Rngs,
        name: str | None = None,
    ) -> None:
        """Initialize fusion operator."""
        super().__init__(config, rngs=rngs, name=name)
        self._cfg = config

        dim = config.embed_dim

        if config.fusion_strategy == FusionStrategy.CROSS_ATTENTION:
            self.cross_attn = CrossModalAttention(
                query_dim=dim,
                key_dim=dim,
                value_dim=dim,
                num_heads=config.num_heads,
                dropout_rate=config.dropout_rate,
                rngs=rngs,
            )
        elif config.fusion_strategy == FusionStrategy.EARLY:
            self.self_attn = TransformerEncoderBlock(
                hidden_dim=dim,
                num_heads=config.num_heads,
                dropout_rate=config.dropout_rate,
                rngs=rngs,
            )

        self.output_proj = nnx.Linear(dim, dim, rngs=rngs)
        self.output_norm = nnx.LayerNorm(dim, rngs=rngs)

    def _gather_tokens(self, data: dict[str, Any]) -> jnp.ndarray:
        """Gather modality embeddings into a single token sequence.

        Args:
            data: Dict with ``*_emb`` fields.

        Returns:
            Concatenated tokens ``[total_tokens, embed_dim]``.
        """
        tokens = []
        for field_name in self._cfg.input_fields:
            emb = jnp.array(data[field_name])
            if emb.ndim == 1:
                emb = emb[jnp.newaxis, :]
            tokens.append(emb)
        return jnp.concatenate(tokens, axis=0)

    def _gather_token_validity(
        self, data: dict[str, Any], validity_fields: list[str]
    ) -> jnp.ndarray:
        """Concatenate per-modality token validity in ``input_fields`` order.

        Args:
            data: Dict with ``*_emb`` fields and optional ``*_token_valid``
                fields.
            validity_fields: Per-modality validity keys, parallel to
                ``config.input_fields``.

        Returns:
            Boolean validity ``[total_tokens]`` aligned with the fused tokens.
        """
        valids: list[jnp.ndarray] = []
        for field_name, valid_field in zip(self._cfg.input_fields, validity_fields, strict=True):
            emb = jnp.asarray(data[field_name])
            num_tokens = 1 if emb.ndim == 1 else emb.shape[0]
            if valid_field in data:
                valids.append(jnp.asarray(data[valid_field]).astype(bool).reshape(-1))
            else:
                valids.append(jnp.ones((num_tokens,), dtype=bool))
        return jnp.concatenate(valids)

    def _fuse_unmasked(
        self,
        all_tokens: jnp.ndarray,
        call_rngs: nnx.Rngs | None,
    ) -> jnp.ndarray:
        """Fuse tokens when all modality positions are valid."""
        strategy = self._cfg.fusion_strategy
        if strategy == FusionStrategy.CROSS_ATTENTION:
            q = all_tokens[jnp.newaxis, ...]
            fused = self.cross_attn(q, q, q, rngs=call_rngs)
            return fused[0] if fused.ndim == 3 else fused
        if strategy == FusionStrategy.EARLY:
            return self.self_attn(all_tokens[jnp.newaxis, ...], rngs=call_rngs)[0]
        pooled = jnp.mean(all_tokens, axis=0, keepdims=True)
        return jnp.broadcast_to(pooled, all_tokens.shape)

    def _fuse_masked(
        self,
        all_tokens: jnp.ndarray,
        token_valid: jnp.ndarray,
        call_rngs: nnx.Rngs | None,
    ) -> jnp.ndarray:
        """Fuse tokens while excluding padded positions from keys and averages."""
        safe_tokens = jnp.where(token_valid[:, jnp.newaxis], all_tokens, 0.0)
        has_any = jnp.any(token_valid)
        num_tokens = safe_tokens.shape[0]
        attn_mask_3d = (
            jnp.broadcast_to(token_valid[jnp.newaxis, jnp.newaxis, :], (1, num_tokens, num_tokens))
            | jnp.eye(num_tokens, dtype=bool)[jnp.newaxis, :, :]
        )
        strategy = self._cfg.fusion_strategy
        if strategy == FusionStrategy.CROSS_ATTENTION:
            q = safe_tokens[jnp.newaxis, ...]
            attended = self.cross_attn.attention(
                q,
                q,
                q,
                mask=attn_mask_3d[:, jnp.newaxis, :, :],
                decode=False,
                rngs=call_rngs,
            )
            if self.cross_attn.dropout is not None:
                attended = self.cross_attn.dropout(attended, rngs=call_rngs)
            return jnp.where(has_any, attended[0], 0.0)
        if strategy == FusionStrategy.EARLY:
            attended = self.self_attn(
                safe_tokens[jnp.newaxis, ...],
                mask=attn_mask_3d,
                rngs=call_rngs,
            )[0]
            return jnp.where(has_any, attended, 0.0)
        valid_f = token_valid.astype(safe_tokens.dtype)[:, jnp.newaxis]
        denom = jnp.maximum(jnp.sum(valid_f), 1.0)
        pooled = jnp.sum(safe_tokens * valid_f, axis=0, keepdims=True) / denom
        return jnp.where(has_any, jnp.broadcast_to(pooled, safe_tokens.shape), 0.0)

    def _fuse(self, element: Element, dropout_key: jax.Array | None) -> Element:
        """Fuse modality embeddings with optional dropout."""
        data = element.data
        all_tokens = self._gather_tokens(data)
        token_valid = (
            self._gather_token_validity(data, self._cfg.validity_fields)
            if self._cfg.validity_fields is not None
            else None
        )
        call_rngs = nnx.Rngs(dropout=dropout_key) if dropout_key is not None else None

        if token_valid is None:
            fused = self._fuse_unmasked(all_tokens, call_rngs)
            scene_emb = self.output_norm(self.output_proj(fused))
        else:
            fused = self._fuse_masked(all_tokens, token_valid, call_rngs)
            scene_emb = jnp.where(
                token_valid[:, jnp.newaxis],
                self.output_norm(self.output_proj(fused)),
                0.0,
            )

        result = self._store_outputs(dict(data), [scene_emb])
        if token_valid is not None:
            result[SCENE_TOKEN_VALID] = token_valid
        return element.replace(data=result)

    def apply(
        self,
        element: Element,
        key: jax.Array | None = None,
        stats: dict[str, Any] | None = None,
    ) -> Element:
        """Fuse modality embeddings into unified scene embedding.

        Args:
            element: Record carrying modality embeddings.
            key: Optional PRNG key supplying call-time dropout in train mode.
            stats: Unused.

        Returns:
            Updated element with ``scene_embedding`` (and ``scene_token_valid``).
        """
        del stats
        dropout_key = resolve_dropout_key(self, self._cfg.dropout_rate, key)
        return self._fuse(element, dropout_key)

    def apply_deterministic(
        self,
        element: Element,
        stats: dict[str, Any] | None = None,
    ) -> Element:
        """Fuse modality embeddings deterministically in eval mode."""
        del stats
        return self._fuse(element, dropout_key=None)
