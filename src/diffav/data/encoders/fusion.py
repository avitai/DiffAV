"""Cross-modal fusion of scene modality embeddings with residual SE(2) attention."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from artifex.generative_models.core.layers.transformers import (
    FeedForwardNetwork,
    TransformerEncoderBlock,
)
from datarax.core.cross_modal import CrossModalOperator, CrossModalOperatorConfig
from datarax.core.element_batch import Element
from flax import nnx

from diffav.core.constants import SCENE_TOKEN_POSE, SCENE_TOKEN_VALID
from diffav.core.se2_attention import SE2PairBiasAttention, SE2PairBiasAttentionConfig
from diffav.core.types import FusionStrategy
from diffav.data.encoders._dropout import (
    enable_dropout_stream_if_needed,
    resolve_dropout_key,
)


_FUSION_SE2_CUTOFF_M = 80.0
_FUSION_MLP_RATIO = 4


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
            token order — so a downstream consumer can mask padded tokens.
        pose_fields: Optional per-modality SE(2) pose keys, parallel to
            ``input_fields``. When set, supplies pairwise SE(2) relative pose
            bias to cross-attention fusion and emits ``scene_token_pose``.
        pad_to_even: When ``True`` and the fused token count is odd, appends
            one zero-masked invalid token so downstream FlashAttention / cuDNN
            receives an even key/value sequence length.
    """

    embed_dim: int = 256
    fusion_strategy: FusionStrategy = FusionStrategy.CROSS_ATTENTION
    num_heads: int = 8
    dropout_rate: float = 0.0
    validity_fields: tuple[str, ...] | None = None
    pose_fields: tuple[str, ...] | None = None
    pad_to_even: bool = False

    def __post_init__(self) -> None:
        """Validate fusion strategy and parallel validity/pose field alignment."""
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
        if self.pose_fields is not None and len(self.pose_fields) != len(self.input_fields):
            msg = (
                f"pose_fields ({len(self.pose_fields)}) must be parallel to "
                f"input_fields ({len(self.input_fields)})"
            )
            raise ValueError(msg)


class SceneFusionOperator(CrossModalOperator):
    """Cross-modal fusion of scene modality embeddings.

    Supports three fusion strategies:
    - cross_attention: Learned modality-type embeddings + Pre-Norm residual
      :class:`~diffav.core.se2_attention.SE2PairBiasAttention` + Pre-Norm
      residual :class:`FeedForwardNetwork`.
    - early: Concatenate all tokens with modality-type embeddings, run joint
      self-attention via :class:`TransformerEncoderBlock`.
    - additive: Mean-pool across all valid tokens, broadcast back.

    Output: ``scene_embedding`` of shape ``[total_tokens, embed_dim]`` (plus
    optional ``scene_token_valid`` and ``scene_token_pose``).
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
        num_modalities = max(len(config.input_fields), 1)
        self.modality_embed = nnx.Embed(
            num_embeddings=num_modalities,
            features=dim,
            rngs=rngs,
        )

        if config.fusion_strategy == FusionStrategy.CROSS_ATTENTION:
            self.attn_norm = nnx.LayerNorm(dim, use_fast_variance=False, rngs=rngs)
            self.cross_attn = SE2PairBiasAttention(
                SE2PairBiasAttentionConfig(
                    embed_dim=dim,
                    num_heads=config.num_heads,
                    cutoff=_FUSION_SE2_CUTOFF_M,
                    dropout_rate=config.dropout_rate,
                    use_output_gate=True,
                    zero_init_output=True,
                ),
                rngs=rngs,
            )
            self.ffn_norm = nnx.LayerNorm(dim, use_fast_variance=False, rngs=rngs)
            self.ffn = FeedForwardNetwork(
                in_features=dim,
                hidden_features=dim * _FUSION_MLP_RATIO,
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
        self.output_norm = nnx.LayerNorm(dim, use_fast_variance=False, rngs=rngs)

    def _gather_tokens_and_modality_ids(
        self, data: dict[str, Any]
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Gather modality embeddings and parallel integer modality IDs."""
        tokens = []
        mod_ids = []
        for mod_idx, field_name in enumerate(self._cfg.input_fields):
            emb = jnp.asarray(data[field_name])
            if emb.ndim == 1:
                emb = emb[jnp.newaxis, :]
            tokens.append(emb)
            mod_ids.append(jnp.full((emb.shape[0],), mod_idx, dtype=jnp.int32))
        return jnp.concatenate(tokens, axis=0), jnp.concatenate(mod_ids, axis=0)

    def _gather_token_validity(
        self, data: dict[str, Any], validity_fields: tuple[str, ...]
    ) -> jnp.ndarray:
        """Concatenate per-modality token validity in ``input_fields`` order."""
        valids: list[jnp.ndarray] = []
        for field_name, valid_field in zip(self._cfg.input_fields, validity_fields, strict=True):
            emb = jnp.asarray(data[field_name])
            num_tokens = 1 if emb.ndim == 1 else emb.shape[0]
            if valid_field in data:
                valids.append(jnp.asarray(data[valid_field]).astype(bool).reshape(-1))
            else:
                valids.append(jnp.ones((num_tokens,), dtype=bool))
        return jnp.concatenate(valids)

    def _gather_token_poses(
        self, data: dict[str, Any], pose_fields: tuple[str, ...], dtype: jnp.dtype
    ) -> jnp.ndarray | None:
        """Concatenate per-modality SE(2) poses when at least one pose key is present."""
        if not any(field in data for field in pose_fields):
            return None
        poses: list[jnp.ndarray] = []
        for field_name, pose_field in zip(self._cfg.input_fields, pose_fields, strict=True):
            emb = jnp.asarray(data[field_name])
            num_tokens = 1 if emb.ndim == 1 else emb.shape[0]
            if pose_field in data:
                pose = jnp.asarray(data[pose_field], dtype=dtype)
                if pose.ndim == 1:
                    pose = pose[jnp.newaxis, :]
                poses.append(pose)
            else:
                poses.append(jnp.zeros((num_tokens, 3), dtype=dtype))
        return jnp.concatenate(poses, axis=0)

    def _run_cross_attention_block(
        self,
        tokens: jnp.ndarray,
        poses: jnp.ndarray | None,
        mask_4d: jnp.ndarray | None,
        call_rngs: nnx.Rngs | None,
    ) -> jnp.ndarray:
        """Pre-Norm residual SE(2) pair-bias attention + Pre-Norm residual FFN."""
        normed = self.attn_norm(tokens)
        attn_delta = self.cross_attn(
            normed[jnp.newaxis, ...],
            query_pose=poses,
            mask=mask_4d,
            rngs=call_rngs,
        )[0]
        x = tokens + attn_delta
        return x + self.ffn(self.ffn_norm(x), rngs=call_rngs)

    def _fuse_tokens(
        self,
        tokens: jnp.ndarray,
        token_valid: jnp.ndarray | None,
        token_poses: jnp.ndarray | None,
        call_rngs: nnx.Rngs | None,
    ) -> jnp.ndarray:
        """Dispatch masked or unmasked fusion for the configured strategy."""
        strategy = self._cfg.fusion_strategy
        zero = jnp.asarray(0.0, dtype=tokens.dtype)
        if token_valid is None:
            if strategy == FusionStrategy.CROSS_ATTENTION:
                return self._run_cross_attention_block(tokens, token_poses, None, call_rngs)
            if strategy == FusionStrategy.EARLY:
                return self.self_attn(tokens[jnp.newaxis, ...], rngs=call_rngs)[0]
            pooled = jnp.mean(tokens, axis=0, keepdims=True)
            return jnp.broadcast_to(pooled, tokens.shape)

        safe_tokens = jnp.where(token_valid[:, jnp.newaxis], tokens, zero)
        has_any = jnp.any(token_valid)
        num_tokens = safe_tokens.shape[0]
        attn_mask_3d = (
            jnp.broadcast_to(token_valid[jnp.newaxis, jnp.newaxis, :], (1, num_tokens, num_tokens))
            | jnp.eye(num_tokens, dtype=bool)[jnp.newaxis, :, :]
        )
        if strategy == FusionStrategy.CROSS_ATTENTION:
            out = self._run_cross_attention_block(
                safe_tokens, token_poses, attn_mask_3d[:, jnp.newaxis, :, :], call_rngs
            )
            return jnp.where(has_any, out, zero)
        if strategy == FusionStrategy.EARLY:
            out = self.self_attn(safe_tokens[jnp.newaxis, ...], mask=attn_mask_3d, rngs=call_rngs)[
                0
            ]
            return jnp.where(has_any, out, zero)
        valid_f = token_valid.astype(safe_tokens.dtype)[:, jnp.newaxis]
        denom = jnp.maximum(jnp.sum(valid_f), jnp.asarray(1.0, dtype=safe_tokens.dtype))
        pooled = jnp.sum(safe_tokens * valid_f, axis=0, keepdims=True) / denom
        return jnp.where(has_any, jnp.broadcast_to(pooled, safe_tokens.shape), zero)

    def _maybe_pad_even(
        self,
        scene_emb: jnp.ndarray,
        token_valid: jnp.ndarray | None,
        token_poses: jnp.ndarray | None,
    ) -> tuple[jnp.ndarray, jnp.ndarray | None, jnp.ndarray | None]:
        """Append one zero-masked invalid token when ``pad_to_even`` is enabled and S is odd."""
        if not self._cfg.pad_to_even or scene_emb.shape[0] % 2 == 0:
            return scene_emb, token_valid, token_poses
        pad_emb = jnp.zeros((1, scene_emb.shape[1]), dtype=scene_emb.dtype)
        scene_emb = jnp.concatenate([scene_emb, pad_emb], axis=0)
        if token_valid is not None:
            token_valid = jnp.concatenate([token_valid, jnp.zeros((1,), dtype=bool)], axis=0)
        if token_poses is not None:
            token_poses = jnp.concatenate(
                [token_poses, jnp.zeros((1, 3), dtype=token_poses.dtype)], axis=0
            )
        return scene_emb, token_valid, token_poses

    def _fuse(self, element: Element, dropout_key: jax.Array | None) -> Element:
        """Fuse modality embeddings with modality-type embeddings and optional SE(2) bias."""
        data = element.data
        raw_tokens, mod_ids = self._gather_tokens_and_modality_ids(data)
        dtype = raw_tokens.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        token_valid = (
            self._gather_token_validity(data, self._cfg.validity_fields)
            if self._cfg.validity_fields is not None
            else None
        )
        token_poses = (
            self._gather_token_poses(data, self._cfg.pose_fields, dtype)
            if self._cfg.pose_fields is not None
            else None
        )
        mod_bias = self.modality_embed(mod_ids).astype(dtype)
        if token_valid is not None:
            mod_bias = jnp.where(token_valid[:, jnp.newaxis], mod_bias, zero)
        all_tokens = raw_tokens + mod_bias

        call_rngs = nnx.Rngs(dropout=dropout_key) if dropout_key is not None else None
        fused = self._fuse_tokens(all_tokens, token_valid, token_poses, call_rngs)
        projected = self.output_norm(self.output_proj(fused))
        scene_emb = (
            projected
            if token_valid is None
            else jnp.where(token_valid[:, jnp.newaxis], projected, zero)
        )
        scene_emb, token_valid, token_poses = self._maybe_pad_even(
            scene_emb, token_valid, token_poses
        )

        result = self._store_outputs(dict(data), [scene_emb])
        if token_valid is not None:
            result[SCENE_TOKEN_VALID] = token_valid
        if token_poses is not None:
            result[SCENE_TOKEN_POSE] = token_poses
        return element.replace(data=result)

    def apply(
        self,
        element: Element,
        key: jax.Array | None = None,
        stats: dict[str, Any] | None = None,
    ) -> Element:
        """Fuse modality embeddings into unified scene embedding."""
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
