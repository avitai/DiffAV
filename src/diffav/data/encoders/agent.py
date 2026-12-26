"""Transformer-based agent state encoder with rich kinematics, type, and SE(2) pose."""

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
    AGENT_TOKEN_POSE,
    AGENT_TOKEN_VALID,
    STACKED_HISTORY,
    STATE_BBOX_YAW,
    STATE_LENGTH,
    STATE_TYPE,
    STATE_VALID,
    STATE_VELOCITY_X,
    STATE_VELOCITY_Y,
    STATE_WIDTH,
    STATE_X,
    STATE_Y,
    WOD_HISTORY_STEPS,
)
from diffav.core.masks import to_bool_mask
from diffav.data.encoders._dropout import (
    enable_dropout_stream_if_needed,
    resolve_dropout_key,
)


_NUM_AGENT_TYPES = 8
_RICH_KINEMATIC_DIM = 12
_VEL_SCALE = 20.0
_LEN_SCALE = 10.0
_WID_SCALE = 5.0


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


def _resolve_history_steps(history: jax.Array, valid: jax.Array) -> int:
    """Infer history horizon from ``stacked_history`` and ``state/all/valid`` shapes."""
    valid_steps = valid.shape[-1] if valid.ndim >= 2 else 0
    if valid_steps > 0 and history.shape[-1] % valid_steps == 0:
        return valid_steps
    if valid_steps >= WOD_HISTORY_STEPS and history.shape[-1] % WOD_HISTORY_STEPS == 0:
        return WOD_HISTORY_STEPS
    return 0


def _extract_agent_pose(
    data: dict[str, Any],
    agent_valid: jax.Array,
    hist_steps: int,
    dtype: jnp.dtype,
) -> jax.Array:
    """Extract current-step ``[x, y, yaw]`` SE(2) pose ``(num_agents, 3)`` when available."""
    num_agents = agent_valid.shape[0]
    zero = jnp.asarray(0.0, dtype=dtype)
    if STATE_X not in data or STATE_Y not in data or STATE_BBOX_YAW not in data:
        return jnp.zeros((num_agents, 3), dtype=dtype)
    x_arr = jnp.asarray(data[STATE_X], dtype=dtype)
    y_arr = jnp.asarray(data[STATE_Y], dtype=dtype)
    yaw_arr = jnp.asarray(data[STATE_BBOX_YAW], dtype=dtype)
    cur_idx = (
        max(hist_steps - 1, 0)
        if hist_steps > 0
        else min(WOD_HISTORY_STEPS - 1, x_arr.shape[-1] - 1)
    )
    pose = jnp.stack([x_arr[:, cur_idx], y_arr[:, cur_idx], yaw_arr[:, cur_idx]], axis=-1)
    return jnp.where(agent_valid[:, jnp.newaxis], pose, zero)


def _extract_rich_kinematic_features(
    data: dict[str, Any],
    step_valid: jax.Array | None,
    agent_valid: jax.Array,
    hist_steps: int,
    dtype: jnp.dtype,
) -> jax.Array | None:
    """Extract 12-D summary of velocity, heading ``(cos, sin)``, validity, and box dims."""
    if (
        STATE_VELOCITY_X not in data
        or STATE_VELOCITY_Y not in data
        or STATE_BBOX_YAW not in data
        or hist_steps <= 0
    ):
        return None
    zero = jnp.asarray(0.0, dtype=dtype)
    vel_scale = jnp.asarray(_VEL_SCALE, dtype=dtype)
    vx = jnp.asarray(data[STATE_VELOCITY_X], dtype=dtype)[:, :hist_steps] / vel_scale
    vy = jnp.asarray(data[STATE_VELOCITY_Y], dtype=dtype)[:, :hist_steps] / vel_scale
    yaw = jnp.asarray(data[STATE_BBOX_YAW], dtype=dtype)[:, :hist_steps]
    sv = (
        jnp.broadcast_to(agent_valid[:, jnp.newaxis], (agent_valid.shape[0], hist_steps))
        if step_valid is None
        else step_valid
    )
    sv_f = sv.astype(dtype)
    per_step = jnp.stack([vx, vy, jnp.cos(yaw), jnp.sin(yaw), sv_f], axis=-1)
    per_step = jnp.where(sv[..., jnp.newaxis], per_step, zero)

    count = jnp.maximum(jnp.sum(sv_f, axis=-1, keepdims=True), jnp.asarray(1.0, dtype=dtype))
    mean_feats = jnp.sum(per_step, axis=-2) / count  # (N, 5)
    cur_feats = per_step[:, hist_steps - 1, :]  # (N, 5)

    cur_idx = hist_steps - 1
    length = (
        jnp.asarray(data[STATE_LENGTH], dtype=dtype)[:, cur_idx]
        / jnp.asarray(_LEN_SCALE, dtype=dtype)
        if STATE_LENGTH in data
        else jnp.zeros((agent_valid.shape[0],), dtype=dtype)
    )
    width = (
        jnp.asarray(data[STATE_WIDTH], dtype=dtype)[:, cur_idx]
        / jnp.asarray(_WID_SCALE, dtype=dtype)
        if STATE_WIDTH in data
        else jnp.zeros((agent_valid.shape[0],), dtype=dtype)
    )
    dims = jnp.stack([length, width], axis=-1)
    rich = jnp.concatenate([mean_feats, cur_feats, dims], axis=-1)  # (N, 12)
    return jnp.where(agent_valid[:, jnp.newaxis], rich, zero)


class AgentEncoder(OperatorModule):
    """Encode agent states into learned embeddings, validity, and SE(2) poses.

    Projects stacked history features (plus optional velocity, circular
    heading, box dimensions, and categorical agent type when present) through
    an MLP, applies self-attention via TransformerEncoderBlock, and masks
    invalid agents to produce per-agent embeddings ``[num_agents, embed_dim]``.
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
        self.rich_proj = nnx.Linear(_RICH_KINEMATIC_DIM, config.embed_dim, rngs=rngs)
        self.type_embed = nnx.Embed(
            num_embeddings=_NUM_AGENT_TYPES,
            features=config.embed_dim,
            rngs=rngs,
        )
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
        dtype = history.dtype
        zero = jnp.asarray(0.0, dtype=dtype)

        num_agents = history.shape[0]
        hist_steps = _resolve_history_steps(history, valid)
        step_valid: jax.Array | None = None
        if hist_steps > 0:
            step_valid = valid_bool[:, :hist_steps]
            agent_valid = jnp.any(step_valid, axis=-1)
            num_fields = history.shape[-1] // hist_steps
            safe_history = jnp.where(
                step_valid[:, jnp.newaxis, :],
                history.reshape(num_agents, num_fields, hist_steps),
                zero,
            ).reshape(num_agents, -1)
        else:
            agent_valid = jnp.any(valid_bool, axis=-1)
            safe_history = history
        safe_history = jnp.where(agent_valid[:, jnp.newaxis], safe_history, zero)

        projected = self.input_proj(safe_history)
        rich_feats = _extract_rich_kinematic_features(
            data, step_valid, agent_valid, hist_steps, dtype
        )
        if rich_feats is not None:
            projected = projected + self.rich_proj(rich_feats)
        if STATE_TYPE in data:
            raw_types = jnp.asarray(data[STATE_TYPE], dtype=jnp.int32).reshape(-1)
            safe_types = jnp.where(
                agent_valid,
                jnp.clip(raw_types, 0, _NUM_AGENT_TYPES - 1),
                jnp.asarray(0, dtype=jnp.int32),
            )
            projected = projected + jnp.where(
                agent_valid[:, jnp.newaxis], self.type_embed(safe_types).astype(dtype), zero
            )

        projected = nnx.relu(self.input_norm(projected))
        projected = jnp.where(agent_valid[:, jnp.newaxis], projected, zero)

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
        agent_poses = _extract_agent_pose(data, agent_valid, hist_steps, dtype)

        return element.update_data(
            {
                AGENT_EMBEDDING: jnp.where(agent_valid[:, jnp.newaxis], encoded, zero),
                AGENT_TOKEN_VALID: agent_valid,
                AGENT_TOKEN_POSE: agent_poses,
            }
        )

    def apply(
        self,
        element: Element,
        key: jax.Array | None = None,
        stats: dict[str, Any] | None = None,
    ) -> Element:
        """Encode agent states into embeddings, validity, and SE(2) poses."""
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
