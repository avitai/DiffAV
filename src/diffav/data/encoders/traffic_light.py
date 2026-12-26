"""Traffic-light state encoder for WOD Motion scenes."""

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
    TRAFFIC_LIGHT_EMBEDDING,
    TRAFFIC_LIGHT_STATE,
    TRAFFIC_LIGHT_TOKEN_POSE,
    TRAFFIC_LIGHT_TOKEN_VALID,
    TRAFFIC_LIGHT_VALID,
    TRAFFIC_LIGHT_X,
    TRAFFIC_LIGHT_Y,
    WOD_CURRENT_TIME_INDEX,
)
from diffav.core.masks import to_bool_mask
from diffav.data.encoders._dropout import (
    enable_dropout_stream_if_needed,
    resolve_dropout_key,
)


# WOD LaneState enum covers values 0..8 (unknown, arrow/solid/flashing stop/caution/go).
_NUM_SIGNAL_STATES = 16
_SIGNAL_STATE_EMBED_DIM = 16
_COORD_SCALE_M = 100.0


@dataclass(frozen=True, slots=True, kw_only=True)
class TrafficLightEncoderConfig(OperatorConfig):
    """Configuration for traffic-light tokenization.

    Attributes:
        embed_dim: Output token embedding dimension.
        max_signals: Fixed number of traffic-light slots per scene (16 in WOD).
        current_step_idx: Current-step index along the time axis (default 10).
        dropout_rate: Dropout probability applied to projected tokens.
    """

    embed_dim: int = 256
    max_signals: int = 16
    current_step_idx: int = WOD_CURRENT_TIME_INDEX
    dropout_rate: float = 0.0

    def __post_init__(self) -> None:
        """Configure the datarax dropout stream when ``dropout_rate > 0``."""
        enable_dropout_stream_if_needed(self, self.dropout_rate)
        super(TrafficLightEncoderConfig, self).__post_init__()


class TrafficLightEncoder(OperatorModule):
    """Encode ego-frame traffic-light positions and categorical states into tokens.

    Reads ``traffic_light_state/all/{x, y, state, valid}`` at
    ``current_step_idx`` and produces fixed-shape tokens
    ``[max_signals, embed_dim]``, validity ``[max_signals]``, and SE(2) poses
    ``[max_signals, 3]`` (with zero heading). When traffic-light keys are absent
    from a synthetic record, emits zero tokens marked all-invalid.
    """

    def __init__(
        self,
        config: TrafficLightEncoderConfig,
        *,
        rngs: nnx.Rngs,
        name: str | None = None,
    ) -> None:
        """Initialize traffic-light embeddings and projection layers."""
        super().__init__(config, rngs=rngs, name=name)
        self._cfg = config
        self.state_embed = nnx.Embed(
            num_embeddings=_NUM_SIGNAL_STATES,
            features=_SIGNAL_STATE_EMBED_DIM,
            rngs=rngs,
        )
        self.input_proj = nnx.Linear(2 + _SIGNAL_STATE_EMBED_DIM, config.embed_dim, rngs=rngs)
        self.input_norm = nnx.LayerNorm(config.embed_dim, use_fast_variance=False, rngs=rngs)
        self.output_proj = nnx.Linear(config.embed_dim, config.embed_dim, rngs=rngs)
        self.dropout = nnx.Dropout(
            rate=config.dropout_rate,
            deterministic=False,
            rngs=rngs,
        )

    def _encode(self, element: Element, dropout_key: jax.Array | None) -> Element:
        """Encode traffic-light tokens with padding exclusion and optional dropout."""
        data = element.data
        max_signals = self._cfg.max_signals
        if TRAFFIC_LIGHT_X not in data or TRAFFIC_LIGHT_Y not in data:
            return element.update_data(
                {
                    TRAFFIC_LIGHT_EMBEDDING: jnp.zeros(
                        (max_signals, self._cfg.embed_dim), dtype=jnp.float32
                    ),
                    TRAFFIC_LIGHT_TOKEN_VALID: jnp.zeros((max_signals,), dtype=bool),
                    TRAFFIC_LIGHT_TOKEN_POSE: jnp.zeros((max_signals, 3), dtype=jnp.float32),
                }
            )

        t_idx = self._cfg.current_step_idx
        x = jnp.asarray(data[TRAFFIC_LIGHT_X], dtype=jnp.float32)
        y = jnp.asarray(data[TRAFFIC_LIGHT_Y], dtype=jnp.float32)
        state = jnp.asarray(data[TRAFFIC_LIGHT_STATE], dtype=jnp.int32)
        valid = to_bool_mask(jnp.asarray(data[TRAFFIC_LIGHT_VALID]))

        if x.ndim == 2:
            step = min(t_idx, x.shape[0] - 1)
            x, y, state, valid = x[step], y[step], state[step], valid[step]

        x = x[:max_signals]
        y = y[:max_signals]
        state = jnp.clip(state[:max_signals], 0, _NUM_SIGNAL_STATES - 1)
        valid = valid[:max_signals]
        pad = max_signals - x.shape[0]
        if pad > 0:
            x = jnp.pad(x, (0, pad))
            y = jnp.pad(y, (0, pad))
            state = jnp.pad(state, (0, pad))
            valid = jnp.pad(valid, (0, pad), constant_values=False)

        safe_x = jnp.where(valid, x, jnp.asarray(0.0, dtype=x.dtype))
        safe_y = jnp.where(valid, y, jnp.asarray(0.0, dtype=y.dtype))
        safe_state = jnp.where(valid, state, jnp.asarray(0, dtype=jnp.int32))
        xy_scaled = jnp.stack([safe_x, safe_y], axis=-1) / jnp.asarray(
            _COORD_SCALE_M, dtype=x.dtype
        )
        state_emb = self.state_embed(safe_state).astype(x.dtype)
        feats = jnp.concatenate([xy_scaled, state_emb], axis=-1)

        hidden = nnx.relu(self.input_norm(self.input_proj(feats)))
        if dropout_key is not None and not self.dropout.deterministic:
            hidden = self.dropout(hidden, rngs=nnx.Rngs(dropout=dropout_key))
        embs = self.output_proj(hidden)
        embs = jnp.where(valid[:, jnp.newaxis], embs, jnp.asarray(0.0, dtype=embs.dtype))
        poses = jnp.stack([safe_x, safe_y, jnp.zeros_like(safe_x)], axis=-1)

        return element.update_data(
            {
                TRAFFIC_LIGHT_EMBEDDING: embs,
                TRAFFIC_LIGHT_TOKEN_VALID: valid,
                TRAFFIC_LIGHT_TOKEN_POSE: poses,
            }
        )

    def apply(
        self,
        element: Element,
        key: jax.Array | None = None,
        stats: dict[str, Any] | None = None,
    ) -> Element:
        """Encode traffic-light signals into fixed-shape tokens."""
        del stats
        dropout_key = resolve_dropout_key(self, self._cfg.dropout_rate, key)
        return self._encode(element, dropout_key)

    def apply_deterministic(
        self,
        element: Element,
        stats: dict[str, Any] | None = None,
    ) -> Element:
        """Encode traffic-light signals deterministically in eval mode."""
        del stats
        return self._encode(element, dropout_key=None)
