"""Factorized temporal + social scene-diffusion backbone.

The denoiser treats a scene as a grid of ``(num_agents, future_steps)``
trajectory tokens and mixes them along three factorized axes:

* **temporal** attention lets each agent attend over its own future timesteps
  (the time axis, batched over agents);
* **map cross-attention** (optional, ``use_map_cross_attention``) lets each
  trajectory token attend over a shared, persistent set of fused scene tokens
  (map + agent + ego);
* **social** attention lets the agents at each timestep attend across one
  another (the agent axis, batched over time).

Every attention kernel is :class:`flax.nnx.MultiHeadAttention` initialized with
``keep_rngs=False, deterministic=False`` so fresh modules start in train mode,
carry no stored PRNG state across ``nnx.split(..., graph=False)``, and switch
determinism cleanly via ``.eval()``, ``.train()``, and ``nnx.view``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Self

import jax
import jax.numpy as jnp
from artifex.generative_models.core.gradient_checkpointing import apply_remat
from artifex.generative_models.core.layers.conditioning import (
    AdaptiveLayerNormModulation,
    AdaptiveLayerNormModulationConfig,
    modulate,
)
from artifex.generative_models.core.layers.flash_attention import flash_dot_product_attention
from artifex.generative_models.core.layers.transformers import (
    attention_dropout_rngs,
    FeedForwardNetwork,
)
from artifex.generative_models.models.backbones.dit import (
    get_1d_sincos_pos_embed,
    TimestepEmbedder,
)
from flax import nnx

from diffav.core.config import (
    FactorizedBackboneHyperparams,
    FactorizedBackboneLikeConfig,
    validate_positive,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class FactorizedSceneBackboneConfig(FactorizedBackboneHyperparams):
    """Configuration for :class:`FactorizedSceneBackbone`.

    Attributes:
        state_dim: Per-timestep trajectory state dimension.
        num_agents_max: Maximum agents per scene.
        future_steps: Prediction horizon in timesteps.
        context_dim: Per-agent scene-context row dimension.
        mlp_ratio: Feed-forward hidden-dimension multiplier.
        dropout_rate: Attention/FFN dropout probability.
    """

    state_dim: int = 4
    num_agents_max: int = 32
    future_steps: int = 80
    context_dim: int = 64
    mlp_ratio: float = 4.0
    dropout_rate: float = 0.0

    @classmethod
    def from_config(
        cls,
        config: FactorizedBackboneLikeConfig,
        *,
        dropout_rate: float = 0.0,
    ) -> Self:
        """Build a backbone config directly from a compatible model config."""
        return cls(
            hidden_dim=config.hidden_dim,
            num_blocks=config.num_blocks,
            num_temporal_layers=config.num_temporal_layers,
            num_social_layers=config.num_social_layers,
            num_heads=config.num_heads,
            state_dim=config.state_dim,
            num_agents_max=config.num_agents_max,
            future_steps=config.future_steps,
            context_dim=config.context_dim,
            mlp_ratio=config.mlp_ratio,
            use_social_interaction=config.use_social_interaction,
            use_map_cross_attention=config.use_map_cross_attention,
            scene_token_dim=config.scene_token_dim,
            gradient_checkpointing=config.gradient_checkpointing,
            dropout_rate=dropout_rate,
        )

    @property
    def resolved_scene_token_dim(self) -> int:
        """Fused-scene-token key/value width, defaulting to ``hidden_dim``."""
        return self.hidden_dim if self.scene_token_dim is None else self.scene_token_dim

    def __post_init__(self) -> None:
        """Validate positive dimensions and head divisibility."""
        for name in (
            "hidden_dim",
            "num_heads",
            "state_dim",
            "num_agents_max",
            "future_steps",
            "context_dim",
            "num_blocks",
            "num_temporal_layers",
            "num_social_layers",
        ):
            validate_positive(name, getattr(self, name))
        if self.scene_token_dim is not None:
            validate_positive("scene_token_dim", self.scene_token_dim)
        if self.hidden_dim % self.num_heads != 0:
            msg = (
                f"hidden_dim ({self.hidden_dim}) must be divisible by num_heads ({self.num_heads})"
            )
            raise ValueError(msg)
        if self.dropout_rate < 0.0 or self.dropout_rate >= 1.0:
            msg = f"dropout_rate must be in [0, 1), got {self.dropout_rate}"
            raise ValueError(msg)


def _temporal_mask(time_valid: jax.Array | None, future_steps: int) -> jax.Array | None:
    """Boolean key-validity mask for the temporal (per-agent, over-time) pass."""
    if time_valid is None:
        return None
    key_valid = time_valid[:, None, None, :]
    mask = jnp.broadcast_to(key_valid, (time_valid.shape[0], 1, future_steps, future_steps))
    eye = jnp.eye(future_steps, dtype=bool)[None, None, :, :]
    return mask | eye


def _social_mask(
    agent_valid: jax.Array | None,
    num_agents: int,
    *,
    use_interaction: bool,
) -> jax.Array | None:
    """Boolean mask for the social (per-timestep, across-agents) pass."""
    if agent_valid is None and use_interaction:
        return None
    eye = jnp.eye(num_agents, dtype=bool)[None, None, :, :]
    key_valid = jnp.ones((num_agents,), dtype=bool) if agent_valid is None else agent_valid
    allow = jnp.broadcast_to(key_valid[None, None, None, :], (1, 1, num_agents, num_agents))
    if not use_interaction:
        allow = allow & eye
    return allow | eye


def _scene_token_mask(scene_token_valid: jax.Array | None) -> jax.Array | None:
    """Boolean key-validity mask for the map cross-attention pass."""
    if scene_token_valid is None:
        return None
    valid = jnp.asarray(scene_token_valid).astype(bool)
    valid = jnp.where(jnp.any(valid), valid, True)
    return valid[None, None, None, :]


def _sublayer_rngs(block_key: jax.Array | None, sublayer_index: int) -> nnx.Rngs | None:
    """Derive a pure per-sublayer dropout Rngs from an optional block PRNG key."""
    if block_key is None:
        return None
    return nnx.Rngs(dropout=jax.random.fold_in(block_key, sublayer_index))


class _MapCrossAttentionSublayer(nnx.Module):
    """adaLN-gated cross-attention from trajectory tokens to scene tokens."""

    def __init__(
        self,
        hidden_dim: int,
        scene_token_dim: int,
        num_heads: int,
        dropout_rate: float,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        """Build the query norm and the cross-attention kernel."""
        self.norm = nnx.LayerNorm(num_features=hidden_dim, use_fast_variance=False, rngs=rngs)
        self.attn = nnx.MultiHeadAttention(
            num_heads=num_heads,
            in_features=hidden_dim,
            qkv_features=hidden_dim,
            in_kv_features=scene_token_dim,
            dropout_rate=dropout_rate,
            attention_fn=flash_dot_product_attention,
            decode=False,
            keep_rngs=False,
            deterministic=False,
            rngs=rngs,
        )

    def __call__(
        self,
        x: jax.Array,
        shift: jax.Array,
        scale: jax.Array,
        gate: jax.Array,
        scene_tokens: jax.Array,
        *,
        mask: jax.Array | None,
        scene_token_valid: jax.Array | None = None,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Modulate, cross-attend to the scene tokens, and residually gate."""
        num_agents, steps, hidden = x.shape
        normed = modulate(self.norm(x), shift, scale)
        queries = normed.reshape(1, num_agents * steps, hidden)
        if scene_token_valid is not None:
            valid_bool = jnp.asarray(scene_token_valid).astype(bool)
            safe_scene_tokens = jnp.where(valid_bool[:, None], scene_tokens, 0.0)
        else:
            valid_bool = None
            safe_scene_tokens = scene_tokens
        tokens = safe_scene_tokens[jnp.newaxis, ...]
        attended = self.attn(
            inputs_q=queries,
            inputs_k=tokens,
            inputs_v=tokens,
            mask=mask,
            rngs=attention_dropout_rngs(self.attn, rngs),
        )
        attended = attended.reshape(num_agents, steps, hidden)
        if valid_bool is not None:
            attended = jnp.where(jnp.any(valid_bool), attended, jnp.zeros_like(attended))
        return x + gate * attended


class _AdaLNAttentionSublayer(nnx.Module):
    """One adaLN-gated multi-head attention over axis ``-2`` of the tokens."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        dropout_rate: float,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        """Build the norm and attention kernel."""
        self.norm = nnx.LayerNorm(num_features=hidden_dim, use_fast_variance=False, rngs=rngs)
        self.attn = nnx.MultiHeadAttention(
            num_heads=num_heads,
            in_features=hidden_dim,
            qkv_features=hidden_dim,
            dropout_rate=dropout_rate,
            attention_fn=flash_dot_product_attention,
            decode=False,
            keep_rngs=False,
            deterministic=False,
            rngs=rngs,
        )

    def __call__(
        self,
        x: jax.Array,
        shift: jax.Array,
        scale: jax.Array,
        gate: jax.Array,
        *,
        mask: jax.Array | None,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Modulate, attend over axis ``-2``, and residually gate."""
        normed = modulate(self.norm(x), shift, scale)
        attended = self.attn(
            inputs_q=normed,
            mask=mask,
            rngs=attention_dropout_rngs(self.attn, rngs),
        )
        return x + gate * attended


class _FactorizedBlock(nnx.Module):
    """A block of temporal, [map cross-attention,] social, and FFN sublayers."""

    def __init__(self, config: FactorizedSceneBackboneConfig, *, rngs: nnx.Rngs) -> None:
        """Build the sublayers and the zero-initialised adaLN projection."""
        hidden = config.hidden_dim
        self.temporal = nnx.List(
            [
                _AdaLNAttentionSublayer(hidden, config.num_heads, config.dropout_rate, rngs=rngs)
                for _ in range(config.num_temporal_layers)
            ]
        )
        self.map_cross: _MapCrossAttentionSublayer | None = (
            _MapCrossAttentionSublayer(
                hidden,
                config.resolved_scene_token_dim,
                config.num_heads,
                config.dropout_rate,
                rngs=rngs,
            )
            if config.use_map_cross_attention
            else None
        )
        self.social = nnx.List(
            [
                _AdaLNAttentionSublayer(hidden, config.num_heads, config.dropout_rate, rngs=rngs)
                for _ in range(config.num_social_layers)
            ]
        )
        self.ffn_norm = nnx.LayerNorm(num_features=hidden, use_fast_variance=False, rngs=rngs)
        self.ffn = FeedForwardNetwork(
            in_features=hidden,
            hidden_features=int(hidden * config.mlp_ratio),
            dropout_rate=config.dropout_rate,
            rngs=rngs,
        )
        num_map_layers = 1 if config.use_map_cross_attention else 0
        self._num_sublayers = (
            config.num_temporal_layers + num_map_layers + config.num_social_layers + 1
        )
        self.adaln = AdaptiveLayerNormModulation(
            AdaptiveLayerNormModulationConfig(
                cond_dim=hidden,
                feature_dim=hidden,
                num_chunks=3 * self._num_sublayers,
                zero_init=True,
            ),
            rngs=rngs,
        )

    def __call__(
        self,
        x: jax.Array,
        conditioning: jax.Array,
        *,
        temporal_mask: jax.Array | None,
        social_mask: jax.Array | None,
        scene_tokens: jax.Array | None,
        scene_mask: jax.Array | None,
        scene_token_valid: jax.Array | None = None,
        dropout_key: jax.Array | None = None,
    ) -> jax.Array:
        """Run temporal, [map], social, and feed-forward passes with adaLN gating."""
        triples = self.adaln(conditioning)
        cursor = 0
        sublayer_idx = 0

        for sublayer in self.temporal:
            shift, scale, gate = triples[cursor : cursor + 3]
            cursor += 3
            x = sublayer(
                x,
                shift[:, None, :],
                scale[:, None, :],
                gate[:, None, :],
                mask=temporal_mask,
                rngs=_sublayer_rngs(dropout_key, sublayer_idx),
            )
            sublayer_idx += 1

        if self.map_cross is not None:
            if scene_tokens is None:
                msg = "map cross-attention block requires scene_tokens"
                raise ValueError(msg)
            shift, scale, gate = triples[cursor : cursor + 3]
            cursor += 3
            x = self.map_cross(
                x,
                shift[:, None, :],
                scale[:, None, :],
                gate[:, None, :],
                scene_tokens,
                mask=scene_mask,
                scene_token_valid=scene_token_valid,
                rngs=_sublayer_rngs(dropout_key, sublayer_idx),
            )
            sublayer_idx += 1

        xs = jnp.swapaxes(x, -3, -2)
        for sublayer in self.social:
            shift, scale, gate = triples[cursor : cursor + 3]
            cursor += 3
            xs = sublayer(
                xs,
                shift[None, :, :],
                scale[None, :, :],
                gate[None, :, :],
                mask=social_mask,
                rngs=_sublayer_rngs(dropout_key, sublayer_idx),
            )
            sublayer_idx += 1
        x = jnp.swapaxes(xs, -3, -2)

        shift, scale, gate = triples[cursor : cursor + 3]
        normed = modulate(self.ffn_norm(x), shift[:, None, :], scale[:, None, :])
        return x + gate[:, None, :] * self.ffn(
            normed, rngs=_sublayer_rngs(dropout_key, sublayer_idx)
        )


def _sanitize_trajectories(
    trajectories: jax.Array,
    agent_valid_mask: jax.Array | None,
    time_valid_mask: jax.Array | None,
) -> jax.Array:
    """Zero out masked agents and timesteps before projection to isolate NaNs."""
    safe = trajectories
    if agent_valid_mask is not None:
        safe = jnp.where(agent_valid_mask[:, jnp.newaxis, jnp.newaxis], safe, 0.0)
    if time_valid_mask is not None:
        safe = jnp.where(time_valid_mask[:, :, jnp.newaxis], safe, 0.0)
    return safe


class FactorizedSceneBackbone(nnx.Module):
    """Factorized temporal + social denoiser for multi-agent trajectories."""

    def __init__(self, config: FactorizedSceneBackboneConfig, *, rngs: nnx.Rngs) -> None:
        """Build projections, embedders, and the factorized blocks.

        Args:
            config: Backbone configuration.
            rngs: NNX random number generators.
        """
        self.config = config
        hidden = config.hidden_dim
        self.input_proj = nnx.Linear(config.state_dim, hidden, rngs=rngs)
        self.context_proj = nnx.Linear(config.context_dim, hidden, rngs=rngs)
        self.timestep_embedder = TimestepEmbedder(hidden, rngs=rngs)
        self.blocks = nnx.List(
            [_FactorizedBlock(config, rngs=rngs) for _ in range(config.num_blocks)]
        )
        self.output_norm = nnx.LayerNorm(num_features=hidden, use_fast_variance=False, rngs=rngs)
        self.output_proj = nnx.Linear(hidden, config.state_dim, rngs=rngs)
        self.output_adaln = AdaptiveLayerNormModulation(
            AdaptiveLayerNormModulationConfig(
                cond_dim=hidden,
                feature_dim=hidden,
                num_chunks=2,
                zero_init=True,
            ),
            rngs=rngs,
        )

    def _needs_dropout_draw(self) -> bool:
        """Return whether dropout is active in the current module mode."""
        if self.config.dropout_rate <= 0.0:
            return False
        return not bool(self.blocks[0].temporal[0].attn.deterministic)

    def _validate_scene_tokens(self, scene_tokens: jax.Array | None) -> None:
        """Enforce the scene-token contract against the map-attention config."""
        if not self.config.use_map_cross_attention:
            if scene_tokens is not None:
                msg = "map cross-attention is disabled; do not pass scene_tokens"
                raise ValueError(msg)
            return
        if scene_tokens is None:
            msg = "map cross-attention is enabled; scene_tokens is required"
            raise ValueError(msg)
        if scene_tokens.ndim != 2:
            msg = (
                f"scene_tokens must be 2-D (num_tokens, scene_token_dim), got {scene_tokens.shape}"
            )
            raise ValueError(msg)
        expected = self.config.resolved_scene_token_dim
        if scene_tokens.shape[1] != expected:
            msg = (
                f"scene_tokens dim {scene_tokens.shape[1]} != configured scene_token_dim {expected}"
            )
            raise ValueError(msg)

    def __call__(
        self,
        noisy_trajectories: jax.Array,
        timestep: jax.Array,
        scene_context: jax.Array,
        *,
        scene_tokens: jax.Array | None = None,
        scene_token_valid: jax.Array | None = None,
        agent_valid_mask: jax.Array | None = None,
        time_valid_mask: jax.Array | None = None,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Predict noise conditioned on per-agent context and fused scene tokens.

        Args:
            noisy_trajectories: Noisy tokens ``(num_agents, future_steps, state_dim)``.
            timestep: Scalar diffusion timestep.
            scene_context: Per-agent context ``(num_agents, context_dim)``.
            scene_tokens: Optional fused scene tokens ``(num_tokens, scene_token_dim)``.
            scene_token_valid: Optional ``(num_tokens,)`` boolean mask.
            agent_valid_mask: Optional ``(num_agents,)`` boolean mask.
            time_valid_mask: Optional ``(num_agents, future_steps)`` boolean mask.
            rngs: Optional call-time NNX random streams (``dropout`` stream used
                when ``dropout_rate > 0`` in train mode).

        Returns:
            Predicted noise, same shape as ``noisy_trajectories``.
        """
        num_agents = noisy_trajectories.shape[0]
        future_steps = noisy_trajectories.shape[1]
        if scene_context.ndim != 2:
            msg = f"scene_context must be 2-D (num_agents, context_dim), got {scene_context.shape}"
            raise ValueError(msg)
        if scene_context.shape[0] != num_agents:
            msg = (
                f"scene_context has {scene_context.shape[0]} rows but there are "
                f"{num_agents} agents; exactly one context row per agent is required"
            )
            raise ValueError(msg)
        if scene_context.shape[1] != self.config.context_dim:
            msg = (
                f"scene_context dim {scene_context.shape[1]} != configured "
                f"context_dim {self.config.context_dim}"
            )
            raise ValueError(msg)
        self._validate_scene_tokens(scene_tokens)

        base_dropout_key: jax.Array | None = None
        if self._needs_dropout_draw():
            if rngs is None:
                msg = "FactorizedSceneBackbone requires call-time rngs with 'dropout' in train mode"
                raise ValueError(msg)
            base_dropout_key = rngs.dropout()

        safe_trajectories = _sanitize_trajectories(
            noisy_trajectories, agent_valid_mask, time_valid_mask
        )
        x = self.input_proj(safe_trajectories)
        x = x + get_1d_sincos_pos_embed(self.config.hidden_dim, future_steps)[None, :, :]

        time_embedding = self.timestep_embedder(jnp.atleast_1d(timestep))[0]
        conditioning = time_embedding[None, :] + self.context_proj(scene_context)

        temporal_mask = _temporal_mask(time_valid_mask, future_steps)
        social_mask = _social_mask(
            agent_valid_mask,
            num_agents,
            use_interaction=self.config.use_social_interaction,
        )
        scene_mask = _scene_token_mask(scene_token_valid)

        def make_block_forward(block_index: int) -> Callable[..., jax.Array]:
            def forward(
                tokens: jax.Array,
                cond: jax.Array,
                fused: jax.Array | None,
                block_key: jax.Array | None,
            ) -> jax.Array:
                return self.blocks[block_index](
                    tokens,
                    cond,
                    temporal_mask=temporal_mask,
                    social_mask=social_mask,
                    scene_tokens=fused,
                    scene_mask=scene_mask,
                    scene_token_valid=scene_token_valid,
                    dropout_key=block_key,
                )

            return forward

        for index in range(len(self.blocks)):
            block_key = (
                None if base_dropout_key is None else jax.random.fold_in(base_dropout_key, index)
            )
            forward = make_block_forward(index)
            if self.config.gradient_checkpointing:
                forward = apply_remat(forward)
            x = forward(x, conditioning, scene_tokens, block_key)

        shift, scale = self.output_adaln(conditioning)
        x = modulate(self.output_norm(x), shift[:, None, :], scale[:, None, :])
        return self.output_proj(x)
