"""Structured validity and evaluation masks for multi-agent driving scenes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp


def to_bool_mask(mask: Any) -> jax.Array:
    """Convert a boolean, integer, or real floating-point validity mask to ``jnp.bool_``.

    Safe under ``jax.numpy_dtype_promotion("strict")`` and ``jax.debug_nans(True)``.
    Treats positive values as ``True`` and ``0``, ``-0.0``, negative values,
    ``-inf``, and ``NaN`` as ``False`` (avoiding ``jnp.asarray(jnp.nan, dtype=bool)
    -> True``). Boolean JAX arrays pass through unchanged without copying.

    Args:
        mask: Validity mask array-like where ``True`` or positive entries denote
            active positions.

    Returns:
        Boolean JAX array matching the shape of ``mask``.

    Raises:
        TypeError: If ``mask`` has a complex dtype.
    """
    arr = mask if isinstance(mask, jax.Array) else jnp.asarray(mask)
    if arr.dtype == jnp.bool_:
        return arr
    if jnp.issubdtype(arr.dtype, jnp.complexfloating):
        msg = f"to_bool_mask does not accept complex masks, got {arr.dtype}"
        raise TypeError(msg)
    zero = jnp.asarray(0.0 if jnp.issubdtype(arr.dtype, jnp.floating) else 0, dtype=arr.dtype)
    return arr > zero


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class SceneMaskBundle:
    """Unified validity masks for agents, timesteps, evaluated tracks, and scene tokens.

    Registered as a JAX PyTree so instances trace cleanly through ``jax.jit``,
    ``jax.vmap``, and ``jax.grad``.

    Attributes:
        agent_valid: Per-agent boolean validity, shape ``(..., num_agents)``.
        step_valid: Per-agent, per-timestep boolean validity,
            shape ``(..., num_agents, num_steps)``.
        evaluated_mask: Optional boolean mask of evaluated/predicted target tracks
            (e.g. ``tracks_to_predict``), shape ``(..., num_agents)``.
        scene_token_valid: Optional boolean mask for fused conditioning tokens,
            shape ``(..., num_tokens)``.
    """

    agent_valid: jax.Array
    step_valid: jax.Array
    evaluated_mask: jax.Array | None = None
    scene_token_valid: jax.Array | None = None

    def __post_init__(self) -> None:
        """Validate concrete rank and leading-dimension alignment when unbatched."""
        if self.step_valid.ndim >= 2 and self.agent_valid.ndim >= 1:
            expected_agents = self.step_valid.shape[-2]
            actual_agents = self.agent_valid.shape[-1]
            if actual_agents != expected_agents:
                msg = (
                    f"agent_valid trailing dimension ({actual_agents}) must match "
                    f"step_valid agent dimension ({expected_agents})"
                )
                raise ValueError(msg)
        if (
            self.evaluated_mask is not None
            and self.evaluated_mask.shape[-1] != self.agent_valid.shape[-1]
        ):
            msg = (
                f"evaluated_mask trailing dimension ({self.evaluated_mask.shape[-1]}) "
                f"must match agent_valid ({self.agent_valid.shape[-1]})"
            )
            raise ValueError(msg)

    @classmethod
    def from_step_valid(
        cls,
        step_valid: jax.Array,
        *,
        evaluated_mask: jax.Array | None = None,
        scene_token_valid: jax.Array | None = None,
    ) -> SceneMaskBundle:
        """Construct a :class:`SceneMaskBundle` from per-step validity.

        Args:
            step_valid: Per-step validity ``(..., num_agents, num_steps)``.
            evaluated_mask: Optional evaluated-agent mask ``(..., num_agents)``.
            scene_token_valid: Optional scene-token mask ``(..., num_tokens)``.

        Returns:
            Populated :class:`SceneMaskBundle`.
        """
        step_bool = to_bool_mask(step_valid)
        agent_bool = jnp.any(step_bool, axis=-1)
        eval_bool = None if evaluated_mask is None else to_bool_mask(evaluated_mask)
        tok_bool = None if scene_token_valid is None else to_bool_mask(scene_token_valid)
        return cls(
            agent_valid=agent_bool,
            step_valid=step_bool,
            evaluated_mask=eval_bool,
            scene_token_valid=tok_bool,
        )

    @property
    def transition_valid(self) -> jax.Array:
        """Boolean mask for consecutive step transitions ``(..., num_agents, num_steps - 1)``."""
        step_bool = self.step_valid.astype(bool)
        return step_bool[..., :-1] & step_bool[..., 1:]

    @property
    def pair_step_valid(self) -> jax.Array:
        """Ordered non-self pair validity per step ``(..., num_agents, num_agents, num_steps)``."""
        step_bool = self.step_valid.astype(bool)
        num_agents = step_bool.shape[-2]
        both = step_bool[..., :, None, :] & step_bool[..., None, :, :]
        not_self = ~jnp.eye(num_agents, dtype=bool)[..., :, :, None]
        return both & not_self

    @property
    def active_evaluated_agents(self) -> jax.Array:
        """Boolean mask of agents that are both valid and marked for evaluation."""
        base = self.agent_valid.astype(bool)
        if self.evaluated_mask is None:
            return base
        return base & self.evaluated_mask.astype(bool)

    @property
    def has_valid_scene_tokens(self) -> jax.Array:
        """Scalar/batched boolean indicating whether at least one scene token is valid."""
        if self.scene_token_valid is None:
            return jnp.asarray(True)
        return jnp.any(self.scene_token_valid.astype(bool), axis=-1)
