"""Shared dropout-stream helpers for datarax encoder operators."""

from __future__ import annotations

import jax
from datarax.core.config import OperatorConfig
from datarax.core.operator import OperatorModule, require_key
from flax import nnx


def enable_dropout_stream_if_needed(config: OperatorConfig, dropout_rate: float) -> None:
    """Enable datarax per-record ``dropout`` RNG stream when ``dropout_rate > 0``."""
    if dropout_rate > 0.0 and not config.stochastic:
        object.__setattr__(config, "stochastic", True)
        if config.stream_name is None:
            object.__setattr__(config, "stream_name", "dropout")


def is_dropout_active(module: nnx.Module, dropout_rate: float) -> bool:
    """Return ``True`` when ``dropout_rate > 0`` and any child dropout leaf is in train mode."""
    if dropout_rate <= 0.0:
        return False
    return any(
        isinstance(sub, nnx.Dropout | nnx.MultiHeadAttention) and sub.deterministic is False
        for _, sub in nnx.iter_modules(module)
    )


def resolve_dropout_key(
    operator: OperatorModule,
    dropout_rate: float,
    key: jax.Array | None,
) -> jax.Array | None:
    """Return the active call-time dropout key, or ``None`` when deterministic.

    Args:
        operator: Datarax operator whose child dropout modules are inspected.
        dropout_rate: Configured dropout probability.
        key: Explicit call-time JAX PRNG key, or ``None``.

    Returns:
        Validated JAX PRNG key when dropout is active, otherwise ``None``.

    Raises:
        ValueError: When dropout is active in train mode and ``key`` is ``None``.
    """
    if not is_dropout_active(operator, dropout_rate):
        return None
    return require_key(key, operator)
