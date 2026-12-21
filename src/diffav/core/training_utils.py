"""Shared training utilities for gradient safety and diagnostics.

Provides JIT-compatible gradient processing functions used by both
the trajectory trainer and the DPO alignment trainer.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp


def nan_safe_gradients(
    loss: jax.Array,
    grads: Any,
) -> tuple[Any, jax.Array]:
    """Zero gradients when non-finite (NaN or +/-Inf) values appear in loss or gradients.

    JIT-compatible: uses ``jnp.where`` instead of Python branching so both
    forward values and reverse-mode derivatives remain finite.

    Args:
        loss: Scalar loss value to check for finiteness.
        grads: PyTree of gradients (e.g. from ``nnx.value_and_grad``).

    Returns:
        Tuple of ``(safe_grads, has_nonfinite)`` where ``safe_grads`` has all
        array leaves zeroed if any non-finite value was found, and
        ``has_nonfinite`` is a scalar boolean array.
    """
    grad_leaves = jax.tree_util.tree_leaves(grads)

    all_finite = jnp.isfinite(loss)
    for g in grad_leaves:
        if hasattr(g, "shape"):
            all_finite = all_finite & jnp.all(jnp.isfinite(g))
    has_nonfinite = ~all_finite

    safe_grads = jax.tree_util.tree_map(
        lambda g: jnp.where(has_nonfinite, jnp.zeros_like(g), g) if hasattr(g, "shape") else g,
        grads,
    )
    return safe_grads, has_nonfinite
