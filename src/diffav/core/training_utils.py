"""Shared training utilities for gradient safety and diagnostics.

Provides JIT-compatible gradient processing functions used by both
the trajectory trainer and the DPO alignment trainer.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx
from jax.sharding import NamedSharding, PartitionSpec
from substrax.spmd.data_parallel import place_nnx_state_on_shards


def replicate_module_on_mesh(
    module: nnx.Module | nnx.Optimizer[Any], mesh: jax.sharding.Mesh
) -> None:
    """Replicate all NNX variables and array buffers of ``module`` onto ``mesh``.

    Uses :func:`substrax.spmd.data_parallel.place_nnx_state_on_shards` for all
    :class:`flax.nnx.Variable` leaves and ``jax.reshard`` for any plain
    ``jax.Array`` buffers (such as precomputed diffusion noise-schedule arrays)
    held on the module.

    Args:
        module: Flax NNX module or optimizer whose state should be replicated.
        mesh: Target JAX device mesh.
    """
    replicated_filter: dict[nnx.filterlib.Filter, PartitionSpec] = {
        nnx.Everything(): PartitionSpec()
    }
    var_state = nnx.state(module, nnx.Variable)
    if jax.tree.leaves(var_state):
        nnx.update(module, place_nnx_state_on_shards(var_state, mesh, replicated_filter))
    buffer_state = nnx.state(module, nnx.Not(nnx.Variable))
    if jax.tree.leaves(buffer_state):
        replicated = NamedSharding(mesh, PartitionSpec())
        sharded_buffers = jax.tree.map(
            lambda leaf: jax.reshard(leaf, replicated) if isinstance(leaf, jax.Array) else leaf,
            buffer_state,
        )
        nnx.update(module, sharded_buffers)


def nan_safe_gradients(
    loss: jax.Array,
    grads: Any,
) -> tuple[Any, jax.Array]:
    """Zero gradients when non-finite (NaN or +/-Inf) values appear in loss or gradients.

    JIT-compatible: uses double-``jnp.where`` instead of Python branching so both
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

    has_nonfinite = ~jnp.isfinite(loss)
    for g in grad_leaves:
        if hasattr(g, "shape"):
            has_nonfinite = has_nonfinite | jnp.any(~jnp.isfinite(g))

    def _sanitize_leaf(g: Any) -> Any:
        if not hasattr(g, "shape"):
            return g
        zeros = jnp.zeros_like(g)
        finite_g = jnp.where(jnp.isfinite(g), g, zeros)
        return jnp.where(has_nonfinite, zeros, finite_g)

    safe_grads = jax.tree_util.tree_map(_sanitize_leaf, grads)
    return safe_grads, has_nonfinite
