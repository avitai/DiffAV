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
    """Zero gradients when NaN is detected in loss or gradient leaves.

    JIT-compatible: uses ``jnp.where`` instead of Python branching.

    Args:
        loss: Scalar loss value to check for NaN.
        grads: PyTree of gradients (e.g. from ``nnx.value_and_grad``).

    Returns:
        Tuple of ``(safe_grads, has_nan)`` where ``safe_grads`` has all
        array leaves zeroed if any NaN was found, and ``has_nan`` is a
        scalar boolean array.
    """
    grad_leaves = jax.tree_util.tree_leaves(grads)

    has_nan = jnp.isnan(loss)
    for g in grad_leaves:
        if hasattr(g, "shape"):
            has_nan = has_nan | jnp.any(jnp.isnan(g))

    safe_grads = jax.tree_util.tree_map(
        lambda g: jnp.where(has_nan, jnp.zeros_like(g), g) if hasattr(g, "shape") else g,
        grads,
    )
    return safe_grads, has_nan
