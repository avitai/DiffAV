"""Differentiable discrete Beer-Lambert volume-rendering transmittance quadrature.

Shared between LiDAR soft first-hit ray casting and NeRF volumetric rendering
following Max (1995) and Mildenhall et al. (2020).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def beer_lambert_weights(optical_depth_step: jax.Array) -> jax.Array:
    """Compute discrete Beer-Lambert volume-rendering weights along the last axis.

    Evaluates per-step opacity ``alpha_i = 1 - exp(-tau_i)`` via ``-expm1`` and
    exclusive accumulated transmittance ``T_i = exp(-sum_{j < i} tau_j)``,
    returning ``w_i = alpha_i * T_i``. Non-positive optical depths are clipped
    at zero so transmittance remains monotonically non-increasing in ``(0, 1]``.

    Args:
        optical_depth_step: Per-step optical depths ``sigma_i * delta_i`` along
            each ray, shape ``(..., num_steps)``.

    Returns:
        Per-step quadrature weights ``w_i``, shape ``(..., num_steps)``.
    """
    nonneg_depth = jnp.clip(optical_depth_step, 0.0, None)
    alpha = -jnp.expm1(-nonneg_depth)
    zeros = jnp.zeros((*nonneg_depth.shape[:-1], 1), dtype=nonneg_depth.dtype)
    exclusive_depth = jnp.concatenate(
        [zeros, jnp.cumsum(nonneg_depth[..., :-1], axis=-1)],
        axis=-1,
    )
    transmittance = jnp.exp(-exclusive_depth)
    return alpha * transmittance
