"""Multi-expert Rewarded Weight-Soup parameter interpolation.

Implements parameter-space linear mode interpolation across a base model and
one or more single-reward fine-tuned experts (Wortsman et al., ICML 2022;
Ramé et al., NeurIPS 2023 *Rewarded Soups*), sweeping the simplex to trace
multi-objective Pareto fronts at zero inference overhead.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx


_SIMPLEX_SUM_TOLERANCE = 1e-6


def _validate_simplex_weights(weight_list: list[float]) -> None:
    """Enforce non-negativity and unit sum on simplex mixing weights."""
    if any(w < 0.0 for w in weight_list):
        msg = f"Simplex weights must be non-negative, got {weight_list}"
        raise ValueError(msg)
    total = sum(weight_list)
    if abs(total - 1.0) > _SIMPLEX_SUM_TOLERANCE:
        msg = f"Simplex weights must sum to 1.0 (tol={_SIMPLEX_SUM_TOLERANCE}), got {total}"
        raise ValueError(msg)


def _validate_soup_inputs[M: nnx.Module](
    models: Sequence[M],
    weights: Sequence[float] | jax.Array,
    *,
    validate_simplex: bool,
) -> list[float]:
    """Validate model count, weight finiteness, and optional simplex constraints."""
    if not models:
        msg = "models must contain at least one nnx.Module"
        raise ValueError(msg)
    host_weights = jax.device_get(weights) if isinstance(weights, jax.Array) else weights
    weight_list = [float(w) for w in host_weights]
    if len(weight_list) != len(models):
        msg = (
            f"models and weights must have the same length, "
            f"got {len(models)} and {len(weight_list)}"
        )
        raise ValueError(msg)
    if not all(math.isfinite(w) for w in weight_list):
        msg = f"All soup weights must be finite, got {weight_list}"
        raise ValueError(msg)
    if validate_simplex:
        _validate_simplex_weights(weight_list)
    return weight_list


def _collect_aligned_params[M: nnx.Module](
    models: Sequence[M],
    base_graphdef: nnx.GraphDef[M],
    base_params: nnx.State[Any, Any],
) -> list[nnx.State[Any, Any]]:
    """Extract parameter states after verifying every model shares ``base_graphdef``."""
    param_states = [base_params]
    for idx, candidate in enumerate(models[1:], start=1):
        cand_graphdef, cand_params, _ = nnx.split(candidate, nnx.Param, ...)
        if cand_graphdef != base_graphdef:
            msg = (
                f"All soup models must have identical NNX graph structure; "
                f"model at index {idx} differs from model 0"
            )
            raise ValueError(msg)
        param_states.append(cand_params)
    return param_states


def make_rewarded_soup[M: nnx.Module](
    models: Sequence[M],
    weights: Sequence[float] | jax.Array,
    *,
    validate_simplex: bool = True,
) -> M:
    """Form an N-model parameter-space Rewarded Soup: ``theta = sum_k w_k * theta_k``.

    Only ``nnx.Param`` leaves are interpolated; non-parameter buffers (such as
    noise schedules or RNG state) are taken from ``models[0]`` and copied so
    returned arrays never alias the input models' device buffers. All input
    models are left untouched.

    Args:
        models: Non-empty sequence of structurally identical ``nnx.Module``
            instances (for example ``TrajectoryDiffusionModel`` or
            ``MapConditionedTrajectoryModel``).
        weights: Mixing weights with the same length as ``models``.
        validate_simplex: If ``True`` (default), require non-negative weights
            summing to ``1.0`` within ``1e-6``. Set ``False`` to allow affine
            extrapolation.

    Returns:
        A new module of the same type carrying the interpolated parameters and
        isolated copies of non-parameter buffers.

    Raises:
        ValueError: If ``models`` is empty, ``weights`` length mismatches or
            violates finiteness/simplex constraints, or module structures differ.
    """
    weight_list = _validate_soup_inputs(models, weights, validate_simplex=validate_simplex)

    base_graphdef, base_params, base_rest = nnx.split(models[0], nnx.Param, ...)
    param_states = _collect_aligned_params(models, base_graphdef, base_params)

    def _combine_leaves(*leaves: jax.Array) -> jax.Array:
        acc = jnp.asarray(weight_list[0], dtype=leaves[0].dtype) * leaves[0]
        for weight, leaf in zip(weight_list[1:], leaves[1:], strict=True):
            acc = acc + jnp.asarray(weight, dtype=leaf.dtype) * leaf
        return acc

    souped_params = jax.tree.map(_combine_leaves, *param_states)
    isolated_rest = jax.tree.map(
        lambda leaf: leaf.copy() if isinstance(leaf, jax.Array) else leaf,
        base_rest,
    )
    return nnx.merge(base_graphdef, souped_params, isolated_rest)


def make_weight_soup[M: nnx.Module](
    base_model: M,
    target_model: M,
    interpolation_weight: float,
) -> M:
    """Interpolate two models: ``theta = (1 - lam) * theta_base + lam * theta_target``.

    Convenience wrapper over :func:`make_rewarded_soup` for the two-model
    endpoint interpolation between an unsteered base model and one expert.

    Args:
        base_model: The unsteered reference model (``lam = 0`` endpoint).
        target_model: The reward-fine-tuned expert (``lam = 1`` endpoint).
        interpolation_weight: Scalar ``lam`` in ``[0.0, 1.0]``.

    Returns:
        A new model carrying the interpolated parameters and isolated buffers.

    Raises:
        ValueError: If ``interpolation_weight`` is outside ``[0.0, 1.0]``.
    """
    if not (math.isfinite(interpolation_weight) and 0.0 <= interpolation_weight <= 1.0):
        msg = f"interpolation_weight must be in [0.0, 1.0], got {interpolation_weight}"
        raise ValueError(msg)
    return make_rewarded_soup(
        (base_model, target_model),
        (1.0 - interpolation_weight, interpolation_weight),
    )


def _integer_compositions(total: int, parts: int) -> list[tuple[int, ...]]:
    """Return all ``parts``-tuples of non-negative integers summing to ``total``."""
    if parts == 1:
        return [(total,)]
    result: list[tuple[int, ...]] = []
    for head in range(total, -1, -1):
        for tail in _integer_compositions(total - head, parts - 1):
            result.append((head, *tail))
    return result


def simplex_grid(num_models: int, steps: int) -> tuple[tuple[float, ...], ...]:
    """Generate a uniform barycentric lattice on the ``(num_models - 1)``-simplex.

    Args:
        num_models: Number of models ``K >= 1``.
        steps: Number of grid subdivisions per edge ``S >= 1``.

    Returns:
        Tuple of ``C(S + K - 1, K - 1)`` simplex weight tuples summing to ``1.0``.

    Raises:
        ValueError: If ``num_models < 1`` or ``steps < 1``.
    """
    if num_models < 1:
        msg = f"num_models must be >= 1, got {num_models}"
        raise ValueError(msg)
    if steps < 1:
        msg = f"steps must be >= 1, got {steps}"
        raise ValueError(msg)
    return tuple(
        tuple(count / steps for count in comp) for comp in _integer_compositions(steps, num_models)
    )
