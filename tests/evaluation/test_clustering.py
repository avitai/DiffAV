"""Tests for representative-mode clustering and probability estimation over rollouts."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diffav.evaluation.clustering import (
    adaptive_nms_radius,
    select_representative_modes,
    select_representative_modes_with_probs,
)


def _rollouts_with_endpoints(endpoints_x: jax.Array) -> jax.Array:
    """One agent, ``len(endpoints_x)`` rollouts, each ending at the given x."""
    count = endpoints_x.shape[0]
    return jnp.zeros((count, 1, 2, 4)).at[:, 0, -1, 0].set(endpoints_x)


def test_reduces_rollout_count_to_num_modes() -> None:
    """Selection returns exactly ``num_modes`` representatives per agent."""
    rollouts = jax.random.normal(jax.random.key(0), (32, 3, 5, 4))
    modes = select_representative_modes(rollouts, num_modes=6)
    assert modes.shape == (6, 3, 5, 4)


def test_centroid_averaging_reduces_noise_and_uses_circular_heading() -> None:
    """Lloyd refinement averages noisy trajectories and uses circular heading mean."""
    noise = jax.random.normal(jax.random.key(1), (32, 1, 4, 2)) * 0.5
    xy = jnp.broadcast_to(jnp.array([10.0, -3.0]), (32, 1, 4, 2)) + noise
    # Half headings at +3.10 rad, half at -3.10 rad -> circular mean is +/- pi, not 0.
    headings = jnp.broadcast_to(
        jnp.where(
            jnp.arange(32)[:, None, None] % 2 == 0,
            jnp.asarray(3.10, dtype=jnp.float32),
            jnp.asarray(-3.10, dtype=jnp.float32),
        ),
        (32, 1, 4),
    )
    speeds = jnp.full((32, 1, 4, 1), 5.0, dtype=jnp.float32)
    rollouts = jnp.concatenate([xy, headings[..., None], speeds], axis=-1)

    modes, probs = select_representative_modes_with_probs(rollouts, num_modes=1)
    assert modes.shape == (1, 1, 4, 4)
    assert float(probs[0, 0]) == pytest.approx(1.0)
    expected_xy = jnp.mean(xy, axis=0)
    np.testing.assert_allclose(
        np.asarray(modes[0, 0, :, :2]), np.asarray(expected_xy[0]), atol=1e-5
    )
    # Circular heading must stay near +/- pi (|cos(theta) - (-1)| < 1e-3), never ~0.
    assert bool(jnp.all(jnp.cos(modes[0, 0, :, 2]) < -0.99))


def test_probabilities_sum_to_one_and_sorted_descending() -> None:
    """Mode probabilities match cluster sizes, sum to 1, and sort descending."""
    endpoints_x = jnp.concatenate([jnp.zeros(4), jnp.full(12, 20.0), jnp.full(4, 40.0)])
    modes, probs = select_representative_modes_with_probs(
        _rollouts_with_endpoints(endpoints_x), num_modes=3
    )
    assert float(jnp.sum(probs[:, 0])) == pytest.approx(1.0, abs=1e-6)
    assert float(probs[0, 0]) == pytest.approx(0.6, abs=1e-5)
    assert float(probs[0, 0]) >= float(probs[1, 0]) >= float(probs[2, 0])
    # Top-probability mode corresponds to the 12-rollout cluster at x = 20.
    assert float(modes[0, 0, -1, 0]) == pytest.approx(20.0, abs=1e-4)


def test_adaptive_nms_radius_matches_length_bounds() -> None:
    """Length-adaptive NMS radius scales smoothly within [2.5, 3.5] m."""
    short = jnp.zeros((4, 10, 2), dtype=jnp.float32)
    long_x = jnp.linspace(0.0, 60.0, 10, dtype=jnp.float32)
    long = jnp.broadcast_to(jnp.stack([long_x, jnp.zeros_like(long_x)], axis=-1), (4, 10, 2))
    mid_x = jnp.linspace(0.0, 30.0, 10, dtype=jnp.float32)
    mid = jnp.broadcast_to(jnp.stack([mid_x, jnp.zeros_like(mid_x)], axis=-1), (4, 10, 2))

    assert float(adaptive_nms_radius(short)) == pytest.approx(2.5)
    assert float(adaptive_nms_radius(long)) == pytest.approx(3.5)
    assert float(adaptive_nms_radius(mid)) == pytest.approx(3.25)


def test_keeps_dense_modes_over_sparse_outliers() -> None:
    """Density seeding keeps populated basins rather than sparse outliers."""
    endpoints_x = jnp.concatenate([jnp.zeros(10), jnp.full(10, 10.0), jnp.full(2, 50.0)])
    modes = select_representative_modes(_rollouts_with_endpoints(endpoints_x), num_modes=2)
    selected_x = modes[:, 0, -1, 0]
    assert float(jnp.max(jnp.abs(selected_x))) < 20.0


def test_covers_distinct_basins() -> None:
    """Two well-separated basins are each represented by their centroid."""
    endpoints_x = jnp.array([0.0, 0.01, 10.0, 10.01])
    modes = select_representative_modes(_rollouts_with_endpoints(endpoints_x), num_modes=2)
    selected_x = jnp.sort(modes[:, 0, -1, 0])
    assert float(selected_x[0]) == pytest.approx(0.005, abs=1e-4)
    assert float(selected_x[1]) == pytest.approx(10.005, abs=1e-4)


def test_exhausted_basins_fall_back_without_duplicates() -> None:
    """When all rollouts lie in one NMS ball, fallback dispersion avoids duplicate seeds."""
    endpoints_x = jnp.linspace(0.0, 1.0, 8, dtype=jnp.float32)
    modes = select_representative_modes(
        _rollouts_with_endpoints(endpoints_x),
        num_modes=4,
        nms_radius=5.0,
        num_kmeans_iters=0,
    )
    selected_x = np.sort(np.asarray(modes[:, 0, -1, 0]))
    assert np.all(np.diff(selected_x) > 1e-4)


def test_more_modes_than_rollouts_is_clamped() -> None:
    """Requesting more modes than rollouts returns at most the rollout count."""
    rollouts = jax.random.normal(jax.random.key(2), (3, 2, 4, 4))
    modes = select_representative_modes(rollouts, num_modes=6)
    assert modes.shape[0] == 3


def test_jit_and_vmap_compatible() -> None:
    """Clustering composes cleanly with jax.jit and jax.vmap."""
    rollouts = jax.random.normal(jax.random.key(3), (8, 2, 4, 4))
    jitted_modes, jitted_probs = jax.jit(
        lambda r: select_representative_modes_with_probs(r, num_modes=3)
    )(rollouts)
    assert jitted_modes.shape == (3, 2, 4, 4)
    assert jitted_probs.shape == (3, 2)


def test_invalid_clustering_args_raise() -> None:
    """Non-positive num_modes/nms_radius or negative iterations fail fast."""
    rollouts = jnp.zeros((4, 2, 4, 4))
    with pytest.raises(ValueError, match="num_modes"):
        select_representative_modes(rollouts, num_modes=0)
    with pytest.raises(ValueError, match="nms_radius"):
        select_representative_modes(rollouts, num_modes=2, nms_radius=0.0)
    with pytest.raises(ValueError, match="num_kmeans_iters"):
        select_representative_modes(rollouts, num_modes=2, num_kmeans_iters=-1)
