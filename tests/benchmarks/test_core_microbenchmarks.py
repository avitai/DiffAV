"""Fast CodSpeed microbenchmarks for core DiffAV numerical primitives."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from diffav.core.geometry import (
    cartesian_to_frenet,
    FrenetReferencePoint,
    RoadEdges,
    signed_distance_to_polylines,
)
from diffav.core.stl import Always, And, Eventually, Predicate
from diffav.evaluation.wosac_metametric import compute_rounded_box_distances
from diffav.physics.kinematics import BicycleModelConstraint, compute_kinematic_features


def test_bench_signed_distance_to_polylines(benchmark: Any) -> None:
    """Benchmark JIT-compiled signed distance to oriented road-edge polylines."""
    poly = np.array(
        [[-50.0, -10.0, 0.0], [50.0, -10.0, 0.0], [50.0, 10.0, 0.0], [-50.0, 10.0, 0.0]],
        dtype=np.float32,
    )
    edges = RoadEdges.from_polylines([poly] * 4)
    points = jnp.zeros((64, 3), dtype=jnp.float32)
    fn = jax.jit(lambda p: signed_distance_to_polylines(p, edges.polylines, edges.is_cyclic))
    fn(points).block_until_ready()
    out = benchmark(lambda: fn(points).block_until_ready())
    assert out.shape == (64,)


def test_bench_stl_quantitative_robustness(benchmark: Any) -> None:
    """Benchmark JIT-compiled parallel masked STL robustness."""
    signal = jax.random.normal(jax.random.key(0), (8, 40, 2))
    formula = And(
        left=Eventually(subformula=Predicate(fn=lambda s: s[..., 0]), interval=(0, 10)),
        right=Always(subformula=Predicate(fn=lambda s: s[..., 1]), interval=(0, 10)),
    )
    fn = jax.jit(lambda s: formula.robustness(s, approx_method="softmax", temperature=5.0))
    fn(signal).block_until_ready()
    out = benchmark(lambda: fn(signal).block_until_ready())
    assert out.shape == (8, 40)


def test_bench_rounded_box_distances(benchmark: Any) -> None:
    """Benchmark JIT-compiled rounded-OBB Minkowski signed clearance."""
    centers = jax.random.normal(jax.random.key(1), (16, 2)) * 20.0
    headings = jax.random.uniform(jax.random.key(2), (16,), minval=-jnp.pi, maxval=jnp.pi)
    dims = jnp.broadcast_to(jnp.array([4.5, 2.0], dtype=jnp.float32), (16, 2))
    valid = jnp.ones((16,), dtype=bool)
    fn = jax.jit(compute_rounded_box_distances)
    fn(centers, headings, dims, valid).block_until_ready()
    out = benchmark(lambda: fn(centers, headings, dims, valid).block_until_ready())
    assert out.shape == (16,)


def test_bench_bicycle_and_frenet_primitives(benchmark: Any) -> None:
    """Benchmark JIT-compiled bicycle residuals, kinematic features, and Frenet transform."""
    constraint = BicycleModelConstraint()
    traj = jnp.zeros((8, 40, 4), dtype=jnp.float32).at[..., 3].set(10.0)
    ref = FrenetReferencePoint(
        s=jnp.zeros((8,), dtype=jnp.float32),
        x=jnp.zeros((8,), dtype=jnp.float32),
        y=jnp.zeros((8,), dtype=jnp.float32),
        theta=jnp.zeros((8,), dtype=jnp.float32),
        kappa=jnp.full((8,), 0.02, dtype=jnp.float32),
        dkappa=jnp.zeros((8,), dtype=jnp.float32),
    )

    @jax.jit
    def _kernel(t: jax.Array) -> jax.Array:
        res = constraint.compute_residuals(t)
        spd, _, _, _ = compute_kinematic_features(
            t[..., 0], t[..., 1], jnp.zeros_like(t[..., 0]), t[..., 2]
        )
        fr = cartesian_to_frenet(
            ref,
            x=t[:, 0, 0],
            y=t[:, 0, 1],
            v=t[:, 0, 3],
            a=jnp.zeros((8,), dtype=jnp.float32),
            theta=t[:, 0, 2],
            kappa=jnp.zeros((8,), dtype=jnp.float32),
        )
        return res + jnp.nanmean(spd) + jnp.mean(fr.d)

    _kernel(traj).block_until_ready()
    out = benchmark(lambda: _kernel(traj).block_until_ready())
    assert bool(jnp.isfinite(out))
