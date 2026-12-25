"""Tests for on-manifold SE(2) trajectory smoothing via opifex Lie groups and LM."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.typing import DTypeLike
from opifex.geometry.algebra import SE2Group
from substrax.testing import TraceCounter
from substrax.testing.accuracy import assert_forward_error

from diffav.planners import SE2SmootherConfig, SE2SmootherResult, smooth_se2_trajectory


def _make_arc_poses(
    num_steps: int = 16,
    *,
    start_angle: float = 2.6,
    end_angle: float = 3.7,
    radius: float = 15.0,
    dtype: DTypeLike = jnp.float64,
) -> jax.Array:
    """Construct a constant-curvature circular arc crossing the +-pi heading cut."""
    angles = jnp.linspace(start_angle, end_angle, num_steps, dtype=dtype)
    wrapped = jnp.arctan2(jnp.sin(angles), jnp.cos(angles))
    return jnp.stack([radius * jnp.sin(angles), -radius * jnp.cos(angles), wrapped], axis=-1)


def _mean_body_lateral_slip(poses: jax.Array) -> float:
    """Mean absolute body-frame lateral displacement |Delta y| in se(2)."""
    se2 = SE2Group()
    transforms = se2.from_angle_translation(poses[:, 2], poses[:, :2])
    rel = se2.log_map(se2.compose(se2.inverse(transforms[:-1]), transforms[1:]))
    return float(jnp.mean(jnp.abs(rel[:, 1])))


class TestSE2SmootherConfig:
    """Validation tests for SE2SmootherConfig."""

    def test_rejects_invalid_weights_and_bounds(self) -> None:
        with pytest.raises(ValueError, match="position_weight"):
            SE2SmootherConfig(position_weight=0.0)
        with pytest.raises(ValueError, match="heading_weight"):
            SE2SmootherConfig(heading_weight=-1.0)
        with pytest.raises(ValueError, match="lateral_slip_weight"):
            SE2SmootherConfig(lateral_slip_weight=-0.5)
        with pytest.raises(ValueError, match="curvature_weight"):
            SE2SmootherConfig(curvature_weight=-0.1)
        with pytest.raises(ValueError, match="velocity_smoothness_weight"):
            SE2SmootherConfig(velocity_smoothness_weight=-1.0)
        with pytest.raises(ValueError, match="anchor_weight"):
            SE2SmootherConfig(anchor_weight=0.0)
        with pytest.raises(ValueError, match="max_iterations"):
            SE2SmootherConfig(max_iterations=0)
        with pytest.raises(ValueError, match="max_position_correction_m"):
            SE2SmootherConfig(max_position_correction_m=0.0)
        with pytest.raises(ValueError, match="max_heading_correction_rad"):
            SE2SmootherConfig(max_heading_correction_rad=-0.1)
        with pytest.raises(ValueError, match="lateral_slip_weight"):
            SE2SmootherConfig(lateral_slip_weight=float("nan"))
        with pytest.raises(ValueError, match="position_weight"):
            SE2SmootherConfig(position_weight=float("inf"))
        with pytest.raises(TypeError, match="max_iterations"):
            SE2SmootherConfig(max_iterations=True)


class TestSmoothSE2Trajectory:
    """Numerical accuracy, transform compatibility, and efficiency checks."""

    def test_smooths_noisy_arc_across_pi_branch_cut_and_reduces_lateral_slip(self) -> None:
        """On-manifold SE(2) smoothing handles +-pi wrap seamlessly and cuts lateral slip."""
        with jax.enable_x64(True):
            arc = _make_arc_poses(num_steps=16, dtype=jnp.float64)
            rng = np.random.default_rng(7)
            noise = jnp.asarray(
                rng.normal(scale=[0.14, 0.14, 0.05], size=(16, 3)), dtype=jnp.float64
            )
            noise = noise.at[0].set(0.0)
            noisy = arc + noise

            res_block = smooth_se2_trajectory(noisy, SE2SmootherConfig(), blockwise=True)
            res_dense = smooth_se2_trajectory(noisy, SE2SmootherConfig(), blockwise=False)

            assert isinstance(res_block, SE2SmootherResult)
            assert bool(res_block.converged)
            assert bool(res_dense.converged)
            assert res_block.poses.dtype == jnp.float64
            # Blockwise QR and dense QR converge to the same optimum.
            assert_forward_error(
                res_block.poses,
                res_dense.poses,
                condition=1.0,
                what="blockwise vs dense SE(2) smoothed poses",
            )
            # Initial pose stays anchored; lateral slip drops substantially.
            assert float(jnp.max(jnp.abs(res_block.poses[0, :2] - noisy[0, :2]))) < 1e-2
            assert _mean_body_lateral_slip(res_block.poses) < 0.1 * _mean_body_lateral_slip(noisy)

    def test_coleman_li_box_bounds_respect_corridor_limits(self) -> None:
        """Optional max position/heading corrections stay strictly within box bounds."""
        with jax.enable_x64(True):
            arc = _make_arc_poses(num_steps=12, dtype=jnp.float64)
            rng = np.random.default_rng(11)
            noisy = arc + jnp.asarray(
                rng.normal(scale=[0.2, 0.2, 0.06], size=(12, 3)), dtype=jnp.float64
            ).at[0].set(0.0)
            cfg = SE2SmootherConfig(
                max_position_correction_m=0.05,
                max_heading_correction_rad=0.02,
            )
            res_dense = smooth_se2_trajectory(noisy, cfg, blockwise=False)
            res_block = smooth_se2_trajectory(noisy, cfg, blockwise=True)
            assert bool(res_dense.converged) and bool(res_block.converged)
            assert_forward_error(
                res_block.poses,
                res_dense.poses,
                condition=1.0,
                what="blockwise vs dense Coleman-Li bounded SE(2) poses",
            )
            for res in (res_dense, res_block):
                max_delta = np.asarray(jnp.max(jnp.abs(res.tangent_deltas), axis=0))
                assert max_delta[0] <= 0.05 + 1e-7
                assert max_delta[1] <= 0.05 + 1e-7
                assert max_delta[2] <= 0.02 + 1e-7

    def test_implicit_adjoint_grad_and_jvp_match_finite_differences(self) -> None:
        """Implicit differentiation through smooth_se2_trajectory matches float64 FD."""
        with jax.enable_x64(True):
            arc = _make_arc_poses(num_steps=8, dtype=jnp.float64)
            rng = np.random.default_rng(3)
            noisy = arc + jnp.asarray(
                rng.normal(scale=[0.08, 0.08, 0.03], size=(8, 3)), dtype=jnp.float64
            ).at[0].set(0.0)
            cfg = SE2SmootherConfig(curvature_weight=0.1)

            def objective(poses: jax.Array, *, blockwise: bool = False) -> jax.Array:
                out = smooth_se2_trajectory(poses, cfg, blockwise=blockwise)
                return jnp.sum(out.poses[-1, :2] ** 2)

            grad_ad = np.asarray(jax.grad(objective)(noisy))
            grad_block = jax.grad(lambda p: objective(p, blockwise=True))(noisy)
            anchor_cond = cfg.anchor_weight**2
            assert_forward_error(
                grad_block,
                jnp.asarray(grad_ad),
                condition=anchor_cond,
                what="blockwise vs dense implicit SE(2) gradient",
            )
            tangent = jnp.ones_like(noisy) * 0.1
            _, jvp_val = jax.jvp(objective, (noisy,), (tangent,))
            _, jvp_block = jax.jvp(lambda p: objective(p, blockwise=True), (noisy,), (tangent,))
            assert bool(jnp.isfinite(jvp_val)) and bool(jnp.isfinite(jvp_block))
            assert_forward_error(
                jvp_val,
                np.float64(np.sum(grad_ad * np.asarray(tangent))),
                condition=anchor_cond,
                what="SE(2) JVP vs VJP inner product",
            )
            assert_forward_error(
                jvp_block,
                jvp_val,
                condition=anchor_cond,
                what="SE(2) blockwise vs dense JVP",
            )

            # vmap(grad) == grad(vmap) parity.
            batch_poses = jnp.stack([noisy, noisy + jnp.array([1.0, -0.5, 0.05])])
            g_vmap = jax.vmap(lambda p: jax.grad(lambda q: objective(q, blockwise=True))(p))(
                batch_poses
            )
            g_sum = jax.grad(
                lambda bp: jnp.sum(jax.vmap(lambda q: objective(q, blockwise=True))(bp))
            )(batch_poses)
            assert_forward_error(
                g_vmap, g_sum, condition=1.0, what="SE(2) vmap(grad) vs grad(vmap)"
            )

            # Spot-check gradient entries against central finite differences.
            jitted_obj = jax.jit(objective)
            eps = 1e-6
            for i in (1, 4):
                for j in (0, 1, 2):
                    e = jnp.zeros_like(noisy).at[i, j].set(eps)
                    fd = (float(jitted_obj(noisy + e)) - float(jitted_obj(noisy - e))) / (2.0 * eps)
                    assert grad_ad[i, j] == pytest.approx(fd, rel=1e-5, abs=1e-6)

    def test_jit_single_trace_vmap_and_short_horizons(self) -> None:
        """Single-trace JIT invariance, vmap batching, unanchored mode, and H in {1, 2}."""
        cfg = SE2SmootherConfig(anchor_initial_pose=False)
        counter = TraceCounter()
        jitted = jax.jit(counter.wrap(lambda p: smooth_se2_trajectory(p, cfg, blockwise=True)))

        p1 = _make_arc_poses(num_steps=6, dtype=jnp.float32)
        p2 = _make_arc_poses(num_steps=6, start_angle=0.0, end_angle=0.8, dtype=jnp.float32)
        with counter.expect(new_traces=1):
            r1 = jitted(p1)
        with counter.expect(new_traces=0):
            r2 = jitted(p2)
        assert bool(r1.converged) and bool(r2.converged)

        batched = jax.jit(jax.vmap(lambda p: smooth_se2_trajectory(p, cfg)))(jnp.stack([p1, p2]))
        assert batched.poses.shape == (2, 6, 3)
        assert bool(jnp.all(batched.converged))

        # Short horizons H=1 and H=2.
        r_one = smooth_se2_trajectory(p1[:1], cfg)
        assert r_one.poses.shape == (1, 3)
        assert bool(r_one.converged)
        assert float(r_one.cost) == 0.0

        r_two = smooth_se2_trajectory(p1[:2], cfg)
        assert r_two.poses.shape == (2, 3)
        assert bool(r_two.converged)

        r_two_dense = smooth_se2_trajectory(p1[:2], cfg, blockwise=False)
        assert r_two_dense.poses.shape == (2, 3)
        assert bool(r_two_dense.converged)

        # Translation-gauge invariance in float32 at 500 km / 4,100 km UTM world coordinates.
        # Compare identical relative displacements (p_utm vs p_utm shifted to origin) so the
        # check isolates solver gauge invariance from float32 input quantization at 4.1e6 m.
        utm_shift = jnp.array([500_000.0, 4_100_000.0, 0.0], dtype=jnp.float32)
        p_utm = p1 + utm_shift
        p_recentered = p_utm.at[:, :2].add(-p_utm[0:1, :2])
        r_recentered = jitted(p_recentered)
        r_utm = jitted(p_utm)
        assert bool(r_utm.converged)
        assert_forward_error(
            r_utm.tangent_deltas,
            r_recentered.tangent_deltas,
            condition=1.0,
            what="UTM float32 translation-gauge tangent_deltas",
        )
        assert float(r_utm.cost) == pytest.approx(float(r_recentered.cost), rel=1e-6, abs=1e-6)

        with pytest.raises(ValueError, match="shape"):
            smooth_se2_trajectory(jnp.zeros((0, 3), dtype=jnp.float32), cfg)
