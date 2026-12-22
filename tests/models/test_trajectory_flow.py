"""Tests for TrajectoryFlowModel composing FactorizedSceneBackbone and artifex FlowMatchingModel."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import optax
import pytest
from artifex.generative_models.models.flow import FlowMatchingModel
from artifex.generative_models.training.trainers.flow_trainer import FlowTrainer
from flax import nnx
from substrax.testing.accuracy import assert_forward_error

from diffav.core.types import TrajectoryPrediction
from diffav.models.trajectory_diffusion import StateNormalizationConfig
from diffav.models.trajectory_flow import (
    create_trajectory_flow_model,
    FlowScheduleConfig,
    TrajectoryFlowConfig,
    TrajectoryFlowModel,
)


_NUM_AGENTS = 4
_FUTURE_STEPS = 8
_STATE_DIM = 4
_CONTEXT_DIM = 16


def _small_flow_config(
    *,
    schedule: FlowScheduleConfig | None = None,
    **overrides: object,
) -> TrajectoryFlowConfig:
    defaults: dict[str, object] = {
        "hidden_dim": 32,
        "num_heads": 4,
        "num_blocks": 1,
        "num_temporal_layers": 1,
        "num_social_layers": 1,
        "state_dim": _STATE_DIM,
        "num_agents_max": _NUM_AGENTS,
        "future_steps": _FUTURE_STEPS,
        "context_dim": _CONTEXT_DIM,
        "schedule": schedule or FlowScheduleConfig(num_steps=4),
    }
    defaults.update(overrides)
    return TrajectoryFlowConfig(**defaults)  # type: ignore[arg-type]


def _make_scene_data() -> tuple[jax.Array, jax.Array]:
    key = jax.random.key(0)
    k1, k2 = jax.random.split(key)
    traj = jax.random.normal(k1, (_NUM_AGENTS, _FUTURE_STEPS, _STATE_DIM))
    ctx = jax.random.normal(k2, (_NUM_AGENTS, _CONTEXT_DIM))
    return traj, ctx


class TestTrajectoryFlowConfig:
    """Validation tests for TrajectoryFlowConfig and FlowScheduleConfig."""

    def test_rejects_invalid_flow_and_backbone_fields(self) -> None:
        with pytest.raises(ValueError, match="solver"):
            FlowScheduleConfig(solver="adams")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="prediction_type"):
            FlowScheduleConfig(prediction_type="score")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="time_sampling"):
            FlowScheduleConfig(time_sampling="cosine")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="coupling"):
            FlowScheduleConfig(coupling="greedy")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="num_steps"):
            FlowScheduleConfig(num_steps=0)
        with pytest.raises(ValueError, match="dropout_rate"):
            _small_flow_config(dropout_rate=1.0)


class TestTrajectoryFlowModel:
    """Composition, transform compatibility, sampling, and OT-CFM training tests."""

    def test_composes_artifex_flow_matching_model_and_trainer(self) -> None:
        model = create_trajectory_flow_model(_small_flow_config(), rngs=nnx.Rngs(0))
        assert isinstance(model, TrajectoryFlowModel)
        assert isinstance(model.flow_model, FlowMatchingModel)
        assert isinstance(model.flow_trainer, FlowTrainer)

    def test_velocity_and_sample_support_jit_vmap_grad_and_all_solvers(self) -> None:
        model = create_trajectory_flow_model(
            _small_flow_config(
                state_normalizer=StateNormalizationConfig(
                    scales=(20.0, 20.0, 3.14, 15.0),
                    offsets=(0.0, 0.0, 0.0, 0.0),
                )
            ),
            rngs=nnx.Rngs(1),
        )
        traj, ctx = _make_scene_data()

        # Unbatched & batched velocity calls.
        v_single = model.velocity(traj, jnp.asarray(0.5), ctx)
        assert v_single.shape == traj.shape
        assert bool(jnp.all(jnp.isfinite(v_single)))

        v_batch = model.velocity(
            jnp.stack([traj, traj + 0.2]),
            jnp.array([0.25, 0.75]),
            jnp.stack([ctx, ctx - 0.1]),
        )
        assert v_batch.shape == (2, *traj.shape)
        assert bool(jnp.all(jnp.isfinite(v_batch)))

        # Sampling across Euler, Midpoint, RK4 + determinism + JIT + grad.
        key = jax.random.key(7)
        for solver in ("euler", "midpoint", "rk4"):
            pred = model.sample(ctx, key=key, solver=solver, num_steps=3)
            assert isinstance(pred, TrajectoryPrediction)
            assert pred.trajectories.shape == traj.shape
            assert bool(jnp.all(jnp.isfinite(pred.trajectories)))

        jitted_sample = jax.jit(lambda c, k: model.sample(c, key=k, num_steps=3).trajectories)
        s1 = jitted_sample(ctx, key)
        s2 = jitted_sample(ctx, key)
        assert jnp.array_equal(s1, s2)

        grad_ctx = jax.grad(lambda c: jnp.sum(jitted_sample(c, key)))(ctx)
        assert bool(jnp.all(jnp.isfinite(grad_ctx)))

        batch_ctx = jnp.stack([ctx, ctx + 0.25], axis=0)
        batched_samples = jax.vmap(jitted_sample)(batch_ctx, jax.random.split(key, 2))
        assert batched_samples.shape == (2, *traj.shape)

    def test_compute_loss_supports_sinkhorn_ot_masking_and_nnx_optimizer_step(self) -> None:
        cfg = _small_flow_config(
            schedule=FlowScheduleConfig(
                num_steps=4, coupling="sinkhorn", time_sampling="logit_normal"
            )
        )
        model = create_trajectory_flow_model(cfg, rngs=nnx.Rngs(2))
        traj, ctx = _make_scene_data()
        traj_b = jnp.stack([traj, traj + 0.5, traj - 0.3], axis=0)
        ctx_b = jnp.stack([ctx, ctx, ctx], axis=0)

        # Masking out agent slot 1 isolates its perturbation from the flow loss.
        mask = jnp.ones((3, _NUM_AGENTS, _FUTURE_STEPS), dtype=jnp.float32).at[:, 1, :].set(0.0)
        traj_b_pert = traj_b.at[:, 1, :, :].set(999.0)
        loss_a, metrics_a = model.compute_loss(
            traj_b, ctx_b, key=jax.random.key(9), valid_mask=mask
        )
        loss_b, _ = model.compute_loss(traj_b_pert, ctx_b, key=jax.random.key(9), valid_mask=mask)
        assert bool(jnp.isfinite(loss_a)) and float(loss_a) >= 0.0
        assert "ot_converged" in metrics_a
        assert_forward_error(
            loss_a,
            loss_b,
            condition=1.0,
            what="masked agent isolation in flow loss",
        )

        # Verify finite NNX gradient update.
        optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)

        @nnx.jit
        def step(
            m: TrajectoryFlowModel, opt: nnx.Optimizer[TrajectoryFlowModel], k: jax.Array
        ) -> jax.Array:
            def _loss(mod: TrajectoryFlowModel) -> jax.Array:
                val, _ = mod.compute_loss(traj_b, ctx_b, key=k)
                return val

            val, grads = nnx.value_and_grad(_loss)(m)
            opt.update(m, grads)
            return val

        first_loss = float(step(model, optimizer, jax.random.key(10)))
        assert jnp.isfinite(first_loss)

    def test_train_mode_dropout_compute_loss_and_velocity_rngs(self) -> None:
        cfg = _small_flow_config(dropout_rate=0.2)
        model = create_trajectory_flow_model(cfg, rngs=nnx.Rngs(3))
        model.train()
        traj, ctx = _make_scene_data()
        traj_b = jnp.stack([traj, traj + 0.2], axis=0)
        ctx_b = jnp.stack([ctx, ctx], axis=0)

        @nnx.jit
        def train_loss(m: TrajectoryFlowModel, k: jax.Array) -> jax.Array:
            val, _ = m.compute_loss(traj_b, ctx_b, key=k)
            return val

        loss_val, grads = nnx.value_and_grad(train_loss)(model, jax.random.key(12))
        assert bool(jnp.isfinite(loss_val))
        assert any(bool(jnp.any(g != 0)) for g in jax.tree.leaves(grads))

        vel = model.velocity(
            traj_b,
            jnp.array([0.25, 0.75], dtype=jnp.float32),
            ctx_b,
            rngs=nnx.Rngs(dropout=jax.random.key(13)),
        )
        assert vel.shape == traj_b.shape
        assert bool(jnp.all(jnp.isfinite(vel)))

        # Calling velocity(..., rngs=None) in train mode with dropout > 0 must run
        # deterministically via nnx.view rather than crashing for missing dropout rngs.
        vel_det_1 = model.velocity(traj_b, jnp.array([0.25, 0.75], dtype=jnp.float32), ctx_b)
        vel_det_2 = model.velocity(traj_b, jnp.array([0.25, 0.75], dtype=jnp.float32), ctx_b)
        assert vel_det_1.shape == traj_b.shape
        assert bool(jnp.all(jnp.isfinite(vel_det_1)))
        assert bool(jnp.array_equal(vel_det_1, vel_det_2))

    def test_compute_loss_time_valid_mask_blocks_nan_before_normalization(self) -> None:
        """time_valid_mask masks invalid NaN slots prior to normalization and loss reduction."""
        cfg = _small_flow_config(
            state_normalizer=StateNormalizationConfig(
                scales=(50.0, 50.0, 3.14, 20.0),
                offsets=(1.0, -1.0, 0.0, 0.5),
            ),
        )
        model = TrajectoryFlowModel(cfg, rngs=nnx.Rngs(params=jax.random.key(0)))
        traj, ctx = _make_scene_data()
        time_mask = jnp.ones(traj.shape[:2], dtype=bool).at[1, 2:].set(False)
        traj_with_nan = traj.at[1, 2:, :].set(jnp.nan)

        def loss_fn(m: TrajectoryFlowModel) -> jax.Array:
            val, _ = m.compute_loss(
                traj_with_nan,
                ctx,
                key=jax.random.key(9),
                time_valid_mask=time_mask,
            )
            return val

        loss_val, grads = nnx.value_and_grad(loss_fn)(model)
        assert bool(jnp.isfinite(loss_val))
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(grads))

    def test_sample_forwards_x0_projection_to_flow_model_integrate(self) -> None:
        """TrajectoryFlowModel.sample enforces clean-endpoint x0_projection constraints."""
        from artifex.generative_models.core.configuration.projection_config import (
            StaticThresholdConfig,
        )

        cfg = _small_flow_config()
        model = TrajectoryFlowModel(cfg, rngs=nnx.Rngs(params=jax.random.key(0)))
        _, ctx = _make_scene_data()
        projection = StaticThresholdConfig(min_value=-0.25, max_value=0.25)
        pred = model.sample(
            ctx,
            key=jax.random.key(5),
            num_steps=4,
            solver="euler",
            x0_projection=projection,
        )
        assert pred.trajectories.shape == (_NUM_AGENTS, _FUTURE_STEPS, _STATE_DIM)
        assert bool(jnp.all(jnp.isfinite(pred.trajectories)))
        assert float(jnp.min(pred.trajectories)) >= -0.25 - 1e-6
        assert float(jnp.max(pred.trajectories)) <= 0.25 + 1e-6
