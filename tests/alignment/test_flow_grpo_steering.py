"""Tests for Flow-GRPO scenario steering composing artifex GRPOTrainer and FlowGRPOPolicyAdapter."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from artifex.generative_models.training.rl.adapters import FlowGRPOPolicyAdapter
from artifex.generative_models.training.rl.grpo import GRPOTrainer
from artifex.generative_models.training.rl.types import GroupRolloutBatch, IterativeGenerationBatch
from flax import nnx
from substrax.testing.compiles import expect_compiles

from diffav.alignment.flow_grpo_steering import (
    FlowGRPOSteeringConfig,
    FlowGRPOSteeringMetrics,
    FlowGRPOSteeringTrainer,
)
from diffav.alignment.scenario_steering import ScenarioSteeringConfig, SteeringStrategy
from diffav.api import create_scenario_miner, MinerConfig
from diffav.core.geometry import RoadEdges
from diffav.models.trajectory_flow import (
    create_trajectory_flow_model,
    FlowScheduleConfig,
    TrajectoryFlowConfig,
    TrajectoryFlowModel,
)


_NUM_AGENTS = 3
_FUTURE_STEPS = 8
_STATE_DIM = 4
_CONTEXT_DIM = 16


def _small_flow_model(seed: int = 0, *, dropout_rate: float = 0.0) -> TrajectoryFlowModel:
    cfg = TrajectoryFlowConfig(
        hidden_dim=32,
        num_heads=4,
        num_blocks=1,
        num_temporal_layers=1,
        num_social_layers=1,
        dropout_rate=dropout_rate,
        state_dim=_STATE_DIM,
        num_agents_max=_NUM_AGENTS,
        future_steps=_FUTURE_STEPS,
        context_dim=_CONTEXT_DIM,
        schedule=FlowScheduleConfig(num_steps=4),
    )
    return create_trajectory_flow_model(cfg, rngs=nnx.Rngs(seed))


def _probe_contexts(num_scenes: int = 2) -> jax.Array:
    return jax.random.normal(jax.random.key(42), (num_scenes, _NUM_AGENTS, _CONTEXT_DIM))


class TestFlowGRPOSteeringConfig:
    """Validation tests for FlowGRPOSteeringConfig and SteeringStrategy.FLOW_GRPO."""

    def test_enum_and_config_validation(self) -> None:
        assert SteeringStrategy.FLOW_GRPO == "flow_grpo"
        cfg = FlowGRPOSteeringConfig(target_scenario="forward")
        assert cfg.advantage_estimator == "drgrpo"
        assert cfg.group_size == 4

        with pytest.raises(ValueError, match="group_size"):
            FlowGRPOSteeringConfig(target_scenario="forward", group_size=1)
        with pytest.raises(ValueError, match="num_flow_steps"):
            FlowGRPOSteeringConfig(target_scenario="forward", num_flow_steps=1)
        with pytest.raises(ValueError, match="window_bounds"):
            FlowGRPOSteeringConfig(
                target_scenario="forward", num_flow_steps=4, window_bounds=(3, 3)
            )
        with pytest.raises(ValueError, match="noise_level"):
            FlowGRPOSteeringConfig(target_scenario="forward", noise_level=-0.1)
        with pytest.raises(ValueError, match="beta"):
            FlowGRPOSteeringConfig(target_scenario="forward", beta=-0.01)
        with pytest.raises(ValueError, match="safety_weight"):
            FlowGRPOSteeringConfig(target_scenario="forward", safety_weight=-1.0)


class TestFlowGRPOSteeringTrainer:
    """End-to-end Flow-GRPO rollout, scoring, and Dr.GRPO parameter update tests."""

    def test_rollout_score_and_steer_step_updates_policy_not_reference(self) -> None:
        model = _small_flow_model(seed=0)
        cfg = FlowGRPOSteeringConfig(
            target_scenario="forward",
            group_size=2,
            num_flow_steps=4,
            window_bounds=(1, 2),
            noise_level=0.35,
            learning_rate=1e-3,
        )
        trainer = FlowGRPOSteeringTrainer(model=model, config=cfg)
        assert isinstance(trainer.policy_adapter, FlowGRPOPolicyAdapter)
        assert isinstance(trainer.grpo_trainer, GRPOTrainer)
        assert trainer.grpo_trainer.config.entropy_coeff == 0.0
        assert trainer.grpo_trainer.config.advantage_estimator == "drgrpo"

        contexts = _probe_contexts(num_scenes=2)
        square = np.array(
            [
                [-50.0, -50.0, 0.0],
                [50.0, -50.0, 0.0],
                [50.0, 50.0, 0.0],
                [-50.0, 50.0, 0.0],
                [-50.0, -50.0, 0.0],
            ]
        )
        road_edges = RoadEdges.from_polylines([square])
        box_dims = jnp.broadcast_to(jnp.array([[4.5, 2.0]], dtype=jnp.float32), (_NUM_AGENTS, 2))

        group_batch, rewards = trainer.rollout_and_score(
            contexts,
            jax.random.key(3),
            road_edges=road_edges,
            box_dimensions=box_dims,
        )
        assert isinstance(group_batch, GroupRolloutBatch)
        assert isinstance(group_batch.rollout, IterativeGenerationBatch)
        assert group_batch.batch_size == 4
        assert rewards.shape == (4,)
        assert bool(jnp.all(jnp.isfinite(rewards)))

        policy_before = [
            np.array(leaf, copy=True)
            for leaf in jax.tree.leaves(nnx.state(trainer.model.flow_model, nnx.Param))
        ]
        ref_before = [
            np.array(leaf, copy=True)
            for leaf in jax.tree.leaves(nnx.state(trainer.reference_model.flow_model, nnx.Param))
        ]

        metrics = trainer.steer_step(
            contexts,
            jax.random.key(4),
            road_edges=road_edges,
            box_dimensions=box_dims,
        )
        assert isinstance(metrics, FlowGRPOSteeringMetrics)
        assert metrics.step == 1
        assert np.isfinite(metrics.total_loss)
        assert np.isfinite(metrics.policy_loss)
        assert np.isfinite(metrics.kl_penalty)
        assert np.isfinite(metrics.mean_reward)

        policy_after = [
            np.array(leaf)
            for leaf in jax.tree.leaves(nnx.state(trainer.model.flow_model, nnx.Param))
        ]
        ref_after = [
            np.array(leaf)
            for leaf in jax.tree.leaves(nnx.state(trainer.reference_model.flow_model, nnx.Param))
        ]
        assert any(not np.allclose(a, b) for a, b in zip(policy_before, policy_after, strict=True))
        for a, b in zip(ref_before, ref_after, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_scenario_miner_supports_flow_grpo_strategy(self) -> None:
        miner = create_scenario_miner(
            MinerConfig(
                max_agents=4,
                prediction_horizon=8,
                context_dim=16,
                num_diffusion_steps=6,
                hidden_dim=32,
                num_blocks=1,
                num_heads=4,
            ),
            rngs=nnx.Rngs(params=jax.random.key(5)),
        )
        steering_cfg = ScenarioSteeringConfig(
            target_scenario="forward",
            strategy=SteeringStrategy.FLOW_GRPO,
            steering_strength=0.4,
            num_candidates=2,
            num_steering_steps=1,
        )
        scenarios = miner.steer(
            "forward",
            "low",
            steering_config=steering_cfg,
            count=2,
            key=jax.random.key(6),
        )
        assert len(scenarios) == 2
        for scenario in scenarios:
            assert bool(jnp.all(jnp.isfinite(scenario.predictions.trajectories)))

    def test_steer_step_device_compiles_once_and_handles_train_mode_dropout(self) -> None:
        model = _small_flow_model(seed=7, dropout_rate=0.2)
        model.train()
        cfg = FlowGRPOSteeringConfig(
            target_scenario="forward",
            group_size=2,
            num_flow_steps=4,
            window_bounds=(1, 2),
            noise_level=0.35,
            learning_rate=1e-3,
        )
        trainer = FlowGRPOSteeringTrainer(model=model, config=cfg)
        contexts = _probe_contexts(num_scenes=2)
        policy_before = [
            np.array(leaf, copy=True)
            for leaf in jax.tree.leaves(nnx.state(trainer.model.flow_model, nnx.Param))
        ]
        ref_before = [
            np.array(leaf, copy=True)
            for leaf in jax.tree.leaves(nnx.state(trainer.reference_model.flow_model, nnx.Param))
        ]

        loss_1, metrics_1 = trainer.steer_step_device(
            contexts, jax.random.key(10), reference_speed=8.0
        )
        assert isinstance(loss_1, jax.Array)
        assert bool(jnp.isfinite(loss_1))
        assert bool(jnp.isfinite(metrics_1["mean_reward"]))

        # Second call with a fresh key and different reference_speed must reuse the
        # cached XLA executable (zero new backend compiles).
        with expect_compiles(0):
            loss_2, metrics_2 = trainer.steer_step_device(
                contexts, jax.random.key(11), reference_speed=12.0
            )
        assert isinstance(loss_2, jax.Array)
        assert bool(jnp.isfinite(loss_2))
        assert bool(jnp.isfinite(metrics_2["policy_loss"]))
        assert bool(jnp.isfinite(metrics_2["kl_penalty"]))

        policy_after = [
            np.array(leaf)
            for leaf in jax.tree.leaves(nnx.state(trainer.model.flow_model, nnx.Param))
        ]
        ref_after = [
            np.array(leaf)
            for leaf in jax.tree.leaves(nnx.state(trainer.reference_model.flow_model, nnx.Param))
        ]
        assert any(not np.allclose(a, b) for a, b in zip(policy_before, policy_after, strict=True))
        for a, b in zip(ref_before, ref_after, strict=True):
            np.testing.assert_array_equal(a, b)
