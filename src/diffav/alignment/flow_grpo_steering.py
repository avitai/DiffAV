"""Online Flow-GRPO scenario steering built on ``artifex`` RL primitives.

Composes :func:`artifex.generative_models.training.rl.flow_rollout.rollout_flow_grpo_window`,
:class:`artifex.generative_models.training.rl.adapters.FlowGRPOPolicyAdapter`, and
:class:`artifex.generative_models.training.rl.grpo.GRPOTrainer` (defaulting to unbiased
Dr.GRPO advantage estimation with ``entropy_coeff=0.0`` and zero-variance group
skipping) to align :class:`~diffav.models.trajectory_flow.TrajectoryFlowModel` toward
target traffic scenarios and physical safety rewards (Liu et al., arXiv:2505.05470;
Liu et al., arXiv:2503.20783).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import jax
import jax.numpy as jnp
from artifex.generative_models.training.rl.adapters import FlowGRPOPolicyAdapter
from artifex.generative_models.training.rl.configs import GRPOConfig
from artifex.generative_models.training.rl.flow_rollout import (
    FlowSDERolloutConfig,
    rollout_flow_grpo_window,
)
from artifex.generative_models.training.rl.grpo import GRPOTrainer
from artifex.generative_models.training.rl.types import (
    GeneratedBatch,
    GroupRolloutBatch,
    IterativeGenerationBatch,
)
from flax import nnx
from substrax.optim import OptimizerConfig

from diffav.alignment.rewards import compute_scenario_reward, SafetyReward
from diffav.core.config import validate_positive
from diffav.core.geometry import RoadEdges
from diffav.core.training_utils import create_finite_guarded_optimizer
from diffav.models.trajectory_flow import TrajectoryFlowModel


@dataclass(frozen=True, slots=True, kw_only=True)
class FlowGRPOSteeringConfig:
    """Configuration for Flow-GRPO online scenario steering.

    Attributes:
        target_scenario: Canonical scenario label scored by STL robustness.
        group_size: Number of grouped SDE rollouts sampled per scene context.
        num_flow_steps: Number of time steps discretizing ``[0, 1]``.
        window_bounds: Static ``(start, length)`` SDE window inside ``[0, num_flow_steps)``.
        noise_level: Non-negative Flow-GRPO SDE diffusion scale.
        learning_rate: Adam optimizer learning rate.
        beta: KL penalty coefficient against the frozen reference flow policy.
        clip_param: PPO/GRPO importance-ratio clipping parameter.
        advantage_estimator: Group advantage rule (``'drgrpo'`` or ``'grpo'``).
        safety_weight: Non-negative weight on composite :class:`SafetyReward`.
    """

    target_scenario: str
    group_size: int = 4
    num_flow_steps: int = 6
    window_bounds: tuple[int, int] = (1, 2)
    noise_level: float = 0.5
    learning_rate: float = 1e-4
    beta: float = 0.01
    clip_param: float = 0.2
    advantage_estimator: Literal["grpo", "drgrpo"] = "drgrpo"
    safety_weight: float = 1.0

    def __post_init__(self) -> None:
        """Validate Flow-GRPO rollout window and optimization hyperparameters."""
        if self.group_size < 2:
            msg = f"group_size must be >= 2, got {self.group_size}"
            raise ValueError(msg)
        if self.num_flow_steps < 2:
            msg = f"num_flow_steps must be >= 2, got {self.num_flow_steps}"
            raise ValueError(msg)
        win_start, win_len = self.window_bounds
        if win_start < 0 or win_len < 1 or win_start + win_len > self.num_flow_steps:
            msg = (
                f"window_bounds={self.window_bounds} must lie within "
                f"[0, {self.num_flow_steps}) with positive length"
            )
            raise ValueError(msg)
        if self.noise_level < 0.0:
            msg = f"noise_level must be non-negative, got {self.noise_level}"
            raise ValueError(msg)
        validate_positive("learning_rate", self.learning_rate)
        if self.beta < 0.0:
            msg = f"beta must be non-negative, got {self.beta}"
            raise ValueError(msg)
        validate_positive("clip_param", self.clip_param)
        if self.safety_weight < 0.0:
            msg = f"safety_weight must be non-negative, got {self.safety_weight}"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True, kw_only=True)
class FlowGRPOSteeringMetrics:
    """Scalar diagnostics returned by one :meth:`FlowGRPOSteeringTrainer.steer_step`.

    Attributes:
        total_loss: Combined clipped surrogate + KL loss.
        policy_loss: Masked clipped policy-gradient loss.
        kl_penalty: Analytical Gaussian transition KL against the reference policy.
        mean_reward: Mean scalar reward across the grouped rollouts.
        active_groups_fraction: Fraction of prompt groups with non-zero reward spread.
        step: 1-based trainer step count after the update.
    """

    total_loss: float
    policy_loss: float
    kl_penalty: float
    mean_reward: float
    active_groups_fraction: float
    step: int


def _deterministic_flow_view(flow_model: nnx.Module) -> nnx.Module:
    """Return a non-mutating deterministic view of ``flow_model``.

    Ensures rollout sampling and GRPO log-probability re-evaluation run with
    identical dropout/running-stat behavior even when ``flow_model`` is in
    train mode with ``dropout_rate > 0``, preserving on-policy ratio
    consistency without mutating module state.
    """
    return nnx.view(
        flow_model,
        only=nnx.Module,
        raise_if_not_found=False,
        deterministic=True,
        use_running_average=True,
    )


def _make_flow_grpo_runners(
    config: FlowGRPOSteeringConfig,
    safety_reward: SafetyReward,
    grpo_trainer: GRPOTrainer,
) -> tuple[Any, Any]:
    """Build cached ``nnx.jit`` rollout+scoring and fused steer-step runners.

    Module-level factory keeps static configuration and reward evaluators in
    closure while passing ``model``, ``reference_model``, and ``optimizer`` as
    explicit NNX-traced arguments (avoiding ``self`` reference cycles and
    preventing per-step recompilation).
    """

    def rollout_and_score_impl(
        model: TrajectoryFlowModel,
        scene_contexts: jax.Array,
        key: jax.Array,
        reference_speed: jax.Array,
        road_edges: RoadEdges | None,
        box_dimensions: jax.Array | None,
    ) -> tuple[GroupRolloutBatch[IterativeGenerationBatch], jax.Array]:
        init_key, sde_key = jax.random.split(key)
        num_scenes, num_agents, _ = scene_contexts.shape
        total_rollouts = num_scenes * config.group_size
        repeated_ctx = jnp.repeat(scene_contexts, config.group_size, axis=0)
        x_init = jax.random.normal(
            init_key,
            (
                total_rollouts,
                num_agents,
                model.config.future_steps,
                model.config.state_dim,
            ),
            dtype=scene_contexts.dtype,
        )
        time_grid = jnp.linspace(0.0, 1.0, config.num_flow_steps + 1, dtype=scene_contexts.dtype)
        eval_flow = _deterministic_flow_view(model.flow_model)
        rollout = rollout_flow_grpo_window(
            eval_flow,
            x_init,
            time_grid,
            rngs=nnx.Rngs(sample=sde_key),
            config=FlowSDERolloutConfig(
                window_bounds=config.window_bounds,
                noise_level=config.noise_level,
                conditioning=repeated_ctx,
            ),
        )
        trajectories = model.denormalize_states(rollout.generation.outputs)
        scenario_rewards = jax.vmap(
            lambda traj: compute_scenario_reward(
                traj,
                config.target_scenario,
                reference_speed=reference_speed,
                box_dimensions=box_dimensions,
            )
        )(trajectories)
        if config.safety_weight > 0.0:
            safety_scores = safety_reward(
                trajectories,
                road_edges=road_edges,
                box_dimensions=box_dimensions,
            )
            rewards = scenario_rewards + config.safety_weight * safety_scores
        else:
            rewards = scenario_rewards

        scored_generation = GeneratedBatch(
            outputs=rollout.generation.outputs,
            conditioning=rollout.generation.conditioning,
            output_mask=rollout.generation.output_mask,
            generation_metadata=rollout.generation.generation_metadata,
            old_log_probs=rollout.generation.old_log_probs,
            reference_log_probs=rollout.generation.reference_log_probs,
            rewards=rewards,
        )
        scored_rollout = IterativeGenerationBatch(
            generation=scored_generation,
            step_indices=rollout.step_indices,
            transition_log_probs=rollout.transition_log_probs,
            reference_transition_log_probs=rollout.reference_transition_log_probs,
            trajectory_mask=rollout.trajectory_mask,
        )
        return GroupRolloutBatch(rollout=scored_rollout, group_size=config.group_size), rewards

    grpo_loss_fn = grpo_trainer.create_loss_fn()

    def det_loss_fn(
        flow_model: nnx.Module,
        batch: GroupRolloutBatch[IterativeGenerationBatch],
        ref_flow: nnx.Module,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        return grpo_loss_fn(_deterministic_flow_view(flow_model), batch, ref_flow)

    def steer_step_impl(
        model: TrajectoryFlowModel,
        reference_model: TrajectoryFlowModel,
        optimizer: nnx.Optimizer[Any],
        scene_contexts: jax.Array,
        key: jax.Array,
        reference_speed: jax.Array,
        road_edges: RoadEdges | None,
        box_dimensions: jax.Array | None,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        group_batch, rewards = rollout_and_score_impl(
            model,
            scene_contexts,
            key,
            reference_speed,
            road_edges,
            box_dimensions,
        )
        detached_batch = jax.lax.stop_gradient(group_batch)
        (loss, raw_metrics), grads = nnx.value_and_grad(det_loss_fn, argnums=0, has_aux=True)(
            model.flow_model,
            detached_batch,
            reference_model.flow_model,
        )
        optimizer.update(model.flow_model, grads)
        return loss, {**raw_metrics, "mean_reward": jnp.mean(rewards)}

    return nnx.jit(rollout_and_score_impl), nnx.jit(
        steer_step_impl, donate_argnames=("model", "optimizer")
    )


class FlowGRPOSteeringTrainer:
    """Online Flow-GRPO steering trainer composing ``artifex`` ``GRPOTrainer``."""

    def __init__(
        self,
        model: TrajectoryFlowModel,
        config: FlowGRPOSteeringConfig,
        *,
        reference_model: TrajectoryFlowModel | None = None,
        safety_reward: SafetyReward | None = None,
    ) -> None:
        """Initialize the Flow-GRPO steering trainer.

        Args:
            model: Trainable :class:`TrajectoryFlowModel` policy.
            config: Flow-GRPO rollout and optimization configuration.
            reference_model: Optional frozen reference flow model for analytical KL
                regularization. Cloned via ``nnx.clone(..., arrays=True)`` when omitted.
            safety_reward: Optional composite physical safety reward.
        """
        self.model = model
        self.config = config
        self.reference_model = (
            nnx.clone(model, arrays=True) if reference_model is None else reference_model
        )
        self.safety_reward = SafetyReward() if safety_reward is None else safety_reward
        self.optimizer = create_finite_guarded_optimizer(
            self.model.flow_model,
            OptimizerConfig(optimizer_type="adam", learning_rate=config.learning_rate),
        )
        self.policy_adapter = FlowGRPOPolicyAdapter(
            self.model.flow_model,
            noise_level=config.noise_level,
            window_bounds=config.window_bounds,
        )
        grpo_cfg = GRPOConfig(
            num_generations=config.group_size,
            clip_param=config.clip_param,
            beta=config.beta,
            entropy_coeff=0.0,
            advantage_estimator=config.advantage_estimator,
            skip_zero_variance_groups=True,
        )
        self.grpo_trainer = GRPOTrainer(
            model=self.model.flow_model,
            optimizer=self.optimizer,
            config=grpo_cfg,
            reference_model=self.reference_model.flow_model,
            policy_adapter=self.policy_adapter,
        )
        self._step = 0
        self._jitted_rollout_and_score, self._jitted_steer_step = _make_flow_grpo_runners(
            self.config,
            self.safety_reward,
            self.grpo_trainer,
        )

    def rollout_and_score(
        self,
        scene_contexts: jax.Array,
        key: jax.Array,
        *,
        reference_speed: float = 10.0,
        road_edges: RoadEdges | None = None,
        box_dimensions: jax.Array | None = None,
    ) -> tuple[GroupRolloutBatch[IterativeGenerationBatch], jax.Array]:
        """Generate grouped Flow-GRPO SDE window rollouts and score them."""
        speed_arr = jnp.asarray(reference_speed, dtype=scene_contexts.dtype)
        return self._jitted_rollout_and_score(
            self.model,
            scene_contexts,
            key,
            speed_arr,
            road_edges,
            box_dimensions,
        )

    def steer_step_device(
        self,
        scene_contexts: jax.Array,
        key: jax.Array,
        *,
        reference_speed: float = 10.0,
        road_edges: RoadEdges | None = None,
        box_dimensions: jax.Array | None = None,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        """Execute one compiled Flow-GRPO update keeping all outputs on device."""
        speed_arr = jnp.asarray(reference_speed, dtype=scene_contexts.dtype)
        loss, raw_metrics = self._jitted_steer_step(
            self.model,
            self.reference_model,
            self.optimizer,
            scene_contexts,
            key,
            speed_arr,
            road_edges,
            box_dimensions,
        )
        self._step += 1
        return loss, raw_metrics

    def steer_step(
        self,
        scene_contexts: jax.Array,
        key: jax.Array,
        *,
        reference_speed: float = 10.0,
        road_edges: RoadEdges | None = None,
        box_dimensions: jax.Array | None = None,
    ) -> FlowGRPOSteeringMetrics:
        """Execute one Flow-GRPO rollout and Dr.GRPO policy update step."""
        loss, raw_metrics = self.steer_step_device(
            scene_contexts,
            key,
            reference_speed=reference_speed,
            road_edges=road_edges,
            box_dimensions=box_dimensions,
        )
        host_loss, host_policy, host_kl, host_reward, host_active = jax.device_get(
            (
                loss,
                raw_metrics["policy_loss"],
                raw_metrics["kl_penalty"],
                raw_metrics["mean_reward"],
                raw_metrics["active_groups_fraction"],
            )
        )
        return FlowGRPOSteeringMetrics(
            total_loss=float(host_loss),
            policy_loss=float(host_policy),
            kl_penalty=float(host_kl),
            mean_reward=float(host_reward),
            active_groups_fraction=float(host_active),
            step=self._step,
        )
