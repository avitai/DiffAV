"""Physics-informed training loop for trajectory diffusion models.

Composes substrax's optimizer creation, opifex's error recovery and calibrax's
timing infrastructure to implement a training coordinator that combines
diffusion loss with physics-informed penalties.

The core computation (:meth:`TrajectoryTrainer.compute_train_step`) is
JIT-compatible via ``nnx.jit``.  Wrap it for compiled performance::

    jit_step = nnx.jit(trainer.compute_train_step)
    total_loss, aux = jit_step(
        trainer.model, trainer.optimizer,
        trajectories, scene_context, key, epoch,
    )

Python-level operations (timing, checkpointing, logging) are provided
by :meth:`TrajectoryTrainer.train_step`, which wraps the core and
returns :class:`TrainingMetrics`.

For distributed training across multiple devices, use
:meth:`TrajectoryTrainer.train_step_distributed`, which wraps
:meth:`compute_train_step` with ``nnx.jit`` and runs it inside a
:func:`jax.set_mesh` context for SPMD execution.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from functools import partial
from types import TracebackType
from typing import Any, Self

import jax
import jax.numpy as jnp
import optax
from calibrax.profiling import FlopsCounter
from flax import nnx
from jax.sharding import NamedSharding, PartitionSpec
from opifex.core.training.components.recovery import ErrorRecoveryManager
from substrax.optim import (
    create_optimizer,
    current_learning_rate,
    OptimizerConfig,
)
from substrax.spmd import replicate_module_on_mesh
from substrax.spmd.data_parallel import (
    create_data_parallel_sharding,
    place_batch_on_shards,
)

from diffav.core.config import validate_positive
from diffav.core.constants import SCENE_BACKBONE_ARCHITECTURE_VERSION
from diffav.core.geometry import RoadEdges
from diffav.core.training_utils import nan_safe_gradients
from diffav.models.checkpointing import (
    CheckpointConfig,
    DiffAVCheckpointManager,
    TrainingState,
)
from diffav.models.trajectory_diffusion import TrajectoryDiffusionModel
from diffav.physics.losses import DiffAVPhysicsConfig, DiffAVPhysicsLoss


logger = logging.getLogger(__name__)


def _carries_learning_rate(optimizer: nnx.Optimizer[Any]) -> bool:
    """Whether ``optimizer``'s state holds the learning rate its updates apply.

    substrax's transformation injects the rate; a caller-supplied optax transformation
    usually does not, and then the rate is unknown to the trainer.
    """
    try:
        current_learning_rate(optimizer)
    except ValueError:
        return False
    return True


def _default_optimizer_config() -> OptimizerConfig:
    """Create default optimizer config for trajectory training."""
    return OptimizerConfig(
        optimizer_type="adam",
        learning_rate=1e-4,
        gradient_clip_norm=1.0,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class StabilityConfig:
    """Numerical stability and rollback thresholds for training.

    Attributes:
        nan_detection: Zero NaN gradients in-step and enforce stability checks.
        loss_explosion_threshold: Loss value above which training rolls back.
        gradient_explosion_threshold: Global gradient norm rollback bound.
    """

    nan_detection: bool = True
    loss_explosion_threshold: float = 1e6
    gradient_explosion_threshold: float = 1e4

    def __post_init__(self) -> None:
        """Validate positive stability thresholds."""
        validate_positive("loss_explosion_threshold", self.loss_explosion_threshold)
        validate_positive("gradient_explosion_threshold", self.gradient_explosion_threshold)


@dataclass(frozen=True, slots=True, kw_only=True)
class TrainerConfig:
    """Configuration for the trajectory training loop.

    Attributes:
        optimizer_config: substrax's optimizer specification.
        num_epochs: Number of training epochs.
        physics_config: Optional physics loss configuration.
        checkpoint_config: Optional checkpoint configuration.
        log_interval: Log metrics every N steps.
        stability: Numerical stability and rollback thresholds.
        profile_flops: Measure per-step FLOPs once via calibrax's FlopsCounter.
        physics_x0_annealing: Scale physics penalty on clean reconstruction by alpha_bar_t.
        architecture_version: Backbone architecture revision stamped into checkpoints.
    """

    optimizer_config: OptimizerConfig = field(
        default_factory=_default_optimizer_config,
    )
    num_epochs: int = 100
    physics_config: DiffAVPhysicsConfig | None = None
    checkpoint_config: CheckpointConfig | None = None
    log_interval: int = 50
    stability: StabilityConfig = field(default_factory=StabilityConfig)
    profile_flops: bool = False
    physics_x0_annealing: bool = False
    architecture_version: int = SCENE_BACKBONE_ARCHITECTURE_VERSION

    def __post_init__(self) -> None:
        """Validate configuration constraints."""
        validate_positive("num_epochs", self.num_epochs)
        validate_positive("log_interval", self.log_interval)


@dataclass(frozen=True, slots=True, kw_only=True)
class StepProfile:
    """Per-step timing and cost profile measurements.

    Attributes:
        wall_clock_sec: Wall-clock time for the step in seconds.
        flops_per_step: XLA HLO cost-analysis FLOPs when profiling is enabled.
    """

    wall_clock_sec: float = 0.0
    flops_per_step: float = 0.0


@dataclass(frozen=True, slots=True, kw_only=True)
class TrainingMetrics:
    """Immutable snapshot of metrics from a single training step.

    Attributes:
        step: Training step number.
        epoch: Current epoch number.
        total_loss: Combined diffusion + physics loss.
        diffusion_loss: Diffusion noise prediction loss.
        physics_loss: Physics constraint loss (zero if disabled).
        physics_weight: Adaptive physics weight for this epoch.
        grad_norm: Global gradient norm before optimizer update.
        learning_rate: Learning rate applied by the step's update.
        has_nan: Whether NaN was detected in loss or gradients.
        profile: Timing and FLOP profile measurements.
    """

    step: int
    epoch: int
    total_loss: float
    diffusion_loss: float
    physics_loss: float
    physics_weight: float
    grad_norm: float
    learning_rate: float
    has_nan: bool
    profile: StepProfile = field(default_factory=StepProfile)


def _copy_if_array(leaf: Any) -> Any:
    """Copy JAX arrays so donated training buffers never invalidate rollback snapshots."""
    return leaf.copy() if isinstance(leaf, jax.Array) else leaf


def _compute_train_step_impl(
    model: TrajectoryDiffusionModel,
    optimizer: nnx.Optimizer[Any],
    trajectories: jax.Array,
    scene_context: jax.Array,
    key: jax.Array,
    epoch: jax.Array | int,
    road_edges: RoadEdges | None,
    valid_mask: jax.Array | None,
    *,
    physics: DiffAVPhysicsLoss | None,
    config: TrainerConfig,
    reports_learning_rate: bool,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Unbound JIT-compatible core of a diffusion training step."""

    def loss_fn(
        traced_model: TrajectoryDiffusionModel,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        """Compute combined diffusion + physics loss for differentiation."""

        def scene_losses(
            scene_traj: jax.Array,
            scene_ctx: jax.Array,
            scene_key: jax.Array,
            timestep_stratum: tuple[jax.Array, int] | None,
            scene_valid: jax.Array | None,
        ) -> tuple[jax.Array, jax.Array]:
            outputs = traced_model.compute_loss_outputs(
                scene_traj,
                scene_ctx,
                key=scene_key,
                valid_mask=scene_valid,
                timestep_stratum=timestep_stratum,
            )
            if physics is None:
                return outputs.loss, jnp.array(0.0)
            physics_total, _ = physics.compute_loss(
                outputs.prediction, epoch, road_edges, scene_valid
            )
            if config.physics_x0_annealing:
                physics_total = outputs.alpha_bar_t * physics_total
            return outputs.loss, physics_total

        if trajectories.ndim == 4:
            batch_size = trajectories.shape[0]
            scene_keys = jax.random.split(key, batch_size)
            strata = jnp.arange(batch_size)
            valid_axis = 0 if valid_mask is not None else None
            diffusion_losses, physics_losses = jax.vmap(
                scene_losses, in_axes=(0, 0, 0, (0, None), valid_axis)
            )(trajectories, scene_context, scene_keys, (strata, batch_size), valid_mask)
            diffusion_loss = jnp.mean(diffusion_losses)
            physics_loss = jnp.mean(physics_losses)
        else:
            diffusion_loss, physics_loss = scene_losses(
                trajectories, scene_context, key, None, valid_mask
            )

        physics_weight = (
            physics.get_current_weight(epoch) if physics is not None else jnp.array(0.0)
        )
        total = diffusion_loss + physics_loss

        aux = {
            "diffusion_loss": diffusion_loss,
            "physics_loss": physics_loss,
            "physics_weight": physics_weight,
        }
        return total, aux

    (total_loss, aux), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model)

    grad_norm = jnp.asarray(optax.tree.norm(grads))

    safe_grads, has_nan = nan_safe_gradients(total_loss, grads)
    grads_to_apply = safe_grads if config.stability.nan_detection else grads

    optimizer.update(model, grads_to_apply)

    aux["grad_norm"] = grad_norm
    aux["has_nan"] = has_nan
    if reports_learning_rate:
        aux["learning_rate"] = current_learning_rate(optimizer)

    return total_loss, aux


def _make_train_step_runner(
    step_fn: Callable[..., tuple[jax.Array, dict[str, jax.Array]]],
) -> Callable[..., tuple[jax.Array, dict[str, jax.Array]]]:
    """Build a module-level buffer-donating ``@nnx.jit`` step runner with no trainer cycle."""

    @nnx.jit(donate_argnames=("model", "optimizer"))
    def _run_step(
        model: TrajectoryDiffusionModel,
        optimizer: nnx.Optimizer[Any],
        trajectories: jax.Array,
        scene_context: jax.Array,
        key: jax.Array,
        epoch: jax.Array | int,
        road_edges: RoadEdges | None = None,
        valid_mask: jax.Array | None = None,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        return step_fn(
            model,
            optimizer,
            trajectories,
            scene_context,
            key,
            epoch,
            road_edges,
            valid_mask,
        )

    return _run_step


def _make_scanned_epoch_runner(
    step_fn: Callable[..., tuple[jax.Array, dict[str, jax.Array]]],
) -> Callable[..., dict[str, jax.Array]]:
    """Build a cached ``@nnx.jit`` scanned-epoch runner over ``(model, optimizer)`` state."""

    @nnx.jit(donate_argnames=("model", "optimizer"))
    def _run_scanned_epoch(
        model: TrajectoryDiffusionModel,
        optimizer: nnx.Optimizer[Any],
        trajectories_batches: jax.Array,
        scene_context_batches: jax.Array,
        key: jax.Array,
        epoch: jax.Array,
        road_edges: RoadEdges | None,
        valid_mask_batches: jax.Array | None,
    ) -> dict[str, jax.Array]:
        graphdef, variables, static = nnx.split((model, optimizer), nnx.Variable, ...)
        step_indices = jnp.arange(trajectories_batches.shape[0], dtype=jnp.int32)

        def _scan_body(
            curr_vars: nnx.State[Any, Any],
            inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array | None],
        ) -> tuple[
            nnx.State[Any, Any],
            tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        ]:
            idx, traj_b, ctx_b, mask_b = inputs
            step_model, step_opt = nnx.merge(graphdef, curr_vars, static)
            step_key = jax.random.fold_in(key, idx)
            loss, aux = step_fn(
                step_model,
                step_opt,
                traj_b,
                ctx_b,
                step_key,
                epoch,
                road_edges,
                mask_b,
            )
            _, next_vars, _ = nnx.split((step_model, step_opt), nnx.Variable, ...)
            return next_vars, (
                loss,
                aux["diffusion_loss"],
                aux["physics_loss"],
                aux["grad_norm"],
                aux["has_nan"],
            )

        final_vars, (losses, diff_losses, phys_losses, grad_norms, nans) = jax.lax.scan(
            _scan_body,
            variables,
            (step_indices, trajectories_batches, scene_context_batches, valid_mask_batches),
        )
        nnx.update((model, optimizer), final_vars)
        return {
            "total_loss": jnp.mean(losses),
            "diffusion_loss": jnp.mean(diff_losses),
            "physics_loss": jnp.mean(phys_losses),
            "grad_norm": jnp.mean(grad_norms),
            "any_nan": jnp.any(nans),
        }

    return _run_scanned_epoch


class _TrainerCounters:
    """Mutable step, epoch, cached FLOP, and compiled scan bookkeeping for TrajectoryTrainer."""

    __slots__ = ("epoch", "flops_per_step", "scanned_epoch_fn", "step")

    def __init__(self, scanned_epoch_fn: Callable[..., dict[str, jax.Array]]) -> None:
        self.step: int = 0
        self.epoch: int = 0
        self.flops_per_step: float | None = None
        self.scanned_epoch_fn = scanned_epoch_fn


@dataclass(frozen=True, slots=True, kw_only=True)
class _StableTrainingState:
    """Snapshot of a stable training state for instability rollback.

    Attributes:
        model_state: NNX state of the model at snapshot time.
        optimizer_state: NNX state of the optimizer at snapshot time.
        step: Trainer step counter at snapshot time.
        epoch: Trainer epoch counter at snapshot time.
        recovery_state: Mutable scratch dict the opifex recovery manager
            annotates during recovery (e.g. reduced learning rate).
    """

    model_state: Any
    optimizer_state: Any
    step: int
    epoch: int
    recovery_state: dict[str, Any] = field(default_factory=dict)


class TrajectoryTrainer:
    """Physics-informed trainer for trajectory diffusion models.

    Composes :class:`TrajectoryDiffusionModel` with substrax's
    :func:`create_optimizer`, opifex's :class:`ErrorRecoveryManager`, calibrax's
    :class:`TimingCollector`, and diffav's :class:`DiffAVPhysicsLoss`
    and :class:`DiffAVCheckpointManager` to implement a training loop
    that combines diffusion loss with physics-informed penalties.

    The core computation (:meth:`compute_train_step`) is JIT-compatible
    via ``nnx.jit``.  Wrap it for compiled performance::

        jit_step = nnx.jit(trainer.compute_train_step)
        total_loss, aux = jit_step(
            trainer.model, trainer.optimizer,
            trajectories, scene_context, key, epoch,
        )

    The trainer's physics config is captured in the bound method's
    closure and treated as a static compile-time constant by JAX;
    ``epoch`` is a traced argument, so the adaptive physics weight
    advances across epochs under a single compiled function.
    """

    def __init__(
        self,
        model: TrajectoryDiffusionModel,
        config: TrainerConfig,
        *,
        optimizer: optax.GradientTransformation | None = None,
    ) -> None:
        """Initialize the trajectory trainer.

        Args:
            model: Trajectory diffusion model to train.
            config: Trainer configuration.
            optimizer: Optional custom optax optimizer. If ``None``,
                creates one from ``config.optimizer_config`` via substrax.
        """
        self.config = config
        self.model = model

        # Build the optimizer from substrax's specification, or wrap a custom one.
        # When stability.nan_detection is enabled, guard with optax.apply_if_finite so
        # non-finite gradients never corrupt optimizer moments or advance step count.
        if optimizer is None:
            opt_cfg = config.optimizer_config
            if config.stability.nan_detection and opt_cfg.max_consecutive_nonfinite is None:
                opt_cfg = replace(opt_cfg, max_consecutive_nonfinite=10)
            self.optimizer = create_optimizer(model, opt_cfg)
        else:
            effective_tx = (
                optax.apply_if_finite(optimizer, max_consecutive_errors=10)
                if config.stability.nan_detection
                else optimizer
            )
            self.optimizer = nnx.Optimizer(model, effective_tx, wrt=nnx.Param)
        # substrax's transformation injects its learning rate into the optimizer state,
        # so the step reads the applied rate on device; a caller-supplied optax
        # transformation carries none, and its rate is reported as NaN.
        self._reports_learning_rate = _carries_learning_rate(self.optimizer)

        # Physics loss (optional)
        self._physics: DiffAVPhysicsLoss | None = None
        if config.physics_config is not None:
            self._physics = DiffAVPhysicsLoss(config.physics_config)

        # Checkpoint manager (optional)
        self._checkpoint: DiffAVCheckpointManager | None = None
        if config.checkpoint_config is not None:
            self._checkpoint = DiffAVCheckpointManager(config.checkpoint_config)

        # Error recovery from opifex for NaN/instability detection
        self._recovery: ErrorRecoveryManager | None = None
        if config.stability.nan_detection:
            self._recovery = ErrorRecoveryManager(
                {
                    "gradient_clip_threshold": config.stability.gradient_explosion_threshold,
                    "loss_explosion_threshold": config.stability.loss_explosion_threshold,
                }
            )

        # Unbound step callable capturing only static trainer config/physics (no self cycle)
        step_impl = partial(
            _compute_train_step_impl,
            physics=self._physics,
            config=self.config,
            reports_learning_rate=self._reports_learning_rate,
        )
        self._jitted_step = _make_train_step_runner(step_impl)
        self._sharded_mesh: jax.sharding.Mesh | None = None

        # Internal step/epoch/FLOP counters and cached compiled scanned-epoch runner
        self._counters = _TrainerCounters(_make_scanned_epoch_runner(step_impl))

    def __enter__(self) -> Self:
        """Enter the trainer context manager."""
        if self._checkpoint is not None:
            self._checkpoint.__enter__()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Exit the trainer context manager."""
        if self._checkpoint is not None:
            self._checkpoint.__exit__(exc_type, exc_val, exc_tb)

    @property
    def physics_enabled(self) -> bool:
        """Whether a physics loss is applied during training."""
        return self._physics is not None

    @property
    def recovery_manager(self) -> ErrorRecoveryManager | None:
        """Access the opifex ErrorRecoveryManager (if enabled)."""
        return self._recovery

    @property
    def checkpoint_manager(self) -> DiffAVCheckpointManager | None:
        """Access the checkpoint manager (if configured)."""
        return self._checkpoint

    def set_epoch(self, epoch: int) -> None:
        """Set the current epoch number.

        Args:
            epoch: Epoch number to set.
        """
        self._counters.epoch = epoch

    def restore_latest(self) -> TrainingState | None:
        """Resume model, optimizer, and step/epoch counters from the latest checkpoint."""
        if self._checkpoint is None:
            return None
        state = self._checkpoint.restore_latest(
            self.model,
            optimizer=self.optimizer,
            expected_architecture_version=self.config.architecture_version,
        )
        if state is not None:
            self._counters.step = state.step
            self._counters.epoch = state.epoch
        return state

    def compute_train_step(
        self,
        model: TrajectoryDiffusionModel,
        optimizer: nnx.Optimizer[Any],
        trajectories: jax.Array,
        scene_context: jax.Array,
        key: jax.Array,
        epoch: jax.Array | int,
        road_edges: RoadEdges | None = None,
        valid_mask: jax.Array | None = None,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        """JIT-compatible core of a training step.

        Computes combined diffusion + physics loss, gradients, NaN-safe
        optimizer update, and auxiliary metrics.  This method follows the
        artifex pattern: ``model`` and ``optimizer`` are explicit arguments
        (NNX-traced by ``nnx.jit``); the physics config is captured in the
        bound method's closure (static), while ``epoch`` is a traced
        argument so the adaptive physics-weight schedule advances across
        epochs without retracing.

        The physics penalty is applied to the model's clean-trajectory
        reconstruction (x̂₀) from
        :meth:`TrajectoryDiffusionModel.compute_loss_and_prediction`, so
        its gradients shape the model rather than scoring the fixed
        ground-truth batch.

        Wrap with ``nnx.jit`` for compiled performance::

            jit_step = nnx.jit(trainer.compute_train_step)
            total_loss, aux = jit_step(
                trainer.model, trainer.optimizer,
                trajectories, scene_context, key, epoch,
            )

        When called without JIT, the method works identically but without
        XLA compilation.

        Args:
            model: Trajectory diffusion model (NNX-traced).
            optimizer: Flax NNX optimizer (NNX-traced).
            trajectories: Ground-truth trajectories,
                shape ``(num_agents, future_steps, state_dim)``, or a
                stacked scene batch ``(batch, num_agents, future_steps,
                state_dim)`` whose per-scene losses are averaged.
            scene_context: Per-agent scene context, shape
                ``(num_agents, context_dim)`` — one row per agent, batched
                ``(batch, num_agents, context_dim)`` when trajectories are.
            key: JAX random key for diffusion sampling.
            epoch: Current training epoch (traced) for adaptive weighting.
            road_edges: Optional oriented road edges for the
                off-road boundary penalty.
            valid_mask: Optional boolean/float validity mask of shape
                ``(num_agents, future_steps)`` or ``(batch, num_agents, future_steps)``
                threaded into both the backbone attention masks and loss reductions.

        Returns:
            Tuple of ``(total_loss, aux_dict)`` where ``aux_dict``
            contains ``diffusion_loss``, ``physics_loss``,
            ``physics_weight``, ``grad_norm``, ``has_nan`` and, when the optimizer
            carries one, the applied ``learning_rate``.
        """
        return _compute_train_step_impl(
            model,
            optimizer,
            trajectories,
            scene_context,
            key,
            epoch,
            road_edges,
            valid_mask,
            physics=self._physics,
            config=self.config,
            reports_learning_rate=self._reports_learning_rate,
        )

    def _snapshot(self) -> _StableTrainingState:
        """Capture an owned copy of model/optimizer state for rollback.

        ``nnx.state`` returns a live view, and ``donate_argnames`` may
        recycle device buffers on subsequent compiled steps; copying each
        array keeps the rollback snapshot valid after donation.
        """
        return _StableTrainingState(
            model_state=jax.tree.map(_copy_if_array, nnx.state(self.model)),
            optimizer_state=jax.tree.map(_copy_if_array, nnx.state(self.optimizer)),
            step=self._counters.step,
            epoch=self._counters.epoch,
        )

    def _restore(self, snapshot: _StableTrainingState) -> None:
        """Restore model, optimizer, and counters from a snapshot."""
        nnx.update(self.model, snapshot.model_state)
        nnx.update(self.optimizer, snapshot.optimizer_state)
        self._counters.step = snapshot.step
        self._counters.epoch = snapshot.epoch

    def _enforce_stability(self, total_loss: float, grad_norm: float) -> bool:
        """Run the opifex stability policy after a step.

        Checks loss explosion, gradient explosion, and NaN via
        ``ErrorRecoveryManager.check_training_stability`` (the gradient
        norm is passed as a single-leaf pytree whose norm equals the true
        global norm; in-step clipping is already enforced JIT-safely by
        the optax ``gradient_clip`` chain). Stable steps refresh the
        manager's stable snapshot; unstable steps roll back to it, and
        persistent instability raises ``RuntimeError`` from the manager.

        Args:
            total_loss: Materialized scalar loss of the step.
            grad_norm: Materialized global gradient norm of the step.

        Returns:
            ``True`` when the step is stable (or stability recovery is
            disabled), ``False`` after rolling back an unstable step.
        """
        if self._recovery is None:
            return True
        is_stable, issue = self._recovery.check_training_stability(
            total_loss,
            [jnp.asarray(grad_norm)],
            None,
        )
        if is_stable:
            self._recovery.update_stable_state(self._snapshot())
            return True
        logger.warning(
            "Training instability '%s' at step %d; rolling back to last stable state",
            issue,
            self._counters.step,
        )
        recovered = self._recovery.recover_from_instability(
            issue if issue is not None else "unknown",
            self._snapshot(),
        )
        self._restore(recovered)
        return False

    def _measure_flops_if_due(
        self,
        trajectories: jax.Array,
        scene_context: jax.Array,
        key: jax.Array,
        road_edges: RoadEdges | None,
        valid_mask: jax.Array | None = None,
    ) -> float:
        """Measure per-step FLOPs once via calibrax when profiling is enabled."""
        if not self.config.profile_flops:
            return 0.0
        if self._counters.flops_per_step is None:
            graphdef, state = nnx.split((self.model, self.optimizer))

            def pure_step(
                module_state: Any,
                traj: jax.Array,
                ctx: jax.Array,
                step_key: jax.Array,
                mask: jax.Array | None,
            ) -> jax.Array:
                model, optimizer = nnx.merge(graphdef, module_state)
                loss, _ = self.compute_train_step(
                    model, optimizer, traj, ctx, step_key, 0, road_edges, mask
                )
                return loss

            result = FlopsCounter().count(
                pure_step, state, trajectories, scene_context, key, valid_mask
            )
            self._counters.flops_per_step = float(result.total_flops)
        return self._counters.flops_per_step

    def train_step(
        self,
        trajectories: jax.Array,
        scene_context: jax.Array,
        *,
        key: jax.Array,
        road_edges: RoadEdges | None = None,
        valid_mask: jax.Array | None = None,
    ) -> TrainingMetrics:
        """Execute a single training step with timing and logging.

        Runs the pre-built ``nnx.jit``-compiled step (compiled once per
        input shape) and wraps it with Python-level operations (wall-clock
        timing, NaN logging, checkpointing) that cannot run inside JIT.

        For custom compilation control, wrap :meth:`compute_train_step`
        directly.

        Args:
            trajectories: Ground-truth trajectories,
                shape ``(num_agents, future_steps, state_dim)`` or
                ``(batch, num_agents, future_steps, state_dim)``.
            scene_context: Per-agent scene context, shape
                ``(num_agents, context_dim)`` or ``(batch, num_agents, context_dim)``.
            key: JAX random key for diffusion sampling.
            road_edges: Optional oriented road edges for the
                off-road boundary penalty.
            valid_mask: Optional per-step validity mask.

        Returns:
            TrainingMetrics for this step.
        """
        start = time.perf_counter()

        total_loss, aux = self._jitted_step(
            self.model,
            self.optimizer,
            trajectories,
            scene_context,
            key,
            self._counters.epoch,
            road_edges,
            valid_mask,
        )

        flops = self._measure_flops_if_due(trajectories, scene_context, key, road_edges, valid_mask)
        return self._finalize_step(total_loss, aux, start, flops)

    def _finalize_step(
        self,
        total_loss: jax.Array,
        aux: dict[str, jax.Array],
        start: float,
        flops: float,
    ) -> TrainingMetrics:
        """Shared Python-level tail of a training step."""
        scalar_bundle: dict[str, jax.Array] = {
            "total_loss": total_loss,
            "has_nan": aux["has_nan"],
            "grad_norm": aux["grad_norm"],
            "diffusion_loss": aux["diffusion_loss"],
            "physics_loss": aux["physics_loss"],
            "physics_weight": aux["physics_weight"],
        }
        if "learning_rate" in aux:
            scalar_bundle["learning_rate"] = aux["learning_rate"]
        host_scalars = jax.device_get(scalar_bundle)
        has_nan = bool(host_scalars["has_nan"])
        loss_value = float(host_scalars["total_loss"])
        grad_norm = float(host_scalars["grad_norm"])

        if has_nan:
            logger.warning(
                "NaN detected at step %d%s",
                self._counters.step,
                ", grads zeroed" if self.config.stability.nan_detection else "",
            )

        step = self._counters.step
        epoch = self._counters.epoch
        self._counters.step += 1

        is_stable = self._enforce_stability(loss_value, grad_norm)

        if is_stable and self._checkpoint is not None:
            self._checkpoint.save_if_due(
                self.model,
                self._counters.step,
                loss_value,
                optimizer=self.optimizer,
                epoch=self._counters.epoch,
                architecture_version=self.config.architecture_version,
            )

        wall_clock = time.perf_counter() - start

        return TrainingMetrics(
            step=step,
            epoch=epoch,
            total_loss=loss_value,
            diffusion_loss=float(host_scalars["diffusion_loss"]),
            physics_loss=float(host_scalars["physics_loss"]),
            physics_weight=float(host_scalars["physics_weight"]),
            grad_norm=grad_norm,
            learning_rate=(
                float(host_scalars["learning_rate"])
                if "learning_rate" in host_scalars
                else math.nan
            ),
            has_nan=has_nan,
            profile=StepProfile(wall_clock_sec=wall_clock, flops_per_step=flops),
        )

    def _ensure_replicated_on_mesh(self, mesh: jax.sharding.Mesh) -> None:
        """Place model and optimizer NNX state onto ``mesh`` once per mesh."""
        if self._sharded_mesh == mesh:
            return
        replicate_module_on_mesh(self.model, mesh)
        replicate_module_on_mesh(self.optimizer, mesh)
        self._sharded_mesh = mesh

    def train_step_distributed(
        self,
        trajectories: jax.Array,
        scene_context: jax.Array,
        *,
        key: jax.Array,
        mesh: jax.sharding.Mesh,
        data_axis: str = "data",
        road_edges: RoadEdges | None = None,
        valid_mask: jax.Array | None = None,
    ) -> TrainingMetrics:
        """Execute a distributed training step using SPMD via ``nnx.jit``.

        Replicates model and optimizer NNX state onto ``mesh`` using
        :func:`substrax.spmd.data_parallel.place_nnx_state_on_shards` and shards
        batched 4-D inputs along ``data_axis`` via
        :func:`substrax.spmd.data_parallel.place_batch_on_shards` when the batch
        dimension is divisible by the mesh axis size (replicating unbatched 3-D
        inputs cleanly).

        Args:
            trajectories: Ground-truth trajectories, shape
                ``(num_agents, future_steps, state_dim)`` or
                ``(batch, num_agents, future_steps, state_dim)``.
            scene_context: Per-agent scene context, shape
                ``(num_agents, context_dim)`` or ``(batch, num_agents, context_dim)``.
            key: JAX random key for diffusion sampling.
            mesh: JAX device mesh, for data parallelism
                ``substrax.mesh.DeviceMeshManager.create_device_mesh({"data": n})``.
            data_axis: Mesh axis name used to partition batched inputs.
            road_edges: Optional oriented road edges for the
                off-road boundary penalty.
            valid_mask: Optional per-step validity mask.

        Returns:
            Training metrics for this step, including FLOP count in
            ``metrics.profile.flops_per_step`` when profiling is enabled.
        """
        start = time.perf_counter()

        self._ensure_replicated_on_mesh(mesh)
        replicated = NamedSharding(mesh, PartitionSpec())
        axis_size = mesh.shape.get(data_axis, 1)
        use_data_sharding = (
            trajectories.ndim == 4
            and data_axis in mesh.shape
            and trajectories.shape[0] % axis_size == 0
        )
        batch_sharding = (
            create_data_parallel_sharding(mesh, data_axis) if use_data_sharding else replicated
        )
        sharded_traj = place_batch_on_shards(trajectories, batch_sharding)
        sharded_ctx = place_batch_on_shards(scene_context, batch_sharding)
        sharded_mask = (
            place_batch_on_shards(valid_mask, batch_sharding) if valid_mask is not None else None
        )
        sharded_edges = (
            place_batch_on_shards(road_edges, replicated) if road_edges is not None else None
        )
        sharded_key = jax.device_put(key, replicated)

        with jax.set_mesh(mesh):
            total_loss, aux = self._jitted_step(
                self.model,
                self.optimizer,
                sharded_traj,
                sharded_ctx,
                sharded_key,
                self._counters.epoch,
                sharded_edges,
                sharded_mask,
            )

        flops = self._measure_flops_if_due(trajectories, scene_context, key, road_edges, valid_mask)
        return self._finalize_step(total_loss, aux, start, flops)

    def train_epoch(
        self,
        data_iterator: Iterator[tuple[jax.Array, jax.Array]],
        *,
        key: jax.Array,
        road_edges: RoadEdges | None = None,
    ) -> list[TrainingMetrics]:
        """Train for one epoch over a data iterator."""
        metrics_list: list[TrainingMetrics] = []

        for i, (trajectories, scene_context) in enumerate(data_iterator):
            step_key = jax.random.fold_in(key, i)
            metrics = self.train_step(
                trajectories,
                scene_context,
                key=step_key,
                road_edges=road_edges,
            )
            metrics_list.append(metrics)

            if self.config.log_interval > 0 and self._counters.step % self.config.log_interval == 0:
                logger.info(
                    "Step %d | loss=%.6f | diff=%.6f | phys=%.6f | grad=%.4f",
                    metrics.step,
                    metrics.total_loss,
                    metrics.diffusion_loss,
                    metrics.physics_loss,
                    metrics.grad_norm,
                )

        self._counters.epoch += 1
        return metrics_list

    def train_epoch_scanned(
        self,
        trajectories_batches: jax.Array,
        scene_context_batches: jax.Array,
        *,
        key: jax.Array,
        road_edges: RoadEdges | None = None,
        valid_mask_batches: jax.Array | None = None,
    ) -> dict[str, jax.Array]:
        """Run a full epoch inside a single compiled ``jax.lax.scan`` with zero per-step host syncs.

        Splits ``(self.model, self.optimizer)`` into pure ``nnx.Variable`` state once,
        executes all ``num_batches`` steps inside one compiled XLA scan loop, and updates
        the live model and optimizer in place on exit.

        Args:
            trajectories_batches: Stacked trajectory batches ``(num_batches, B, A, T, 4)``.
            scene_context_batches: Stacked scene-context batches ``(num_batches, B, A, D)``.
            key: Epoch PRNG key (folded per batch index inside the scan).
            road_edges: Optional shared road-edge geometry for boundary losses.
            valid_mask_batches: Optional validity masks ``(num_batches, B, A, T)``.

        Returns:
            Dictionary of device-resident epoch-mean scalar arrays (``total_loss``,
            ``diffusion_loss``, ``physics_loss``, ``grad_norm``, ``any_nan``).
        """
        num_batches = int(trajectories_batches.shape[0])
        if num_batches == 0:
            zero = jnp.asarray(0.0, dtype=trajectories_batches.dtype)
            return {
                "total_loss": zero,
                "diffusion_loss": zero,
                "physics_loss": zero,
                "grad_norm": zero,
                "any_nan": jnp.asarray(False),
            }

        epoch_arr = jnp.asarray(self._counters.epoch, dtype=jnp.int32)
        summary = self._counters.scanned_epoch_fn(
            self.model,
            self.optimizer,
            trajectories_batches,
            scene_context_batches,
            key,
            epoch_arr,
            road_edges,
            valid_mask_batches,
        )
        self._counters.step += num_batches
        self._counters.epoch += 1
        return summary

    def train(
        self,
        data_fn: Callable[[], Iterator[tuple[jax.Array, jax.Array]]],
        *,
        key: jax.Array,
        road_edges: RoadEdges | None = None,
    ) -> list[TrainingMetrics]:
        """Run the full training loop for ``num_epochs`` epochs."""
        all_metrics: list[TrainingMetrics] = []

        for epoch in range(self.config.num_epochs):
            epoch_key = jax.random.fold_in(key, epoch)
            data_iterator = data_fn()
            epoch_metrics = self.train_epoch(
                data_iterator,
                key=epoch_key,
                road_edges=road_edges,
            )
            all_metrics.extend(epoch_metrics)
            logger.info(
                "Epoch %d complete | steps=%d | last_loss=%.6f",
                epoch,
                len(epoch_metrics),
                epoch_metrics[-1].total_loss if epoch_metrics else float("nan"),
            )

        return all_metrics
