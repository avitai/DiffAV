"""Serious training entrypoint for the map-conditioned trajectory model.

Composes the map-conditioned model with a warmup-cosine AdamW optimizer, an
exponential moving average of the parameters, periodic held-out validation, and
the caller's checkpointing. The loop is house-style: a jitted step over
``(model, optimizer, ema, batch)`` with ``nnx.value_and_grad``,
``optimizer.update``, and :meth:`flax.nnx.EMA.update` fused inside ``nnx.jit``;
and validation runs against the smoothed weights via ``inference_view(ema.apply_to(model))``.
Validation is an injected callback, so this module does not depend on the evaluation
layer.

The optimizer delegates to :func:`substrax.optim.create_optimizer`
and :class:`substrax.optim.OptimizerConfig` (global-norm-clipped AdamW under a
warmup-cosine schedule guarded by ``max_consecutive_nonfinite=10``, exposing
on-device ``substrax.optim.current_learning_rate``); parameter averaging uses
:class:`flax.nnx.EMA` filtered to ``nnx.Param``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import optax
from artifex.generative_models.core.sampling.inference import inference_view
from flax import nnx
from substrax.optim import create_optimizer, create_transformation, OptimizerConfig

from diffav.api.map_conditioned import MapConditionedTrajectoryModel
from diffav.core.config import validate_positive


@dataclass(frozen=True, slots=True, kw_only=True)
class TrainBatch:
    """One batched training step's inputs, stacked along a leading scene axis.

    Attributes:
        scene: Batched raw tokenizer keys; each value ``(batch, ...)``.
        trajectories: Ground-truth futures, ``(batch, num_agents, future_steps,
            state_dim)``.
        agent_rows: Anchor rows per scene, ``(batch, num_agents)``.
        valid: Per-step validity, ``(batch, num_agents, future_steps)``.
        reference_pose: Per-agent current pose, ``(batch, num_agents, 3)``,
            defining each agent's local frame for the diffusion target.
    """

    scene: Mapping[str, jax.Array]
    trajectories: jax.Array
    agent_rows: jax.Array
    valid: jax.Array
    reference_pose: jax.Array


@dataclass(frozen=True, slots=True, kw_only=True)
class TrainingConfig:
    """Optimizer, EMA, and schedule configuration for the training loop.

    Attributes:
        total_steps: Total optimizer steps; the cosine decay spans them.
        peak_learning_rate: Peak learning rate at the end of warmup.
        warmup_steps: Linear warmup steps from zero to the peak.
        final_lr_fraction: Cosine end value as a fraction of the peak.
        weight_decay: AdamW decoupled weight decay.
        gradient_clip: Global-norm gradient clip applied before AdamW.
        ema_decay: Parameter EMA decay in ``[0, 1)``.
        eval_every: Run the validation callback every this many steps
            (``0`` disables periodic validation).
    """

    total_steps: int
    peak_learning_rate: float = 2e-4
    warmup_steps: int = 1000
    final_lr_fraction: float = 0.1
    weight_decay: float = 0.0
    gradient_clip: float = 1.0
    ema_decay: float = 0.9999
    eval_every: int = 2000

    def __post_init__(self) -> None:
        """Validate the schedule and EMA bounds."""
        validate_positive("total_steps", self.total_steps)
        validate_positive("peak_learning_rate", self.peak_learning_rate)
        if self.warmup_steps < 0:
            msg = f"warmup_steps must be non-negative, got {self.warmup_steps}"
            raise ValueError(msg)
        if self.warmup_steps >= self.total_steps:
            msg = (
                f"warmup_steps ({self.warmup_steps}) must be less than total_steps "
                f"({self.total_steps}) so the cosine decay spans at least one step"
            )
            raise ValueError(msg)
        if not 0.0 <= self.final_lr_fraction <= 1.0:
            msg = f"final_lr_fraction must be in [0, 1], got {self.final_lr_fraction}"
            raise ValueError(msg)
        if not 0.0 <= self.ema_decay < 1.0:
            msg = f"ema_decay must be in [0, 1), got {self.ema_decay}"
            raise ValueError(msg)


def build_optimizer_config(config: TrainingConfig) -> OptimizerConfig:
    """Build the ``substrax.optim.OptimizerConfig`` for ``config``.

    Args:
        config: Training configuration.

    Returns:
        Substrax optimizer configuration with warmup-cosine AdamW and
        global-norm gradient clipping.
    """
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=config.peak_learning_rate,
        warmup_steps=config.warmup_steps,
        decay_steps=config.total_steps,
        end_value=config.peak_learning_rate * config.final_lr_fraction,
    )
    return OptimizerConfig(
        optimizer_type="adamw",
        learning_rate=schedule,
        weight_decay=config.weight_decay,
        gradient_clip_norm=config.gradient_clip,
        wrt=nnx.Param,
        max_consecutive_nonfinite=10,
    )


def build_optimizer(model: nnx.Module, config: TrainingConfig) -> optax.GradientTransformation:
    """Global-norm-clipped AdamW under a warmup-cosine learning-rate schedule.

    Args:
        model: Flax NNX model whose parameter structure configures the transform.
        config: Training configuration.

    Returns:
        The composed optax gradient transformation guarded by ``apply_if_finite``.
    """
    base_tx = create_transformation(model, build_optimizer_config(config))
    return optax.apply_if_finite(base_tx, max_consecutive_errors=10)


def _ema_update_with_warmup(ema: nnx.EMA, model: nnx.Module, step: jax.Array) -> None:
    """Update EMA parameters using warmup decay ``min(decay, (1 + step) / (10 + step))``.

    Follows the standard diffusion EMA warmup schedule (``0.0`` on step 0 so
    shadow weights immediately adopt the first trained iterate rather than
    staying anchored to random initialization, then ramping smoothly to
    ``ema.decay``).
    """
    target_decay = jnp.asarray(ema.decay, dtype=jnp.float32)
    step_f = jnp.asarray(step, dtype=jnp.float32)
    warmup_decay = jnp.where(step_f <= 0.0, 0.0, (1.0 + step_f) / (10.0 + step_f))
    eff_decay = jnp.minimum(target_decay, warmup_decay)

    def _blend(ema_var: nnx.Variable[Any], update: Any) -> None:
        decay = eff_decay.astype(ema_var.dtype)
        one = jnp.asarray(1.0, dtype=ema_var.dtype)
        ema_var[...] = decay * ema_var[...] + (one - decay) * update

    jax.tree.map(
        _blend,
        ema.params,
        nnx.state(model, ema.filter),
        is_leaf=lambda node: isinstance(node, nnx.Variable),
    )


def _train_step(
    model: MapConditionedTrajectoryModel,
    optimizer: nnx.Optimizer[Any],
    ema: nnx.EMA,
    scene: Mapping[str, jax.Array],
    trajectories: jax.Array,
    agent_rows: jax.Array,
    valid: jax.Array,
    reference_pose: jax.Array,
    epoch: jax.Array,
    key: jax.Array,
) -> jax.Array:
    """One batched joint step: mean per-scene loss, gradients, AdamW and EMA update."""

    def loss_fn(traced_model: MapConditionedTrajectoryModel) -> jax.Array:
        keys = jax.random.split(key, trajectories.shape[0])
        losses = jax.vmap(
            lambda sc, tr, rw, vm, rp, k: traced_model.compute_loss(
                sc, tr, rw, reference_pose=rp, key=k, epoch=epoch, valid_mask=vm
            )
        )(scene, trajectories, agent_rows, valid, reference_pose, keys)
        return jnp.mean(losses)

    loss, grads = nnx.value_and_grad(loss_fn)(model)
    optimizer.update(model, grads)
    _ema_update_with_warmup(ema, model, epoch)
    return loss


ValidationCallback = Callable[[MapConditionedTrajectoryModel], Mapping[str, float]]


class MapConditionedTrainer:
    """Trains a map-conditioned model with warmup-cosine AdamW, EMA, and val-eval."""

    def __init__(self, model: MapConditionedTrajectoryModel, config: TrainingConfig) -> None:
        """Build the optimizer and the parameter EMA for ``model``.

        Args:
            model: The map-conditioned model to train (updated in place).
            config: Training configuration.
        """
        self.model = model
        self._config = config
        self.optimizer = create_optimizer(model, build_optimizer_config(config))
        self._ema = nnx.EMA(model, decay=config.ema_decay, only=nnx.Param)
        self._jit_step = nnx.jit(_train_step, donate_argnames=("model", "optimizer", "ema"))
        self._step = 0

    @property
    def ema(self) -> nnx.EMA:
        """The parameter exponential moving average."""
        return self._ema

    def fit(
        self,
        batches: Iterable[TrainBatch],
        *,
        key: jax.Array,
        validation_callback: ValidationCallback | None = None,
        on_step: Callable[[int, dict[str, Any]], None] | None = None,
    ) -> list[dict[str, Any]]:
        """Train over the batches, updating the EMA and running periodic eval.

        The training loss is kept as an on-device array rather than blocked on
        each step, so JAX async-dispatches the steps and the GPU runs ahead
        (the flax nnx loop convention). Callers realize it (``float(...)``) only
        when they log or checkpoint, which is the loop's only periodic sync.

        Args:
            batches: Iterable of batched training inputs.
            key: JAX random key; each step folds in its index.
            validation_callback: Optional callable scoring the model; run every
                ``config.eval_every`` steps against the EMA weights (via
                ``nnx.EMA.apply_to``) and merged into that step's record.
            on_step: Optional callback invoked after each step with the step
                index and its record (``loss`` is an on-device array), e.g. for
                logging or checkpointing.

        Returns:
            One record per step with the step index, the training loss (an
            on-device array), and any validation metrics on evaluation steps.
        """
        history: list[dict[str, Any]] = []
        # Train mode enables encoder/tokenizer dropout when ``dropout_rate > 0``;
        # at the default rate of 0.0 it is a numerical no-op. Restored to eval
        # mode on exit so a subsequent ``sample`` runs deterministically.
        self.model.train()
        try:
            history = self._run_epoch(batches, key, validation_callback, on_step, history)
        finally:
            self.model.eval()
        return history

    def _run_epoch(
        self,
        batches: Iterable[TrainBatch],
        key: jax.Array,
        validation_callback: ValidationCallback | None,
        on_step: Callable[[int, dict[str, Any]], None] | None,
        history: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Run the training loop body; see :meth:`fit` for semantics."""
        for batch in batches:
            step_key = jax.random.fold_in(key, self._step)
            loss = self._jit_step(
                self.model,
                self.optimizer,
                self._ema,
                batch.scene,
                batch.trajectories,
                batch.agent_rows,
                batch.valid,
                batch.reference_pose,
                jnp.asarray(self._step),
                step_key,
            )
            record: dict[str, Any] = {"step": self._step, "loss": loss}

            if (
                validation_callback is not None
                and self._config.eval_every > 0
                and (self._step + 1) % self._config.eval_every == 0
            ):
                ema_model = inference_view(self._ema.apply_to(self.model))
                record.update(validation_callback(ema_model))

            if on_step is not None:
                on_step(self._step, record)
            history.append(record)
            self._step += 1
        return history
