"""DPO fine-tuning trainer for trajectory diffusion models.

Implements the Diffusion-DPO approach (Wallace et al. 2023) for aligning
trajectory generation toward safer, physically plausible scenarios.
Unlike discrete-token DPO, log-probabilities are estimated via Monte Carlo
averaging of negative diffusion noise prediction error:

    log p_theta(x) ~ -E_{t,eps}[ ||eps - eps_theta(x_t, t)||^2 ]

The trainer supports:
- Standard DPO with a frozen reference model (via ``nnx.clone``)
- Reference-free SimPO mode (``reference_free=True``)
- Optional physics regularisation using ``DiffAVPhysicsLoss``
- NaN-safe gradient handling following ``TrajectoryTrainer`` patterns
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import optax
from artifex.generative_models.training.rl import (
    DPOConfig,
    DPOTrainer,
    GeneratedSequenceBatch,
    PreferenceBatch,
)
from flax import nnx
from jax.sharding import NamedSharding, PartitionSpec
from substrax.spmd.data_parallel import (
    create_data_parallel_sharding,
    place_batch_on_shards,
)

from diffav.core.config import validate_positive
from diffav.core.training_utils import nan_safe_gradients, replicate_module_on_mesh
from diffav.models.trajectory_diffusion import TrajectoryDiffusionModel
from diffav.physics.losses import DiffAVPhysicsLoss


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True, kw_only=True)
class DPOAlignmentConfig:
    """Configuration for DPO alignment training.

    Attributes:
        beta: DPO temperature controlling preference strength. Diffusion
            log-prob proxies are MSE-scale, so useful values are far larger
            than token-DPO's 0.1-0.5 (Diffusion-DPO uses 2000-5000).
        label_smoothing: Robust DPO label smoothing in ``[0, 0.5)``.
        reference_free: Drop the reference-model anchor (CPO/SimPO family).
        simpo_gamma: SimPO target reward margin, already beta-scaled;
            subtracted from the logits in reference-free mode. ``0``
            recovers plain reference-free DPO.
        num_log_prob_samples: Monte Carlo samples for diffusion log-prob.
            Timesteps are stratified: each of the K draws lands in its own
            bin of the schedule, reducing estimator variance without bias.
        physics_weight: Weight for physics regularisation loss.
    """

    beta: float = 0.1
    label_smoothing: float = 0.0
    reference_free: bool = False
    simpo_gamma: float = 0.0
    num_log_prob_samples: int = 4
    physics_weight: float = 0.0

    def __post_init__(self) -> None:
        """Validate configuration constraints."""
        validate_positive("beta", self.beta)
        if self.label_smoothing < 0 or self.label_smoothing >= 0.5:
            msg = f"label_smoothing must be in [0, 0.5), got {self.label_smoothing}"
            raise ValueError(msg)
        if self.simpo_gamma < 0:
            msg = f"simpo_gamma must be non-negative, got {self.simpo_gamma}"
            raise ValueError(msg)
        validate_positive("num_log_prob_samples", self.num_log_prob_samples)
        if self.physics_weight < 0:
            msg = f"physics_weight must be non-negative, got {self.physics_weight}"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True, kw_only=True)
class DPOAlignmentMetrics:
    """Immutable snapshot of metrics from a DPO training step.

    Attributes:
        dpo_loss: Total DPO loss (including physics regularisation).
        chosen_log_ratio: Mean chosen log-ratio (policy minus reference, or
            policy log-prob in reference-free mode).
        rejected_log_ratio: Mean rejected log-ratio (policy minus reference, or
            policy log-prob in reference-free mode).
        reward_accuracy: Fraction where chosen implicit reward exceeds rejected.
        reward_margin: Mean beta-scaled implicit-reward margin.
        grad_norm: Global gradient norm before optimizer update.
    """

    dpo_loss: float
    chosen_log_ratio: float
    rejected_log_ratio: float
    reward_accuracy: float
    reward_margin: float
    grad_norm: float


def build_alignment_metrics(
    loss: jax.Array,
    aux: dict[str, jax.Array],
    grad_norm: float,
) -> DPOAlignmentMetrics:
    """Construct a ``DPOAlignmentMetrics`` from a loss scalar and aux dict.

    Args:
        loss: Scalar DPO loss array.
        aux: Auxiliary outputs containing log-ratio and reward keys.
        grad_norm: Gradient norm before optimizer update.

    Returns:
        Immutable ``DPOAlignmentMetrics`` snapshot.
    """
    host_loss, host_chosen, host_rejected, host_acc, host_margin = jax.device_get(
        (
            loss,
            aux["chosen_log_ratios"],
            aux["rejected_log_ratios"],
            aux["reward_accuracy"],
            aux["reward_margin"],
        )
    )
    return DPOAlignmentMetrics(
        dpo_loss=float(host_loss),
        chosen_log_ratio=float(host_chosen),
        rejected_log_ratio=float(host_rejected),
        reward_accuracy=float(host_acc),
        reward_margin=float(host_margin),
        grad_norm=grad_norm,
    )


def dpo_loss_from_log_probs(
    policy_chosen_log_prob: jax.Array,
    policy_rejected_log_prob: jax.Array,
    reference_chosen_log_prob: jax.Array | None,
    reference_rejected_log_prob: jax.Array | None,
    config: DPOAlignmentConfig,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """DPO preference loss and reward metrics from four log-prob arrays.

    The parameterization-agnostic core of the DPO objective, shared by the
    bare-context SimPO margin path and the map-conditioned trainer: it forms
    the (reference-anchored or reference-free) log-ratios, the ``beta``-scaled
    logits with optional SimPO margin and label smoothing, and the
    implicit-reward metrics. The log-prob *estimation* (which differs by
    conditioning and parameterization) is the caller's responsibility.

    Args:
        policy_chosen_log_prob: Policy log-prob proxies for chosen ``(batch,)``.
        policy_rejected_log_prob: Policy log-prob proxies for rejected.
        reference_chosen_log_prob: Reference log-probs for chosen, or ``None``
            in reference-free mode.
        reference_rejected_log_prob: Reference log-probs for rejected, or
            ``None`` in reference-free mode.
        config: DPO configuration.

    Returns:
        Tuple of ``(scalar_loss, aux)`` where aux carries
        ``chosen_log_ratios``, ``rejected_log_ratios``,
        ``reward_accuracy``, and ``reward_margin``.

    Raises:
        ValueError: If reference log-probs are missing when
            ``reference_free`` is ``False``.
    """
    if config.reference_free:
        log_ratio_chosen = policy_chosen_log_prob
        log_ratio_rejected = policy_rejected_log_prob
    else:
        if reference_chosen_log_prob is None or reference_rejected_log_prob is None:
            msg = "reference log-probs are required when reference_free=False"
            raise ValueError(msg)
        log_ratio_chosen = policy_chosen_log_prob - reference_chosen_log_prob
        log_ratio_rejected = policy_rejected_log_prob - reference_rejected_log_prob

    logits = config.beta * (log_ratio_chosen - log_ratio_rejected)
    if config.reference_free and config.simpo_gamma > 0:
        logits = logits - config.simpo_gamma

    if config.label_smoothing > 0:
        ls = config.label_smoothing
        dpo_loss = (1 - ls) * (-jax.nn.log_sigmoid(logits)) + ls * (-jax.nn.log_sigmoid(-logits))
    else:
        dpo_loss = -jax.nn.log_sigmoid(logits)

    chosen_reward = config.beta * log_ratio_chosen
    rejected_reward = config.beta * log_ratio_rejected
    aux = {
        "chosen_log_ratios": jnp.mean(log_ratio_chosen),
        "rejected_log_ratios": jnp.mean(log_ratio_rejected),
        "reward_accuracy": jnp.mean((chosen_reward > rejected_reward).astype(jnp.float32)),
        "reward_margin": jnp.mean(chosen_reward - rejected_reward),
    }
    return jnp.mean(dpo_loss), aux


def create_reference_model(
    model: TrajectoryDiffusionModel,
) -> TrajectoryDiffusionModel:
    """Create a frozen reference copy of the policy model.

    Uses ``nnx.clone`` for a deep copy with independent parameters.
    The returned model should not be passed to an optimizer.

    Args:
        model: Policy model to clone.

    Returns:
        Independent copy of the model.
    """
    return nnx.clone(model, arrays=True)


def _compute_single_log_prob(
    model: TrajectoryDiffusionModel,
    trajectory: jax.Array,
    scene_ctx: jax.Array,
    key: jax.Array,
    valid_mask: jax.Array | None = None,
    *,
    num_samples: int,
) -> jax.Array:
    """Estimate log p(trajectory) for a single scene via Monte Carlo.

    Averages the negative denoising loss over ``num_samples`` stratified
    (timestep, noise) draws by delegating to
    :meth:`TrajectoryDiffusionModel.compute_loss_outputs`. Delegating ensures
    state normalization, prediction parameterization (``epsilon`` / ``x0`` /
    ``v``), ``snr_gamma`` weighting, and optional ``valid_mask`` masking stay
    identical to supervised diffusion training.

    Args:
        model: Diffusion model for denoising loss evaluation.
        trajectory: Single scene trajectories ``(num_agents, future_steps, 4)``.
        scene_ctx: Per-agent scene context ``(num_agents, ctx_dim)`` —
            one row per agent.
        key: JAX random key.
        valid_mask: Optional per-step validity mask ``(num_agents, future_steps)``.
        num_samples: Number of Monte Carlo samples (K).

    Returns:
        Scalar log-probability proxy (non-positive).
    """
    eval_model = nnx.view(
        model,
        deterministic=True,
        use_running_average=True,
        raise_if_not_found=False,
    )

    @jax.checkpoint
    def sample_loss(sample_index: jax.Array, step_key: jax.Array) -> jax.Array:
        outputs = eval_model.compute_loss_outputs(
            trajectory,
            scene_ctx,
            key=step_key,
            valid_mask=valid_mask,
            timestep_stratum=(sample_index, num_samples),
        )
        return outputs.loss

    def body_fn(i: jax.Array, carry: jax.Array) -> jax.Array:
        """Accumulate denoising loss for one stratified (timestep, noise) draw."""
        return carry + sample_loss(i, jax.random.fold_in(key, i))

    total_loss = jax.lax.fori_loop(0, num_samples, body_fn, jnp.array(0.0, dtype=trajectory.dtype))
    return -(total_loss / num_samples)


@dataclass(frozen=True, slots=True, kw_only=True)
class DiffusionELBOScorer:
    """Stratified Monte Carlo diffusion ELBO scorer implementing ``LogProbScorer``.

    Attributes:
        num_samples: Number of stratified diffusion timestep draws ``K``.
        eval_key: Optional explicit PRNG key used when batch conditioning omits ``eval_key``.
        model: Bound :class:`TrajectoryDiffusionModel` (set via :meth:`bind`).
    """

    num_samples: int = 4
    eval_key: jax.Array | None = None
    model: TrajectoryDiffusionModel | None = None

    def __post_init__(self) -> None:
        """Validate positive Monte Carlo sample count."""
        validate_positive("num_samples", self.num_samples)

    def bind(self, model: TrajectoryDiffusionModel) -> DiffusionELBOScorer:
        """Return a copy bound to ``model`` for transform-safe ``artifex.DPOTrainer``."""
        return replace(self, model=model)

    def sequence_log_probs(self, batch: GeneratedSequenceBatch) -> jax.Array:
        """Estimate stratified diffusion ELBO proxies ``(batch,)``."""
        if self.model is None:
            msg = "DiffusionELBOScorer must be bound via .bind(model) before scoring"
            raise ValueError(msg)
        trajectories = batch.sequences
        cond = batch.conditioning
        key = self.eval_key
        valid_mask: jax.Array | None = None
        if isinstance(cond, Mapping):
            scene_contexts = jnp.asarray(cond["scene_contexts"])
            if "eval_key" in cond:
                key = jnp.asarray(cond["eval_key"])
            if cond.get("valid_mask") is not None:
                valid_mask = jnp.asarray(cond["valid_mask"])
        elif cond is not None:
            scene_contexts = jnp.asarray(cond)
        else:
            msg = "GeneratedSequenceBatch.conditioning must supply scene_contexts"
            raise ValueError(msg)

        if key is None:
            msg = "DiffusionELBOScorer requires eval_key on the scorer or in conditioning"
            raise ValueError(msg)

        batch_size = trajectories.shape[0]
        batch_keys = (
            key
            if key.ndim >= 1 and key.shape[0] == batch_size
            else jax.random.split(key, batch_size)
        )
        compute_fn = partial(
            _compute_single_log_prob,
            self.model,
            num_samples=self.num_samples,
        )
        if valid_mask is None:
            return jax.vmap(compute_fn)(trajectories, scene_contexts, batch_keys)
        return jax.vmap(compute_fn)(trajectories, scene_contexts, batch_keys, valid_mask)


def _build_dpo_conditioning(
    scene_contexts: jax.Array,
    key: jax.Array,
    batch_size: int,
    valid_mask: jax.Array | None,
) -> dict[str, jax.Array]:
    """Build shared per-scene conditioning payload for ``DiffusionELBOScorer``."""
    conditioning: dict[str, jax.Array] = {
        "scene_contexts": scene_contexts,
        "eval_key": jax.random.split(key, batch_size),
    }
    if valid_mask is not None:
        conditioning["valid_mask"] = valid_mask
    return conditioning


def _compute_dpo_physics_loss(
    model: TrajectoryDiffusionModel,
    physics: DiffAVPhysicsLoss | None,
    chosen: jax.Array,
    scene_contexts: jax.Array,
    key: jax.Array,
    valid_mask: jax.Array | None,
    *,
    physics_weight: float,
) -> jax.Array:
    """Evaluate differentiable physics regularisation on the policy's x̂₀ reconstruction."""
    if physics is None or physics_weight <= 0:
        return jnp.array(0.0, dtype=chosen.dtype)

    eval_model = nnx.view(
        model,
        deterministic=True,
        use_running_average=True,
        raise_if_not_found=False,
    )
    batch_size = chosen.shape[0]
    scene_keys = jax.random.split(key, batch_size)
    strata = jnp.arange(batch_size)

    def single_physics(
        traj: jax.Array,
        ctx: jax.Array,
        scene_key: jax.Array,
        stratum: jax.Array,
        mask: jax.Array | None,
    ) -> jax.Array:
        outputs = eval_model.compute_loss_outputs(
            traj,
            ctx,
            key=scene_key,
            valid_mask=mask,
            timestep_stratum=(stratum, batch_size),
        )
        loss, _ = physics.compute_loss(outputs.prediction, epoch=0, valid_mask=mask)
        return outputs.alpha_bar_t * loss

    valid_axis = 0 if valid_mask is not None else None
    per_scene = jax.vmap(single_physics, in_axes=(0, 0, 0, 0, valid_axis))(
        chosen, scene_contexts, scene_keys, strata, valid_mask
    )
    return jnp.mean(per_scene)


def _compute_dpo_loss_impl(
    model: TrajectoryDiffusionModel,
    reference_model: TrajectoryDiffusionModel | None,
    batch: dict[str, jax.Array],
    key: jax.Array,
    *,
    config: DPOAlignmentConfig,
    physics: DiffAVPhysicsLoss | None,
    artifex_trainer: DPOTrainer | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Unbound transform-safe DPO + physics loss using traced policy and reference models."""
    chosen = batch["chosen"]
    rejected = batch["rejected"]
    scene_contexts = batch.get("scene_contexts")
    if scene_contexts is None:
        msg = "batch must contain 'scene_contexts' for DPO log-prob estimation"
        raise ValueError(msg)
    if not config.reference_free and reference_model is None:
        msg = "reference_model is required when reference_free=False"
        raise ValueError(msg)
    valid_mask = batch.get("valid_mask")

    conditioning = _build_dpo_conditioning(scene_contexts, key, chosen.shape[0], valid_mask)
    chosen_seq = GeneratedSequenceBatch.from_sequences(chosen, conditioning=conditioning)
    rejected_seq = GeneratedSequenceBatch.from_sequences(rejected, conditioning=conditioning)

    base_scorer = DiffusionELBOScorer(num_samples=config.num_log_prob_samples)
    policy_scorer = base_scorer.bind(model)

    if config.reference_free and config.simpo_gamma > 0:
        total_loss, dpo_aux = dpo_loss_from_log_probs(
            policy_scorer.sequence_log_probs(chosen_seq),
            policy_scorer.sequence_log_probs(rejected_seq),
            None,
            None,
            config,
        )
    else:
        active_trainer = artifex_trainer
        if active_trainer is None:
            ref_scorer = None if reference_model is None else base_scorer.bind(reference_model)
            active_trainer = DPOTrainer(
                model=model,
                reference_model=reference_model,
                optimizer=None,  # type: ignore[arg-type]
                config=DPOConfig(
                    beta=config.beta,
                    label_smoothing=config.label_smoothing,
                    reference_free=config.reference_free,
                ),
                policy_adapter=policy_scorer,
                reference_adapter=ref_scorer,
            )
        pref_batch = PreferenceBatch(chosen=chosen_seq, rejected=rejected_seq)
        total_loss, artifex_aux = active_trainer.create_loss_fn()(model, pref_batch)
        dpo_aux = {
            "chosen_log_ratios": jnp.asarray(artifex_aux["chosen_log_ratios"]),
            "rejected_log_ratios": jnp.asarray(artifex_aux["rejected_log_ratios"]),
            "reward_accuracy": jnp.asarray(artifex_aux["reward_accuracy"]),
            "reward_margin": config.beta * jnp.asarray(artifex_aux["margin"]),
        }

    physics_loss = _compute_dpo_physics_loss(
        model,
        physics,
        chosen,
        scene_contexts,
        key,
        valid_mask,
        physics_weight=config.physics_weight,
    )
    if physics is not None and config.physics_weight > 0:
        total_loss = total_loss + config.physics_weight * physics_loss

    return total_loss, {**dpo_aux, "physics_loss": physics_loss}


def _compute_dpo_step_impl(
    model: TrajectoryDiffusionModel,
    optimizer: nnx.Optimizer[Any],
    reference_model: TrajectoryDiffusionModel | None,
    batch: dict[str, jax.Array],
    key: jax.Array,
    *,
    config: DPOAlignmentConfig,
    physics: DiffAVPhysicsLoss | None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Unbound JIT-compatible DPO training step with explicit traced reference model."""

    def loss_fn(
        traced_model: TrajectoryDiffusionModel,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        return _compute_dpo_loss_impl(
            traced_model,
            reference_model,
            batch,
            key,
            config=config,
            physics=physics,
        )

    (loss, aux), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model)
    grad_norm = jnp.asarray(optax.tree.norm(grads))
    safe_grads, has_nan = nan_safe_gradients(loss, grads)
    optimizer.update(model, safe_grads)

    aux["grad_norm"] = grad_norm
    aux["has_nan"] = has_nan
    return loss, aux


def _make_dpo_step_runner(
    config: DPOAlignmentConfig,
    physics: DiffAVPhysicsLoss | None,
) -> Callable[..., tuple[jax.Array, dict[str, jax.Array]]]:
    """Build a module-level buffer-donating ``@nnx.jit`` DPO step with no trainer cycle."""

    @nnx.jit(donate_argnames=("model", "optimizer"))
    def _run_dpo_step(
        model: TrajectoryDiffusionModel,
        optimizer: nnx.Optimizer[Any],
        reference_model: TrajectoryDiffusionModel | None,
        batch: dict[str, jax.Array],
        key: jax.Array,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        return _compute_dpo_step_impl(
            model,
            optimizer,
            reference_model,
            batch,
            key,
            config=config,
            physics=physics,
        )

    return _run_dpo_step


class DPOAlignmentTrainer:
    """DPO trainer for trajectory diffusion model alignment.

    Consumes preference pairs (chosen/rejected trajectories) to fine-tune
    the diffusion model using the DPO objective. Supports optional physics
    regularisation and reference-free (SimPO) mode.

    The trainer follows the ``TrajectoryTrainer`` pattern for NaN-safe
    gradient handling and optimizer updates.
    """

    def __init__(
        self,
        model: TrajectoryDiffusionModel,
        optimizer: nnx.Optimizer[Any],
        config: DPOAlignmentConfig | None = None,
        reference_model: TrajectoryDiffusionModel | None = None,
        physics: DiffAVPhysicsLoss | None = None,
    ) -> None:
        """Initialize the DPO alignment trainer.

        Args:
            model: Policy model to fine-tune.
            optimizer: Pre-configured NNX optimizer (with gradient clipping).
            config: DPO training configuration. Uses defaults if ``None``.
            reference_model: Frozen reference model for standard DPO.
                Required when ``config.reference_free`` is ``False``.
            physics: Optional physics loss for regularisation.
        """
        self.model = model
        self.optimizer = optimizer
        self.config = config or DPOAlignmentConfig()
        self.reference_model = reference_model
        self.physics = physics
        base_scorer = DiffusionELBOScorer(num_samples=self.config.num_log_prob_samples)
        self._policy_scorer = base_scorer.bind(self.model)
        self._reference_scorer = (
            None if self.reference_model is None else base_scorer.bind(self.reference_model)
        )
        self.artifex_trainer = DPOTrainer(
            model=self.model,
            reference_model=self.reference_model,
            optimizer=self.optimizer,
            config=DPOConfig(
                beta=self.config.beta,
                label_smoothing=self.config.label_smoothing,
                reference_free=self.config.reference_free,
            ),
            policy_adapter=self._policy_scorer,
            reference_adapter=self._reference_scorer,
        )

        # Module-level compiled step taking reference_model explicitly so
        # updates/resharding stay live and no bound-method self cycle exists.
        self._jitted_dpo_step = _make_dpo_step_runner(self.config, self.physics)
        self._sharded_mesh: jax.sharding.Mesh | None = None

    @staticmethod
    def _build_conditioning(
        scene_contexts: jax.Array,
        key: jax.Array,
        batch_size: int,
        valid_mask: jax.Array | None,
    ) -> dict[str, jax.Array]:
        """Build shared per-scene conditioning payload for ``DiffusionELBOScorer``."""
        return _build_dpo_conditioning(scene_contexts, key, batch_size, valid_mask)

    def compute_trajectory_log_prob(
        self,
        model: TrajectoryDiffusionModel,
        trajectories: jax.Array,
        scene_contexts: jax.Array,
        key: jax.Array,
        *,
        valid_mask: jax.Array | None = None,
    ) -> jax.Array:
        """Estimate diffusion log-probabilities for batched trajectories.

        Routes through :class:`DiffusionELBOScorer` so standalone log-prob
        evaluation, :meth:`compute_dpo_loss`, and :attr:`artifex_trainer`
        execute the exact same stratified Monte Carlo ELBO path.

        Args:
            model: Diffusion model for denoising loss evaluation.
            trajectories: Batched trajectories
                ``(batch, num_agents, future_steps, 4)``.
            scene_contexts: Batched per-agent scene contexts
                ``(batch, num_agents, ctx_dim)`` — one row per agent.
            key: JAX random key.
            valid_mask: Optional per-step validity mask
                ``(batch, num_agents, future_steps)``.

        Returns:
            Log-probability proxies ``(batch,)``, non-positive.
        """
        conditioning = self._build_conditioning(
            scene_contexts, key, trajectories.shape[0], valid_mask
        )
        seq_batch = GeneratedSequenceBatch.from_sequences(trajectories, conditioning=conditioning)
        scorer = self._policy_scorer if model is self.model else self._policy_scorer.bind(model)
        return scorer.sequence_log_probs(seq_batch)

    def compute_dpo_loss(
        self,
        batch: dict[str, jax.Array],
        key: jax.Array,
        policy_model: TrajectoryDiffusionModel | None = None,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        """Compute the DPO loss with optional differentiable physics regularisation.

        Delegates standard and plain reference-free DPO directly to
        :meth:`artifex.generative_models.training.rl.DPOTrainer.create_loss_fn`
        on a typed :class:`PreferenceBatch` sharing the same ``eval_key`` across
        chosen/rejected and policy/reference evaluations so per-sample Monte
        Carlo noise cancels in both log-ratios and pair differences. When
        ``physics`` is enabled, evaluates physics regularisation on the policy
        model's ``x̂₀`` reconstruction (annealed by ``ᾱ_t``) so gradients flow
        into model parameters.

        Args:
            batch: Dict with ``"chosen"``, ``"rejected"``, ``"scene_contexts"``,
                and optional ``"valid_mask"`` arrays.
            key: JAX random key.
            policy_model: Policy model to compute log-probs with.
                Defaults to ``self.model`` when ``None``. Passed
                explicitly by ``train_step`` for gradient tracing.

        Returns:
            Tuple of ``(scalar_loss, aux_dict)`` where aux contains
            per-metric values for logging.
        """
        model = policy_model if policy_model is not None else self.model
        active_trainer = (
            self.artifex_trainer
            if self.artifex_trainer.reference_model is self.reference_model
            else None
        )
        return _compute_dpo_loss_impl(
            model,
            self.reference_model,
            batch,
            key,
            config=self.config,
            physics=self.physics,
            artifex_trainer=active_trainer,
        )

    def compute_dpo_step(
        self,
        model: TrajectoryDiffusionModel,
        optimizer: nnx.Optimizer[Any],
        batch: dict[str, jax.Array],
        key: jax.Array,
        reference_model: TrajectoryDiffusionModel | None = None,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        """JIT-compatible core of a DPO training step.

        Computes DPO loss, gradients, NaN-safe update, and auxiliary metrics.

        Args:
            model: Policy model (NNX-traced).
            optimizer: Flax NNX optimizer (NNX-traced).
            batch: DPO batch dict with ``"chosen"``, ``"rejected"``, and
                ``"scene_contexts"`` arrays.
            key: JAX random key.
            reference_model: Optional explicit reference model (defaults to
                ``self.reference_model``).

        Returns:
            Tuple of ``(loss, aux_dict)`` where ``aux_dict`` contains
            ``chosen_log_ratios``, ``rejected_log_ratios``,
            ``reward_accuracy``, ``reward_margin``, ``grad_norm``, and
            ``has_nan``.
        """
        ref = self.reference_model if reference_model is None else reference_model
        return _compute_dpo_step_impl(
            model,
            optimizer,
            ref,
            batch,
            key,
            config=self.config,
            physics=self.physics,
        )

    def train_step(
        self,
        batch: dict[str, jax.Array],
        key: jax.Array,
    ) -> DPOAlignmentMetrics:
        """Execute a single DPO training step.

        Runs the prebuilt ``nnx.jit``-compiled step and wraps it with
        Python-level operations (NaN logging) that cannot run inside JIT.

        For uncompiled debugging, call :meth:`compute_dpo_step` directly.

        Args:
            batch: DPO batch dict from ``PreferenceBatch.to_dpo_batch()``.
            key: JAX random key.

        Returns:
            Training metrics for this step.
        """
        loss, aux = self._jitted_dpo_step(
            self.model, self.optimizer, self.reference_model, batch, key
        )

        if bool(aux["has_nan"]):
            logger.warning("NaN detected in DPO step, gradients zeroed")

        return build_alignment_metrics(loss, aux, float(aux["grad_norm"]))

    def _ensure_replicated_on_mesh(self, mesh: jax.sharding.Mesh) -> None:
        """Place policy, optimizer, and reference NNX state onto ``mesh`` once per mesh."""
        if self._sharded_mesh == mesh:
            return
        replicate_module_on_mesh(self.model, mesh)
        replicate_module_on_mesh(self.optimizer, mesh)
        if self.reference_model is not None:
            replicate_module_on_mesh(self.reference_model, mesh)
        self._sharded_mesh = mesh

    def train_step_distributed(
        self,
        batch: dict[str, jax.Array],
        key: jax.Array,
        *,
        mesh: jax.sharding.Mesh,
        data_axis: str = "data",
    ) -> DPOAlignmentMetrics:
        """Execute a distributed DPO training step using SPMD via ``nnx.jit``.

        Replicates policy, optimizer, and optional reference NNX state onto
        ``mesh`` via :func:`substrax.spmd.data_parallel.place_nnx_state_on_shards`
        and shards batch arrays along ``data_axis`` via
        :func:`substrax.spmd.data_parallel.place_batch_on_shards` whenever the
        leading batch dimension is divisible by the mesh axis size.

        Args:
            batch: DPO batch dict from ``PreferenceBatch.to_dpo_batch()``.
            key: JAX random key.
            mesh: JAX device mesh, for data parallelism
                ``substrax.mesh.DeviceMeshManager.create_device_mesh({"data": n})``.
            data_axis: Mesh axis name used to partition batched inputs.

        Returns:
            DPO alignment metrics for this step.
        """
        self._ensure_replicated_on_mesh(mesh)
        replicated = NamedSharding(mesh, PartitionSpec())
        axis_size = mesh.shape.get(data_axis, 1)
        batch_size = int(batch["chosen"].shape[0])
        use_data_sharding = data_axis in mesh.shape and batch_size % axis_size == 0
        batch_sharding = (
            create_data_parallel_sharding(mesh, data_axis) if use_data_sharding else replicated
        )
        sharded_batch = place_batch_on_shards(batch, batch_sharding)
        sharded_key = jax.device_put(key, replicated)

        with jax.set_mesh(mesh):
            loss, aux = self._jitted_dpo_step(
                self.model, self.optimizer, self.reference_model, sharded_batch, sharded_key
            )

        if bool(aux["has_nan"]):
            logger.warning("NaN detected in distributed DPO step, gradients zeroed")

        return build_alignment_metrics(loss, aux, float(aux["grad_norm"]))
