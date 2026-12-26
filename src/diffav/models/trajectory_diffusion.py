"""Trajectory diffusion model for multi-agent future prediction.

Composes artifex's NoiseSchedule with a factorized scene backbone
to implement denoising diffusion for trajectory generation.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import jax
import jax.numpy as jnp
from artifex.generative_models.core.configuration import NoiseScheduleConfig
from artifex.generative_models.core.configuration.diffusion_config import DiffusionPredictionType
from artifex.generative_models.core.configuration.extension_config import PotentialGuidanceConfig
from artifex.generative_models.core.noise_schedule import (
    create_noise_schedule,
    NoiseSchedule,
    weight_for_prediction_type,
)
from artifex.generative_models.core.sampling.inference import (
    inference_view,
    run_in_inference_mode,
)
from artifex.generative_models.extensions.base.constraints import PotentialGuidanceExtension
from flax import nnx
from substrax.control_flow import RematConfig, scan as remat_scan
from substrax.control_flow.ad import filter_custom_jvp
from substrax.control_flow.trees import combine, is_inexact_array, partition
from substrax.math import safe_divide, safe_sqrt

from diffav.core.config import (
    FactorizedBackboneHyperparams,
    validate_factorized_backbone_config,
    validate_positive,
)
from diffav.core.constants import WOD_FUTURE_STEPS
from diffav.core.masks import to_bool_mask
from diffav.core.types import (
    LossType,
    NoiseScheduleType,
    PredictionType,
    TrajectoryPrediction,
)
from diffav.models.factorized_backbone import (
    FactorizedSceneBackbone,
    FactorizedSceneBackboneConfig,
)
from diffav.models.sampling_utils import stratified_timestep


def _clipped_potential_grad(
    x0: jax.Array,
    *,
    potential_fn: Callable[[jax.Array], jax.Array],
    grad_clip: float | None,
) -> jax.Array:
    """Evaluate potential gradient with optional global L2 norm clipping."""
    ext = PotentialGuidanceExtension(
        PotentialGuidanceConfig(
            name="trajectory_guidance",
            guidance_scale=1.0,
            gradient_clip=grad_clip,
            clip_mode="global",
        ),
        potential_fn=lambda x_in, _ctx: potential_fn(x_in),
    )
    return ext.potential_grad(x0, {"sample": x0})


def normalize_trajectory_states(
    states: jax.Array,
    state_normalizer: StateNormalizationConfig | None,
) -> jax.Array:
    """Map raw physical states into normalized model coordinates."""
    if state_normalizer is None:
        return states
    offsets = jnp.asarray(state_normalizer.offsets, dtype=states.dtype)
    scales = jnp.asarray(state_normalizer.scales, dtype=states.dtype)
    return (states + offsets) / scales


def denormalize_trajectory_states(
    states: jax.Array,
    state_normalizer: StateNormalizationConfig | None,
) -> jax.Array:
    """Map normalized model coordinates back to raw physical units."""
    if state_normalizer is None:
        return states
    offsets = jnp.asarray(state_normalizer.offsets, dtype=states.dtype)
    scales = jnp.asarray(state_normalizer.scales, dtype=states.dtype)
    return states * scales - offsets


def _denormalize_with_config(
    states: jax.Array,
    state_normalizer: StateNormalizationConfig | None,
) -> jax.Array:
    """Map diffusion-space states back to raw data units using ``state_normalizer``."""
    return denormalize_trajectory_states(states, state_normalizer)


@filter_custom_jvp
def _guided_update(
    x0: jax.Array,
    scale: jax.Array,
    reward_fn: Callable[[jax.Array], jax.Array],
    grad_clip: float | None,
    state_normalizer: StateNormalizationConfig | None,
) -> jax.Array:
    """Apply fail-safe physical-space gradient ascent step with finite guard.

    Computes and clips the reward gradient directly in physical coordinates so
    anisotropic state-normalization scales do not distort the update direction
    or clip norm, applies ``x_phys + scale * grad_phys``, and maps back into
    diffusion space. Uses :class:`substrax.control_flow.ad.filter_custom_jvp`
    so PyTree-registered ``reward_fn`` callables pass dynamic per-scene arrays
    as traced operands across ``jit``/``vmap``/``grad``.
    """
    x_phys = _denormalize_with_config(x0, state_normalizer)
    grad_phys = _clipped_potential_grad(
        x_phys,
        potential_fn=reward_fn,
        grad_clip=grad_clip,
    )
    safe_grad_phys = jnp.where(jnp.isfinite(grad_phys), grad_phys, jnp.zeros_like(grad_phys))
    guided_phys = x_phys + scale * safe_grad_phys
    guided = normalize_trajectory_states(guided_phys, state_normalizer)
    ok = jnp.all(jnp.isfinite(grad_phys)) & jnp.all(jnp.isfinite(guided))
    return jnp.where(ok, guided, x0)


def _sanitize_tangent_tree(tree: Any, primals_tree: Any, ok: jax.Array) -> Any:
    """Zero-mask reward tangents when primal guidance failed finite checks."""

    def _mask_leaf(t_leaf: Any, p_leaf: Any) -> Any:
        if p_leaf is None:
            return None
        if t_leaf is None:
            return jnp.zeros_like(p_leaf)
        return jnp.where(ok, t_leaf, jnp.zeros_like(t_leaf))

    return jax.tree.map(_mask_leaf, tree, primals_tree, is_leaf=lambda node: node is None)


def _linearize_physical_grad(
    x_phys: jax.Array,
    reward_fn: Callable[[jax.Array], jax.Array],
    grad_clip: float | None,
    *,
    has_reward_tangent: bool,
) -> tuple[jax.Array, Any, Any]:
    """Linearize ``_clipped_potential_grad`` at ``x_phys`` (with optional reward tangent)."""
    if not has_reward_tangent:
        grad_phys, lin_fn = jax.linearize(
            lambda u_phys: _clipped_potential_grad(
                u_phys, potential_fn=reward_fn, grad_clip=grad_clip
            ),
            x_phys,
        )
        return grad_phys, lin_fn, None

    reward_dyn, reward_static = partition(reward_fn, is_inexact_array)

    def _grad_of_inputs(u_phys: jax.Array, r_dyn: Any) -> jax.Array:
        r_fn = combine(r_dyn, reward_static)
        return _clipped_potential_grad(u_phys, potential_fn=r_fn, grad_clip=grad_clip)

    grad_phys, lin_fn = jax.linearize(_grad_of_inputs, x_phys, reward_dyn)
    return grad_phys, lin_fn, reward_dyn


def _guided_update_jvp(
    primals: tuple[Any, ...],
    tangents: tuple[Any, ...],
) -> tuple[jax.Array, jax.Array]:
    """Single-evaluation linearized JVP with residual sanitization for ``vmap``+``grad``."""
    x0, scale, reward_fn, grad_clip, state_normalizer = primals
    t_x0_raw, t_scale_raw, t_reward_fn, _, _ = tangents
    t_x0 = jnp.zeros_like(x0) if t_x0_raw is None else t_x0_raw
    t_scale = jnp.zeros_like(scale) if t_scale_raw is None else t_scale_raw

    x_phys = _denormalize_with_config(x0, state_normalizer)
    scales = (
        None if state_normalizer is None else jnp.asarray(state_normalizer.scales, dtype=x0.dtype)
    )
    t_x_phys = t_x0 if scales is None else t_x0 * scales

    has_reward_tangent = len(jax.tree.leaves(t_reward_fn)) > 0
    grad_phys, lin_fn, reward_dyn = _linearize_physical_grad(
        x_phys, reward_fn, grad_clip, has_reward_tangent=has_reward_tangent
    )

    safe_grad_phys = jnp.where(jnp.isfinite(grad_phys), grad_phys, jnp.zeros_like(grad_phys))
    guided = normalize_trajectory_states(x_phys + scale * safe_grad_phys, state_normalizer)
    ok = jnp.all(jnp.isfinite(grad_phys)) & jnp.all(jnp.isfinite(guided))
    out = jnp.where(ok, guided, x0)
    safe_lin = jax.tree.map(
        lambda leaf: (
            jnp.where(ok & jnp.isfinite(leaf), leaf, jnp.zeros_like(leaf))
            if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.inexact)
            else leaf
        ),
        lin_fn,
    )
    safe_t_x_phys = jnp.where(ok, t_x_phys, jnp.zeros_like(t_x_phys))
    if has_reward_tangent:
        t_grad_phys = safe_lin(safe_t_x_phys, _sanitize_tangent_tree(t_reward_fn, reward_dyn, ok))
    else:
        t_grad_phys = safe_lin(safe_t_x_phys)
    t_delta_phys = t_scale * safe_grad_phys + scale * t_grad_phys
    t_delta_norm = t_delta_phys if scales is None else t_delta_phys / scales
    t_delta = jnp.where(ok, t_delta_norm, jnp.zeros_like(t_x0))
    return out, t_x0 + t_delta


_guided_update.def_jvp(_guided_update_jvp)


@dataclass(frozen=True, slots=True, kw_only=True)
class GuidanceSpec:
    """Test-time clean-estimate guidance configuration for reverse-diffusion sampling.

    Registered as a JAX PyTree: when ``reward_fn`` is itself a registered JAX
    PyTree (such as :class:`~diffav.alignment.steering_spine.AdversarialGuidance`
    or :class:`~diffav.alignment.steering_spine.SteeringGuidance`), its array
    fields and ``scale`` are traced without triggering per-scene recompilation;
    plain Python callables remain static auxiliary metadata.

    Attributes:
        reward_fn: Differentiable scalar reward of the clean estimate in raw units.
        scale: Guidance step size. Zero disables guidance.
        grad_clip: Optional global L2 norm clip on the reward gradient.
    """

    reward_fn: Callable[[jax.Array], jax.Array]
    scale: float | jax.Array = 0.0
    grad_clip: float | None = None


def _flatten_guidance_spec(spec: GuidanceSpec) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    """Flatten ``GuidanceSpec`` into traced dynamic children and static aux metadata."""
    if callable(spec.reward_fn) and jax.tree_util.treedef_is_leaf(
        jax.tree_util.tree_structure(spec.reward_fn)
    ):
        return (spec.scale,), (True, spec.reward_fn, spec.grad_clip)
    return (spec.reward_fn, spec.scale), (False, None, spec.grad_clip)


def _unflatten_guidance_spec(
    aux: tuple[Any, ...],
    children: tuple[Any, ...],
) -> GuidanceSpec:
    """Reconstruct ``GuidanceSpec`` from PyTree metadata and children."""
    is_leaf_fn, static_fn, grad_clip = aux
    if is_leaf_fn:
        (scale_child,) = children
        return GuidanceSpec(reward_fn=static_fn, scale=scale_child, grad_clip=grad_clip)
    reward_fn, scale_child = children
    return GuidanceSpec(reward_fn=reward_fn, scale=scale_child, grad_clip=grad_clip)


jax.tree_util.register_pytree_node(
    GuidanceSpec,
    _flatten_guidance_spec,
    _unflatten_guidance_spec,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class DiffusionScheduleConfig:
    """Diffusion noise schedule and objective parameterization settings.

    Attributes:
        noise_schedule_type: Noise schedule variant.
        num_timesteps: Number of diffusion timesteps.
        beta_start: Starting noise schedule value.
        beta_end: Ending noise schedule value.
        loss_type: Training loss (``"mse"`` or ``"l1"``).
        prediction_type: Regression target (``"epsilon"``, ``"x0"``, or ``"v"``).
        snr_gamma: Optional Min-SNR loss-weighting clamp.
    """

    noise_schedule_type: NoiseScheduleType = NoiseScheduleType.COSINE
    num_timesteps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 2e-2
    loss_type: LossType = LossType.MSE
    prediction_type: PredictionType = PredictionType.EPSILON
    snr_gamma: float | None = None

    def __post_init__(self) -> None:
        """Validate schedule hyperparameters."""
        validate_positive("num_timesteps", self.num_timesteps)
        if self.snr_gamma is not None and self.snr_gamma <= 0.0:
            msg = f"snr_gamma must be positive when set, got {self.snr_gamma}"
            raise ValueError(msg)
        LossType(self.loss_type)
        NoiseScheduleType(self.noise_schedule_type)
        PredictionType(self.prediction_type)


@dataclass(frozen=True, slots=True, kw_only=True)
class StateNormalizationConfig:
    """Per-dimension affine normalization between raw units and diffusion space.

    Diffusion runs on ``(x + offsets) / scales`` while model boundaries remain
    in raw physical units.

    Attributes:
        offsets: Per-dimension additive offsets.
        scales: Per-dimension positive divisor scales.
    """

    offsets: tuple[float, ...]
    scales: tuple[float, ...]

    def validate_for_dim(self, state_dim: int) -> None:
        """Validate length against ``state_dim`` and positive scales."""
        if len(self.scales) != state_dim or len(self.offsets) != state_dim:
            msg = f"state_scales/state_offsets must have length state_dim={state_dim}"
            raise ValueError(msg)
        if any(scale <= 0.0 for scale in self.scales):
            msg = f"state_scales must be positive, got {self.scales}"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True, kw_only=True)
class DiffusionLossOutputs:
    """Structured outputs of one diffusion-loss evaluation.

    Attributes:
        loss: Scalar diffusion training loss.
        prediction: Predicted clean trajectories in raw data units.
        alpha_bar_t: Schedule cumulative alpha product at the drawn timestep.
    """

    loss: jax.Array
    prediction: jax.Array
    alpha_bar_t: jax.Array


@dataclass(frozen=True, slots=True, kw_only=True)
class TrajectoryDiffusionConfig(FactorizedBackboneHyperparams):
    """Configuration for the trajectory diffusion model.

    Attributes:
        model_type: Generative model family (must be ``"diffusion"``).
        future_steps: Prediction horizon in timesteps.
        num_agents_max: Maximum number of agents.
        state_dim: Per-timestep state dimension.
        context_dim: Scene context embedding dimension.
        mlp_ratio: Feed-forward hidden dimension multiplier.
        dropout_rate: Dropout probability.
        x0_clip_bound: Optional bound for clamping the clean estimate.
        schedule: Noise schedule and loss parameterization config.
        state_normalizer: Optional affine state normalizer.
    """

    model_type: str = "diffusion"
    future_steps: int = WOD_FUTURE_STEPS
    num_agents_max: int = 32
    state_dim: int = 4
    context_dim: int = 64
    mlp_ratio: float = 4.0
    dropout_rate: float = 0.0
    x0_clip_bound: float | None = None
    schedule: DiffusionScheduleConfig = field(default_factory=DiffusionScheduleConfig)
    state_normalizer: StateNormalizationConfig | None = None

    def __post_init__(self) -> None:
        """Validate configuration constraints."""
        if self.model_type != "diffusion":
            msg = f"model_type must be 'diffusion', got {self.model_type!r}"
            raise ValueError(msg)
        if self.x0_clip_bound is not None and self.x0_clip_bound <= 0.0:
            msg = f"x0_clip_bound must be positive when set, got {self.x0_clip_bound}"
            raise ValueError(msg)
        if self.state_normalizer is not None:
            self.state_normalizer.validate_for_dim(self.state_dim)
        validate_factorized_backbone_config(
            self,
            extra_positive={
                "num_timesteps": self.schedule.num_timesteps,
            },
        )
        if self.dropout_rate < 0.0 or self.dropout_rate >= 1.0:
            msg = f"dropout_rate must be in [0, 1), got {self.dropout_rate}"
            raise ValueError(msg)


def _masked_elementwise_loss(
    elementwise: jax.Array,
    valid_mask: jax.Array | None,
    *,
    state_dim: int,
) -> jax.Array:
    """Compute double-where masked mean of ``elementwise`` diffusion errors."""
    if valid_mask is None:
        return jnp.mean(elementwise)
    valid_bool = to_bool_mask(valid_mask)
    zero = jnp.asarray(0.0, dtype=elementwise.dtype)
    weights = jnp.where(valid_bool, jnp.asarray(valid_mask, dtype=elementwise.dtype), zero)
    masked_elementwise = jnp.where(valid_bool[..., None], elementwise, zero)
    numerator = jnp.sum(weights[..., None] * masked_elementwise)
    denominator = jnp.maximum(
        jnp.sum(weights) * jnp.asarray(state_dim, dtype=elementwise.dtype),
        jnp.asarray(1.0, dtype=elementwise.dtype),
    )
    return numerator / denominator


class TrajectoryDiffusionModel(nnx.Module):
    """Diffusion model for multi-agent trajectory generation."""

    def __init__(
        self,
        config: TrajectoryDiffusionConfig,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        """Initialize trajectory diffusion model.

        Args:
            config: Model configuration.
            rngs: Flax NNX random number generators.
        """
        self.config = config

        backbone_config = FactorizedSceneBackboneConfig.from_config(
            config,
            dropout_rate=config.dropout_rate,
        )
        self.backbone = FactorizedSceneBackbone(backbone_config, rngs=rngs)

        ns_config = NoiseScheduleConfig(
            name="traj_noise",
            schedule_type=config.schedule.noise_schedule_type,
            num_timesteps=config.schedule.num_timesteps,
            beta_start=config.schedule.beta_start,
            beta_end=config.schedule.beta_end,
        )
        self.noise_schedule: NoiseSchedule = create_noise_schedule(ns_config)

    def q_sample(
        self,
        x_start: jax.Array,
        t: int | jax.Array,
        noise: jax.Array,
    ) -> jax.Array:
        """Forward diffusion: add noise to clean trajectories."""
        t_batch = jnp.atleast_1d(jnp.asarray(t))
        return self.noise_schedule.q_sample(x_start, t_batch, noise)

    def predict_noise(  # noqa: PLR0913
        self,
        noisy_traj: jax.Array,
        t: int | jax.Array,
        scene_context: jax.Array,
        *,
        scene_tokens: jax.Array | None = None,
        scene_token_valid: jax.Array | None = None,
        agent_valid_mask: jax.Array | None = None,
        time_valid_mask: jax.Array | None = None,
        agent_pose: jax.Array | None = None,
        scene_token_pose: jax.Array | None = None,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Predict the diffusion target for ``noisy_traj`` at timestep ``t``."""
        t_arr = jnp.asarray(t, dtype=jnp.float32)
        return self.backbone(
            noisy_traj,
            t_arr,
            scene_context,
            scene_tokens=scene_tokens,
            scene_token_valid=scene_token_valid,
            agent_valid_mask=agent_valid_mask,
            time_valid_mask=time_valid_mask,
            agent_pose=agent_pose,
            scene_token_pose=scene_token_pose,
            rngs=rngs,
        )

    def _normalize_states(self, states: jax.Array) -> jax.Array:
        """Map raw-unit states into the model's diffusion space."""
        return normalize_trajectory_states(states, self.config.state_normalizer)

    def _denormalize_states(self, states: jax.Array) -> jax.Array:
        """Map diffusion-space states back to raw data units."""
        return denormalize_trajectory_states(states, self.config.state_normalizer)

    def _prediction_target(self, x_0: jax.Array, noise: jax.Array, t: int | jax.Array) -> jax.Array:
        """Return the regression target for the configured parameterization."""
        pred_type = self.config.schedule.prediction_type
        if pred_type == PredictionType.EPSILON:
            return noise
        if pred_type == PredictionType.X0:
            return x_0
        return self.noise_schedule.predict_v(x_0, jnp.atleast_1d(t), noise)

    def _predict_x0_from_output(
        self, x_t: jax.Array, t: int | jax.Array, model_output: jax.Array
    ) -> jax.Array:
        """Reconstruct the clean estimate from the backbone output."""
        pred_type = self.config.schedule.prediction_type
        if pred_type == PredictionType.EPSILON:
            return self.noise_schedule.predict_start_from_noise(
                x_t, jnp.atleast_1d(t), model_output
            )
        if pred_type == PredictionType.X0:
            return model_output
        return self.noise_schedule.predict_start_from_v(x_t, jnp.atleast_1d(t), model_output)

    def _apply_guidance(
        self,
        x_0_pred: jax.Array,
        t: int | jax.Array,
        guidance: GuidanceSpec,
    ) -> jax.Array:
        """Apply artifex ``PotentialGuidanceExtension`` with optional global L2 gradient clip."""
        annealing = self.noise_schedule.alphas_cumprod[jnp.asarray(t)]
        step_scale = jnp.asarray(guidance.scale, dtype=x_0_pred.dtype) * annealing
        return _guided_update(
            x_0_pred,
            step_scale,
            guidance.reward_fn,
            guidance.grad_clip,
            self.config.state_normalizer,
        )

    def _predict_guided_x0(  # noqa: PLR0913
        self,
        x_t: jax.Array,
        t: int | jax.Array,
        scene_context: jax.Array,
        *,
        scene_tokens: jax.Array | None = None,
        scene_token_valid: jax.Array | None = None,
        agent_valid_mask: jax.Array | None = None,
        time_valid_mask: jax.Array | None = None,
        agent_pose: jax.Array | None = None,
        scene_token_pose: jax.Array | None = None,
        guidance: GuidanceSpec | None = None,
    ) -> jax.Array:
        """Evaluate eval-mode backbone, reconstruct clean ``x_0``, clip, and apply guidance."""
        eval_backbone = inference_view(self.backbone)
        model_output = eval_backbone(
            x_t,
            jnp.asarray(t, dtype=jnp.float32),
            scene_context,
            scene_tokens=scene_tokens,
            scene_token_valid=scene_token_valid,
            agent_valid_mask=agent_valid_mask,
            time_valid_mask=time_valid_mask,
            agent_pose=agent_pose,
            scene_token_pose=scene_token_pose,
        )

        x_0_pred = self._predict_x0_from_output(x_t, t, model_output)
        if self.config.x0_clip_bound is not None:
            bound = self.config.x0_clip_bound
            x_0_pred = jnp.clip(x_0_pred, -bound, bound)

        if guidance is not None:
            if isinstance(guidance.scale, int | float) and guidance.scale == 0.0:
                return x_0_pred
            x_0_pred = self._apply_guidance(x_0_pred, t, guidance)
        return x_0_pred

    def p_sample_step(  # noqa: PLR0913
        self,
        x_t: jax.Array,
        t: int | jax.Array,
        scene_context: jax.Array,
        *,
        key: jax.Array,
        scene_tokens: jax.Array | None = None,
        scene_token_valid: jax.Array | None = None,
        agent_valid_mask: jax.Array | None = None,
        time_valid_mask: jax.Array | None = None,
        agent_pose: jax.Array | None = None,
        scene_token_pose: jax.Array | None = None,
        guidance: GuidanceSpec | None = None,
        temperature: float = 1.0,
    ) -> jax.Array:
        """Single reverse diffusion step: denoise x_t to x_{t-1}."""
        t_batch = jnp.atleast_1d(jnp.asarray(t))
        x_0_pred = self._predict_guided_x0(
            x_t,
            t,
            scene_context,
            scene_tokens=scene_tokens,
            scene_token_valid=scene_token_valid,
            agent_valid_mask=agent_valid_mask,
            time_valid_mask=time_valid_mask,
            agent_pose=agent_pose,
            scene_token_pose=scene_token_pose,
            guidance=guidance,
        )
        mean, _, log_var = self.noise_schedule.q_posterior_mean_variance(x_0_pred, x_t, t_batch)

        noise = jax.random.normal(key, x_t.shape)
        t_val = jnp.asarray(t)
        is_not_zero = (t_val > 0).astype(jnp.float32)
        return mean + temperature * is_not_zero * jnp.exp(0.5 * log_var) * noise

    def ddim_step(  # noqa: PLR0913
        self,
        x_t: jax.Array,
        t: int | jax.Array,
        t_prev: int | jax.Array,
        scene_context: jax.Array,
        *,
        key: jax.Array,
        eta: float = 0.0,
        scene_tokens: jax.Array | None = None,
        scene_token_valid: jax.Array | None = None,
        agent_valid_mask: jax.Array | None = None,
        time_valid_mask: jax.Array | None = None,
        agent_pose: jax.Array | None = None,
        scene_token_pose: jax.Array | None = None,
        guidance: GuidanceSpec | None = None,
        temperature: float = 1.0,
    ) -> jax.Array:
        """Execute one singularity-safe DDIM reverse transition ``x_t -> x_{t_prev}``.

        Follows Song et al. (ICLR 2021, Eq. 12) and ``artifex.DDIMModel``:
        ``eta = 0.0`` yields deterministic implicit ODE steps while ``eta = 1.0``
        at ``t_prev = t - 1`` recovers the DDPM posterior distribution.
        """
        x_0_pred = self._predict_guided_x0(
            x_t,
            t,
            scene_context,
            scene_tokens=scene_tokens,
            scene_token_valid=scene_token_valid,
            agent_valid_mask=agent_valid_mask,
            time_valid_mask=time_valid_mask,
            agent_pose=agent_pose,
            scene_token_pose=scene_token_pose,
            guidance=guidance,
        )
        t_idx = jnp.asarray(t, dtype=jnp.int32)
        t_prev_idx = jnp.asarray(t_prev, dtype=jnp.int32)
        safe_prev = jnp.maximum(t_prev_idx, 0)
        is_non_terminal_bool = t_prev_idx >= 0
        eps_pred = self.noise_schedule.predict_noise_from_start(
            x_t, jnp.atleast_1d(t_idx), x_0_pred
        )
        sqrt_alphas = self.noise_schedule.sqrt_alphas_cumprod
        sqrt_alpha_prev = jnp.where(
            is_non_terminal_bool,
            sqrt_alphas[safe_prev].astype(x_t.dtype),
            jnp.ones((), dtype=x_t.dtype),
        )
        if eta == 0.0:
            sqrt_one_minus_alphas = self.noise_schedule.sqrt_one_minus_alphas_cumprod
            sqrt_one_minus_prev = jnp.where(
                is_non_terminal_bool,
                sqrt_one_minus_alphas[safe_prev].astype(x_t.dtype),
                jnp.zeros((), dtype=x_t.dtype),
            )
            return sqrt_alpha_prev * x_0_pred + sqrt_one_minus_prev * eps_pred

        alphas = self.noise_schedule.alphas_cumprod
        one_minus_alphas = self.noise_schedule.one_minus_alphas_cumprod

        alpha_t = alphas[t_idx].astype(x_t.dtype)
        one_minus_alpha_t = one_minus_alphas[t_idx].astype(x_t.dtype)
        alpha_prev = jnp.where(
            is_non_terminal_bool,
            alphas[safe_prev].astype(x_t.dtype),
            jnp.ones((), dtype=x_t.dtype),
        )
        one_minus_alpha_prev = jnp.where(
            is_non_terminal_bool,
            one_minus_alphas[safe_prev].astype(x_t.dtype),
            jnp.zeros((), dtype=x_t.dtype),
        )
        ratio_prev = jnp.maximum(safe_divide(one_minus_alpha_prev, one_minus_alpha_t), 0.0)
        # Complementary-representation switching avoids catastrophic cancellation at both
        # ends of the schedule (alpha_prev near 1 vs near 0) in pure float32.
        alpha_delta = jnp.where(
            alpha_prev > 0.5,
            one_minus_alpha_t - one_minus_alpha_prev,
            alpha_prev - alpha_t,
        )
        ratio_step = jnp.maximum(safe_divide(alpha_delta, alpha_prev, fill_value=0.0), 0.0)
        sigma_t = eta * safe_sqrt(ratio_prev * ratio_step)
        # Exact algebraic factorization of (1 - alpha_prev) - sigma_t^2 eliminates
        # catastrophic cancellation near t = T - 1 when eta = 1 in pure float32.
        dir_factor = (1.0 - eta) * (1.0 + eta) + (eta * eta) * safe_divide(
            alpha_t, alpha_prev
        ) * ratio_prev
        dir_coeff = safe_sqrt(jnp.maximum(one_minus_alpha_prev * dir_factor, 0.0))

        mean = sqrt_alpha_prev * x_0_pred + dir_coeff * eps_pred
        if eta > 0.0 and temperature > 0.0:
            noise = jax.random.normal(key, x_t.shape, dtype=x_t.dtype)
            is_non_terminal = is_non_terminal_bool.astype(x_t.dtype)
            return mean + temperature * is_non_terminal * sigma_t * noise
        return mean

    def sample(  # noqa: PLR0913
        self,
        scene_context: jax.Array,
        *,
        key: jax.Array,
        scene_tokens: jax.Array | None = None,
        scene_token_valid: jax.Array | None = None,
        agent_valid_mask: jax.Array | None = None,
        time_valid_mask: jax.Array | None = None,
        agent_pose: jax.Array | None = None,
        scene_token_pose: jax.Array | None = None,
        guidance: GuidanceSpec | None = None,
        temperature: float = 1.0,
        num_sampling_steps: int | None = None,
        ddim_eta: float = 0.0,
        ddim_skip_type: Literal["uniform", "quadratic"] = "uniform",
    ) -> TrajectoryPrediction:
        """Generate trajectories via full DDPM reverse diffusion or strided DDIM."""
        _validate_sample_args(
            temperature=temperature,
            ddim_eta=ddim_eta,
            num_sampling_steps=num_sampling_steps,
            total_steps=self.config.schedule.num_timesteps,
        )

        num_agents = scene_context.shape[0]
        shape = (num_agents, self.config.future_steps, self.config.state_dim)
        key, init_key = jax.random.split(key)
        x_init = jax.random.normal(init_key, shape)

        guidance_reward_fn, guidance_scale, guidance_grad_clip, can_compile = _unpack_guidance(
            guidance, x_init.dtype
        )
        loop_args = (
            x_init,
            key,
            scene_context,
            scene_tokens,
            scene_token_valid,
            agent_valid_mask,
            time_valid_mask,
            agent_pose,
            scene_token_pose,
            guidance_reward_fn,
            guidance_scale,
        )
        if num_sampling_steps is None:
            loop_fn: Callable[..., jax.Array] = _ddpm_sample_loop
            loop_options: dict[str, Any] = {
                "temperature": float(temperature),
                "guidance_grad_clip": guidance_grad_clip,
            }
        else:
            loop_fn = _ddim_sample_loop
            loop_options = {
                "temperature": float(temperature),
                "num_sampling_steps": int(num_sampling_steps),
                "ddim_eta": float(ddim_eta),
                "ddim_skip_type": ddim_skip_type,
                "guidance_grad_clip": guidance_grad_clip,
            }

        if can_compile:
            x_final = run_in_inference_mode(loop_fn, self, *loop_args, **loop_options)
        else:
            x_final = loop_fn(inference_view(self), *loop_args, **loop_options)

        x_final = self._denormalize_states(x_final)
        agent_ids = tuple(f"agent_{i}" for i in range(num_agents))
        return TrajectoryPrediction(trajectories=x_final, agent_ids=agent_ids)

    def compute_loss_outputs(  # noqa: PLR0913
        self,
        trajectories: jax.Array,
        scene_context: jax.Array,
        *,
        key: jax.Array,
        scene_tokens: jax.Array | None = None,
        scene_token_valid: jax.Array | None = None,
        valid_mask: jax.Array | None = None,
        agent_valid_mask: jax.Array | None = None,
        time_valid_mask: jax.Array | None = None,
        agent_pose: jax.Array | None = None,
        scene_token_pose: jax.Array | None = None,
        timestep_stratum: tuple[jax.Array | int, int] | None = None,
    ) -> DiffusionLossOutputs:
        """Compute the diffusion loss, clean prediction, and cumulative alpha."""
        key_t, key_noise, key_dropout = jax.random.split(key, 3)
        schedule = self.config.schedule

        resolved_time_valid = (
            to_bool_mask(valid_mask)
            if (time_valid_mask is None and valid_mask is not None)
            else time_valid_mask
        )
        resolved_agent_valid = (
            jnp.any(resolved_time_valid, axis=-1)
            if (agent_valid_mask is None and resolved_time_valid is not None)
            else agent_valid_mask
        )
        if resolved_time_valid is not None:
            trajectories = jnp.where(resolved_time_valid[..., None], trajectories, 0.0)
        trajectories = self._normalize_states(trajectories)

        if timestep_stratum is None:
            t = jax.random.randint(key_t, (), 0, schedule.num_timesteps, dtype=jnp.int32)
        else:
            stratum_index, stratum_count = timestep_stratum
            t = stratified_timestep(key_t, stratum_index, stratum_count, schedule.num_timesteps)

        noise = jax.random.normal(key_noise, trajectories.shape)
        noisy = self.q_sample(trajectories, t, noise)

        if resolved_time_valid is not None:
            noisy = jnp.where(resolved_time_valid[..., None], noisy, 0.0)

        model_output = self.predict_noise(
            noisy,
            t,
            scene_context,
            scene_tokens=scene_tokens,
            scene_token_valid=scene_token_valid,
            agent_valid_mask=resolved_agent_valid,
            time_valid_mask=resolved_time_valid,
            agent_pose=agent_pose,
            scene_token_pose=scene_token_pose,
            rngs=nnx.Rngs(dropout=key_dropout),
        )

        x_0_pred = self._predict_x0_from_output(noisy, t, model_output)
        if self.config.x0_clip_bound is not None:
            bound = self.config.x0_clip_bound
            x_0_pred = jnp.clip(x_0_pred, -bound, bound)
        predicted = self._denormalize_states(x_0_pred)

        target = self._prediction_target(trajectories, noise, t)
        elementwise = (
            (model_output - target) ** 2
            if schedule.loss_type == LossType.MSE
            else jnp.abs(model_output - target)
        )
        loss = _masked_elementwise_loss(elementwise, valid_mask, state_dim=self.config.state_dim)

        alpha_bar_t = self.noise_schedule.alphas_cumprod[t]
        loss = self._apply_snr_weighting(loss, t)

        return DiffusionLossOutputs(loss=loss, prediction=predicted, alpha_bar_t=alpha_bar_t)

    def _apply_snr_weighting(self, loss: jax.Array, t: int | jax.Array) -> jax.Array:
        """Apply Min-SNR-gamma timestep weighting using float64-derived schedule SNR."""
        schedule = self.config.schedule
        if schedule.snr_gamma is None:
            return loss
        snr = self.noise_schedule.snr(jnp.asarray(t, dtype=jnp.int32))
        capped = jnp.minimum(snr, schedule.snr_gamma)
        pred_type: DiffusionPredictionType = (
            "epsilon"
            if schedule.prediction_type == PredictionType.EPSILON
            else ("v" if schedule.prediction_type == PredictionType.V else "x0")
        )
        weight = weight_for_prediction_type(capped, snr, pred_type)
        return loss * weight

    def compute_loss_and_prediction(
        self,
        trajectories: jax.Array,
        scene_context: jax.Array,
        *,
        key: jax.Array,
        scene_tokens: jax.Array | None = None,
        scene_token_valid: jax.Array | None = None,
        valid_mask: jax.Array | None = None,
        agent_valid_mask: jax.Array | None = None,
        time_valid_mask: jax.Array | None = None,
        timestep_stratum: tuple[jax.Array | int, int] | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        """Compute the diffusion loss and the predicted clean trajectories."""
        outputs = self.compute_loss_outputs(
            trajectories,
            scene_context,
            key=key,
            scene_tokens=scene_tokens,
            scene_token_valid=scene_token_valid,
            valid_mask=valid_mask,
            agent_valid_mask=agent_valid_mask,
            time_valid_mask=time_valid_mask,
            timestep_stratum=timestep_stratum,
        )
        return outputs.loss, outputs.prediction

    def compute_loss(
        self,
        trajectories: jax.Array,
        scene_context: jax.Array,
        *,
        key: jax.Array,
        scene_tokens: jax.Array | None = None,
        scene_token_valid: jax.Array | None = None,
        valid_mask: jax.Array | None = None,
        agent_valid_mask: jax.Array | None = None,
        time_valid_mask: jax.Array | None = None,
        timestep_stratum: tuple[jax.Array | int, int] | None = None,
    ) -> jax.Array:
        """Compute diffusion training loss."""
        loss, _ = self.compute_loss_and_prediction(
            trajectories,
            scene_context,
            key=key,
            scene_tokens=scene_tokens,
            scene_token_valid=scene_token_valid,
            valid_mask=valid_mask,
            agent_valid_mask=agent_valid_mask,
            time_valid_mask=time_valid_mask,
            timestep_stratum=timestep_stratum,
        )
        return loss


def _validate_sample_args(
    *,
    temperature: float,
    ddim_eta: float,
    num_sampling_steps: int | None,
    total_steps: int,
) -> None:
    """Validate runtime arguments for ``TrajectoryDiffusionModel.sample``."""
    if temperature < 0.0:
        msg = f"temperature must be non-negative, got {temperature}"
        raise ValueError(msg)
    if not (math.isfinite(ddim_eta) and 0.0 <= ddim_eta <= 1.0):
        msg = f"ddim_eta must be in [0, 1], got {ddim_eta}"
        raise ValueError(msg)
    if num_sampling_steps is not None and not (1 <= num_sampling_steps <= total_steps):
        msg = f"num_sampling_steps must be in [1, {total_steps}], got {num_sampling_steps}"
        raise ValueError(msg)


def _unpack_guidance(
    guidance: GuidanceSpec | None,
    dtype: jnp.dtype,
) -> tuple[Callable[[jax.Array], jax.Array] | None, jax.Array | None, float | None, bool]:
    """Normalize zero-scale guidance and report whether it can enter ``run_in_inference_mode``."""
    if guidance is None:
        return None, None, None, True
    if isinstance(guidance.scale, int | float) and guidance.scale == 0.0:
        return None, None, None, True
    can_compile = not jax.tree_util.treedef_is_leaf(
        jax.tree_util.tree_structure(guidance.reward_fn)
    )
    return (
        guidance.reward_fn,
        jnp.asarray(guidance.scale, dtype=dtype),
        guidance.grad_clip,
        can_compile,
    )


def _build_ddim_timesteps(
    total_steps: int,
    num_sampling_steps: int,
    skip_type: Literal["uniform", "quadratic"],
) -> tuple[jax.Array, jax.Array]:
    """Build descending DDIM ``(t, t_prev)`` schedule matching ``artifex`` ``DDIMModel``."""
    if skip_type == "uniform":
        ascending = jnp.linspace(0, total_steps - 1, num_sampling_steps, dtype=jnp.int32)
    elif skip_type == "quadratic":
        seq = jnp.linspace(0.0, jnp.sqrt(total_steps * 0.8), num_sampling_steps) ** 2
        ascending = jnp.asarray(seq, dtype=jnp.int32)
    else:
        msg = f"ddim_skip_type must be 'uniform' or 'quadratic', got {skip_type!r}"
        raise ValueError(msg)
    timesteps = jnp.flip(ascending)
    t_prevs = jnp.concatenate([timesteps[1:], jnp.full((1,), -1, dtype=jnp.int32)], axis=0)
    return timesteps, t_prevs


def _build_guidance_spec(
    reward_fn: Callable[[jax.Array], jax.Array] | None,
    scale: jax.Array | None,
    grad_clip: float | None,
) -> GuidanceSpec | None:
    """Reconstruct ``GuidanceSpec`` inside a compiled sampling loop."""
    if reward_fn is None or scale is None:
        return None
    return GuidanceSpec(reward_fn=reward_fn, scale=scale, grad_clip=grad_clip)


def _ddpm_sample_loop(  # noqa: PLR0913
    model: TrajectoryDiffusionModel,
    x_init: jax.Array,
    key: jax.Array,
    scene_context: jax.Array,
    scene_tokens: jax.Array | None,
    scene_token_valid: jax.Array | None,
    agent_valid_mask: jax.Array | None,
    time_valid_mask: jax.Array | None,
    agent_pose: jax.Array | None,
    scene_token_pose: jax.Array | None,
    guidance_reward_fn: Callable[[jax.Array], jax.Array] | None,
    guidance_scale: jax.Array | None,
    *,
    temperature: float,
    guidance_grad_clip: float | None,
) -> jax.Array:
    """Module-level compiled DDPM reverse scan loop for ``run_in_inference_mode``."""
    guidance = _build_guidance_spec(guidance_reward_fn, guidance_scale, guidance_grad_clip)
    timesteps = jnp.arange(model.config.schedule.num_timesteps - 1, -1, -1)

    def denoise_step(x_t: jax.Array, t_val: jax.Array) -> tuple[jax.Array, None]:
        """Advance one DDPM reverse diffusion step."""
        step_key = jax.random.fold_in(key, t_val)
        next_x = model.p_sample_step(
            x_t,
            t_val,
            scene_context,
            key=step_key,
            scene_tokens=scene_tokens,
            scene_token_valid=scene_token_valid,
            agent_valid_mask=agent_valid_mask,
            time_valid_mask=time_valid_mask,
            agent_pose=agent_pose,
            scene_token_pose=scene_token_pose,
            guidance=guidance,
            temperature=temperature,
        )
        return next_x, None

    x_final, _ = remat_scan(
        denoise_step,
        x_init,
        timesteps,
        kind="lax",
        remat=RematConfig(prevent_cse=False),
    )
    return x_final


def _ddim_sample_loop(  # noqa: PLR0913
    model: TrajectoryDiffusionModel,
    x_init: jax.Array,
    key: jax.Array,
    scene_context: jax.Array,
    scene_tokens: jax.Array | None,
    scene_token_valid: jax.Array | None,
    agent_valid_mask: jax.Array | None,
    time_valid_mask: jax.Array | None,
    agent_pose: jax.Array | None,
    scene_token_pose: jax.Array | None,
    guidance_reward_fn: Callable[[jax.Array], jax.Array] | None,
    guidance_scale: jax.Array | None,
    *,
    temperature: float,
    num_sampling_steps: int,
    ddim_eta: float,
    ddim_skip_type: Literal["uniform", "quadratic"],
    guidance_grad_clip: float | None,
) -> jax.Array:
    """Module-level compiled strided DDIM reverse scan loop for ``run_in_inference_mode``."""
    guidance = _build_guidance_spec(guidance_reward_fn, guidance_scale, guidance_grad_clip)
    timesteps, t_prevs = _build_ddim_timesteps(
        model.config.schedule.num_timesteps, num_sampling_steps, ddim_skip_type
    )

    def ddim_scan_step(
        x_t: jax.Array,
        step_pair: tuple[jax.Array, jax.Array],
    ) -> tuple[jax.Array, None]:
        """Advance one strided DDIM reverse transition."""
        t_val, t_prev = step_pair
        step_key = jax.random.fold_in(key, t_val)
        next_x = model.ddim_step(
            x_t,
            t_val,
            t_prev,
            scene_context,
            key=step_key,
            eta=ddim_eta,
            scene_tokens=scene_tokens,
            scene_token_valid=scene_token_valid,
            agent_valid_mask=agent_valid_mask,
            time_valid_mask=time_valid_mask,
            agent_pose=agent_pose,
            scene_token_pose=scene_token_pose,
            guidance=guidance,
            temperature=temperature,
        )
        return next_x, None

    x_final, _ = remat_scan(
        ddim_scan_step,
        x_init,
        (timesteps, t_prevs),
        kind="lax",
        remat=RematConfig(prevent_cse=False),
    )
    return x_final


def create_trajectory_model(
    config: TrajectoryDiffusionConfig,
    *,
    rngs: nnx.Rngs,
) -> TrajectoryDiffusionModel:
    """Factory function to create a trajectory diffusion model."""
    return TrajectoryDiffusionModel(config, rngs=rngs)
