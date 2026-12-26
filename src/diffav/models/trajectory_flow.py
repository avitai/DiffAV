"""Continuous-time Flow Matching model for multi-agent trajectory generation.

Composes :class:`~diffav.models.factorized_backbone.FactorizedSceneBackbone`
with :class:`artifex.generative_models.models.flow.FlowMatchingModel` and
:class:`artifex.generative_models.training.trainers.flow_trainer.FlowTrainer`
for Rectified Flow / Conditional Flow Matching (Lipman et al., ICLR 2023;
Liu et al., ICLR 2023) with optional entropic Sinkhorn minibatch optimal
transport coupling (Tong et al., TMLR 2024; Pooladian et al., ICML 2023).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import jax
import jax.numpy as jnp
from artifex.generative_models.core.configuration.flow_config import (
    FlowMatchingConfig,
    VALID_FLOW_MATCHING_SOLVERS,
    VALID_FLOW_PREDICTION_TYPES,
)
from artifex.generative_models.core.configuration.projection_config import CleanEstimateProjection
from artifex.generative_models.core.sampling.inference import inference_view
from artifex.generative_models.core.sampling.projection import CleanEstimateProjector
from artifex.generative_models.models.flow.flow_matching import (
    FlowMatchingModel,
    prediction_to_velocity,
)
from artifex.generative_models.training.trainers.flow_trainer import (
    FlowTrainer,
    FlowTrainingConfig,
)
from flax import nnx

from diffav.core.config import (
    FactorizedBackboneHyperparams,
    validate_factorized_backbone_config,
    validate_positive,
)
from diffav.core.constants import WOD_FUTURE_STEPS
from diffav.core.masks import to_bool_mask
from diffav.core.types import TrajectoryPrediction
from diffav.models.factorized_backbone import (
    FactorizedSceneBackbone,
    FactorizedSceneBackboneConfig,
)
from diffav.models.trajectory_diffusion import (
    denormalize_trajectory_states,
    normalize_trajectory_states,
    StateNormalizationConfig,
)


_VALID_TIME_SAMPLINGS: tuple[str, ...] = ("uniform", "logit_normal", "u_shaped")
_VALID_COUPLINGS: tuple[str, ...] = ("independent", "sinkhorn")
_TIME_EMBED_SCALE: float = 1000.0


@dataclass(frozen=True, slots=True, kw_only=True)
class FlowScheduleConfig:
    """ODE integration and Conditional Flow Matching training schedule settings.

    Attributes:
        solver: Fixed-step ODE solver (``'euler'``, ``'midpoint'``, or ``'rk4'``).
        num_steps: Default ODE integration steps over ``[0, 1]``.
        prediction_type: Model target (``'velocity'``, ``'x_start'``, or ``'noise'``).
        time_sampling: Training time sampler (``'uniform'``, ``'logit_normal'``, ``'u_shaped'``).
        coupling: Minibatch pairing (``'independent'`` or ``'sinkhorn'``).
        sinkhorn_epsilon: Relative entropic optimal transport regularization scale.
        sinkhorn_iters: Maximum Sinkhorn dual iterations.
    """

    solver: Literal["euler", "midpoint", "rk4"] = "midpoint"
    num_steps: int = 16
    prediction_type: Literal["velocity", "x_start", "noise"] = "velocity"
    time_sampling: Literal["uniform", "logit_normal", "u_shaped"] = "logit_normal"
    coupling: Literal["independent", "sinkhorn"] = "independent"
    sinkhorn_epsilon: float = 0.05
    sinkhorn_iters: int = 200

    def __post_init__(self) -> None:
        """Validate ODE solver, prediction target, and coupling hyperparameters."""
        validate_positive("num_steps", self.num_steps)
        if self.solver not in VALID_FLOW_MATCHING_SOLVERS:
            msg = f"solver must be one of {VALID_FLOW_MATCHING_SOLVERS}, got {self.solver!r}"
            raise ValueError(msg)
        if self.prediction_type not in VALID_FLOW_PREDICTION_TYPES:
            msg = (
                f"prediction_type must be one of {VALID_FLOW_PREDICTION_TYPES}, "
                f"got {self.prediction_type!r}"
            )
            raise ValueError(msg)
        if self.time_sampling not in _VALID_TIME_SAMPLINGS:
            msg = (
                f"time_sampling must be one of {_VALID_TIME_SAMPLINGS}, got {self.time_sampling!r}"
            )
            raise ValueError(msg)
        if self.coupling not in _VALID_COUPLINGS:
            msg = f"coupling must be one of {_VALID_COUPLINGS}, got {self.coupling!r}"
            raise ValueError(msg)
        validate_positive("sinkhorn_epsilon", self.sinkhorn_epsilon)
        validate_positive("sinkhorn_iters", self.sinkhorn_iters)


@dataclass(frozen=True, slots=True, kw_only=True)
class TrajectoryFlowConfig(FactorizedBackboneHyperparams):
    """Configuration for :class:`TrajectoryFlowModel`.

    Attributes:
        state_dim: Per-timestep trajectory state dimension.
        num_agents_max: Maximum number of agents per scene.
        future_steps: Prediction horizon in timesteps.
        context_dim: Per-agent scene-context embedding width.
        mlp_ratio: Feed-forward hidden-dimension multiplier.
        dropout_rate: Attention/FFN dropout probability in ``[0, 1)``.
        schedule: ODE solver and flow-matching training schedule configuration.
        state_normalizer: Optional reversible per-channel state normalization.
    """

    state_dim: int = 4
    num_agents_max: int = 32
    future_steps: int = WOD_FUTURE_STEPS
    context_dim: int = 64
    mlp_ratio: float = 4.0
    dropout_rate: float = 0.0
    schedule: FlowScheduleConfig = field(default_factory=FlowScheduleConfig)
    state_normalizer: StateNormalizationConfig | None = None

    def __post_init__(self) -> None:
        """Validate backbone dimensions and dropout rate."""
        validate_factorized_backbone_config(self)
        for name in ("state_dim", "num_agents_max", "future_steps", "context_dim"):
            validate_positive(name, getattr(self, name))
        if self.dropout_rate < 0.0 or self.dropout_rate >= 1.0:
            msg = f"dropout_rate must be in [0, 1), got {self.dropout_rate}"
            raise ValueError(msg)


def _maybe_add_batch(arr: jax.Array | None, add_batch: bool) -> jax.Array | None:
    """Prepend a singleton batch axis when ``add_batch`` is True and ``arr`` is present."""
    if arr is None or not add_batch:
        return arr
    return arr[None]


def _pack_conditioning(
    scene_context: jax.Array,
    *,
    scene_tokens: jax.Array | None = None,
    scene_token_valid: jax.Array | None = None,
    agent_valid_mask: jax.Array | None = None,
    time_valid_mask: jax.Array | None = None,
    dropout_keys: jax.Array | None = None,
) -> jax.Array | dict[str, jax.Array | None]:
    """Pack scene conditioning into a bare array or PyTree mapping for ``FlowMatchingModel``."""
    extras = (scene_tokens, scene_token_valid, agent_valid_mask, time_valid_mask, dropout_keys)
    if all(item is None for item in extras):
        return scene_context
    return {
        "scene_context": scene_context,
        "scene_tokens": scene_tokens,
        "scene_token_valid": scene_token_valid,
        "agent_valid_mask": agent_valid_mask,
        "time_valid_mask": time_valid_mask,
        "dropout_keys": dropout_keys,
    }


def _unpack_conditioning(
    conditioning: jax.Array | Mapping[str, jax.Array | None] | None,
) -> tuple[
    jax.Array,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
]:
    """Unpack scene context and optional map/validity/dropout tensors from ``conditioning``."""
    if conditioning is None:
        msg = "TrajectoryFlowModel requires scene_context conditioning"
        raise ValueError(msg)
    if not isinstance(conditioning, Mapping):
        return conditioning, None, None, None, None, None
    scene_context = conditioning["scene_context"]
    if scene_context is None:
        msg = "conditioning['scene_context'] cannot be None"
        raise ValueError(msg)
    return (
        scene_context,
        conditioning.get("scene_tokens"),
        conditioning.get("scene_token_valid"),
        conditioning.get("agent_valid_mask"),
        conditioning.get("time_valid_mask"),
        conditioning.get("dropout_keys"),
    )


def _resolve_batch_dropout_keys(
    rngs: nnx.Rngs | None,
    cond_dropout_keys: jax.Array | None,
    batch_size: int,
) -> jax.Array | None:
    """Resolve per-batch dropout keys outside ``jax.vmap`` to avoid cross-trace RNG mutation."""
    if rngs is not None:
        return jax.random.split(rngs.dropout(), batch_size)
    return cond_dropout_keys


class _BatchedSceneVelocityAdapter(nnx.Module):
    """Adapt unbatched :class:`FactorizedSceneBackbone` to ``artifex`` ``FlowMatchingModel``."""

    def __init__(
        self,
        backbone: FactorizedSceneBackbone,
        *,
        time_scale: float = _TIME_EMBED_SCALE,
    ) -> None:
        """Wrap ``backbone`` for batched ``(x, t, conditioning=...)`` calls."""
        self.backbone = backbone
        self.time_scale = float(time_scale)

    def __call__(
        self,
        x: jax.Array,
        t: jax.Array,
        *,
        conditioning: jax.Array | Mapping[str, jax.Array | None] | None = None,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Evaluate ``FactorizedSceneBackbone`` across a leading batch dimension."""
        (
            scene_context,
            scene_tokens,
            scene_token_valid,
            agent_valid_mask,
            time_valid_mask,
            cond_dropout_keys,
        ) = _unpack_conditioning(conditioning)
        dropout_keys = _resolve_batch_dropout_keys(rngs, cond_dropout_keys, x.shape[0])
        t_scaled = jnp.asarray(t, dtype=x.dtype) * self.time_scale
        if time_valid_mask is not None:
            x = jnp.where(time_valid_mask[..., None], x, jnp.zeros_like(x))

        def _eval_one(
            x_i: jax.Array,
            t_i: jax.Array,
            ctx_i: jax.Array,
            tok_i: jax.Array | None,
            tok_v_i: jax.Array | None,
            ag_v_i: jax.Array | None,
            tm_v_i: jax.Array | None,
            dkey_i: jax.Array | None,
        ) -> jax.Array:
            """Run factorized backbone on one scene element."""
            elem_rngs = nnx.Rngs(dropout=dkey_i) if dkey_i is not None else None
            return self.backbone(
                x_i,
                t_i,
                ctx_i,
                scene_tokens=tok_i,
                scene_token_valid=tok_v_i,
                agent_valid_mask=ag_v_i,
                time_valid_mask=tm_v_i,
                rngs=elem_rngs,
            )

        optional_args = (
            scene_tokens,
            scene_token_valid,
            agent_valid_mask,
            time_valid_mask,
            dropout_keys,
        )
        in_axes = (0, 0, 0, *(0 if arg is not None else None for arg in optional_args))
        return jax.vmap(_eval_one, in_axes=in_axes)(x, t_scaled, scene_context, *optional_args)


class TrajectoryFlowModel(nnx.Module):
    """Continuous-time Flow Matching model for multi-agent trajectory generation."""

    def __init__(
        self,
        config: TrajectoryFlowConfig,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        """Initialize the trajectory flow matching model.

        Args:
            config: Flow and factorized scene backbone configuration.
            rngs: Flax NNX random number generators.
        """
        self.config = config
        sched = config.schedule
        backbone_config = FactorizedSceneBackboneConfig.from_config(
            config,
            dropout_rate=config.dropout_rate,
        )
        backbone = FactorizedSceneBackbone(backbone_config, rngs=rngs)
        adapter = _BatchedSceneVelocityAdapter(backbone)
        flow_cfg = FlowMatchingConfig(
            name="trajectory_flow",
            input_shape=(config.num_agents_max, config.future_steps, config.state_dim),
            solver=sched.solver,
            num_steps=sched.num_steps,
            prediction_type=sched.prediction_type,
        )
        self.flow_model = FlowMatchingModel(flow_cfg, adapter)
        self._flow_trainer = FlowTrainer(
            FlowTrainingConfig(
                time_sampling=sched.time_sampling,
                prediction_type=sched.prediction_type,
                coupling=sched.coupling,
                sinkhorn_epsilon=sched.sinkhorn_epsilon,
                sinkhorn_iters=sched.sinkhorn_iters,
            )
        )

    @property
    def backbone(self) -> FactorizedSceneBackbone:
        """Underlying :class:`FactorizedSceneBackbone` module."""
        adapter = self.flow_model.backbone
        if not isinstance(adapter, _BatchedSceneVelocityAdapter):
            msg = f"Unexpected flow backbone adapter type: {type(adapter).__name__}"
            raise TypeError(msg)
        return adapter.backbone

    @property
    def flow_trainer(self) -> FlowTrainer:
        """Configured ``artifex`` :class:`FlowTrainer` owning CFM training losses."""
        return self._flow_trainer

    def _normalize_states(self, states: jax.Array) -> jax.Array:
        """Map raw-unit states into normalized flow coordinates."""
        return normalize_trajectory_states(states, self.config.state_normalizer)

    def denormalize_states(self, states: jax.Array) -> jax.Array:
        """Map normalized flow coordinates back to raw physical units."""
        return denormalize_trajectory_states(states, self.config.state_normalizer)

    def velocity(
        self,
        x_t: jax.Array,
        t: float | jax.Array,
        scene_context: jax.Array,
        *,
        scene_tokens: jax.Array | None = None,
        scene_token_valid: jax.Array | None = None,
        agent_valid_mask: jax.Array | None = None,
        time_valid_mask: jax.Array | None = None,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Evaluate instantaneous velocity field ``v_theta(x_t, t | scene_context)``."""
        unbatched = x_t.ndim == 3
        x_in = x_t[None] if unbatched else x_t
        ctx_in = scene_context[None] if unbatched else scene_context
        t_in = jnp.broadcast_to(jnp.asarray(t, dtype=x_in.dtype), (x_in.shape[0],))
        cond = _pack_conditioning(
            ctx_in,
            scene_tokens=_maybe_add_batch(scene_tokens, unbatched),
            scene_token_valid=_maybe_add_batch(scene_token_valid, unbatched),
            agent_valid_mask=_maybe_add_batch(agent_valid_mask, unbatched),
            time_valid_mask=_maybe_add_batch(time_valid_mask, unbatched),
        )
        if rngs is None:
            eval_flow = inference_view(self.flow_model)
            vel = eval_flow.velocity(x_in, t_in, conditioning=cond)
        else:
            pred = self.flow_model(x_in, t_in, conditioning=cond, rngs=rngs)
            vel = prediction_to_velocity(
                pred,
                x_in,
                t_in,
                prediction_type=self.config.schedule.prediction_type,
                time_eps=self.flow_model.config.time_eps,
            )
        return vel[0] if unbatched else vel

    def sample(
        self,
        scene_context: jax.Array,
        *,
        key: jax.Array,
        num_steps: int | None = None,
        solver: Literal["euler", "midpoint", "rk4"] | None = None,
        temperature: float = 1.0,
        scene_tokens: jax.Array | None = None,
        scene_token_valid: jax.Array | None = None,
        agent_valid_mask: jax.Array | None = None,
        time_valid_mask: jax.Array | None = None,
        x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None,
    ) -> TrajectoryPrediction:
        """Generate trajectories by ODE integration from ``t = 0`` Gaussian noise to ``t = 1``."""
        if temperature < 0.0:
            msg = f"temperature must be non-negative, got {temperature}"
            raise ValueError(msg)
        num_agents = scene_context.shape[0]
        x_init = (
            jax.random.normal(
                key,
                (1, num_agents, self.config.future_steps, self.config.state_dim),
                dtype=scene_context.dtype,
            )
            * temperature
        )
        cond = _pack_conditioning(
            scene_context[None],
            scene_tokens=_maybe_add_batch(scene_tokens, True),
            scene_token_valid=_maybe_add_batch(scene_token_valid, True),
            agent_valid_mask=_maybe_add_batch(agent_valid_mask, True),
            time_valid_mask=_maybe_add_batch(time_valid_mask, True),
        )
        x_final = self.flow_model.integrate(
            x_init,
            num_steps=num_steps,
            solver=solver,
            x0_projection=x0_projection,
            conditioning=cond,
        )[0]
        x_final = self.denormalize_states(x_final)
        agent_ids = tuple(f"agent_{i}" for i in range(num_agents))
        return TrajectoryPrediction(trajectories=x_final, agent_ids=agent_ids)

    def _mask_and_normalize(
        self,
        traj_b: jax.Array,
        resolved_tm: jax.Array | None,
    ) -> jax.Array:
        """Zero invalid trajectory slots before and after state normalization."""
        if resolved_tm is None:
            return self._normalize_states(traj_b)
        mask = resolved_tm[..., None]
        safe_traj = jnp.where(mask, traj_b, jnp.zeros_like(traj_b))
        traj_norm = self._normalize_states(safe_traj)
        return jnp.where(mask, traj_norm, jnp.zeros_like(traj_norm))

    @staticmethod
    def _resolve_loss_masks(
        valid_mask: jax.Array | None,
        agent_valid_mask: jax.Array | None,
        time_valid_mask: jax.Array | None,
        *,
        unbatched: bool,
        dtype: jnp.dtype,
    ) -> tuple[jax.Array | None, jax.Array | None, jax.Array | None]:
        """Resolve batched ``(agent_mask, time_mask, loss_mask)`` for flow loss evaluation."""
        mask_b = _maybe_add_batch(valid_mask, unbatched)
        resolved_tm = (
            to_bool_mask(mask_b)
            if (time_valid_mask is None and mask_b is not None)
            else _maybe_add_batch(time_valid_mask, unbatched)
        )
        resolved_ag = (
            jnp.any(resolved_tm, axis=-1)
            if (agent_valid_mask is None and resolved_tm is not None)
            else _maybe_add_batch(agent_valid_mask, unbatched)
        )
        loss_mask = (
            jnp.where(
                to_bool_mask(mask_b),
                jnp.asarray(mask_b, dtype=dtype),
                jnp.asarray(0.0, dtype=dtype),
            )
            if mask_b is not None
            else (resolved_tm.astype(dtype) if resolved_tm is not None else None)
        )
        return resolved_ag, resolved_tm, loss_mask

    def compute_loss(
        self,
        trajectories: jax.Array,
        scene_context: jax.Array,
        *,
        key: jax.Array,
        valid_mask: jax.Array | None = None,
        scene_tokens: jax.Array | None = None,
        scene_token_valid: jax.Array | None = None,
        agent_valid_mask: jax.Array | None = None,
        time_valid_mask: jax.Array | None = None,
    ) -> tuple[jax.Array, dict[str, Any]]:
        """Compute Conditional Flow Matching loss via ``artifex`` ``FlowTrainer``."""
        unbatched = trajectories.ndim == 3
        traj_b = trajectories[None] if unbatched else trajectories
        ctx_b = scene_context[None] if unbatched else scene_context
        resolved_ag, resolved_tm, loss_mask = self._resolve_loss_masks(
            valid_mask,
            agent_valid_mask,
            time_valid_mask,
            unbatched=unbatched,
            dtype=traj_b.dtype,
        )
        traj_norm = self._mask_and_normalize(traj_b, resolved_tm)

        flow_key, dropout_key = jax.random.split(key)
        dropout_keys = (
            jax.random.split(dropout_key, traj_b.shape[0])
            if self.config.dropout_rate > 0.0
            else None
        )
        cond = _pack_conditioning(
            ctx_b,
            scene_tokens=_maybe_add_batch(scene_tokens, unbatched),
            scene_token_valid=_maybe_add_batch(scene_token_valid, unbatched),
            agent_valid_mask=resolved_ag,
            time_valid_mask=resolved_tm,
            dropout_keys=dropout_keys,
        )
        batch: dict[str, Any] = {"x": traj_norm, "conditioning": cond}
        if loss_mask is not None:
            batch["loss_mask"] = loss_mask[..., None]
        return self._flow_trainer.compute_loss(self.flow_model, batch, flow_key)


def create_trajectory_flow_model(
    config: TrajectoryFlowConfig,
    *,
    rngs: nnx.Rngs,
) -> TrajectoryFlowModel:
    """Create a :class:`TrajectoryFlowModel` from configuration."""
    return TrajectoryFlowModel(config, rngs=rngs)
