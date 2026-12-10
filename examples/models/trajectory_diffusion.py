# %% [markdown]
"""
# Trajectory Diffusion

| Metadata | Value |
| --- | --- |
| **Tier** | Quick Reference |
| **Devices** | CPU-compatible |
| **Prerequisites** | WOD Data Loading example and JAX/Flax NNX basics |

## Overview

`TrajectoryDiffusionModel` combines a factorized temporal-and-social
transformer backbone (`FactorizedSceneBackbone`) with a cosine DDPM noise
schedule and physical-to-normalized state scaling. This example constructs the
model using nested `DiffusionScheduleConfig` and `StateNormalizationConfig`,
visualizes forward diffusion on a real WOD scenario, verifies gradients of
`compute_loss()`, and runs full reverse diffusion sampling.

## Learning Goals

1. Configure `TrajectoryDiffusionConfig` with nested schedule and normalizer sub-configs
2. Prepare SDC-recentered, full-horizon-valid WOD trajectories
3. Inspect forward diffusion `q_sample()` across the cosine schedule
4. Compute training loss gradients and sample trajectories with `sample()`
"""

# %% [markdown]
"""
## Setup

Set `WOD_MOTION_TFRECORD_PATH` in your environment to a directory holding WOD
Motion validation TFRecords.
"""

# %%
from pathlib import Path

import jax
import jax.numpy as jnp
from datarax.core.element_batch import Element
from flax import nnx

from diffav.api import create_scenario_miner, MinerConfig
from diffav.core.constants import MINER_STATE_OFFSETS, MINER_STATE_SCALES
from diffav.core.types import DatasetMode, LossType, NoiseScheduleType, TrajectoryPrediction
from diffav.data import prepare_full_horizon_scene, resolve_wod_tfrecord_path
from diffav.data.operators import AgentNormalizationConfig, AgentNormalizationOperator
from diffav.data.wod_source import WODSource, WODSourceConfig
from diffav.models.checkpointing import CheckpointCorruptError
from diffav.models.trajectory_diffusion import (
    create_trajectory_model,
    DiffusionScheduleConfig,
    StateNormalizationConfig,
    TrajectoryDiffusionConfig,
    TrajectoryDiffusionModel,
)


HIST_STEPS = 11
FUTURE_STEPS = 80
NUM_AGENTS = 8
CHECKPOINT_DIR = Path("checkpoints/wod-mini")


# %% [markdown]
"""
## Implementation

### Step 1: Configure and build TrajectoryDiffusionModel

All diffusion-schedule parameters live in `DiffusionScheduleConfig` and
coordinate normalization lives in `StateNormalizationConfig`.
"""


# %%
def build_demo_model() -> tuple[TrajectoryDiffusionModel, TrajectoryDiffusionConfig]:
    """Build a compact cosine-schedule TrajectoryDiffusionModel."""
    config = TrajectoryDiffusionConfig(
        hidden_dim=64,
        num_blocks=2,
        num_heads=4,
        mlp_ratio=4.0,
        future_steps=FUTURE_STEPS,
        num_agents_max=32,
        state_dim=4,
        context_dim=64,
        schedule=DiffusionScheduleConfig(
            noise_schedule_type=NoiseScheduleType.COSINE,
            num_timesteps=20,
            beta_start=1e-4,
            beta_end=2e-2,
            loss_type=LossType.MSE,
        ),
        dropout_rate=0.0,
        state_normalizer=StateNormalizationConfig(
            offsets=MINER_STATE_OFFSETS,
            scales=MINER_STATE_SCALES,
        ),
        x0_clip_bound=1.0,
    )
    model = create_trajectory_model(config, rngs=nnx.Rngs(params=jax.random.key(42)))
    return model, config


# %% [markdown]
"""
### Step 2: Load and prepare real WOD trajectories

Re-center scenario 0 on the SDC via `AgentNormalizationOperator` and extract
`NUM_AGENTS` full-horizon-valid trajectories with `prepare_full_horizon_scene`.
"""


# %%
def load_prepared_scene(context_dim: int) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Load real WOD trajectories and zero-padded current-state conditioning."""
    source = WODSource(
        WODSourceConfig(
            wod_path=resolve_wod_tfrecord_path(),
            split="val",
            mode=DatasetMode.STREAMING,
            max_agents=32,
            history_steps=HIST_STEPS,
            future_steps=FUTURE_STEPS,
        )
    )
    norm_op = AgentNormalizationOperator(
        AgentNormalizationConfig(current_step_idx=HIST_STEPS - 1), rngs=nnx.Rngs(0)
    )
    for elem in source:
        recentred = norm_op.apply(Element(data=dict(elem.data))).data
        prepared = prepare_full_horizon_scene(
            recentred,
            num_agents=NUM_AGENTS,
            history_steps=HIST_STEPS,
            future_steps=FUTURE_STEPS,
        )
        if prepared is not None:
            trajectories, current_states = prepared
            scene_context = jnp.pad(
                current_states,
                ((0, 0), (0, context_dim - current_states.shape[1])),
            )
            return trajectories, current_states, scene_context
    raise RuntimeError("No WOD scenario had enough full-horizon-valid agents")


# %% [markdown]
"""
### Step 3: Forward noising, loss gradients, and reverse sampling

Restore a format-3 checkpoint from `checkpoints/wod-mini` when available and
compatible; otherwise sample directly from the freshly initialized model.
"""


# %%
def select_sampling_model(
    model: TrajectoryDiffusionModel,
    scene_context: jax.Array,
    current_states: jax.Array,
) -> tuple[TrajectoryDiffusionModel, jax.Array, str]:
    """Return a restored format-3 checkpoint model or the untrained demo model."""
    if CHECKPOINT_DIR.exists():
        try:
            miner = create_scenario_miner(
                MinerConfig(
                    model_path=str(CHECKPOINT_DIR),
                    max_agents=NUM_AGENTS,
                    num_diffusion_steps=100,
                    hidden_dim=256,
                    num_blocks=6,
                    num_heads=8,
                ),
                rngs=nnx.Rngs(0),
            )
            ckpt_ctx = jnp.pad(
                current_states,
                ((0, 0), (0, miner.config.context_dim - current_states.shape[1])),
            )
            return miner.model, ckpt_ctx, "trained checkpoint"
        except (FileNotFoundError, CheckpointCorruptError) as exc:
            print(f"Skipping incompatible checkpoint at {CHECKPOINT_DIR}: {exc}")
    return model, scene_context, "untrained model"


# %% [markdown]
"""
## Results

### Forward schedule diagnostics, gradient flow, and sampled trajectories

Running `main()` reports parameter counts, forward noising across schedule
timesteps, non-zero gradient coverage, and per-dimension statistics of sampled
trajectories.
"""


# %%
def main() -> dict[str, float]:
    """Execute forward diffusion, loss gradient check, and reverse sampling."""
    model, config = build_demo_model()
    param_count = sum(p.size for p in jax.tree_util.tree_leaves(nnx.state(model, nnx.Param)))
    print(f"Architecture: {config.num_blocks}B / {config.num_heads}H / {config.hidden_dim}D")
    sched = config.schedule
    print(f"Schedule:     {sched.num_timesteps} steps ({sched.noise_schedule_type})")
    print(f"Parameters:   {param_count:,}")

    trajectories, current_states, scene_context = load_prepared_scene(config.context_dim)
    print(f"Trajectories: {trajectories.shape}, scene_context: {scene_context.shape}")

    normalized_clean = (trajectories + jnp.asarray(MINER_STATE_OFFSETS)) / jnp.asarray(
        MINER_STATE_SCALES
    )
    noise = jax.random.normal(jax.random.key(2), trajectories.shape)
    print(f"{'Timestep':>10} {'Mean |x_t - x_0|':>20}")
    for t in (0, 5, 10, config.schedule.num_timesteps - 1):
        noisy = model.q_sample(normalized_clean, t, noise)
        print(f"{t:>10d} {float(jnp.mean(jnp.abs(noisy - normalized_clean))):>20.4f}")

    key = jax.random.key(100)

    def loss_fn(m: TrajectoryDiffusionModel) -> jax.Array:
        return m.compute_loss(trajectories, scene_context, key=key)

    loss_val, grads = nnx.value_and_grad(loss_fn)(model)
    grad_norms = [
        float(jnp.linalg.norm(g)) for g in jax.tree_util.tree_leaves(grads) if hasattr(g, "shape")
    ]
    nonzero = sum(1 for n in grad_norms if n > 0.0)
    print(f"Training loss: {float(loss_val):.6f}, nonzero grad groups: {nonzero}/{len(grad_norms)}")

    sample_model, sample_context, label = select_sampling_model(
        model, scene_context, current_states
    )
    prediction = sample_model.sample(sample_context, key=jax.random.key(99))
    assert isinstance(prediction, TrajectoryPrediction)
    print(f"Sampled trajectories ({label}): {prediction.trajectories.shape}")
    for d, name in enumerate(("x", "y", "heading", "velocity")):
        vals = prediction.trajectories[:, :, d]
        print(f"  {name:>8}: mean={float(jnp.mean(vals)):+.3f}, std={float(jnp.std(vals)):.3f}")

    return {"loss": float(loss_val), "param_count": float(param_count)}


if __name__ == "__main__":
    main()

# %% [markdown]
"""
## Next Steps

- [Physics-Informed Training](physics_informed_training.md): bicycle kinematics and collision loss
- [DPO Fine-Tuning](../alignment/dpo_finetuning.md): align diffusion with preference pairs
- [Models User Guide](../../user-guide/models.md): backbone and schedule architecture details
"""
