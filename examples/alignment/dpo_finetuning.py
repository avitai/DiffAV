# %% [markdown]
"""
# DPO Fine-Tuning

| Metadata | Value |
| --- | --- |
| **Tier** | Quick Reference |
| **Devices** | CPU-compatible |
| **Prerequisites** | Preference Construction and Trajectory Diffusion examples |

## Overview

`DPOAlignmentTrainer` fine-tunes a `TrajectoryDiffusionModel` using
Diffusion-DPO backed by artifex's `DPOTrainer` and `DiffusionELBOScorer`.
Because `DiffusionELBOScorer` delegates directly to
`TrajectoryDiffusionModel.compute_loss_outputs()`, preference pairs stay in
physical metre coordinates and automatically inherit the model's state
normalization, prediction parameterization, and `snr_gamma` weighting.

## Learning Goals

1. Restore a format-3 policy checkpoint (with clean fallback) and clone a frozen reference
2. Build metre-space preference pairs from a real WOD scenario via `PreferencePairBuilder`
3. Run `DPOAlignmentTrainer.train_step()` and track DPO loss, reward margin, and accuracy
4. Verify that the frozen reference model remains unchanged after fine-tuning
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
from substrax.optim import create_optimizer, OptimizerConfig

from diffav.alignment import (
    create_reference_model,
    DPOAlignmentConfig,
    DPOAlignmentTrainer,
    PreferencePairBuilder,
    PreferencePairConfig,
    SafetyReward,
)
from diffav.api import create_scenario_miner, MinerConfig
from diffav.core.types import DatasetMode
from diffav.data import prepare_full_horizon_scene, resolve_wod_tfrecord_path
from diffav.data.operators import AgentNormalizationConfig, AgentNormalizationOperator
from diffav.data.wod_source import WODSource, WODSourceConfig
from diffav.models.checkpointing import CheckpointCorruptError
from diffav.models.trajectory_diffusion import TrajectoryDiffusionModel


HIST_STEPS = 11
FUTURE_STEPS = 20
MAX_AGENTS = 8
CONTEXT_DIM = 64
NUM_CANDIDATES = 8
CHECKPOINT_DIR = Path("checkpoints/wod-mini")


# %% [markdown]
"""
## Implementation

### Step 1: Load policy model and build a real WOD preference batch

When `checkpoints/wod-mini` holds a compatible format-3 checkpoint we restore
it; otherwise we instantiate a compact fresh policy model so the workflow
executes end to end without prior training.
"""


# %%
def build_policy_model() -> tuple[TrajectoryDiffusionModel, int, int, bool]:
    """Load a compatible format-3 checkpoint or construct a compact fallback model."""
    if CHECKPOINT_DIR.exists():
        try:
            miner = create_scenario_miner(
                MinerConfig(
                    model_path=str(CHECKPOINT_DIR),
                    max_agents=MAX_AGENTS,
                    prediction_horizon=80,
                    context_dim=128,
                    num_diffusion_steps=100,
                    hidden_dim=256,
                    num_blocks=6,
                    num_heads=8,
                ),
                rngs=nnx.Rngs(0),
            )
            return miner.model, 80, 128, True
        except (FileNotFoundError, CheckpointCorruptError) as exc:
            print(f"Skipping incompatible checkpoint at {CHECKPOINT_DIR}: {exc}")

    miner = create_scenario_miner(
        MinerConfig(
            model_path="",
            max_agents=MAX_AGENTS,
            prediction_horizon=FUTURE_STEPS,
            context_dim=CONTEXT_DIM,
            num_diffusion_steps=12,
            hidden_dim=32,
            num_blocks=2,
            num_heads=2,
        ),
        rngs=nnx.Rngs(0),
    )
    return miner.model, FUTURE_STEPS, CONTEXT_DIM, False


def build_wod_dpo_batch(horizon: int, context_dim: int) -> dict[str, jax.Array]:
    """Build a physical-space DPO preference batch from a real WOD validation scenario."""
    source = WODSource(
        WODSourceConfig(
            wod_path=resolve_wod_tfrecord_path(),
            split="val",
            mode=DatasetMode.STREAMING,
            max_agents=32,
            history_steps=HIST_STEPS,
            future_steps=horizon,
        )
    )
    norm_op = AgentNormalizationOperator(
        AgentNormalizationConfig(current_step_idx=HIST_STEPS - 1), rngs=nnx.Rngs(0)
    )
    prepared = None
    for elem in source:
        recentred = norm_op.apply(Element(data=dict(elem.data))).data
        prepared = prepare_full_horizon_scene(
            recentred,
            num_agents=MAX_AGENTS,
            history_steps=HIST_STEPS,
            future_steps=horizon,
        )
        if prepared is not None:
            break
    if prepared is None:
        raise RuntimeError("No WOD scenario had enough full-horizon-valid agents")

    gt_traj, current_states = prepared
    scene_ctx = jnp.pad(current_states, ((0, 0), (0, context_dim - current_states.shape[1])))
    noise_scales = jnp.linspace(0.0, 3.5, NUM_CANDIDATES)
    candidates = jnp.stack(
        [
            gt_traj
            + (
                jax.random.normal(jax.random.fold_in(jax.random.key(42), i), gt_traj.shape)
                * noise_scales[i]
            )
            .at[..., 2:]
            .set(0.0)
            for i in range(NUM_CANDIDATES)
        ]
    )
    reward = SafetyReward()
    builder = PreferencePairBuilder(
        reward_fn=reward,
        config=PreferencePairConfig(top_k=2, num_candidates=NUM_CANDIDATES),
    )
    return builder.build_batch(candidates, conditions=None, scene_context=scene_ctx).to_dpo_batch()


# %% [markdown]
"""
## Results

### DPO training steps and frozen-reference verification

Running `main()` clones the frozen reference policy, executes five Diffusion-DPO
updates, and verifies that reference parameters remain bit-identical while the
policy updates cleanly.
"""


# %%
def main() -> dict[str, float]:
    """Run five Diffusion-DPO updates on real WOD preference pairs."""
    model, horizon, context_dim, used_checkpoint = build_policy_model()
    print("Policy source:", "restored checkpoint" if used_checkpoint else "compact fallback model")

    dpo_batch = build_wod_dpo_batch(horizon, context_dim)
    print(f"DPO batch chosen={dpo_batch['chosen'].shape}, rejected={dpo_batch['rejected'].shape}")

    reference = create_reference_model(model)
    ref_before = [jnp.array(p) for p in jax.tree_util.tree_leaves(nnx.state(reference, nnx.Param))]
    optimizer = create_optimizer(
        model, OptimizerConfig(optimizer_type="adam", learning_rate=1e-4, gradient_clip_norm=1.0)
    )
    trainer = DPOAlignmentTrainer(
        model=model,
        optimizer=optimizer,
        config=DPOAlignmentConfig(beta=50.0, num_log_prob_samples=2, reference_free=False),
        reference_model=reference,
    )

    last_loss = 0.0
    last_margin = 0.0
    for step in range(5):
        metrics = trainer.train_step(dpo_batch, jax.random.key(100 + step))
        last_loss = metrics.dpo_loss
        last_margin = metrics.reward_margin
        print(
            f"step {step} | dpo_loss={metrics.dpo_loss:.4f} | "
            f"margin={metrics.reward_margin:+.4f} | acc={metrics.reward_accuracy:.2f}"
        )

    ref_after = jax.tree_util.tree_leaves(nnx.state(reference, nnx.Param))
    ref_unchanged = all(
        bool(jnp.array_equal(a, b)) for a, b in zip(ref_before, ref_after, strict=True)
    )
    print(f"Reference model unchanged: {ref_unchanged}")
    assert ref_unchanged
    return {"final_dpo_loss": last_loss, "final_reward_margin": last_margin}


if __name__ == "__main__":
    main()

# %% [markdown]
"""
## Next Steps

- [DPO and Scenario Steering](dpo_and_scenario_steering.md): DPO with STL steering and weight soup
- [Preference Construction](preference_construction.md): ranking strategies and safety components
"""
