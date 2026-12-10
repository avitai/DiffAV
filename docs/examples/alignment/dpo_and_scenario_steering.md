# DPO and Scenario Steering

> Ran in 35.8 s on 1 cpu (python 3.12.14, jax 0.11.1, substrax 0.1.45, diffav 0.1.2), from [`examples/alignment/dpo_and_scenario_steering.py`](https://github.com/avitai/DiffAV/blob/main/examples/alignment/dpo_and_scenario_steering.py) ([notebook](https://github.com/avitai/DiffAV/blob/main/examples/alignment/dpo_and_scenario_steering.ipynb)). Run it from the repository root:

```bash
source ./activate.sh
uv run python examples/alignment/dpo_and_scenario_steering.py
```

| Metadata | Value |
| --- | --- |
| **Tier** | Tutorial |
| **Devices** | GPU-optional |
| **Prerequisites** | DPO Fine-Tuning example and JAX/Flax NNX basics |

## Overview

This tutorial demonstrates the full alignment stack on real Waymo Open Dataset
scenarios: warming up or restoring an SFT trajectory diffusion model, scoring
multi-scene preference pairs in physical metre coordinates, running
Diffusion-DPO with a frozen reference model, steering candidate pools with
exact Signal Temporal Logic (STL) robustness across the eight `ScenarioType`
rules (`forward`, `lane_change`, `unprotected_left_turn`, `right_turn`,
`merging`, `roundabout`, `crosswalk_yield`, `adversarial`), and blending policy
checkpoints via `ScenarioMiner.steer()` weight soup.

## Learning Goals

1. Build multi-scene physical-space preference pairs from real WOD scenarios
2. Fine-tune a diffusion policy with `DPOAlignmentTrainer` and a frozen reference
3. Evaluate exact STL rewards across all eight `ScenarioType` specifications
4. Run `ScenarioSteeringTrainer.steer_step()` and `ScenarioMiner.steer()`

## Setup

Set `WOD_MOTION_TFRECORD_PATH` in your environment to a directory holding WOD
Motion validation TFRecords.


```python
from pathlib import Path

import jax
import jax.numpy as jnp
from datarax.core.element_batch import Element
from flax import nnx
from substrax.optim import create_optimizer, OptimizerConfig

from diffav.alignment import (
    compute_scenario_reward,
    create_reference_model,
    DPOAlignmentConfig,
    DPOAlignmentTrainer,
    PreferencePairBuilder,
    PreferencePairConfig,
    SafetyReward,
    ScenarioSteeringConfig,
    ScenarioSteeringTrainer,
)
from diffav.api import create_scenario_miner, MinerConfig, ScenarioMiner
from diffav.core.types import DatasetMode, ScenarioType
from diffav.data import prepare_full_horizon_scene, resolve_wod_tfrecord_path
from diffav.data.operators import AgentNormalizationConfig, AgentNormalizationOperator
from diffav.data.wod_source import WODSource, WODSourceConfig
from diffav.models.checkpointing import CheckpointCorruptError
from diffav.models.trainer import TrainerConfig, TrajectoryTrainer
from diffav.models.trajectory_diffusion import TrajectoryDiffusionModel


HIST_STEPS = 11
FUTURE_STEPS = 20
MAX_AGENTS = 4
CONTEXT_DIM = 64
NUM_CANDIDATES = 6
CHECKPOINT_DIR = Path("checkpoints/wod-mini")
```

## Implementation

### Step 1: Restore or warm up the SFT policy model

Restore a compatible format-3 checkpoint when available, or run a brief
JIT-compiled synthetic warm-up on a compact diffusion model.


```python
def prepare_policy_miner() -> tuple[ScenarioMiner, int, int]:
    """Build a ScenarioMiner from a format-3 checkpoint or warmed-up compact model."""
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
            return miner, 80, 128
        except (FileNotFoundError, CheckpointCorruptError) as exc:
            print(f"Skipping incompatible checkpoint at {CHECKPOINT_DIR}: {exc}")

    miner = create_scenario_miner(
        MinerConfig(
            model_path="",
            max_agents=MAX_AGENTS,
            prediction_horizon=FUTURE_STEPS,
            context_dim=CONTEXT_DIM,
            num_diffusion_steps=10,
            hidden_dim=32,
            num_blocks=1,
            num_heads=2,
        ),
        rngs=nnx.Rngs(0),
    )
    trainer = TrajectoryTrainer(miner.model, TrainerConfig(num_epochs=1, log_interval=100_000))
    jit_step = nnx.jit(trainer.compute_train_step)
    t_axis = jnp.arange(FUTURE_STEPS)[None, :] * 0.1
    for step in range(40):
        k = jax.random.fold_in(jax.random.key(100), step)
        k_s, k_o = jax.random.split(k)
        speeds = jax.random.uniform(k_s, (MAX_AGENTS, 1), minval=5.0, maxval=15.0)
        offsets = jax.random.uniform(k_o, (MAX_AGENTS, 1), minval=-10.0, maxval=10.0)
        x = speeds * t_axis
        y = jnp.broadcast_to(offsets, (MAX_AGENTS, FUTURE_STEPS))
        trajs = jnp.stack(
            [x, y, jnp.zeros_like(x), jnp.broadcast_to(speeds, (MAX_AGENTS, FUTURE_STEPS))], axis=-1
        )
        rows = jnp.concatenate([x[:, :1], y[:, :1], speeds, jnp.zeros_like(speeds)], axis=-1)
        ctx = jnp.pad(rows, ((0, 0), (0, CONTEXT_DIM - rows.shape[1])))
        jit_step(trainer.model, trainer.optimizer, trajs, ctx, k, 0)
    return miner, FUTURE_STEPS, CONTEXT_DIM
```

### Step 2: Build multi-scene WOD preference pairs and evaluate the 8 STL rules

`compute_scenario_reward()` defaults to exact STL semantics (`approx_method="true"`)
with algebraic `arctan` squashing so scores stay bounded in `[-1.0, 1.0]`
without `log(T)/tau` horizon bias or float32 `tanh` saturation.


```python
def build_multi_scene_dpo_batch(
    horizon: int, context_dim: int, *, num_scenes: int = 3
) -> tuple[dict[str, jax.Array], jax.Array]:
    """Build multi-scene preference pairs and return ``(dpo_batch, sample_contexts)``."""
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
    candidates_per_scene: list[jax.Array] = []
    contexts_per_scene: list[jax.Array] = []
    noise_scales = jnp.linspace(0.0, 3.5, NUM_CANDIDATES)
    for idx, elem in enumerate(source):
        recentred = norm_op.apply(Element(data=dict(elem.data))).data
        prepared = prepare_full_horizon_scene(
            recentred,
            num_agents=MAX_AGENTS,
            history_steps=HIST_STEPS,
            future_steps=horizon,
        )
        if prepared is None:
            continue
        gt_traj, current = prepared
        ctx = jnp.pad(current, ((0, 0), (0, context_dim - current.shape[1])))
        pool = jnp.stack(
            [
                gt_traj
                + (
                    jax.random.normal(jax.random.fold_in(jax.random.key(idx + 1), c), gt_traj.shape)
                    * noise_scales[c]
                )
                .at[..., 2:]
                .set(0.0)
                for c in range(NUM_CANDIDATES)
            ]
        )
        candidates_per_scene.append(pool)
        contexts_per_scene.append(ctx)
        if len(candidates_per_scene) >= num_scenes:
            break

    builder = PreferencePairBuilder(
        reward_fn=SafetyReward(),
        config=PreferencePairConfig(top_k=1, num_candidates=NUM_CANDIDATES),
    )
    batch = builder.build_batch_from_scenes(
        candidates_per_scene=candidates_per_scene,
        conditions_per_scene=[None] * len(candidates_per_scene),
        scene_contexts=contexts_per_scene,
    )
    return batch.to_dpo_batch(), jnp.stack(contexts_per_scene)
```

## Results

### DPO updates, eight-scenario STL rewards, and ScenarioMiner.steer()

Running `main()` executes Diffusion-DPO updates, evaluates all eight
`ScenarioType` STL specifications on a WOD trajectory, performs one
`ScenarioSteeringTrainer.steer_step()`, and generates steered scenarios via
`ScenarioMiner.steer()`.


```python
def main() -> dict[str, float]:
    """Run the full DPO alignment and STL scenario steering tutorial."""
    miner, horizon, context_dim = prepare_policy_miner()
    model: TrajectoryDiffusionModel = miner.model
    dpo_batch, scene_contexts = build_multi_scene_dpo_batch(horizon, context_dim)
    print(f"Multi-scene DPO batch: chosen={dpo_batch['chosen'].shape}")

    reference = create_reference_model(model)
    optimizer = create_optimizer(
        model, OptimizerConfig(optimizer_type="adam", learning_rate=1e-4, gradient_clip_norm=1.0)
    )
    dpo_trainer = DPOAlignmentTrainer(
        model=model,
        optimizer=optimizer,
        config=DPOAlignmentConfig(beta=50.0, num_log_prob_samples=2, reference_free=False),
        reference_model=reference,
    )

    for step in range(3):
        m = dpo_trainer.train_step(dpo_batch, jax.random.key(10 + step))
        print(f"DPO step {step} | loss={m.dpo_loss:.4f} | margin={m.reward_margin:+.4f}")

    sample_traj = dpo_batch["chosen"][0]
    print(f"\nExact STL rewards across all {len(ScenarioType)} ScenarioType rules:")
    stl_scores: dict[str, float] = {}
    for scenario in ScenarioType:
        val = float(compute_scenario_reward(sample_traj, scenario.value, reference_speed=10.0))
        stl_scores[scenario.value] = val
        print(f"  {scenario.value:<24s}: {val:+.4f}")

    steering_trainer = ScenarioSteeringTrainer(
        dpo_trainer=dpo_trainer,
        config=ScenarioSteeringConfig(
            target_scenario="lane_change",
            steering_strength=0.5,
            num_candidates=4,
        ),
    )
    steer_metrics = steering_trainer.steer_step(
        scene_contexts[:2], jax.random.key(55), num_agents=MAX_AGENTS
    )
    print(
        f"\nsteer_step | dpo_loss={steer_metrics.dpo_loss:.4f} | "
        f"margin={steer_metrics.reward_margin:+.4f}"
    )

    steered = miner.steer(
        "forward",
        density="medium",
        steering_config=ScenarioSteeringConfig(
            target_scenario="lane_change",
            steering_strength=0.5,
            num_steering_steps=1,
            num_candidates=4,
        ),
        count=1,
        key=jax.random.key(77),
    )
    sid = steered[0].metadata.scenario_id
    print(f"ScenarioMiner.steer() produced {len(steered)} scenario(s): {sid}")
    return {
        "steer_dpo_loss": steer_metrics.dpo_loss,
        "num_scenario_types": float(len(ScenarioType)),
    }


if __name__ == "__main__":
    main()
```

    Skipping incompatible checkpoint at checkpoints/wod-mini: Checkpoint at step 22000 in 'checkpoints/wod-mini' exists but could not be restored: not a substrax-checkpoint record: format None
    Multi-scene DPO batch: chosen=(3, 4, 20, 4)
    DPO step 0 | loss=0.6931 | margin=+0.0000
    DPO step 1 | loss=0.6926 | margin=+0.0011
    DPO step 2 | loss=0.6895 | margin=+0.0072
    
    Exact STL rewards across all 8 ScenarioType rules:
      forward                 : -0.0537
      lane_change             : -0.3780
      unprotected_left_turn   : -0.2546
      right_turn              : -0.2937
      merging                 : -0.4380
      roundabout              : -0.2319
      crosswalk_yield         : +0.0720
      adversarial             : -0.8292


    WARNING:diffav.alignment.steering_spine:sample_and_score called without road_edges; feasibility gate is inactive.
    WARNING:diffav.alignment.steering_spine:sample_and_score called without road_edges; feasibility gate is inactive.


    
    steer_step | dpo_loss=0.6693 | margin=+0.0574


    WARNING:diffav.alignment.steering_spine:sample_and_score called without road_edges; feasibility gate is inactive.
    WARNING:diffav.alignment.steering_spine:sample_and_score called without road_edges; feasibility gate is inactive.


    ScenarioMiner.steer() produced 1 scenario(s): steered_lane_change_000000


## Next Steps

- [DPO Fine-Tuning](dpo_finetuning.md): minimal single-scene DPO quick reference
- [ScenarioMiner SDK](../advanced/scenario_miner.md): generation, evaluation, and adversarial search

<!-- substrax-notebooks: {"page": {"body": "66716848be723c73416f93d95c372f7cbf0c8231e9153974def87f8cf5675477", "figures": {}, "record": "79badb059d3e506a4bc8a0b4c6fbcc2d0ca30a628bbbaf3c2d34808db121a2f9"}, "provenance": {"device": "1 cpu", "outputs": [[], [], [], ["text"]], "seconds": 35.8, "sha256": "9bc9319414b63181b917e2ef11349f218860ffaaeac55058fb9c519c56592a0f", "source": "examples/alignment/dpo_and_scenario_steering.py", "versions": {"diffav": "0.1.2", "jax": "0.11.1", "python": "3.12.14", "substrax": "0.1.45"}}} -->
