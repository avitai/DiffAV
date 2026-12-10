# Physics-Informed Training

> Ran in 13.2 s on 1 cpu (python 3.12.14, jax 0.11.1, substrax 0.1.45, diffav 0.1.2), from [`examples/models/physics_informed_training.py`](https://github.com/avitai/DiffAV/blob/main/examples/models/physics_informed_training.py) ([notebook](https://github.com/avitai/DiffAV/blob/main/examples/models/physics_informed_training.ipynb)). Run it from the repository root:

```bash
source ./activate.sh
uv run python examples/models/physics_informed_training.py
```

| Metadata | Value |
| --- | --- |
| **Tier** | Tutorial |
| **Devices** | CPU-compatible |
| **Prerequisites** | Trajectory Diffusion and Bicycle Model Kinematics examples |

## Overview

`TrajectoryTrainer` couples DDPM trajectory denoising with `DiffAVPhysicsLoss`
(bicycle-model kinematics and inter-agent collision penalties on the clean
estimate), Min-SNR-gamma timestep weighting, alpha-bar annealing of the physics
term, and an adaptive exponential physics-weight schedule. This tutorial trains
a compact model on a multi-scene batch of real WOD trajectories and tracks both
training losses and held-out sample quality.

## Learning Goals

1. Build a multi-scene WOD training batch plus a held-out evaluation scene
2. Configure `TrainerConfig` with nested `DiffAVPhysicsConfig` and `PhysicsWeightSchedule`
3. Run JIT-compiled physics-informed training steps and log milestone evaluations
4. Inspect `DiffAVPhysicsLoss.get_current_weight()` across training epochs

## Setup

Set `WOD_MOTION_TFRECORD_PATH` in your environment to a directory holding WOD
Motion validation TFRecords.


```python
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import optax
from datarax.core.element_batch import Element
from flax import nnx
from substrax.optim import OptimizerConfig

from diffav.core.constants import MINER_STATE_OFFSETS, MINER_STATE_SCALES
from diffav.core.types import DatasetMode, PhysicsScheduleType
from diffav.data import prepare_full_horizon_scene, resolve_wod_tfrecord_path
from diffav.data.operators import AgentNormalizationConfig, AgentNormalizationOperator
from diffav.data.wod_source import WODSource, WODSourceConfig
from diffav.models.trainer import StabilityConfig, TrainerConfig, TrajectoryTrainer
from diffav.models.trajectory_diffusion import (
    DiffusionScheduleConfig,
    StateNormalizationConfig,
    TrajectoryDiffusionConfig,
    TrajectoryDiffusionModel,
)
from diffav.physics.losses import DiffAVPhysicsConfig, DiffAVPhysicsLoss, PhysicsWeightSchedule


HIST_STEPS = 11
FUTURE_STEPS = 16
NUM_AGENTS = 8
CONTEXT_DIM = 64
BATCH_SCENES = 4
NUM_TRAIN_STEPS = 60
```

## Implementation

### Step 1: Load real WOD scenes for training and held-out evaluation

Standardize the `[x, y, vx, vy]` current-state context rows to match the scale
of the diffusion normalizer, and hold out one unseen scene for milestone
sampling checks.


```python
def load_training_and_eval_scenes() -> tuple[
    jax.Array, jax.Array, jax.Array, jax.Array, list[tuple[jax.Array, jax.Array]]
]:
    """Load ``BATCH_SCENES`` training scenes and one held-out validation scene."""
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
    ctx_scales = jnp.asarray(
        [MINER_STATE_SCALES[0], MINER_STATE_SCALES[1], MINER_STATE_SCALES[3], MINER_STATE_SCALES[3]]
    )
    scenes: list[tuple[jax.Array, jax.Array]] = []
    for elem in source:
        normed = norm_op.apply(Element(data=dict(elem.data))).data
        prepared = prepare_full_horizon_scene(
            normed,
            num_agents=NUM_AGENTS,
            history_steps=HIST_STEPS,
            future_steps=FUTURE_STEPS,
        )
        if prepared is None:
            continue
        trajs, current = prepared
        context = jnp.pad(current / ctx_scales, ((0, 0), (0, CONTEXT_DIM - current.shape[1])))
        scenes.append((trajs, context))
        if len(scenes) >= BATCH_SCENES + 1:
            break
    if len(scenes) < BATCH_SCENES + 1:
        raise RuntimeError("Insufficient full-horizon-valid WOD scenes")
    batch_trajs = jnp.stack([s[0] for s in scenes[:BATCH_SCENES]])
    batch_ctx = jnp.stack([s[1] for s in scenes[:BATCH_SCENES]])
    eval_trajs, eval_ctx = scenes[BATCH_SCENES]
    return batch_trajs, batch_ctx, eval_trajs, eval_ctx, scenes
```

### Step 2: Configure TrajectoryDiffusionModel and TrajectoryTrainer

Enable `snr_gamma=5.0` Min-SNR weighting, `physics_x0_annealing=True`, and an
exponential `PhysicsWeightSchedule` inside `DiffAVPhysicsConfig`.


```python
def build_trainer() -> tuple[TrajectoryTrainer, TrajectoryDiffusionConfig]:
    """Construct the model and physics-informed trainer."""
    model_config = TrajectoryDiffusionConfig(
        hidden_dim=64,
        num_blocks=2,
        num_temporal_layers=1,
        num_social_layers=1,
        num_heads=2,
        future_steps=FUTURE_STEPS,
        num_agents_max=NUM_AGENTS,
        context_dim=CONTEXT_DIM,
        state_normalizer=StateNormalizationConfig(
            offsets=MINER_STATE_OFFSETS,
            scales=MINER_STATE_SCALES,
        ),
        x0_clip_bound=1.0,
        schedule=DiffusionScheduleConfig(num_timesteps=20, snr_gamma=5.0),
    )
    model = TrajectoryDiffusionModel(model_config, rngs=nnx.Rngs(params=jax.random.key(0)))
    trainer_config = TrainerConfig(
        optimizer_config=OptimizerConfig(
            optimizer_type="adam",
            learning_rate=optax.warmup_cosine_decay_schedule(
                init_value=0.0,
                peak_value=2e-4,
                warmup_steps=max(3 * NUM_TRAIN_STEPS // 10, 1),
                decay_steps=3 * NUM_TRAIN_STEPS,
            ),
            gradient_clip_norm=1.0,
        ),
        physics_config=DiffAVPhysicsConfig(
            kinematic_weight=1.0,
            collision_weight=1.0,
            weight_schedule=PhysicsWeightSchedule(
                enabled=True,
                schedule_type=PhysicsScheduleType.EXPONENTIAL,
                initial_weight=0.01,
                final_weight=1.0,
                transition_epochs=50,
            ),
        ),
        physics_x0_annealing=True,
        num_epochs=5,
        log_interval=10,
        stability=StabilityConfig(nan_detection=True),
    )
    return TrajectoryTrainer(model, trainer_config), model_config
```

## Results

### Training loss curves, epoch step API, and adaptive physics weight schedule

Running `main()` trains for `NUM_TRAIN_STEPS` steps, plots total and diffusion
loss curves, demonstrates `trainer.train_epoch()`, and prints the exponential
physics-weight ramp across epochs.


```python
def main() -> dict[str, float]:
    """Run physics-informed training on WOD batches and plot training curves."""
    batch_trajs, batch_ctx, eval_trajs, eval_ctx, scenes = load_training_and_eval_scenes()
    trainer, model_config = build_trainer()
    print(
        f"Batch trajectories: {batch_trajs.shape}, timesteps: {model_config.schedule.num_timesteps}"
    )
    print(f"Physics enabled: {trainer.physics_enabled}")

    total_losses: list[float] = []
    diffusion_losses: list[float] = []
    for step in range(NUM_TRAIN_STEPS):
        metrics = trainer.train_step(
            batch_trajs, batch_ctx, key=jax.random.fold_in(jax.random.key(0), step)
        )
        total_losses.append(metrics.total_loss)
        diffusion_losses.append(metrics.diffusion_loss)
        if step % 20 == 0 or step == NUM_TRAIN_STEPS - 1:
            print(
                f"step {step:3d} | total={metrics.total_loss:.4f} | "
                f"diff={metrics.diffusion_loss:.4f} | phys={metrics.physics_loss:.4f}"
            )

    held_out_sample = trainer.model.sample(eval_ctx, key=jax.random.key(77)).trajectories
    held_out_ade = float(
        jnp.mean(jnp.linalg.norm(held_out_sample[..., :2] - eval_trajs[..., :2], axis=-1))
    )
    print(f"Held-out scene sample ADE: {held_out_ade:.3f} m")

    trainer.set_epoch(10)
    epoch_metrics = trainer.train_epoch(iter(scenes[:3]), key=jax.random.key(99))
    last_w = epoch_metrics[-1].physics_weight
    print(f"train_epoch completed {len(epoch_metrics)} steps (physics_weight={last_w:.4f})")

    phys = DiffAVPhysicsLoss(
        DiffAVPhysicsConfig(
            weight_schedule=PhysicsWeightSchedule(
                initial_weight=0.01,
                final_weight=1.0,
                transition_epochs=100,
            )
        )
    )
    print("Exponential physics weight schedule:")
    for epoch in (0, 10, 25, 50, 100, 200):
        print(f"  Epoch {epoch:3d}: {float(phys.get_current_weight(epoch)):.4f}")

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(total_losses, label="total_loss")
    ax.plot(diffusion_losses, label="diffusion_loss", linestyle="--")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Loss")
    ax.set_title("Physics-informed trajectory diffusion training")
    ax.legend()
    fig.tight_layout()
    plt.show()
    plt.close(fig)

    return {
        "initial_loss": total_losses[0],
        "final_loss": total_losses[-1],
        "held_out_ade": held_out_ade,
    }


if __name__ == "__main__":
    main()
```

    Batch trajectories: (4, 8, 16, 4), timesteps: 20
    Physics enabled: True
    step   0 | total=81.3546 | diff=1.4458 | phys=79.9088
    step  20 | total=76.1995 | diff=1.9256 | phys=74.2738
    step  40 | total=5.9754 | diff=5.4985 | phys=0.4769
    step  59 | total=3.3739 | diff=1.7247 | phys=1.6491
    Held-out scene sample ADE: 177.300 m
    train_epoch completed 3 steps (physics_weight=0.0251)
    Exponential physics weight schedule:
      Epoch   0: 0.0100
      Epoch  10: 0.0158
      Epoch  25: 0.0316
      Epoch  50: 0.1000
      Epoch 100: 1.0000
      Epoch 200: 1.0000



    
![png](physics_informed_training_files/physics_informed_training_10_1.png)
    


## Next Steps

- [Trajectory Diffusion](trajectory_diffusion.md): forward schedule and sampling reference
- [Bicycle Model Kinematics](../physics/bicycle_model.md): kinematic constraint validation details
- [Physics User Guide](../../user-guide/physics.md): configuring kinematic and collision penalties

<!-- substrax-notebooks: {"page": {"body": "19d3dda68d87afacf2ebe309f677839dd50dbe2e89a533dc7df514d111096626", "figures": {"physics_informed_training_files/physics_informed_training_10_1.png": "736b0de067b2f18245f581eae5f874ccb7253b0b5bae0b3c4b427240fcff250a"}, "record": "83a96b886ca8a61c41af12b0d82169de0824552b550d2b5bdd06ddcc109dd825"}, "provenance": {"device": "1 cpu", "outputs": [[], [], [], ["text", "figure"]], "seconds": 13.2, "sha256": "b40d3f41670354a3f23bbd5723e2a861cbc9bbd1348c6370c757a33aff4e598e", "source": "examples/models/physics_informed_training.py", "versions": {"diffav": "0.1.2", "jax": "0.11.1", "python": "3.12.14", "substrax": "0.1.45"}}} -->
