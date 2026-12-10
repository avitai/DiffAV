# End-to-End Scenario Mining

> Ran in 21.4 s on 1 cpu (python 3.12.14, jax 0.11.1, substrax 0.1.45, diffav 0.1.2), from [`examples/core/end_to_end.py`](https://github.com/avitai/DiffAV/blob/main/examples/core/end_to_end.py) ([notebook](https://github.com/avitai/DiffAV/blob/main/examples/core/end_to_end.ipynb)). Run it from the repository root:

```bash
source ./activate.sh
uv run python examples/core/end_to_end.py
```

| Metadata | Value |
| --- | --- |
| **Tier** | Quick Reference |
| **Devices** | CPU-compatible |
| **Prerequisites** | Basic Python and JAX arrays |

## Overview

This example runs the full `ScenarioMiner` workflow on synthetic driving scenes:
configuring and warming up a trajectory diffusion model (or restoring a
format-3 checkpoint when present), generating multi-agent scenarios from a named
template, evaluating a planner on ADE and FDE, and searching for high-severity
adversarial perturbations.

## Learning Goals

1. Create a `ScenarioMiner` from a `MinerConfig` with clean checkpoint fallback
2. Generate multi-agent trajectories with explicit JAX PRNG keys
3. Evaluate a non-differentiable planner with `evaluate_planner()`
4. Run physically constrained `adversarial_search()` and inspect failure cases

## Setup


```python
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from flax import nnx

from diffav.api import create_scenario_miner, MinerConfig, ScenarioMiner
from diffav.core.types import SceneContext, TrajectoryPrediction
from diffav.models.checkpointing import CheckpointCorruptError
from diffav.models.trainer import TrainerConfig, TrajectoryTrainer


CHECKPOINT_DIR = Path("checkpoints/wod-mini")
```

## Implementation

### Step 1: Configure ScenarioMiner and warm up the fallback model

When a compatible format-3 checkpoint exists under `checkpoints/wod-mini`,
`create_scenario_miner()` restores it directly. Otherwise, we instantiate a
compact diffusion model and run a short JIT-compiled warm-up on synthetic
constant-velocity convoys so generated trajectories sit on a realistic scale.


```python
def build_miner(key: jax.Array) -> tuple[ScenarioMiner, MinerConfig, bool]:
    """Build a ScenarioMiner from a format-3 checkpoint or a compact fresh model."""
    if CHECKPOINT_DIR.exists():
        ckpt_config = MinerConfig(
            model_path=str(CHECKPOINT_DIR),
            max_agents=8,
            num_diffusion_steps=100,
            hidden_dim=256,
            num_blocks=6,
            num_heads=8,
        )
        try:
            return create_scenario_miner(ckpt_config, rngs=nnx.Rngs(key)), ckpt_config, True
        except (FileNotFoundError, CheckpointCorruptError) as exc:
            print(f"Skipping incompatible checkpoint at {CHECKPOINT_DIR}: {exc}")

    fallback_config = MinerConfig(
        max_agents=8,
        prediction_horizon=20,
        context_dim=64,
        num_diffusion_steps=10,
    )
    return create_scenario_miner(fallback_config, rngs=nnx.Rngs(key)), fallback_config, False


def convoy_batch(
    key: jax.Array,
    *,
    num_agents: int,
    horizon: int,
    context_dim: int,
) -> tuple[jax.Array, jax.Array]:
    """Generate synthetic constant-velocity convoy trajectories and matching contexts."""
    speed_key, x0_key, y0_key = jax.random.split(key, 3)
    speeds = jax.random.uniform(speed_key, (num_agents, 1), minval=5.0, maxval=15.0)
    x_starts = jax.random.uniform(x0_key, (num_agents, 1), minval=0.0, maxval=60.0)
    y_starts = jax.random.uniform(y0_key, (num_agents, 1), minval=-2.0, maxval=10.0)
    t = jnp.arange(horizon)[None, :] * 0.1
    x = x_starts + speeds * t
    y = jnp.broadcast_to(y_starts, (num_agents, horizon))
    heading = jnp.zeros_like(x)
    velocity = jnp.broadcast_to(speeds, (num_agents, horizon))
    trajectories = jnp.stack([x, y, heading, velocity], axis=-1)
    rows = jnp.concatenate([x_starts, y_starts, speeds, jnp.zeros_like(speeds)], axis=-1)
    context = jnp.pad(rows, ((0, 0), (0, context_dim - rows.shape[1])))
    return trajectories, context


def warm_up_miner(miner: ScenarioMiner, config: MinerConfig, *, steps: int = 120) -> float:
    """Run a short JIT-compiled warm-up loop on synthetic convoy scenes."""
    trainer = TrajectoryTrainer(miner.model, TrainerConfig(num_epochs=1, log_interval=10_000))
    jit_step = nnx.jit(trainer.compute_train_step)
    loss = jnp.asarray(0.0)
    for step in range(steps):
        step_key = jax.random.fold_in(jax.random.key(7), step)
        trajectories, context = convoy_batch(
            step_key,
            num_agents=4,
            horizon=config.prediction_horizon,
            context_dim=config.context_dim,
        )
        loss, _ = jit_step(trainer.model, trainer.optimizer, trajectories, context, step_key, 0)
    return float(loss)
```

### Step 2: Define planners for evaluation and adversarial search

Any callable mapping `SceneContext` to `TrajectoryPrediction` can be evaluated
by `evaluate_planner()` and stress-tested by `adversarial_search()`.


```python
def make_constant_velocity_planner(horizon: int):
    """Build a smooth constant-velocity planner over ``horizon`` steps."""

    def planner(context: SceneContext) -> TrajectoryPrediction:
        steps = jnp.arange(horizon) * 0.1
        rows = []
        for state in context.agent_states:
            vx = state.velocity * jnp.cos(jnp.asarray(state.heading))
            vy = state.velocity * jnp.sin(jnp.asarray(state.heading))
            x = state.position[0] + vx * steps
            y = state.position[1] + vy * steps
            heading = jnp.full_like(steps, state.heading)
            speed = jnp.full_like(steps, state.velocity)
            rows.append(jnp.stack([x, y, heading, speed], axis=-1))
        return TrajectoryPrediction(
            trajectories=jnp.stack(rows),
            agent_ids=tuple(f"agent_{i}" for i in range(len(rows))),
        )

    return planner


def make_reckless_planner(horizon: int):
    """Build a high-jerk weaving planner to contrast against constant velocity."""

    def planner(context: SceneContext) -> TrajectoryPrediction:
        steps = jnp.arange(horizon) * 0.1
        rows = []
        for state in context.agent_states:
            x = state.position[0] + state.velocity * steps
            y = state.position[1] + 4.0 * jnp.sin(6.0 * steps)
            heading = jnp.full_like(steps, state.heading)
            speed = jnp.full_like(steps, state.velocity)
            rows.append(jnp.stack([x, y, heading, speed], axis=-1))
        return TrajectoryPrediction(
            trajectories=jnp.stack(rows),
            agent_ids=tuple(f"agent_{i}" for i in range(len(rows))),
        )

    return planner
```

### Step 3: Plot generated trajectories

Stack the generated multi-agent samples with a shared x-axis so lane-level
lateral detail remains legible across the longitudinal span.


```python
def plot_generated_scenarios(scenarios: list) -> None:
    """Display three generated scenario samples in stacked panels."""
    fig, axes = plt.subplots(len(scenarios), 1, figsize=(10, 5), sharex=True, layout="constrained")
    for panel, (ax, scenario) in enumerate(zip(axes, scenarios, strict=True), start=1):
        trajs = scenario.predictions.trajectories
        for agent in range(trajs.shape[0]):
            ax.plot(
                trajs[agent, :, 0],
                trajs[agent, :, 1],
                alpha=0.8,
                label=f"agent {agent}" if panel == 1 else None,
            )
            ax.scatter(trajs[agent, 0, 0], trajs[agent, 0, 1], s=14, marker="o")
        y_mid = float(trajs[..., 1].mean())
        half_span = max(6.0, float(jnp.abs(trajs[..., 1] - y_mid).max()) * 1.2)
        ax.set_ylim(y_mid - half_span, y_mid + half_span)
        ax.set_title(f"Unprotected left turn — sample {panel}", fontsize=10)
        ax.set_ylabel("y (m)")
    axes[-1].set_xlabel("x (m)")
    fig.legend(loc="outside right center", fontsize=8, frameon=False)
    fig.suptitle("Generated reference trajectories (dots = start)")
    plt.show()
    plt.close(fig)
```

## Results

### Generation, planner metrics, and adversarial failure cases

Running `main()` warms up the model when no format-3 checkpoint is present,
generates three unprotected-left-turn scenarios, evaluates the constant-velocity
planner, and contrasts adversarial failure cases between the smooth and reckless
planners.


```python
def main() -> dict[str, float]:
    """Execute the end-to-end ScenarioMiner pipeline and return summary metrics."""
    miner, config, used_checkpoint = build_miner(jax.random.key(0))
    print("ScenarioMiner ready:", "trained checkpoint" if used_checkpoint else "fresh model")
    if not used_checkpoint:
        warmup_loss = warm_up_miner(miner, config)
        print(f"Warm-up complete — final diffusion loss: {warmup_loss:.3f}")

    scenarios = miner.generate(
        "unprotected_left_turn",
        density="medium",
        count=3,
        key=jax.random.key(11),
    )
    first = scenarios[0]
    print(f"Generated: {len(scenarios)} scenarios")
    print(f"  Agents per scene : {len(first.context.agent_states)}")
    print(f"  Prediction shape : {first.predictions.trajectories.shape}")
    print(f"  Scenario ID      : {first.metadata.scenario_id}")
    print(f"  Tags             : {first.metadata.tags}")
    plot_generated_scenarios(scenarios)

    cv_planner = make_constant_velocity_planner(config.prediction_horizon)
    reckless_planner = make_reckless_planner(config.prediction_horizon)
    report = miner.evaluate_planner(cv_planner, scenarios)
    print("Metrics:", {k: f"{v:.4f}" for k, v in report.metric_values.items()})

    healthy_cases = miner.adversarial_search(
        cv_planner,
        budget=2,
        severity_threshold=0.01,
        perturbation_steps=3,
        key=jax.random.key(21),
    )
    reckless_cases = miner.adversarial_search(
        reckless_planner,
        budget=2,
        severity_threshold=0.01,
        perturbation_steps=3,
        key=jax.random.key(22),
    )
    print(f"Healthy planner failure cases:  {len(healthy_cases)}")
    print(f"Reckless planner failure cases: {len(reckless_cases)}")
    for fc in reckless_cases:
        print(f"  mode={fc.failure_mode:25s}  severity={fc.severity:.4f}")
    return {k: float(v) for k, v in report.metric_values.items()}


if __name__ == "__main__":
    main()
```

    Skipping incompatible checkpoint at checkpoints/wod-mini: Checkpoint at step 22000 in 'checkpoints/wod-mini' exists but could not be restored: not a substrax-checkpoint record: format None
    ScenarioMiner ready: fresh model
    Warm-up complete — final diffusion loss: 0.037
    Generated: 3 scenarios
      Agents per scene : 8
      Prediction shape : (8, 20, 4)
      Scenario ID      : unprotected_left_turn_000000
      Tags             : (<ScenarioType.UNPROTECTED_LEFT_TURN: 'unprotected_left_turn'>, <Density.MEDIUM: 'medium'>)



    
![png](end_to_end_files/end_to_end_12_1.png)
    


    Metrics: {'ade': '32.9003', 'fde': '33.9903'}
    Healthy planner failure cases:  0
    Reckless planner failure cases: 2
      mode=kinematics_violation       severity=0.0271
      mode=kinematics_violation       severity=0.0271


## Next Steps

- [ScenarioMiner SDK](../advanced/scenario_miner.md): densities, budgets, and severity ranking
- [Trajectory Diffusion](../models/trajectory_diffusion.md): diffusion schedule and backbone
- [ScenarioMiner User Guide](../../user-guide/sdk.md): SDK configuration reference

<!-- substrax-notebooks: {"page": {"body": "12bda744cbb4a93f3c9df290f377cec05c7407903920046781ade6e76f48b174", "figures": {"end_to_end_files/end_to_end_12_1.png": "29769cb5e5a34fce7759c35b87220392b1038ee0e432eed6d40e231c23d21cca"}, "record": "73423699bac61887246409d1a23e5319bc234b15f79046c46a28c203890a8d9c"}, "provenance": {"device": "1 cpu", "outputs": [[], [], [], [], ["text", "figure", "text"]], "seconds": 21.4, "sha256": "27ddeb91de084dee047afd4688ae61f6679d369b0835bc0a1502f2b813faed50", "source": "examples/core/end_to_end.py", "versions": {"diffav": "0.1.2", "jax": "0.11.1", "python": "3.12.14", "substrax": "0.1.45"}}} -->
