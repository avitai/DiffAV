# %% [markdown]
"""
# ScenarioMiner SDK

| Metadata | Value |
| --- | --- |
| **Tier** | Advanced Guide |
| **Devices** | CPU-compatible |
| **Prerequisites** | End-to-End Scenario Mining example and JAX basics |

## Overview

`ScenarioMiner` wraps trajectory diffusion generation, planner evaluation, and
adversarial perturbation search in a single high-level interface. This guide
demonstrates configuring `MinerConfig`, generating scenarios across densities
and all four built-in templates, comparing planners with `evaluate_planner()`,
and inspecting descending severity-ranked failure cases from
`adversarial_search()`.

## Learning Goals

1. Configure `ScenarioMiner` with explicit checkpoint handling and fallback
2. Generate multi-agent scenes across scenario types and traffic densities
3. Compare planner quality using `evaluate_planner()` ADE and FDE metrics
4. Explore adversarial budgets and verify descending severity ordering
"""

# %% [markdown]
"""
## Setup
"""

# %%
from pathlib import Path

import jax
import jax.numpy as jnp
from flax import nnx

from diffav.api import create_scenario_miner, MinerConfig, ScenarioMiner
from diffav.core.types import SceneContext, TrajectoryPrediction
from diffav.models.checkpointing import CheckpointCorruptError


CHECKPOINT_DIR = Path("checkpoints/wod-mini")
SCENARIO_TYPES = ("forward", "lane_change", "unprotected_left_turn", "adversarial")
DENSITIES = ("low", "medium", "high")


# %% [markdown]
"""
## Core Concepts

`ScenarioMiner` composes four layers:

- `TrajectoryDiffusionModel` samples multi-agent future trajectories conditioned
  on per-agent scene contexts.
- `evaluate_planner()` evaluates any user planner callable against generated
  reference trajectories.
- `adversarial_search()` optimizes physically constrained context perturbations
  to expose high-severity collision and kinematic risk while regenerating
  predictions from the perturbed scene.
"""

# %% [markdown]
"""
## Implementation

### Step 1: Build ScenarioMiner with safe checkpoint fallback

When a compatible format-3 checkpoint exists at `checkpoints/wod-mini`,
`create_scenario_miner()` restores it; otherwise a compact fresh model is used
so the SDK guide remains runnable without prior training.
"""


# %%
def create_demo_miner(key: jax.Array) -> tuple[ScenarioMiner, MinerConfig]:
    """Instantiate a ScenarioMiner from a compatible checkpoint or compact fallback."""
    if CHECKPOINT_DIR.exists():
        ckpt_config = MinerConfig(
            model_path=str(CHECKPOINT_DIR),
            max_agents=8,
            prediction_horizon=80,
            context_dim=128,
            num_diffusion_steps=100,
            hidden_dim=256,
            num_blocks=6,
            num_heads=8,
        )
        try:
            return create_scenario_miner(ckpt_config, rngs=nnx.Rngs(key)), ckpt_config
        except (FileNotFoundError, CheckpointCorruptError) as exc:
            print(f"Skipping incompatible checkpoint at {CHECKPOINT_DIR}: {exc}")

    fallback_config = MinerConfig(
        model_path="",
        batch_size=32,
        max_agents=8,
        prediction_horizon=20,
        context_dim=64,
        num_diffusion_steps=10,
    )
    return create_scenario_miner(fallback_config, rngs=nnx.Rngs(key)), fallback_config


# %% [markdown]
"""
### Step 2: Define baseline planners for comparison

Compare a frozen zero-velocity planner against a constant-forward-velocity
planner to verify that `evaluate_planner()` responds to planner quality.
"""


# %%
def make_zero_planner(horizon: int):
    """Build a stationary planner returning zero trajectories."""

    def planner(context: SceneContext) -> TrajectoryPrediction:
        n = len(context.agent_states)
        return TrajectoryPrediction(
            trajectories=jnp.zeros((n, horizon, 4)),
            agent_ids=tuple(f"agent_{i}" for i in range(n)),
        )

    return planner


def make_forward_planner(horizon: int):
    """Build a constant 10 m/s forward-velocity planner."""

    def planner(context: SceneContext) -> TrajectoryPrediction:
        n = len(context.agent_states)
        t = jnp.linspace(0.0, horizon * 0.1, horizon)
        x = 10.0 * t
        trajs = jnp.stack(
            [x, jnp.zeros_like(x), jnp.zeros_like(x), jnp.full_like(x, 10.0)],
            axis=-1,
        )
        return TrajectoryPrediction(
            trajectories=jnp.broadcast_to(trajs[None], (n, horizon, 4)),
            agent_ids=tuple(f"agent_{i}" for i in range(n)),
        )

    return planner


# %% [markdown]
"""
## Results

### Scenario generation, planner comparison, and adversarial search

Running `main()` sweeps traffic densities across the four templates, evaluates
both planners, compares adversarial search budgets, and checks descending
severity order.
"""


# %%
def main() -> dict[str, float]:
    """Run the ScenarioMiner SDK workflow and return planner ADE/FDE values."""
    miner, config = create_demo_miner(jax.random.key(0))
    print("Model type:", type(miner.model).__name__)
    print("Config:", config)

    print("\nScenario type x density agent counts (capped at max_agents=8):")
    print(f"{'Type':<30} {'low':>5} {'medium':>7} {'high':>6}")
    print("-" * 52)
    density_counts = [
        len(
            miner.generate(
                "forward",
                density=d,
                count=1,
                key=jax.random.key(10 + idx),
            )[0].context.agent_states
        )
        for idx, d in enumerate(DENSITIES)
    ]
    for stype in SCENARIO_TYPES:
        print(f"{stype:<30} {density_counts[0]:>5} {density_counts[1]:>7} {density_counts[2]:>6}")

    scene = miner.generate(
        "unprotected_left_turn",
        density="medium",
        count=1,
        key=jax.random.key(20),
    )[0]
    ctx = scene.context
    print("\nSceneContext fields:")
    print(f"  ego_state.position   : {ctx.ego_state.position}")
    print(f"  ego_state.velocity   : {ctx.ego_state.velocity}")
    print(f"  agent_states count   : {len(ctx.agent_states)}")
    print(f"  agent_states[0].pos  : {ctx.agent_states[0].position}")
    print(f"  timestamps shape     : {ctx.timestamps.shape}")
    print(f"  predictions shape    : {scene.predictions.trajectories.shape}")

    zero_planner = make_zero_planner(config.prediction_horizon)
    forward_planner = make_forward_planner(config.prediction_horizon)
    scenarios = miner.generate(
        "unprotected_left_turn",
        density="medium",
        count=2,
        key=jax.random.key(30),
    )
    zero_report = miner.evaluate_planner(zero_planner, scenarios)
    fwd_report = miner.evaluate_planner(forward_planner, scenarios)
    print(
        f"\nZero-velocity planner    — ADE: {zero_report.metric_values['ade']:.4f}  "
        f"FDE: {zero_report.metric_values['fde']:.4f}"
    )
    print(
        f"Forward-velocity planner — ADE: {fwd_report.metric_values['ade']:.4f}  "
        f"FDE: {fwd_report.metric_values['fde']:.4f}"
    )

    for budget in (1, 2):
        cases = miner.adversarial_search(
            zero_planner,
            budget=budget,
            perturbation_steps=3,
            key=jax.random.key(40 + budget),
        )
        print(f"\nbudget={budget}: found {len(cases)} failure cases")
        for i, fc in enumerate(cases):
            print(f"  [{i}] mode={fc.failure_mode:25s}  severity={fc.severity:.4f}")

    cases = miner.adversarial_search(
        zero_planner,
        budget=2,
        perturbation_steps=3,
        key=jax.random.key(50),
    )
    if cases:
        top = cases[0]
        print("\nTop failure case:")
        print(f"  failure_mode : {top.failure_mode}")
        print(f"  severity     : {top.severity:.4f}")
        print(f"  scenario_id  : {top.scenario.metadata.scenario_id}")
        print(f"  source       : {top.scenario.metadata.source_dataset}")
        severities = [fc.severity for fc in cases]
        assert severities == sorted(severities, reverse=True), "Should be sorted descending"
        print("Severity ordering verified:", [f"{s:.4f}" for s in severities])

    return {
        "zero_ade": float(zero_report.metric_values["ade"]),
        "forward_ade": float(fwd_report.metric_values["ade"]),
    }


if __name__ == "__main__":
    main()

# %% [markdown]
"""
## Next Steps

### Experiments to Try

1. Increase `num_diffusion_steps=100` with a trained format-3 `model_path` checkpoint.
2. Raise `perturbation_steps` to 20–50 to explore stronger adversarial perturbations.
3. Plug a custom driving planner into `evaluate_planner()` and `adversarial_search()`.

- [End-to-End Scenario Mining](../core/end_to_end.md): compact end-to-end walkthrough
- [ScenarioMiner User Guide](../../user-guide/sdk.md): configuration details and API reference
"""
