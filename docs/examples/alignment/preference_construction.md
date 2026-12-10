# Preference Construction

> Ran in 5.0 s on 1 cpu (python 3.12.14, jax 0.11.1, substrax 0.1.45, diffav 0.1.2), from [`examples/alignment/preference_construction.py`](https://github.com/avitai/DiffAV/blob/main/examples/alignment/preference_construction.py) ([notebook](https://github.com/avitai/DiffAV/blob/main/examples/alignment/preference_construction.ipynb)). Run it from the repository root:

```bash
source ./activate.sh
uv run python examples/alignment/preference_construction.py
```

| Metadata | Value |
| --- | --- |
| **Tier** | Quick Reference |
| **Devices** | CPU-compatible |
| **Prerequisites** | WOD Data Loading example and JAX arrays |

## Overview

This example builds DPO preference pairs from real Waymo Open Dataset Motion
trajectories using `SafetyReward` and `PreferencePairBuilder`. Ground-truth
trajectories are stacked with progressively position-noised variants, scored
across collision, kinematic, boundary, and comfort components, ranked under
`BEST_VS_WORST` and `ADJACENT` strategies, and converted to DPO batches across
single and multiple scenes.

## Learning Goals

1. Extract real WOD agent trajectories and generate position-corrupted candidate pools
2. Score candidates with composite `SafetyReward` and inspect individual components
3. Compare `RankingStrategy.BEST_VS_WORST` and `RankingStrategy.ADJACENT`
4. Convert single-scene and multi-scene batches via `to_dpo_batch()`

## Setup

Set `WOD_MOTION_TFRECORD_PATH` in your environment to a directory holding WOD
Motion validation TFRecords.


```python
from typing import Any

import jax
import jax.numpy as jnp

from diffav.alignment import (
    PreferencePairBuilder,
    PreferencePairConfig,
    RankingStrategy,
    SafetyReward,
    SafetyRewardConfig,
)
from diffav.core.types import DatasetMode
from diffav.data import resolve_wod_tfrecord_path
from diffav.data.wod_source import WODSource, WODSourceConfig


HIST_STEPS = 11
FUTURE_STEPS = 20
MAX_AGENTS = 4
NUM_CANDIDATES = 8
```

## Implementation

### Step 1: Extract real WOD trajectories and build noisy candidate pools

Candidate `0` is untouched ground truth while candidate `K - 1` adds `3.5 m`
Gaussian position noise, keeping heading and speed channels clean.


```python
def extract_traj(raw: dict[str, Any], num_agents: int, future_steps: int) -> jax.Array:
    """Extract future ``[x, y, heading, speed]`` tensor of shape ``(A, T, 4)``."""
    sl = (slice(None, num_agents), slice(HIST_STEPS, HIST_STEPS + future_steps))
    vx = jnp.asarray(raw["state/all/velocity_x"][sl])
    vy = jnp.asarray(raw["state/all/velocity_y"][sl])
    return jnp.stack(
        [
            jnp.asarray(raw["state/all/x"][sl]),
            jnp.asarray(raw["state/all/y"][sl]),
            jnp.asarray(raw["state/all/bbox_yaw"][sl]),
            jnp.sqrt(vx**2 + vy**2),
        ],
        axis=-1,
    )


def build_gt_noise_candidates(
    gt_scene: jax.Array,
    key: jax.Array,
    *,
    num_candidates: int = NUM_CANDIDATES,
    max_noise_metres: float = 3.5,
) -> jax.Array:
    """Stack ground truth with increasingly position-noised variants ``(K, A, T, 4)``."""
    noise_scales = jnp.linspace(0.0, max_noise_metres, num_candidates)
    variants = []
    for index in range(num_candidates):
        noise = jax.random.normal(jax.random.fold_in(key, index), gt_scene.shape)
        variants.append(gt_scene + (noise * noise_scales[index]).at[..., 2:].set(0.0))
    return jnp.stack(variants)
```

## Results

### Safety scores, ranking strategies, and multi-scene DPO batch shapes

Running `main()` scores the candidate pool, verifies that untouched ground truth
outperforms the `3.5 m` corrupted variant, compares `BEST_VS_WORST` vs
`ADJACENT`, and stacks preference pairs across three real WOD scenarios.


```python
def main() -> dict[str, float]:
    """Build and inspect single- and multi-scene preference batches from WOD data."""
    source = WODSource(
        WODSourceConfig(
            wod_path=resolve_wod_tfrecord_path(),
            split="val",
            mode=DatasetMode.STREAMING,
            max_agents=MAX_AGENTS,
            history_steps=HIST_STEPS,
            future_steps=FUTURE_STEPS,
        )
    )
    sample_raws = []
    for elem in source:
        sample_raws.append(elem.data)
        if len(sample_raws) >= 3:
            break
    print(f"Streamed {len(sample_raws)} validation scenarios")

    gt_traj = extract_traj(sample_raws[0], MAX_AGENTS, FUTURE_STEPS)
    candidates = build_gt_noise_candidates(gt_traj, jax.random.key(42))

    reward = SafetyReward(
        SafetyRewardConfig(
            collision_threshold=2.0,
            collision_weight=1.0,
            kinematic_weight=1.0,
            boundary_weight=0.0,
            comfort_weight=0.5,
            dt=0.1,
        )
    )
    scores = reward(candidates)
    print(f"GT score (0.0 m):        {float(scores[0]):.4f}")
    print(f"Corrupted score (3.5 m): {float(scores[-1]):.4f}")
    print(f"GT outperforms corrupted: {bool(scores[0] > scores[-1])}")

    for name, comp_fn in reward.component_rewards.items():
        comp_scores = comp_fn(candidates)
        print(
            f"  {name:>10}: mean={float(jnp.mean(comp_scores)):.4f}, "
            f"min={float(jnp.min(comp_scores)):.4f}, max={float(jnp.max(comp_scores)):.4f}"
        )

    bvw_builder = PreferencePairBuilder(
        reward_fn=reward,
        config=PreferencePairConfig(
            ranking_strategy=RankingStrategy.BEST_VS_WORST,
            num_candidates=NUM_CANDIDATES,
            top_k=2,
            min_reward_margin=0.0,
        ),
    )
    batch = bvw_builder.build_batch(candidates, conditions=None)
    margins = [round(float(m), 3) for m in batch.margins]
    print(f"BEST_VS_WORST pairs: {batch.chosen.shape[0]}, margins={margins}")

    adj_builder = PreferencePairBuilder(
        reward_fn=reward,
        config=PreferencePairConfig(
            ranking_strategy=RankingStrategy.ADJACENT,
            num_candidates=NUM_CANDIDATES,
        ),
    )
    adj_batch = adj_builder.build_batch(candidates, conditions=None)
    print(f"ADJACENT pairs:      {adj_batch.chosen.shape[0]}")

    dpo_batch = batch.to_dpo_batch()
    print(f"DPO batch keys: {list(dpo_batch.keys())}, chosen={dpo_batch['chosen'].shape}")

    scene_candidates = [
        build_gt_noise_candidates(
            extract_traj(sample_raws[idx], MAX_AGENTS, FUTURE_STEPS),
            jax.random.key(idx),
        )
        for idx in range(len(sample_raws))
    ]
    multi_batch = bvw_builder.build_batch_from_scenes(
        candidates_per_scene=scene_candidates,
        conditions_per_scene=[None, None, None],
    )
    print(f"Multi-scene stacked pairs: {multi_batch.chosen.shape[0]}")
    return {"gt_score": float(scores[0]), "corrupted_score": float(scores[-1])}


if __name__ == "__main__":
    main()
```

    Streamed 3 validation scenarios
    GT score (0.0 m):        -24.8164
    Corrupted score (3.5 m): -75.4084
    GT outperforms corrupted: True
       collision: mean=0.0000, min=-0.0000, max=-0.0000
       kinematic: mean=-18.4060, min=-50.5941, max=-0.0020
        boundary: mean=0.0000, min=0.0000, max=0.0000
         comfort: mean=-49.6287, min=-49.6287, max=-49.6287
    BEST_VS_WORST pairs: 2, margins=[50.592, 46.966]
    ADJACENT pairs:      4
    DPO batch keys: ['chosen', 'rejected'], chosen=(2, 4, 20, 4)
    Multi-scene stacked pairs: 6


## Next Steps

- [DPO Fine-Tuning](dpo_finetuning.md): train a diffusion policy on constructed preference pairs
- [DPO and Scenario Steering](dpo_and_scenario_steering.md): full alignment loop with STL steering

<!-- substrax-notebooks: {"page": {"body": "5f1b7f627cb9e46dd97b93de3a80b2c94ac4de6a75cee3ebd9f881f4b478b22b", "figures": {}, "record": "37e052d93556eeee924afa8cfe88e6a31dbe33593cac51b96f6af2b80fbb7fbf"}, "provenance": {"device": "1 cpu", "outputs": [[], [], ["text"]], "seconds": 5.0, "sha256": "8a5fb0446d5a05197fd331af766f7dd00d678e92973921a0e533a49b216d123f", "source": "examples/alignment/preference_construction.py", "versions": {"diffav": "0.1.2", "jax": "0.11.1", "python": "3.12.14", "substrax": "0.1.45"}}} -->
