# %% [markdown]
"""
# WOD Motion Metrics

| Metadata | Value |
| --- | --- |
| **Tier** | Quick Reference |
| **Devices** | CPU-compatible |
| **Prerequisites** | WOD Data Loading example and JAX arrays |

## Overview

This example evaluates trajectory predictions against real Waymo Open Dataset
Motion ground truth restricted to challenge-designated `tracks_to_predict`
agents. It covers pure-JAX `ade`, `fde`, `min_ade`, `min_fde`, and `miss_rate`,
per-agent-type `MotionMetrics` stratification (`VEHICLE`, `PEDESTRIAN`,
`CYCLIST`), multi-scenario accumulation with `EvaluationRunner`, and CSV/HTML
export via `MetricsDashboard`.

## Learning Goals

1. Extract `tracks_to_predict` ground truth, validity masks, and agent types from WOD
2. Verify oracle and multi-hypothesis `ade`, `fde`, `min_ade`, `min_fde`, and `miss_rate`
3. Compute per-agent-type metrics with `MotionMetrics` and `EvaluationRunner`
4. Export summary tables with `MetricsDashboard`
"""

# %% [markdown]
"""
## Setup

Set `WOD_MOTION_TFRECORD_PATH` in your environment to a directory holding WOD
Motion validation TFRecords.
"""

# %%
import tempfile
from collections import defaultdict
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from diffav.core.types import DatasetMode, MetricsReport, TrajectoryPrediction
from diffav.data import resolve_wod_tfrecord_path
from diffav.data.wod_source import WODSource, WODSourceConfig
from diffav.evaluation import (
    ade,
    EvaluationRunner,
    fde,
    MetricsDashboard,
    min_ade,
    min_fde,
    miss_rate,
    MotionMetrics,
    MotionMetricsConfig,
)


HIST_STEPS = 11
FUTURE_STEPS = 80
MAX_AGENTS = 128
K_HYPOTHESES = 6
MAX_EVAL_SCENARIOS = 40


# %% [markdown]
"""
## Implementation

### Step 1: Extract tracks_to_predict ground truth and define a baseline predictor

Restricting evaluation to `state/tracks_to_predict == 1` excludes `-1` padding
sentinels and preserves true vehicle, pedestrian, and cyclist type codes.
"""


# %%
def extract_gt(raw: dict[str, Any]) -> tuple[np.ndarray, jax.Array, jax.Array, jax.Array]:
    """Extract future ground truth, validity masks, and 0-based object types."""
    rows = np.where(np.asarray(raw["state/tracks_to_predict"]).reshape(-1) > 0)[0]
    future = slice(HIST_STEPS, HIST_STEPS + FUTURE_STEPS)

    def _field(name: str) -> jax.Array:
        return jnp.asarray(np.asarray(raw[name])[rows][:, future])

    ground_truth = jnp.stack(
        [
            _field("state/all/x"),
            _field("state/all/y"),
            _field("state/all/length"),
            _field("state/all/width"),
            _field("state/all/bbox_yaw"),
            _field("state/all/velocity_x"),
            _field("state/all/velocity_y"),
        ],
        axis=-1,
    )
    valid = jnp.asarray(np.asarray(raw["state/all/valid"])[rows][:, future], dtype=jnp.float32)
    object_type = jnp.asarray(np.asarray(raw["state/type"]).reshape(-1)[rows].astype(np.int32) - 1)
    return rows, ground_truth, valid, object_type


class NoisyGtPredictor:
    """Calibrated baseline predictor adding time-growing Gaussian noise to GT positions."""

    def __init__(self, ground_truth: jax.Array, noise_max_m: float = 1.5) -> None:
        self._xy = ground_truth[..., :2]
        self._heading = ground_truth[..., 4:5]
        self._speed = jnp.linalg.norm(ground_truth[..., 5:7], axis=-1, keepdims=True)
        self._ramp = jnp.linspace(0.0, noise_max_m, ground_truth.shape[1])

    def sample(self, scene_context: jax.Array, *, key: jax.Array) -> TrajectoryPrediction:
        """Return one noisy rollout with one row per agent in ``scene_context``."""
        num_agents = scene_context.shape[0]
        xy = self._xy[:num_agents]
        noise = jax.random.normal(key, xy.shape) * self._ramp[jnp.newaxis, :, jnp.newaxis]
        trajectories = jnp.concatenate(
            [xy + noise, self._heading[:num_agents], self._speed[:num_agents]],
            axis=-1,
        )
        return TrajectoryPrediction(
            trajectories=trajectories,
            agent_ids=tuple(f"agent_{i}" for i in range(num_agents)),
        )


# %% [markdown]
"""
## Results

### Scalar metrics, per-type MotionMetrics, and dashboard CSV export

Running `main()` checks oracle ADE/FDE (`0.0`), scores `K=6` hypotheses on
scenario 0, runs `EvaluationRunner` across `MAX_EVAL_SCENARIOS` real scenarios,
and prints the exported `motion/table.csv`.
"""


# %%
def main() -> dict[str, float]:
    """Run WOD motion metrics evaluation and print the dashboard summary table."""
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
    scenarios = []
    for i, elem in enumerate(source):
        scenarios.append(elem.data)
        if i + 1 >= MAX_EVAL_SCENARIOS:
            break
    print(f"Streamed {len(scenarios)} validation scenarios")

    ttp_rows, ground_truth, gt_valid, object_type = extract_gt(scenarios[0])
    gt_xy_agent = ground_truth[0, :, :2]
    valid_agent = gt_valid[0]
    print(f"tracks_to_predict rows: {ttp_rows.tolist()}")
    print(f"Oracle ADE: {float(ade(gt_xy_agent, gt_xy_agent, valid_agent)):.4f} m")
    print(f"Oracle FDE: {float(fde(gt_xy_agent, gt_xy_agent, valid_agent)):.4f} m")

    noise_scales = jnp.linspace(0.5, 3.0, K_HYPOTHESES)
    ramp = jnp.linspace(0.0, 1.0, FUTURE_STEPS)
    noise_k = (
        jax.random.normal(jax.random.key(0), (K_HYPOTHESES, FUTURE_STEPS, 2))
        * noise_scales[:, jnp.newaxis, jnp.newaxis]
        * ramp[jnp.newaxis, :, jnp.newaxis]
    )
    pred_k = gt_xy_agent[jnp.newaxis] + noise_k
    print(f"minADE (K={K_HYPOTHESES}): {float(min_ade(pred_k, gt_xy_agent, valid_agent)):.4f} m")
    print(f"minFDE (K={K_HYPOTHESES}): {float(min_fde(pred_k, gt_xy_agent, valid_agent)):.4f} m")
    print(
        f"MissRate (2 m): {float(miss_rate(pred_k, gt_xy_agent, valid_agent, threshold=2.0)):.4f}"
    )

    motion_metrics = MotionMetrics(
        MotionMetricsConfig(
            miss_rate_threshold=2.0,
            top_k=K_HYPOTHESES,
            num_future_steps=FUTURE_STEPS,
        )
    )
    runner = EvaluationRunner(motion_metrics=motion_metrics)
    agg: dict[str, list[float]] = defaultdict(list)
    n_eval = 0
    for i, raw_i in enumerate(scenarios):
        rows_i, gt_i, valid_i, obj_i = extract_gt(raw_i)
        if rows_i.size == 0:
            continue
        predictor = NoisyGtPredictor(gt_i)
        batch = {
            "scene_context": gt_i[..., :2].reshape(rows_i.size, -1)[:, :64],
            "ground_truth": gt_i,
            "ground_truth_is_valid": valid_i,
            "object_type": obj_i,
            "key": jax.random.key(i),
        }
        report = runner.run(predictor, [batch])
        for k, v in report.metric_values.items():
            agg[k].append(v)
        n_eval += 1

    avg_metrics = {k: sum(v) / len(v) for k, v in agg.items()}
    print(f"\n{n_eval}-scenario averages:")
    for k in sorted(avg_metrics):
        print(f"  {k}: {avg_metrics[k]:.4f}")

    with tempfile.TemporaryDirectory() as tmp_dir:
        dashboard = MetricsDashboard(tmp_dir)
        out_path = dashboard.generate(MetricsReport(metric_values=avg_metrics))
        print("\nmotion/table.csv:")
        print((out_path / "motion" / "table.csv").read_text())

    return avg_metrics


if __name__ == "__main__":
    main()

# %% [markdown]
"""
## Next Steps

- [Evaluation Pipeline](evaluation_pipeline.md): WOSAC metametric over 32 rollouts and road edges
- [WOD Data Loading](../core/wod_loading.md): inspect raw WOD scenarios and provenance helpers
- [Evaluation User Guide](../../user-guide/evaluation.md): metrics and dashboard reference
"""
