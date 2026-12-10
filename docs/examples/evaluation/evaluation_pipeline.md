# Evaluation Pipeline

> Ran in 45.5 s on 1 cpu (python 3.12.14, jax 0.11.1, substrax 0.1.45, diffav 0.1.2), from [`examples/evaluation/evaluation_pipeline.py`](https://github.com/avitai/DiffAV/blob/main/examples/evaluation/evaluation_pipeline.py) ([notebook](https://github.com/avitai/DiffAV/blob/main/examples/evaluation/evaluation_pipeline.ipynb)). Run it from the repository root:

```bash
source ./activate.sh
uv run python examples/evaluation/evaluation_pipeline.py
```

| Metadata | Value |
| --- | --- |
| **Tier** | Tutorial |
| **Devices** | CPU-compatible |
| **Prerequisites** | WOD Motion Metrics example and JAX arrays |

## Overview

This tutorial runs the complete DiffAV evaluation stack on real Waymo Open
Dataset Motion scenarios: extracting `tracks_to_predict` ground truth and real
road edges (`roadgraph` types 15 and 16), accumulating per-agent-type
`MotionMetrics`, computing the fast `SimAgentMetrics` feasibility proxy, and
scoring `K=32` rollouts with the histogram/Bernoulli `WosacMetametric`
(`compute_metametric_features`, `MetametricFeatures.concat`, and
`sim_validity_from_log`), followed by `MetricsDashboard` CSV/HTML export.

## Learning Goals

1. Extract `tracks_to_predict` ground truth and signed road-edge distances from WOD
2. Run `EvaluationRunner` with `MotionMetrics` and `SimAgentMetrics`
3. Compute chunked `WosacMetametric` scores over `K=32` rollouts with `MetametricFeatures.concat()`
4. Export per-agent-type summary tables with `MetricsDashboard`

## Setup

Set `WOD_MOTION_TFRECORD_PATH` in your environment to a directory holding WOD
Motion validation TFRecords.


```python
import tempfile
from collections import defaultdict
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from diffav.core.constants import ROAD_EDGE_Z_STRETCH, WOSAC_N_ROLLOUTS
from diffav.core.geometry import RoadEdges, signed_distance_to_polylines
from diffav.core.types import DatasetMode, MetricsReport, TrajectoryPrediction
from diffav.data import resolve_wod_tfrecord_path, road_edges_from_wod_dict
from diffav.data.wod_source import WODSource, WODSourceConfig
from diffav.evaluation import (
    compute_metametric_features,
    EvaluationRunner,
    MetametricFeatures,
    MetricsDashboard,
    MotionMetrics,
    MotionMetricsConfig,
    sim_validity_from_log,
    SimAgentMetrics,
    SimAgentMetricsConfig,
    WosacMetametric,
)


HIST_STEPS = 11
FUTURE_STEPS = 80
MAX_AGENTS = 128
N_SCENARIOS = 8
N_METAMETRIC_SCENARIOS = 4
```

## Implementation

### Step 1: Extract tracks_to_predict batches and signed road-edge distances

Road-edge signed distances query `[x, y, z]` with `ROAD_EDGE_Z_STRETCH` so
elevated overpasses and underpasses associate with the correct roadway surface.


```python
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
        """Return one noisy rollout matching ``scene_context.shape[0]`` agents."""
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


def make_wod_batch(raw: dict[str, Any], scenario_idx: int) -> dict[str, Any] | None:
    """Build one evaluation batch dict with signed road-edge distances."""
    rows, ground_truth, valid, object_type = extract_gt(raw)
    road_edges = road_edges_from_wod_dict(raw)
    if rows.size == 0 or road_edges is None:
        return None
    num_agents = int(rows.size)
    scene_context = ground_truth[..., :2].reshape(num_agents, -1)[:, :64]
    future = slice(HIST_STEPS, HIST_STEPS + FUTURE_STEPS)
    z = jnp.asarray(np.asarray(raw["state/all/z"])[rows][:, future])
    query_xyz = jnp.concatenate([ground_truth[..., :2], z[..., jnp.newaxis]], axis=-1)
    road_edge_distances = signed_distance_to_polylines(
        query_xyz.reshape(-1, 3),
        road_edges.polylines,
        road_edges.is_cyclic,
        z_stretch=ROAD_EDGE_Z_STRETCH,
    ).reshape(num_agents, FUTURE_STEPS)
    return {
        "scene_context": scene_context,
        "ground_truth": ground_truth,
        "ground_truth_is_valid": valid,
        "object_type": object_type,
        "key": jax.random.key(scenario_idx),
        "road_edge_distances": road_edge_distances,
    }
```

### Step 2: Chunked WosacMetametric feature extraction over K=32 rollouts

`MetametricFeatures.concat()` merges rollout chunks cleanly — including optional
`red_light_violation` / `wrong_way` fields — while `sim_validity_from_log()`
keeps simulated rollouts active across the full horizon even if a logged track
drops out early.


```python
def sim_features_chunked(
    rollouts: jax.Array,
    sim_valid: jax.Array,
    road_edges: RoadEdges,
    *,
    object_types: jax.Array,
    chunk_size: int = 8,
) -> MetametricFeatures:
    """Compute WOSAC metametric features over rollout chunks and concatenate."""
    parts = [
        compute_metametric_features(
            rollouts[start : start + chunk_size],
            sim_valid,
            road_edges,
            object_types=object_types,
        )
        for start in range(0, rollouts.shape[0], chunk_size)
    ]
    return MetametricFeatures.concat(parts)
```

## Results

### Motion metrics, SimAgentMetrics proxy, WosacMetametric, and dashboard export

Running `main()` evaluates `MotionMetrics` and `SimAgentMetrics` across
`N_SCENARIOS` real scenarios, scores `K=32` rollouts with `WosacMetametric`, and
prints the dashboard CSV table.


```python
def _score_wosac_metametric(streamed: list[dict[str, Any]]) -> dict[str, float]:
    """Score ``K=32`` noisy rollouts across up to ``N_METAMETRIC_SCENARIOS`` scenarios."""
    metametric = WosacMetametric()
    bucket_totals: dict[str, list[float]] = defaultdict(list)
    scored = 0
    for idx, raw in enumerate(streamed):
        if scored >= N_METAMETRIC_SCENARIOS:
            break
        _, ground_truth, valid, obj_type_0 = extract_gt(raw)
        road_edges = road_edges_from_wod_dict(raw)
        fully_valid = np.where(np.asarray(valid).sum(axis=1) == FUTURE_STEPS)[0]
        if fully_valid.size < 2 or road_edges is None:
            continue
        gt = ground_truth[fully_valid]
        obj_types_wod = obj_type_0[fully_valid] + 1
        log_traj = jnp.concatenate(
            [gt[..., :2], gt[..., 4:5], jnp.linalg.norm(gt[..., 5:7], axis=-1, keepdims=True)],
            axis=-1,
        )[jnp.newaxis]
        log_valid = jnp.ones(log_traj.shape[1:3], dtype=bool)
        sim_valid = sim_validity_from_log(log_valid)
        predictor = NoisyGtPredictor(gt)
        base_key = jax.random.key(1000 + idx)
        rollouts = jnp.stack(
            [
                predictor.sample(
                    jnp.zeros((gt.shape[0], 1)), key=jax.random.fold_in(base_key, k)
                ).trajectories
                for k in range(WOSAC_N_ROLLOUTS)
            ]
        )
        log_features = compute_metametric_features(
            log_traj, log_valid, road_edges, object_types=obj_types_wod
        )
        sim_features = sim_features_chunked(
            rollouts, sim_valid, road_edges, object_types=obj_types_wod
        )
        res = metametric.compute(log_features, sim_features)
        bucket_totals["kinematic"].append(res.kinematic_score)
        bucket_totals["interactive"].append(res.interactive_score)
        bucket_totals["map"].append(res.map_score)
        bucket_totals["normalized_metametric"].append(res.normalized_metametric)
        scored += 1
    print(f"\nWosacMetametric over {scored} scenarios (K={WOSAC_N_ROLLOUTS} rollouts):")
    return {k: sum(v) / len(v) for k, v in bucket_totals.items()}


def main() -> dict[str, float]:
    """Execute the full evaluation pipeline on real WOD validation scenarios."""
    wod_source = WODSource(
        WODSourceConfig(
            wod_path=resolve_wod_tfrecord_path(),
            split="val",
            mode=DatasetMode.STREAMING,
            max_agents=MAX_AGENTS,
            history_steps=HIST_STEPS,
            future_steps=FUTURE_STEPS,
        )
    )
    streamed = []
    for elem in wod_source:
        streamed.append(elem.data)
        if len(streamed) >= N_SCENARIOS * 3:
            break
    print(f"Streamed {len(streamed)} validation scenarios")

    motion_metrics = MotionMetrics(
        MotionMetricsConfig(miss_rate_threshold=2.0, top_k=1, num_future_steps=FUTURE_STEPS)
    )
    sim_metrics = SimAgentMetrics(
        SimAgentMetricsConfig(
            kinematic_weight=0.2,
            interactive_weight=0.45,
            map_weight=0.35,
            collision_threshold=1.0,
        )
    )
    runner = EvaluationRunner(motion_metrics=motion_metrics, sim_agent_metrics=sim_metrics)

    agg: dict[str, list[float]] = defaultdict(list)
    evaluated = 0
    for idx, raw in enumerate(streamed):
        if evaluated >= N_SCENARIOS:
            break
        batch = make_wod_batch(raw, idx)
        if batch is None:
            continue
        report = runner.run(NoisyGtPredictor(batch["ground_truth"]), [batch])
        for k, v in report.metric_values.items():
            agg[k].append(v)
        evaluated += 1

    avg_metrics = {k: sum(v) / len(v) for k, v in agg.items()}
    print(f"\nMotionMetrics over {evaluated} scenarios:")
    for k in sorted(avg_metrics):
        print(f"  {k}: {avg_metrics[k]:.4f}")

    meta_avgs = _score_wosac_metametric(streamed)
    for name in ("kinematic", "interactive", "map", "normalized_metametric"):
        print(f"  {name:<22} {meta_avgs[name]:.4f}")

    with tempfile.TemporaryDirectory() as tmp_dir:
        dashboard = MetricsDashboard(tmp_dir)
        out_path = dashboard.generate(MetricsReport(metric_values=avg_metrics))
        print("\nmotion/table.csv:")
        print((out_path / "motion" / "table.csv").read_text())

    return meta_avgs


if __name__ == "__main__":
    main()
```

    Streamed 24 validation scenarios
    
    MotionMetrics over 8 scenarios:
      CYCLIST/MissRate: 0.5000
      CYCLIST/mAP: 0.5000
      CYCLIST/minADE: 0.9103
      CYCLIST/minFDE: 1.3284
      PEDESTRIAN/MissRate: 1.0000
      PEDESTRIAN/mAP: 0.0000
      PEDESTRIAN/minADE: 0.9178
      PEDESTRIAN/minFDE: 3.0389
      VEHICLE/MissRate: 0.4857
      VEHICLE/mAP: 0.5143
      VEHICLE/minADE: 0.8908
      VEHICLE/minFDE: 1.9428
    
    WosacMetametric over 4 scenarios (K=32 rollouts):
      kinematic              0.3508
      interactive            0.7801
      map                    0.7876
      normalized_metametric  0.6817
    
    motion/table.csv:
    Framework,MissRate,mAP,minADE,minFDE
    VEHICLE,0.48571429401636124,0.5142857208848,0.8908114358782768,1.942783698439598
    PEDESTRIAN,1.0,0.0,0.9177902042865753,3.038908362388611
    CYCLIST,0.5,0.5,0.9103099405765533,1.328357145190239
    


## Next Steps

- [WOD Motion Metrics](wod_metrics.md): compact pure-JAX metric functions quick reference
- [Evaluation User Guide](../../user-guide/evaluation.md): WOSAC estimators and oracle worker

<!-- substrax-notebooks: {"page": {"body": "b18231bc68469b52dd3a75412b10c8349e0299d6e7075e7886928b6f3a5e3a3a", "figures": {}, "record": "910639ecc89a07eb4ca9d380f470acb00f724197b4191ca609574535f94cb631"}, "provenance": {"device": "1 cpu", "outputs": [[], [], [], ["text"]], "seconds": 45.5, "sha256": "ab55f6ca919c7d7113e99fa4adfd49b885ac27f7e0fe0b6a9f9fa60d90128dc9", "source": "examples/evaluation/evaluation_pipeline.py", "versions": {"diffav": "0.1.2", "jax": "0.11.1", "python": "3.12.14", "substrax": "0.1.45"}}} -->
