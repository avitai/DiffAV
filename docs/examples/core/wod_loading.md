# WOD Data Loading

> Ran in 2.3 s on 1 cpu (python 3.12.14, jax 0.11.1, substrax 0.1.45, diffav 0.1.2), from [`examples/core/wod_loading.py`](https://github.com/avitai/DiffAV/blob/main/examples/core/wod_loading.py) ([notebook](https://github.com/avitai/DiffAV/blob/main/examples/core/wod_loading.ipynb)). Run it from the repository root:

```bash
source ./activate.sh
uv run python examples/core/wod_loading.py
```

| Metadata | Value |
| --- | --- |
| **Tier** | Quick Reference |
| **Devices** | CPU-compatible |
| **Prerequisites** | Basic Python, JAX arrays, and a local WOD Motion TFRecord shard |

## Overview

This example loads real Waymo Open Dataset (WOD) Motion scenarios from TFRecord
files using `WODSource`, iterates over datarax `Element` records with host-side
scenario provenance, and parses raw scenario dicts into typed DiffAV domain
objects (`SceneContext`, `AgentState`, and `MapFeature`). `WODSource` decodes
CRC32C-verified TFRecord frames via datarax without importing TensorFlow.

## Learning Goals

1. Configure `WODSourceConfig` pointing to a local WOD Motion TFRecord directory
2. Load scenarios with `WODSource` and inspect host provenance via `scenario_id_for()`
3. Parse raw scenario dicts into `SceneContext`, `AgentState`, and `MapFeature`
4. Inspect 91-step agent trajectories, SDC indices, and validity masks

## Setup

Set `WOD_MOTION_TFRECORD_PATH` in your environment to the directory containing
one or more WOD Motion `tf_example` shards (for example,
`validation/validation_tfexample.tfrecord-00000-of-00150`).


```python
import numpy as np

from diffav.core.types import DatasetMode
from diffav.data import resolve_wod_tfrecord_path
from diffav.data.parsers import parse_scenario
from diffav.data.wod_source import WODSource, WODSourceConfig
```

## Implementation

### Step 1: Configure and load WODSource

Keep `max_agents=128` (the native `tf_example` agent width) when loading so
storage-order truncation never drops the SDC or `tracks_to_predict` rows.


```python
def load_wod_source() -> tuple[WODSource, WODSourceConfig]:
    """Resolve ``WOD_MOTION_TFRECORD_PATH`` and build a streaming validation WODSource."""
    wod_path = resolve_wod_tfrecord_path()
    config = WODSourceConfig(
        wod_path=wod_path,
        split="val",
        mode=DatasetMode.STREAMING,
        max_agents=128,
        history_steps=11,
        future_steps=80,
    )
    return WODSource(config), config
```

### Step 2: Inspect Element records and parse SceneContext

`WODSource` yields pure-array datarax `Element` objects and keeps string
provenance (`scenario_id_for`, `scenario_ids`, `get_by_scenario_id`) on the
host source so records remain JAX PyTree clean.


```python
def summarize_scenario(raw: dict) -> dict[str, int]:
    """Parse one raw WOD scenario dict into SceneContext and return agent/map counts."""
    scene = parse_scenario(raw)
    print(f"Ego position: ({scene.ego_state.position[0]:.2f}, {scene.ego_state.position[1]:.2f})")
    print(f"Ego heading:  {scene.ego_state.heading:.3f} rad")
    print(f"Ego velocity: {scene.ego_state.velocity:.2f} m/s")
    print(f"Agents:       {len(scene.agent_states)}")
    print(f"Map features: {len(scene.map_features)}")
    print(f"Timestamps:   {scene.timestamps.shape}")

    type_counts: dict[str, int] = {}
    for agent in scene.agent_states:
        name = agent.agent_type.value
        type_counts[name] = type_counts.get(name, 0) + 1
    print("Agent breakdown:", dict(sorted(type_counts.items())))

    feat_counts: dict[str, int] = {}
    for feat in scene.map_features:
        name = feat.feature_type.value
        feat_counts[name] = feat_counts.get(name, 0) + 1
    print("Map breakdown:  ", dict(sorted(feat_counts.items())))

    xs = raw["state/all/x"]
    ys = raw["state/all/y"]
    valid = raw["state/all/valid"]
    sdc_rows = np.where(raw["state/is_sdc"] == 1)[0]
    if sdc_rows.size == 0:
        raise RuntimeError("SDC not found in scenario 0")
    sdc_idx = int(sdc_rows[0])
    ttp_rows = np.where(np.asarray(raw["state/tracks_to_predict"]).reshape(-1) > 0)[0]
    print(f"SDC index: {sdc_idx}, tracks_to_predict rows: {ttp_rows.tolist()}")
    for t, label in ((0, "t=0 (past)"), (10, "t=10 (current)"), (90, "t=90 (future)")):
        status = "valid" if valid[sdc_idx, t] == 1 else "invalid"
        print(f"  {label}: ({xs[sdc_idx, t]:.2f}, {ys[sdc_idx, t]:.2f}) [{status}]")

    valid_counts = valid.sum(axis=1)
    return {
        "agents": len(scene.agent_states),
        "map_features": len(scene.map_features),
        "full_valid": int((valid_counts == 91).sum()),
        "padded": int((valid_counts == 0).sum()),
    }
```

## Results

### Loaded scenarios, host provenance, and parsed domain types

Running `main()` streams the first five validation scenarios, verifies
random-access and scenario-ID lookup on an eager slice, and inspects scenario
0's parsed domain structure and 91-step trajectory validity.


```python
def main() -> dict[str, int]:
    """Stream WOD validation scenarios and print structured scenario summaries."""
    source, config = load_wod_source()
    print(f"Config: split={config.split}, mode={config.mode}, total_steps={config.total_steps}")

    sample_scenarios = []
    for i, element in enumerate(source):
        sample_scenarios.append(element.data)
        sid = source.scenario_id_for(i)
        print(f"  Scenario {i}: id={sid}, split={config.split}, features={len(element.data)}")
        if i >= 4:
            break

    eager_slice = WODSource(
        WODSourceConfig(wod_path=config.wod_path, split="val", max_agents=128),
        raw_scenarios=sample_scenarios,
    )
    first_id = eager_slice.scenario_id_for(0)
    found = eager_slice.get_by_scenario_id(first_id)
    print(f"Lookup by ID ({first_id}): {'found' if found is not None else 'missing'}")

    summary = summarize_scenario(sample_scenarios[0])
    print(f"Full-horizon valid agents: {summary['full_valid']}, padded rows: {summary['padded']}")
    return summary


if __name__ == "__main__":
    main()
```

    Config: split=val, mode=streaming, total_steps=91
      Scenario 0: id=b1a62b81ab2e557c, split=val, features=24
      Scenario 1: id=21ddeec557eacfa3, split=val, features=24
      Scenario 2: id=7a8e5e15784c350, split=val, features=24
      Scenario 3: id=befb50d537f4b734, split=val, features=24
      Scenario 4: id=25eba7d16eb582d1, split=val, features=24
    Lookup by ID (b1a62b81ab2e557c): found
    Ego position: (2720.50, -1325.12)
    Ego heading:  2.679 rad
    Ego velocity: 1.54 m/s
    Agents:       18
    Map features: 335
    Timestamps:   (11,)
    Agent breakdown: {'cyclist': 1, 'pedestrian': 4, 'vehicle': 13}
    Map breakdown:   {'crosswalk': 5, 'lane': 320, 'traffic_signal': 10}
    SDC index: 3, tracks_to_predict rows: [0, 1, 2]
      t=0 (past): (2722.08, -1325.92) [valid]
      t=10 (current): (2720.50, -1325.12) [valid]
      t=90 (future): (2703.91, -1317.13) [valid]
    Full-horizon valid agents: 10, padded rows: 96


## Next Steps

- [Scene Tokenization](scene_tokenization.md): encode loaded WOD scenarios into multi-modal tokens
- [WOD Motion Metrics](../evaluation/wod_metrics.md): evaluate predictions against WOD ground truth
- [Tokenization User Guide](../../user-guide/tokenization.md): WOD schema and operator pipeline

<!-- substrax-notebooks: {"page": {"body": "e63eadffbd57339384baba447c967bf43d95358db2939f2e2852b08ce763f105", "figures": {}, "record": "827c827436b9198191212fa92edf76447397f3d81bcf68d3a2f92e6caaf8d081"}, "provenance": {"device": "1 cpu", "outputs": [[], [], [], ["text"]], "seconds": 2.3, "sha256": "8289587dd23779bce728ecc4dc306b24b267f0628e9ca6553e3aae2d6aa72718", "source": "examples/core/wod_loading.py", "versions": {"diffav": "0.1.2", "jax": "0.11.1", "python": "3.12.14", "substrax": "0.1.45"}}} -->
