# Occupancy Flow

> Ran in 15.5 s on 1 cpu (python 3.12.14, jax 0.11.1, substrax 0.1.45, diffav 0.1.2), from [`examples/advanced/occupancy_flow.py`](https://github.com/avitai/DiffAV/blob/main/examples/advanced/occupancy_flow.py) ([notebook](https://github.com/avitai/DiffAV/blob/main/examples/advanced/occupancy_flow.ipynb)). Run it from the repository root:

```bash
source ./activate.sh
uv run python examples/advanced/occupancy_flow.py
```

| Metadata | Value |
| --- | --- |
| **Tier** | Advanced Guide |
| **Devices** | GPU-optional |
| **Prerequisites** | WOD Data Loading example and JAX/Flax NNX basics |

## Overview

This guide predicts future multi-class occupancy grids and backward-displacement
flow fields on real Waymo Open Dataset Motion scenarios using `SceneRasterizer`
and `OccupancyFlowModel` (backed by opifex's `MultiScaleFourierNeuralOperator`).
It trains with sigmoid binary cross-entropy for occupancy, masked L1 loss for
backward grid-cell flow, and a frame-consistent `FlowConsistencyLoss`
continuity regulariser that converts backward grid-cell displacements `(dc, dr)`
into forward ego-frame velocities `(vx, vy)` in metres per second before
evaluating the PDE residual.

## Learning Goals

1. Rasterize real WOD waypoint scenes into 8-channel occupancy, velocity, and map grids
2. Generate ground-truth future occupancy and backward-displacement flow targets
3. Train `OccupancyFlowModel` with sigmoid XE, masked L1 flow, and frame-consistent continuity loss
4. Verify resolution independence of the multi-scale FNO at `64x64` and `128x128`

## Setup

Set `WOD_MOTION_TFRECORD_PATH` in your environment to a directory holding WOD
Motion validation TFRecords.


```python
from typing import Any

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax
from flax import nnx

from diffav.core.types import (
    AgentState,
    AgentType,
    DatasetMode,
    MapFeature,
    MapFeatureType,
    SceneContext,
)
from diffav.data import prepare_full_horizon_scene, resolve_wod_tfrecord_path
from diffav.data.wod_source import WODSource, WODSourceConfig
from diffav.occupancy import (
    create_occupancy_flow_model,
    FlowConsistencyLoss,
    FlowConsistencyLossConfig,
    OccupancyFlowConfig,
    OccupancyFlowModel,
    OccupancyGrid,
    OccupancyGridPrediction,
    RasterizerConfig,
    SceneRasterizer,
)


CURRENT_STEP = 10
NUM_STEPS = 81
WAYPOINT_STRIDE = 10
WAYPOINT_DT = 1.0
HORIZON = 8
NUM_AGENTS = 16
NUM_SCENARIOS = 3
TRAIN_STEPS = 24
GRID_RES = 64
GRID_SIZE_M = 80.0
_FLOW_EXISTS_THRESHOLD = 0.05

_TYPE_MAP = {1: AgentType.VEHICLE, 2: AgentType.PEDESTRIAN, 3: AgentType.CYCLIST}
_ROADGRAPH_CHANNELS = {
    MapFeatureType.LANE: (1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16),
    MapFeatureType.CROSSWALK: (18,),
    MapFeatureType.TRAFFIC_SIGNAL: (17,),
}
```

## Core Concepts

- **Grid geometry:** `80 m x 80 m` field of view anchored at `50%` width and
  `75%` height (`75%` ahead of the ego, `25%` behind) with a y-flipped image
  transform so forward motion points upward.
- **Coordinate-frame consistency:** `SceneRasterizer.rasterize_backward_flow()`
  stores backward grid-cell displacements `(col_prev - col_now, row_prev - row_now)`.
  Because `+x` (forward) maps to decreasing rows and `+y` (left) maps to
  decreasing columns, the corresponding forward ego-frame velocity `(vx, vy)`
  in `m/s` for `FlowConsistencyLoss` is
  `(flow[..., 1] * cell_size_m / dt, flow[..., 0] * cell_size_m / dt)`.

## Implementation

### Step 1: Load real WOD scenes and rasterize waypoint targets

Keep scenarios containing at least `NUM_AGENTS` full-horizon-valid agents
including the SDC, and rasterize both occupancy and backward flow relative to
the ego pose at `t = 0`.


```python
def build_map_features(raw: dict[str, Any], ego_xy: np.ndarray) -> tuple[MapFeature, ...]:
    """Group valid nearby roadgraph points into lane, crosswalk, and signal features."""
    xy = np.asarray(raw["roadgraph_samples/xyz"])[:, :2]
    types = np.asarray(raw["roadgraph_samples/type"]).reshape(-1)
    valid = np.asarray(raw["roadgraph_samples/valid"]).reshape(-1) > 0
    keep = valid & (np.linalg.norm(xy - ego_xy[None, :], axis=1) < 75.0)
    features = []
    for channel_type, codes in _ROADGRAPH_CHANNELS.items():
        mask = keep & np.isin(types, codes)
        if mask.any():
            features.append(
                MapFeature(
                    polyline_points=jnp.asarray(xy[mask], dtype=jnp.float32),
                    feature_type=channel_type,
                )
            )
    return tuple(features)


def make_agent_state(track: np.ndarray, agent_type: AgentType) -> AgentState:
    """Build an ``AgentState`` from one ``[x, y, heading, speed]`` row."""
    return AgentState(
        position=jnp.asarray(track[:2], dtype=jnp.float32),
        heading=float(track[2]),
        velocity=float(track[3]),
        acceleration=0.0,
        agent_type=agent_type,
    )


def load_and_rasterize_scenarios() -> tuple[list[dict[str, jax.Array]], SceneContext]:
    """Load real WOD scenarios and rasterize input grids plus 8-waypoint targets."""
    source = WODSource(
        WODSourceConfig(
            wod_path=resolve_wod_tfrecord_path(),
            split="val",
            mode=DatasetMode.STREAMING,
            max_agents=128,
            history_steps=CURRENT_STEP + 1,
            future_steps=NUM_STEPS - 1,
        )
    )
    rasterizer = SceneRasterizer(
        RasterizerConfig(grid_resolution=GRID_RES, grid_size_m=GRID_SIZE_M)
    )
    training_data: list[dict[str, jax.Array]] = []
    demo_scene: SceneContext | None = None

    for elem in source:
        raw = elem.data
        prepared = prepare_full_horizon_scene(
            raw, num_agents=NUM_AGENTS, history_steps=CURRENT_STEP, future_steps=NUM_STEPS
        )
        if prepared is None:
            continue
        trajectories, _ = prepared
        window = slice(CURRENT_STEP, CURRENT_STEP + NUM_STEPS)
        valid = np.asarray(raw["state/all/valid"])[:, window] > 0
        rows = np.flatnonzero(valid.all(axis=1))[:NUM_AGENTS]
        types = np.asarray(raw["state/type"]).reshape(-1)[rows]
        is_sdc = np.asarray(raw["state/is_sdc"]).reshape(-1)[rows] == 1
        if not is_sdc.any():
            continue

        sdc_slot = int(np.flatnonzero(is_sdc)[0])
        tracks = np.asarray(trajectories)
        agent_slots = [i for i in range(NUM_AGENTS) if i != sdc_slot]
        map_features = build_map_features(raw, tracks[sdc_slot, 0, :2])

        def scene_at(
            step: int,
            *,
            _tracks: np.ndarray = tracks,
            _types: np.ndarray = types,
            _sdc: int = sdc_slot,
            _slots: list[int] = agent_slots,
            _maps: tuple[MapFeature, ...] = map_features,
        ) -> SceneContext:
            agents = tuple(
                make_agent_state(_tracks[i, step], _TYPE_MAP.get(int(_types[i]), AgentType.VEHICLE))
                for i in _slots
            )
            return SceneContext(
                ego_state=make_agent_state(_tracks[_sdc, step], AgentType.VEHICLE),
                agent_states=agents,
                map_features=_maps,
                timestamps=jnp.array([0.0]),
            )

        scene0 = scene_at(0)
        if demo_scene is None:
            demo_scene = scene0
        frame = scene0.ego_state
        input_grid = rasterizer.rasterize(scene0)
        occ_frames = []
        flow_frames = []
        for k in range(HORIZON):
            s_now = scene_at((k + 1) * WAYPOINT_STRIDE)
            s_prev = scene_at(k * WAYPOINT_STRIDE)
            occ_frames.append(
                jnp.minimum(rasterizer.rasterize(s_now, frame_ego=frame).occupancy, 1.0)
            )
            flow_frames.append(rasterizer.rasterize_backward_flow(s_now, s_prev, frame_ego=frame))

        training_data.append(
            {
                "occupancy": input_grid.occupancy,
                "flow": input_grid.flow,
                "map_features": input_grid.map_features,
                "target_occupancy": jnp.transpose(jnp.stack(occ_frames), (0, 3, 1, 2))[None],
                "target_flow": jnp.stack(flow_frames)[None],
            }
        )
        if len(training_data) >= NUM_SCENARIOS:
            break

    if demo_scene is None:
        raise RuntimeError("No qualifying WOD scenarios found")
    return training_data, demo_scene
```

### Step 2: Convert backward flow to forward ego velocity for continuity loss

Map backward grid-cell displacement `(dc, dr)` into forward ego-frame `(vx, vy)`
in `m/s` before passing to `FlowConsistencyLoss.compute()`.


```python
def backward_cells_to_ego_velocity(
    backward_flow: jax.Array, *, cell_size_m: float, dt: float
) -> jax.Array:
    """Convert backward grid-cell flow ``(dc, dr)`` to forward ego velocity ``(vx, vy)`` in m/s."""
    scale = cell_size_m / dt
    return jnp.stack([backward_flow[..., 1] * scale, backward_flow[..., 0] * scale], axis=-1)
```

## Results

### Trained occupancy grids, continuity residual, and resolution independence

Running `main()` trains `OccupancyFlowModel` for `TRAIN_STEPS` iterations on
real WOD scenes, plots input vs target vs predicted occupancy, computes the
frame-consistent `FlowConsistencyLoss`, and verifies resolution independence at
`64x64` and `128x128`.


```python
def main() -> dict[str, float]:
    """Train OccupancyFlowModel on real WOD scenes and check resolution independence."""
    training_data, demo_scene = load_and_rasterize_scenarios()
    print(f"Prepared {len(training_data)} rasterized scenarios at {GRID_RES}x{GRID_RES}")

    model_config = OccupancyFlowConfig(
        grid_resolution=GRID_RES,
        grid_size_m=GRID_SIZE_M,
        temporal_horizon=HORIZON,
        hidden_channels=16,
        modes_per_scale=(8, 4, 2),
        num_layers_per_scale=(1, 1, 1),
    )
    model = create_occupancy_flow_model(model_config, nnx.Rngs(params=jax.random.key(0)))
    optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
    continuity = FlowConsistencyLoss(
        FlowConsistencyLossConfig(weight=0.1, dt=WAYPOINT_DT, cell_size_m=model_config.cell_size_m)
    )

    @nnx.jit
    def train_step(
        model_: OccupancyFlowModel,
        optimizer_: nnx.Optimizer[OccupancyFlowModel],
        occ: jax.Array,
        flow: jax.Array,
        map_feats: jax.Array,
        target_occ: jax.Array,
        target_flow: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        def loss_fn(m: OccupancyFlowModel) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
            pred = m(OccupancyGrid(occupancy=occ, flow=flow, map_features=map_feats))
            xe = optax.sigmoid_binary_cross_entropy(pred.occupancy_logits, target_occ)
            occ_loss = jnp.sum(xe) * 1000.0 / (GRID_RES * GRID_RES) / xe.shape[1] / xe.shape[2]
            flow_exists = (
                jnp.linalg.norm(target_flow, axis=-1, keepdims=True) > _FLOW_EXISTS_THRESHOLD
            ).astype(jnp.float32)
            flow_loss = jnp.sum(jnp.abs(pred.flow - target_flow) * flow_exists) / (
                jnp.sum(flow_exists) + 1.0
            )
            ego_vel = backward_cells_to_ego_velocity(
                pred.flow, cell_size_m=model_config.cell_size_m, dt=WAYPOINT_DT
            )
            cont_loss = continuity.compute(
                OccupancyGridPrediction(occupancy=pred.occupancy, flow=ego_vel)
            )
            return occ_loss + flow_loss + cont_loss, (occ_loss, flow_loss)

        (loss, (occ_l, flow_l)), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model_)
        optimizer_.update(model_, grads)
        return loss, occ_l, flow_l

    last_loss = 0.0
    for step in range(TRAIN_STEPS):
        d = training_data[step % len(training_data)]
        loss, occ_l, flow_l = train_step(
            model,
            optimizer,
            d["occupancy"],
            d["flow"],
            d["map_features"],
            d["target_occupancy"],
            d["target_flow"],
        )
        last_loss = float(loss)
        if step % 8 == 0 or step == TRAIN_STEPS - 1:
            print(
                f"step {step:2d} | total={last_loss:.4f} | "
                f"occ_xe={float(occ_l):.4f} | flow_l1={float(flow_l):.4f}"
            )

    data0 = training_data[0]
    grid0 = OccupancyGrid(
        occupancy=data0["occupancy"], flow=data0["flow"], map_features=data0["map_features"]
    )
    pred0 = model(grid0)
    ego_vel0 = backward_cells_to_ego_velocity(
        pred0.flow, cell_size_m=model_config.cell_size_m, dt=WAYPOINT_DT
    )
    phys_loss = float(
        continuity.compute(OccupancyGridPrediction(occupancy=pred0.occupancy, flow=ego_vel0))
    )
    print(f"Frame-consistent FlowConsistencyLoss: {phys_loss:.6f}")

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5))
    axes[0].imshow(jnp.sum(grid0.occupancy, axis=-1), cmap="magma")
    axes[0].set_title("Input (t=0)")
    axes[1].imshow(data0["target_occupancy"][0, 0].sum(axis=0), cmap="magma")
    axes[1].set_title("GT (t=+1s)")
    axes[2].imshow(pred0.occupancy[0, 0].sum(axis=0), cmap="magma")
    axes[2].set_title("Predicted (t=+1s)")
    axes[3].imshow(pred0.occupancy[0, -1].sum(axis=0), cmap="magma")
    axes[3].set_title(f"Predicted (t=+{HORIZON}s)")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    plt.show()
    plt.close(fig)

    print("Resolution independence check:")
    for res in (64, 128):
        cfg = OccupancyFlowConfig(
            grid_resolution=res,
            grid_size_m=GRID_SIZE_M,
            modes_per_scale=(8, 4, 2),
            num_layers_per_scale=(1, 1, 1),
            hidden_channels=16,
            use_gradient_checkpointing=False,
        )
        m = create_occupancy_flow_model(cfg, nnx.Rngs(params=jax.random.key(0)))
        g = SceneRasterizer(
            RasterizerConfig(grid_resolution=res, grid_size_m=GRID_SIZE_M)
        ).rasterize(demo_scene)
        p = m(g)
        print(f"  {res}x{res}: occupancy={p.occupancy.shape}, flow={p.flow.shape}")

    return {"final_loss": last_loss, "continuity_loss": phys_loss}


if __name__ == "__main__":
    main()
```

    Prepared 3 rasterized scenarios at 64x64
    step  0 | total=694.7343 | occ_xe=692.9529 | flow_l1=1.7809
    step  8 | total=653.0402 | occ_xe=651.9654 | flow_l1=1.0728
    step 16 | total=604.3429 | occ_xe=602.5543 | flow_l1=1.7860
    step 23 | total=564.0388 | occ_xe=562.9233 | flow_l1=1.1121
    Frame-consistent FlowConsistencyLoss: 0.000771



    
![png](occupancy_flow_files/occupancy_flow_11_1.png)
    


    Resolution independence check:
      64x64: occupancy=(1, 8, 3, 64, 64), flow=(1, 8, 64, 64, 2)
      128x128: occupancy=(1, 8, 3, 128, 128), flow=(1, 8, 128, 128, 2)


## Next Steps

### Experiments to Try

1. Scale `grid_resolution=128`, `hidden_channels=32`, and `TRAIN_STEPS=800` on GPU.
2. Sweep `FlowConsistencyLossConfig(weight=...)` to trade occupancy sharpness for conservation.

- [Physics-Informed Training](../models/physics_informed_training.md): trajectory kinematic loss
- [WOD Motion Metrics](../evaluation/wod_metrics.md): trajectory evaluation benchmarks

<!-- substrax-notebooks: {"page": {"body": "324207f3148525c4963dac29f5c1aee80bbb6e0618e0a508398c0ba60ccfbb92", "figures": {"occupancy_flow_files/occupancy_flow_11_1.png": "c82a5b20f9304c2102f8ba79f3315fd43eb63afa1b8512ed80736dbd343e2181"}, "record": "e3c2f0474a756c547d092e3fb23c4ffe592929c2fab89b162a21112e8777a996"}, "provenance": {"device": "1 cpu", "outputs": [[], [], [], ["text", "figure", "text"]], "seconds": 15.5, "sha256": "07553b6bc583c9cda459ca248c7b66a9c56b49c9d5c980a13e2a4f5b82ad6235", "source": "examples/advanced/occupancy_flow.py", "versions": {"diffav": "0.1.2", "jax": "0.11.1", "python": "3.12.14", "substrax": "0.1.45"}}} -->
