# Architecture

DiffAV is structured as an 11-subpackage differentiable autonomous-driving
computation, closed-loop planning, and evaluation engine built on five companion
libraries in the Avitai JAX/Flax NNX ecosystem.

## High-Level Pipeline

```mermaid
graph TB
    subgraph "Data & Adapters"
        WOD[WOD TFRecords] --> WS[WODSource<br/>datarax CRC32C]
        WS --> P[Parsers / Adapters]
        P --> IR[SceneContext &<br/>DrivingSceneBatch 3D FLU]
    end

    subgraph "Tokenization"
        IR --> ST[SceneTokenizer<br/>segment_sum Map + EGNN]
        ST --> TS[Scene Embeddings & Masks]
    end

    subgraph "Generative World Models"
        TS --> TD[TrajectoryDiffusionModel<br/>DDPM / Strided DDIM]
        TS --> TF[TrajectoryFlowModel<br/>Flow Matching / Sinkhorn]
        TD --> TP[TrajectoryPrediction]
        TF --> TP
    end

    subgraph "Physics, STL & Alignment"
        TP --> PV[DiffAVPhysicsLoss & STLFormula]
        PV --> AL[DPO / Flow-GRPO /<br/>Guidance / Weight Soups]
        AL -. updates / guides .-> TD
        AL -. updates .-> TF
    end

    subgraph "Closed-Loop Planning & Safety"
        IR --> PL[IDM / PDM-Closed /<br/>MPC + CBF-QP + CRC/RCPS]
        PL --> SM[SE(2) Lie-Group Smoother]
    end

    subgraph "Evaluation & Promotion"
        TP --> EV[MotionMetrics / WosacMetametric /<br/>Subprocess Oracle]
        SM --> EV
        EV --> PR[Paired Promotion Gates &<br/>MetricsDashboard]
        TP --> CV[WOD Submission Converters]
    end
```

### Shared Trajectory Backbone

Both `TrajectoryDiffusionModel` and `TrajectoryFlowModel` share
`FactorizedSceneBackbone` (architecture v4), which interleaves temporal attention
(per agent across steps) and social attention (per step across agents), with
optional map cross-attention (`use_map_cross_attention=True` in
`MapConditionedTrajectoryModel`). Every attention block uses
`flax.nnx.MultiHeadAttention(..., attention_fn=flash_dot_product_attention)`,
`AdaptiveLayerNormModulation` (`SiLU -> Linear`, zero-initialized), and
`nnx.LayerNorm(..., use_fast_variance=False)` for numerical accuracy across
shifted coordinates and strict `float32` promotion.

## Module Dependency Graph

```mermaid
graph LR
    subgraph "diffav"
        core[core<br/>types, scene, masks, stl,<br/>geometry, config, constants]
        data[data<br/>wod_source, parsers, tokenizer,<br/>encoders, operators]
        models[models<br/>backbone, diffusion, flow,<br/>trainer, checkpointing]
        planners[planners<br/>protocol, idm, pdm_closed,<br/>mpc_shield, se2_smoother]
        physics[physics<br/>kinematics, losses]
        alignment[alignment<br/>rewards, preferences, dpo,<br/>flow_grpo, steering, weight_soup]
        evaluation[evaluation<br/>metrics, estimators, wosac,<br/>oracle, promotion, runner, dashboard]
        occupancy[occupancy<br/>rasterizer, flow_model, losses]
        sensor[sensor<br/>nerf_renderer, lidar, weather]
        adapters[adapters<br/>wod scene & tf converters]
        api[api<br/>scenario_miner, map_conditioned]
    end

    subgraph "Avitai Stack"
        substrax[substrax<br/>Math, scan/AD, SPMD, optim, ckpt]
        calibrax[calibrax<br/>Metrics, bootstrap/Tango, FLOPs]
        datarax[datarax<br/>DataSourceModule, TFRecord, ops]
        artifex[avitai-artifex<br/>Schedules, flow, DiT, DPO, GRPO]
        opifex[opifex<br/>QP, LM/SE(2), conformal, FNO]
    end

    data --> core
    data --> datarax
    data --> artifex
    models --> core
    models --> artifex
    models --> substrax
    models --> calibrax
    planners --> core
    planners --> physics
    planners --> opifex
    planners --> calibrax
    planners --> substrax
    physics --> core
    physics --> opifex
    physics --> substrax
    alignment --> core
    alignment --> models
    alignment --> physics
    alignment --> artifex
    alignment --> calibrax
    alignment --> substrax
    evaluation --> core
    evaluation --> physics
    evaluation --> calibrax
    evaluation --> substrax
    occupancy --> core
    occupancy --> opifex
    sensor --> core
    sensor --> datarax
    sensor --> opifex
    adapters --> core
    api --> alignment
    api --> models
    api --> planners
    api --> evaluation
    api --> data
    api --> substrax
```

## Enforced Layer & Acyclicity Contracts

Module boundaries are enforced statically on every commit and in CI via
`import-linter` (configured in `pyproject.toml`, verified by `lint-imports`):

1. **6-level top-down `layers` contract** (highest to lowest):
   `api` -> `adapters` -> `alignment | evaluation` -> `models | planners` ->
   `data | occupancy | physics | sensor` -> `core`.
2. **4 domain-isolation `forbidden` contracts**:
   - `planners` may not import `data`, `models`, `occupancy`, or `sensor`.
   - `evaluation` may not import `data`, `models`, `occupancy`, or `sensor`.
   - `models` may not import `data`.
   - `alignment` may not import `data`.
3. **Sibling acyclicity (`acyclic_siblings`)**: no import cycles between sibling
   packages anywhere under `diffav`.

## Design Principles

### Consumer-Side Decoupling

Abstractions live next to their consumers:

- `diffav.evaluation.TrajectorySampler` decouples evaluation from concrete model
  classes (`TrajectoryDiffusionModel`, `TrajectoryFlowModel`, or lightweight stubs).
- `diffav.planners.ClosedLoopPlanner` decouples closed-loop evaluation and safety
  testing from concrete planner implementations (`IDMRoutePlanner`,
  `PDMClosedPlanner`, `DifferentiableMPCShieldPlanner`).

### Immutable Data Flow & Double-Where Gradient Safety

All domain containers are frozen dataclasses (`slots=True`, `kw_only=True`) and
JAX PyTrees where traced. Masked reductions isolate invalid or `NaN`-padded entries
before arithmetic (`double-where`) and coerce masks via `diffav.core.masks.to_bool_mask`
so reverse-mode AD and `jax.numpy_dtype_promotion("strict")` stay finite and clean.

### Zero-TensorFlow Core and Optional Dataset Adapters

Core `diffav` has zero runtime TensorFlow dependency: `WODSource` reads TFRecord
frames directly through `datarax.sources.iter_tfrecord_records` (with C-accelerated
Castagnoli CRC32C verification and transparent GZIP decompression) and decodes
`Example` wire records in NumPy. Dataset-specific translations into the 3D FLU
`DrivingSceneBatch` intermediate representation live under `diffav.adapters`, and
the optional TensorFlow `tf.data` reader is isolated in
`diffav.adapters.wod.tf_converter` behind `diffav[wod]`.
