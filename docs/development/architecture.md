# Architecture

DiffAV is structured as a modular evaluation pipeline for autonomous driving,
built on the JAX ecosystem with integration across five sister repositories.

## High-Level Architecture

```mermaid
graph TB
    subgraph "Data Ingestion"
        WOD[WOD TFRecords] --> WS[WODSource]
        WS --> P[Parsers]
        P --> SC[SceneContext]
    end

    subgraph "Tokenization"
        SC --> ST[SceneTokenizer]
        ST --> TS[scene embedding dict]
    end

    subgraph "Generation"
        TS --> TG[TrajectoryDiffusionModel]
        TG --> TP[TrajectoryPrediction]
    end

    subgraph "Validation & Evaluation"
        TP --> PV[DiffAVPhysicsLoss]
        PV --> VR[loss components]
        TP --> EV[EvaluationRunner]
        EV --> MR[MetricsReport]
    end

    subgraph "Output"
        TP --> CV[Converters]
        CV --> SUB[WOD Submission]
    end
```

### Trajectory model architecture

The `TrajectoryDiffusionModel` node above is backed by a factorized design.
The denoiser is a `FactorizedSceneBackbone` that interleaves separate temporal
and social attention blocks, configured by `num_blocks`, `num_temporal_layers`,
and `num_social_layers`. Map conditioning is applied through adaLN-gated
cross-attention to scene tokens, enabled by `use_map_cross_attention`, with
`MapConditionedTrajectoryModel` serving as the map-conditioned entrypoint.
Diffusion is performed in per-agent local frames: the denoiser predicts in each
agent's own local frame, with one context row per agent.

## Module Dependency Graph

```mermaid
graph LR
    subgraph "diffav"
        core[core.types<br/>core.constants<br/>core.config<br/>core.geometry]
        data[data.wod_source<br/>data.parsers<br/>data.encoders]
        models[models]
        planners[planners]
        physics[physics]
        alignment[alignment]
        evaluation[evaluation]
        occupancy[occupancy]
        sensor[sensor]
        adapters[adapters]
        api[api]
    end

    subgraph "Sister Repos"
        substrax[substrax<br/>Optimizers, math, checkpoints]
        datarax[datarax<br/>DataSourceModule, TFRecord<br/>operators]
        artifex[artifex<br/>Noise schedules, DPO]
        opifex[opifex<br/>QP solvers, conformal, physics]
        calibrax[calibrax<br/>Metrics, statistics, reporting]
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
    planners --> substrax
    physics --> core
    physics --> opifex
    physics --> substrax
    alignment --> core
    alignment --> models
    alignment --> physics
    alignment --> artifex
    evaluation --> core
    evaluation --> physics
    evaluation --> calibrax
    occupancy --> core
    occupancy --> opifex
    sensor --> core
    sensor --> datarax
    sensor --> opifex
    adapters --> core
    api --> alignment
    api --> models
    api --> planners
    api --> substrax
```

## Design Principles

### Consumer-Side Decoupling

The one seam where the pipeline consumes an abstract model — the evaluation
runner — is typed by the `TrajectorySampler` protocol defined next to its
consumer in `evaluation.runner`. Any object with a matching `sample` method
can be evaluated, which enables:

- Swapping model architectures without changing evaluation code
- Testing with lightweight stub samplers
- No speculative interfaces: abstractions exist only where consumed

### Immutable Data Flow

All domain types are frozen dataclasses. Data flows through the pipeline as
immutable snapshots, enabling:

- Safe concurrent processing
- Reproducible pipeline runs
- Clear ownership semantics

### Zero-TensorFlow Core and Optional Dataset Adapters

Core `diffav` has zero runtime TensorFlow dependency: `WODSource` reads
TFRecord frames directly through `datarax.sources.iter_tfrecord_records`
(with C-accelerated Castagnoli CRC32C verification and transparent GZIP
decompression) and decodes `Example` wire records in NumPy, while
dataset-specific translations into the 3D FLU `DrivingSceneBatch` intermediate
representation live under `diffav.adapters`. An optional TensorFlow `tf.data`
converter is isolated in `diffav.adapters.wod.tf_converter` under the
`diffav[wod]` extra.

### datarax Integration

`WODSource` extends `DataSourceModule` from datarax, following the
`TFDSEagerSource`/`TFDSStreamingSource` pattern:

- Standard `Element` iteration (data + state + metadata)
- Two loading modes: eager (all-at-init) and streaming (lazy prefetch)
- TFRecord parsing with Waymax-compatible temporal aggregation
- `StructuralConfig` validation pattern
- Compatibility with datarax batchers, operators, and the pipeline API
