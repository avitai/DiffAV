# Core Concepts

DiffAV is built around immutable JAX PyTree containers, consumer-side protocols,
differentiable formal specifications, and integration with the Avitai JAX stack.

## Domain Types & Scene Intermediate Representation

All data containers are frozen dataclasses with `slots=True` and `kw_only=True`
for safety and predictable PyTree behavior.

### High-Level Domain Types (`diffav.core.types`)

- **`AgentState`**: Single traffic participant snapshot (`position`, `heading`,
  `velocity`, `acceleration`, `agent_type` in `VEHICLE | PEDESTRIAN | CYCLIST`).
- **`SceneContext`**: Scene snapshot combining `ego_state`, `agent_states`,
  `map_features` (`MapFeature` polylines), and `timestamps`.
- **`TrajectoryPrediction`**: Predicted future trajectories of shape
  `(num_agents, future_steps, 4)` (`[x, y, heading, velocity]`) paired with `agent_ids`.

### Dataset-Agnostic 3D FLU IR (`diffav.core.scene`)

For dataset-independent modeling and closed-loop simulation, `DrivingSceneBatch`
standardizes coordinate conventions as a JAX PyTree:

- **World & ego frame**: right-handed **FLU** (`+x` forward, `+y` left, `+z` up) in metres.
- **Camera optical frame**: right-handed OpenCV **RDF** (`flu_to_rdf` / `rdf_to_flu`, `det = +1`).
- **Orientation**: scalar-first unit quaternions `wxyz` (`yaw_to_quaternion_wxyz` /
  `quaternion_wxyz_to_yaw`) alongside smooth `(sin_yaw, cos_yaw)` channels.
- **Canonical 11-channel agent kinematics**: `AGENT_KINEMATIC_CHANNELS`
  (`x, y, z, sin_yaw, cos_yaw, vx, vy, vz, ax, ay, yaw_rate`).

Dataset converters (such as `diffav.adapters.wod.wod_dict_to_driving_scene_batch`)
translate dataset-specific records into `DrivingSceneBatch`.

### Validity Masks (`diffav.core.masks`)

- **`SceneMaskBundle`**: PyTree dataclass carrying `agent_valid`, `step_valid`,
  optional `evaluated_mask`, and optional `scene_token_valid`, with derived
  `transition_valid`, `pair_step_valid`, and `active_evaluated_agents` views.
- **`to_bool_mask`**: IEEE-754-safe boolean coercion compatible with
  `jax.numpy_dtype_promotion("strict")` and `jax.debug_nans(True)` — passes boolean
  arrays through unchanged and maps `0`, negative values, `-inf`, and `NaN` to `False`.

### Signal Temporal Logic (`diffav.core.stl`)

`STLFormula` (`Predicate`, `Negation`, `And`, `Or`, `Always`, `Eventually`, `Until`,
`Implies`) evaluates parallel masked quantitative robustness over finite discrete-time
traces using exact (`"true"`) or smooth (`"logsumexp"`, `"softmax"`) reductions with
double-`where` gradient isolation.

## Consumer-Side Protocols

DiffAV defines protocols next to their consumers so models and planners swap without
inheritance:

- **`diffav.evaluation.TrajectorySampler`**: Any object exposing
  `sample(scene_context, *, key) -> TrajectoryPrediction`. Both
  `TrajectoryDiffusionModel` and `TrajectoryFlowModel` satisfy it structurally
  (and `MapConditionedTrajectoryModel` satisfies `MapConditionedSampler`).
- **`diffav.planners.ClosedLoopPlanner`**: Any pure-JAX planner implementing
  `plan(obs: PlannerObservation) -> PlannerAction`. Implemented by `IDMRoutePlanner`,
  `PDMClosedPlanner`, and `DifferentiableMPCShieldPlanner`.

```mermaid
graph LR
    A[SceneContext / DrivingSceneBatch] --> B(SceneTokenizer)
    B --> C[scene embeddings]
    C --> D(TrajectorySampler)
    D --> E[TrajectoryPrediction]
    E --> F(EvaluationRunner / WosacMetametric)
    F --> G[MetricsReport / Promotion Gate]
```

## datarax Integration

`WODSource` extends datarax's `DataSourceModule` with zero runtime TensorFlow
dependency, reading TFRecord frames via `datarax.sources.iter_tfrecord_records`
(with C-accelerated Castagnoli CRC32C verification) and NumPy wire decoding:

- **Config**: `WODSourceConfig` extends `StructuralConfig` (frozen, validated).
- **Iterator**: Yields datarax `Element` objects with `data`, `state`, and `metadata`.
- **Modes**: `"eager"` (load all scenarios into memory at init) or `"streaming"`
  (lazy bounded-prefetch iteration for large training splits).
- **Ecosystem**: Composes directly with `datarax.Pipeline`, `SceneTokenizer`,
  and device prefetching.

```python
import os

from dotenv import load_dotenv

from diffav.data.wod_source import WODSource, WODSourceConfig

load_dotenv()

config = WODSourceConfig(
    wod_path=os.environ["WOD_MOTION_TFRECORD_PATH"],
    split="val",
    mode="eager",
)
source = WODSource(config)

for element in source:
    raw_scenario = element.data
    scenario_id = element.metadata["scenario_id"]
    break
```

## Configuration

Each module owns its frozen configuration dataclass next to the code it configures,
validating inputs in `__post_init__` via `diffav.core.config` (`validate_positive`,
`validate_non_negative`, `validate_positive_int`, `validate_transformer_fields`):

| Config | Module | Purpose |
|---|---|---|
| `WODSourceConfig` | `data.wod_source` | WOD path, split, eager/streaming mode |
| `TokenizerConfig` | `data.tokenizer` | Modality negotiation modes and budgets |
| `TrajectoryDiffusionConfig` | `models.trajectory_diffusion` | Backbone size, DDPM/DDIM schedule, normalization |
| `TrajectoryFlowConfig` | `models.trajectory_flow` | Backbone size, ODE solver, flow coupling |
| `TrainerConfig` | `models.trainer` | Learning rate, physics weight, stability policy |
| `IDMConfig` / `PDMClosedConfig` / `MPCShieldPlannerConfig` | `planners.{idm,pdm_closed,mpc_shield}` | Closed-loop planner, speed/CBF QP, and MRM guard |
| `SE2SmootherConfig` | `planners.se2_smoother` | On-manifold `SE(2)` Lie-group smoothing weights |
| `DPOAlignmentConfig` / `FlowGRPOSteeringConfig` | `alignment.{dpo_trainer,flow_grpo_steering}` | Offline Diffusion-DPO and online Flow-GRPO steering |
| `BinaryGuardrailSpec` / `ContinuousMetricSpec` | `evaluation.promotion` | Paired non-inferiority & bootstrap promotion gates |
| `MinerConfig` | `api.config` | High-level `ScenarioMiner` SDK entry-point settings |
