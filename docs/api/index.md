# API Reference

Complete API documentation for all DiffAV modules, auto-generated from
source code docstrings.

## Module Groups

| Section | Description |
|---------|-------------|
| [Core](#core) | Domain types, constants, and shared configuration validators |
| [Data](#data) | WOD ingestion, tokenization, parsing, and format conversion |
| [Models](#models) | Trajectory diffusion model, trainer, and checkpointing |
| [Planners](#planners) | Closed-loop ego planners, CBF-QP safety shield, and RCPS-calibrated MRM guard |
| [Physics](#physics) | Kinematic constraints and physics-informed loss functions |
| [Alignment](#alignment) | Reward functions, preference construction, DPO fine-tuning, and steering |
| [Evaluation](#evaluation) | Motion metrics, realism metametric, runner, and dashboard |
| [Occupancy](#occupancy) | FNO occupancy flow model, rasterizer, and continuity losses |
| [Sensor](#sensor) | Differentiable LiDAR, NeRF rendering, and weather augmentation |
| [Adapters](#adapters) | Dataset-to-`DrivingSceneBatch` converters and optional format readers |
| [SDK](#sdk) | `ScenarioMiner` high-level entry point and its configuration |

## How It Works

API pages use the `:::` directive to auto-generate documentation from Python
docstrings:

```markdown
::: diffav.data.tokenizer
```

This pulls class signatures, method documentation, type annotations, and
inheritance hierarchies directly from the source code. Google-style docstrings
are parsed automatically.

---

## Core

Domain types, constants, and shared configuration validators.

| Module | Description |
|--------|-------------|
| [types](core/types.md) | Immutable domain types: `AgentState`, `SceneContext`, `MapFeature`, and `StrEnum` vocabularies |
| [scene](core/scene.md) | Dataset-agnostic 3D `DrivingSceneBatch` PyTree IR in FLU / RDF / `wxyz` frames |
| [masks](core/masks.md) | PyTree `SceneMaskBundle` for agent, step, evaluation, and scene-token validity |
| [stl](core/stl.md) | Parallel masked Signal Temporal Logic quantitative robustness operators |
| [config](core/config.md) | Shared configuration field validators |
| [constants](core/constants.md) | WOD/WOSAC constants, scenario-dict keys, and estimator configs |
| [geometry](core/geometry.md) | Signed road-edge distance, `RoadEdges`, rounded-OBB/capsule signed clearances, collision penalties, and guarded 3rd-order Frenet conversions |
| [training_utils](core/training_utils.md) | NaN-safe gradient filtering |

## Data

WOD data ingestion, differentiable scene tokenization, and format conversion.

| Module | Description |
|--------|-------------|
| [wod_source](data/wod_source.md) | `DataSourceModule` for Waymo Open Dataset TFRecords (eager and streaming modes) |
| [tokenizer](data/tokenizer.md) | `SceneTokenizer` — capability-negotiated multi-modal embedding pipeline |
| [encoders](data/encoders.md) | Modality encoders: agent, map, ego, LiDAR, camera, and cross-modal fusion |
| [operators](data/operators.md) | `AgentNormalizationOperator`, `MapCroppingOperator`, `TemporalStackingOperator` |
| [parsers](data/parsers.md) | Raw WOD dict to typed domain object parsers |
| [converters](data/converters.md) | JAX / WOD submission format converters |

## Models

Trajectory generation models, physics-informed training loop, and checkpointing.

| Module | Description |
|--------|-------------|
| [trajectory_diffusion](models/trajectory_diffusion.md) | `TrajectoryDiffusionModel` — DDPM with FactorizedSceneBackbone |
| [trajectory_flow](models/trajectory_flow.md) | `TrajectoryFlowModel` — conditional flow matching with FactorizedSceneBackbone |
| [factorized_backbone](models/factorized_backbone.md) | `FactorizedSceneBackbone` — factorized temporal + social backbone for trajectory diffusion |
| [trainer](models/trainer.md) | `TrajectoryTrainer` — physics-informed training loop with adaptive weighting |
| [checkpointing](models/checkpointing.md) | `DiffAVCheckpointManager` — `substrax` format-3 model state persistence |

## Planners

Pure-JAX closed-loop ego planners, safety filters, and risk-controlled minimum-risk maneuver guards.

| Module | Description |
|--------|-------------|
| [protocol](planners/protocol.md) | `ClosedLoopPlanner`, `PlannerObservation`, `PlannerAction`, kinematic bicycle rollout, and Pure-Pursuit tracking |
| [idm](planners/idm.md) | `IDMRoutePlanner` — Intelligent Driver Model longitudinal control with Pure-Pursuit path tracking |
| [pdm_closed](planners/pdm_closed.md) | `PDMClosedPlanner` — multi-proposal lateral/longitudinal planner with differentiable rollout scoring |
| [mpc_shield](planners/mpc_shield.md) | `DifferentiableMPCShieldPlanner`, multi-obstacle slack-lifted `cbf_qp_safety_filter`, `solve_piecewise_jerk_speed_qp`, and `SelectiveMRMGuard` (RCPS and CRC) |
| [se2_smoother](planners/se2_smoother.md) | `smooth_se2_trajectory`, `SE2SmootherConfig`, `SE2SmootherResult` — on-manifold `SE(2)` trajectory smoothing via `opifex` Lie groups and Levenberg-Marquardt |

## Physics

Kinematic vehicle constraints and composite physics-informed loss functions.

| Module | Description |
|--------|-------------|
| [kinematics](physics/kinematics.md) | `BicycleModelConstraint`, `AckermanSteeringConstraint` — differentiable vehicle dynamics |
| [losses](physics/losses.md) | `DiffAVPhysicsLoss` — adaptive-weighted kinematic + collision + boundary penalties |

## Alignment

Safety reward functions, DPO preference construction, and trajectory alignment training.

| Module | Description |
|--------|-------------|
| [rewards](alignment/rewards.md) | `CollisionReward`, `KinematicReward`, `BoundaryReward`, `ComfortReward`, `SafetyReward` |
| [preferences](alignment/preferences.md) | `PreferencePairBuilder`, `PreferenceBatch` — ranked pair construction for DPO |
| [dpo_trainer](alignment/dpo_trainer.md) | `DPOAlignmentTrainer` — Diffusion-DPO with Monte Carlo log-probability estimation |
| [flow_grpo_steering](alignment/flow_grpo_steering.md) | `FlowGRPOSteeringTrainer` — compiled online Flow-GRPO scenario steering |
| [scenario_steering](alignment/scenario_steering.md) | `ScenarioSteeringTrainer` — ranked-DPO steering toward a target scenario type |
| [steering_spine](alignment/steering_spine.md) | `sample_and_score`, `build_steering_pairs` — shared candidate scoring and gating |
| [weight_soup](alignment/weight_soup.md) | `make_weight_soup`, `make_rewarded_soup`, `simplex_grid` — 2-way and N-model parameter interpolation |

## Evaluation

Motion metrics, WOSAC-style realism scoring, batch orchestration, and reporting.

| Module | Description |
|--------|-------------|
| [metrics](evaluation/metrics.md) | ADE/FDE/miss-rate functions, `MotionMetrics`, `SimAgentMetrics` |
| [estimators](evaluation/estimators.md) | WOSAC histogram/Bernoulli log-likelihood estimators |
| [wosac_metametric](evaluation/wosac_metametric.md) | `WosacMetametric` — per-feature realism scoring vs the 2025 config |
| [wosac_oracle](evaluation/wosac_oracle.md) | Hermetic subprocess oracle protocol for external WOSAC verification |
| [promotion](evaluation/promotion.md) | `evaluate_candidate_promotion`, `BinaryGuardrailSpec`, `ContinuousMetricSpec` — paired statistical promotion and rollback gates |
| [runner](evaluation/runner.md) | `EvaluationRunner` and the `TrajectorySampler` model seam |
| [dashboard](evaluation/dashboard.md) | `MetricsDashboard` — CSV/HTML table export via calibrax |

## Occupancy

Fourier Neural Operator occupancy flow prediction.

| Module | Description |
|--------|-------------|
| [flow_model](occupancy/flow_model.md) | `OccupancyFlowModel` — multi-scale FNO with validated config coupling |
| [rasterizer](occupancy/rasterizer.md) | `SceneRasterizer` — vectorized agent/map rasterization to grids |
| [losses](occupancy/losses.md) | `FlowConsistencyLoss` — continuity-equation residual on interior cells |

## Sensor

Differentiable sensor simulation for perception testing.

| Module | Description |
|--------|-------------|
| [lidar](sensor/lidar.md) | `LiDARRayCaster` — differentiable spherical ray marching |
| [nerf_renderer](sensor/nerf_renderer.md) | `NeRFRenderer` — camera-relative neural rendering |
| [weather](sensor/weather.md) | Rain/fog/glare augmentation operators (datarax `ModalityOperator`) |

## Adapters

Dataset converters into `DrivingSceneBatch` and optional format readers.

| Module | Description |
|--------|-------------|
| [wod](adapters/wod.md) | `wod_dict_to_driving_scene_batch` and optional `diffav[wod]` TensorFlow converter |

## SDK

The high-level public entry point.

| Module | Description |
|--------|-------------|
| [scenario_miner](api/scenario_miner.md) | `ScenarioMiner` — generate, steer, evaluate, and adversarially search |
| [map_conditioned](api/map_conditioned.md) | `MapConditionedTrajectoryModel` — end-to-end map tokenization and cross-attended diffusion |
| [config](api/config.md) | `MinerConfig`, `Scenario`, `FailureCase` containers |
