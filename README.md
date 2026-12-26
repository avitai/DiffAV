# DiffAV

[![CI](https://github.com/avitai/DiffAV/actions/workflows/ci.yml/badge.svg)](https://github.com/avitai/DiffAV/actions/workflows/ci.yml)
[![Docs](https://readthedocs.org/projects/diffav/badge/?version=latest)](https://diffav.readthedocs.io/en/latest/)
[![PyPI](https://img.shields.io/pypi/v/diffav.svg)](https://pypi.org/project/diffav/)
[![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.13-blue)](https://www.python.org/)
[![JAX](https://img.shields.io/badge/JAX-0.12-green)](https://github.com/jax-ml/jax)
[![Flax](https://img.shields.io/badge/Flax-NNX-orange)](https://github.com/google/flax)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v2.json)](https://github.com/astral-sh/uv)
[![License](https://img.shields.io/badge/License-MIT-yellow)](https://github.com/avitai/DiffAV/blob/main/LICENSE)

**Physics-informed, RL-aligned autonomous driving computation, closed-loop planning, and evaluation engine in JAX and Flax NNX.**

[Documentation](https://diffav.readthedocs.io/en/latest/) | [Examples](https://diffav.readthedocs.io/en/latest/examples/) | [Changelog](https://github.com/avitai/DiffAV/blob/main/CHANGELOG.md) | [Issues](https://github.com/avitai/DiffAV/issues)

---

> **Research preview.** DiffAV is under active iteration toward v1.0; public APIs can change
> between releases without deprecation warnings. Pin a release or commit if you need stability,
> and do not deploy this in safety-critical production systems.
>
> | Area | Status | Current expectation |
> |------|--------|---------------------|
> | **API surface** | Evolving | Typed frozen configs and protocols across 11 subpackages; interfaces remain pre-1.0. |
> | **World-model checkpoints** | Research scale | Exercised end-to-end on real Waymo Open Dataset data (~1.6% of WOMD); not a leaderboard-tuned submission. |
> | **Verification & CI** | Blocking CI | Sharded Python 3.12 & 3.13 test suites, combined coverage, Pyright, Ruff, strict MkDocs builds, Docker smoke tests, and 6 `import-linter` contracts. |
> | **Experimental paths** | Scoped | `diffav.sensor.NeRFRenderer` is a differentiable perception-in-the-loop skeleton (not photorealistic); `scripts/export_stablehlo.py` lowers a single denoise step for portability validation. |
>
> Issues, questions, and pull requests directly steer what gets built next.

---

## Why DiffAV?

Autonomous-driving simulation stacks typically split data loading, generative traffic modeling,
ego planning, safety filtering, and statistical evaluation into disconnected, non-differentiable
tools. DiffAV composes them in a **single differentiable JAX and Flax NNX graph**:

```mermaid
flowchart LR
    DATA["Raw WOD TFRecords<br/>WODSource + DrivingSceneBatch"] --> TOK["SceneTokenizer<br/>Agents, Map (EGNN), Ego, Sensor"]
    TOK --> GEN["Generative World Models<br/>Diffusion & Flow Matching"]
    GEN --> PHYS["Physics & STL Specs<br/>Kinematics, Road Edges, OBB, STL"]
    PHYS --> ALIGN["Alignment & Steering<br/>DPO, Flow-GRPO, Guidance, Weight Soups"]
    ALIGN --> GEN
    GEN --> PLAN["Closed-Loop Ego Planners<br/>IDM, PDM-Closed, MPC/CBF-QP, CRC/RCPS, SE(2)"]
    PLAN --> EVAL["Evaluation & Promotion<br/>WOSAC Metametric, Oracle, Paired Gates"]
```

- **Zero-TensorFlow Core & Dataset-Agnostic IR**: Native CRC32C-verified TFRecord streaming via `datarax` into a standardized 3D right-handed FLU `DrivingSceneBatch` intermediate representation (`diffav.core.scene`) with PyTree `SceneMaskBundle` validity masks.
- **Dual Generative World Models**: Shared `FactorizedSceneBackbone` (temporal + social attention with `AdaptiveLayerNormModulation`, `flash_dot_product_attention`, and optional map cross-attention) powering both DDPM/DDIM diffusion (`TrajectoryDiffusionModel`, `MapConditionedTrajectoryModel`) and continuous-time optimal-transport flow matching (`TrajectoryFlowModel`).
- **Differentiable Physics & Occupancy Flow**: Bicycle-model kinematics, Ackerman steering, WOSAC signed road-edge distance, rounded-OBB pairwise clearance, adaptive physics weight scheduling, and multi-scale Fourier Neural Operator occupancy flow with continuity-equation PDE regularization.
- **Closed-Loop Planners & Certified Safety Shields**: Pure-JAX `IDMRoutePlanner`, `PDMClosedPlanner`, `DifferentiableMPCShieldPlanner` (piecewise-jerk speed QP + exact-curvature multi-obstacle CBF-QP safety filter with fail-closed MRM fallback), Conformal Risk Control / RCPS `SelectiveMRMGuard`, and on-manifold `SE(2)` Lie-group trajectory smoothing.
- **Formal Specs, RL Alignment & Weight Soups**: Parallel masked Signal Temporal Logic (STL) quantitative robustness (`diffav.core.stl`), Diffusion-DPO / SimPO (`DPOAlignmentTrainer`), compiled online `FlowGRPOSteeringTrainer`, test-time `x̂₀` reward guidance, N-model `make_rewarded_soup` Pareto sweeps, and gradient-based `ScenarioMiner.adversarial_search`.
- **Dual WOSAC Scoring & Statistical Promotion Gates**: Fast in-process JAX-native 10-feature `WosacMetametric` (histogram/Bernoulli log-likelihoods) and motion proxies, a hermetic subprocess `wosac_oracle` protocol for the official Waymo scorer, and paired Tango/McNemar + BCa bootstrap promotion/rollback gates (`diffav.evaluation.promotion`).

## Status & Results

Every pillar above is implemented and verified by automated tests, and the map-conditioned world
model and steering pipelines have been exercised on real Waymo Open Dataset Motion scenarios.
Results are reported as measured:

- **Trajectory prediction**: A map-conditioned diffusion baseline trained on ~1.6% of WOMD reaches **minADE₆ ≈ 5.6 m** on held-out validation (`tracks_to_predict`, WOMD 2 Hz, scored with in-process JAX metrics — not comparable to the official WOSAC leaderboard). The baseline is under-fit and over-dispersed (best-of-64 ≈ 2.5 m). Map conditioning is load-bearing: zeroing scene tokens degrades minADE ~8.6× (4.4 → 38 m).
- **Adversarial steering**: Test-time reward guidance on the frozen baseline steers a real scene's adversary from **7.30 m → 2.88 m** from its victim while improving off-road feasibility (0.21 → 0.08) and holding WOSAC realism (0.673 → 0.653). Map-conditioned Diffusion-DPO fine-tuning reproduces this steering behavior at training time.
- **End-to-end driver**: [`scripts/train_wod.py`](https://github.com/avitai/DiffAV/blob/main/scripts/train_wod.py) drives `MapConditionedTrajectoryModel` with warmup-cosine scheduling, EMA, and held-out validation.

## Capabilities

### Generative Trajectory Prediction (`diffav.models`)

All trajectory models operate on multi-agent futures (WOSAC convention: 11 history steps / 1.1 s conditioning 80 future steps / 8.0 s at 10 Hz, state `[x, y, heading, velocity]`):

- **Diffusion (`TrajectoryDiffusionModel`, `MapConditionedTrajectoryModel`)**: DDPM and strided DDIM sampling (including a single-rounding `ddim_eta=0.0` ODE fast path), rematerialized reverse scans for memory-bounded adversarial backpropagation, and `GuidanceSpec` test-time reward guidance in `x̂₀`-space.
- **Flow Matching (`TrajectoryFlowModel`)**: Continuous-time conditional flow matching (`euler`, `midpoint`, `rk4`) with optional Sinkhorn minibatch optimal-transport coupling, optional `x0_projection` clean-endpoint projection, and analytical ODE-to-SDE rollout windows for online Flow-GRPO steering.

### Physics Constraints & Occupancy Flow (`diffav.physics`, `diffav.occupancy`)

- **Kinematics & geometry**: Differentiable bicycle and Ackerman constraints, WOSAC signed distance to oriented road-edge polylines (with optional `chunk_size` memory bounding), rounded-OBB signed clearances, and adaptive physics-weight scheduling (`DiffAVPhysicsLoss`).
- **Occupancy flow**: Differentiable ego-centric `SceneRasterizer`, resolution-independent `OccupancyFlowModel` (`MultiScaleFourierNeuralOperator`), and interior central-difference `FlowConsistencyLoss` enforcing the continuity equation.

### Closed-Loop Planning & Safety Shields (`diffav.planners`)

- **Planners**: `ClosedLoopPlanner` protocol over `PlannerObservation` / `PlannerAction` with `IDMRoutePlanner`, `PDMClosedPlanner` (multi-proposal lateral/longitudinal rollouts with first-order actuator lag), and `DifferentiableMPCShieldPlanner`.
- **Safety & smoothing**: `solve_piecewise_jerk_speed_qp`, slack-lifted multi-obstacle `cbf_qp_safety_filter` (failing closed into MRM braking on non-convergence), `calibrate_mrm_guard` (`SelectiveMRMGuard` via exact finite-sample Conformal Risk Control or Hoeffding/Bentkus/WSR RCPS), and on-manifold `SE(2)` Lie-group trajectory smoothing (`smooth_se2_trajectory`).

### Formal Specifications, RL Alignment & Adversarial Search (`diffav.core.stl`, `diffav.alignment`, `diffav.api`)

- **STL & safety rewards**: Parallel masked quantitative Signal Temporal Logic (`Always`, `Eventually`, `Until`, `And`, `Or`, `Negation`, `Implies`) alongside `SafetyReward` (`CollisionReward`, `KinematicReward`, `BoundaryReward`, `ComfortReward`).
- **Alignment strategies**: Offline Diffusion-DPO / SimPO (`DPOAlignmentTrainer`), ranked-pair steering (`ScenarioSteeringTrainer`), compiled online `FlowGRPOSteeringTrainer` (Dr.GRPO/GRPO), test-time reward guidance, N-model `make_rewarded_soup` + `simplex_grid` Pareto sweeps, and `ScenarioMiner.adversarial_search`.

### Evaluation & Statistical Promotion (`diffav.evaluation`)

- **Motion & WOSAC metrics**: Pure-JAX `ade`, `fde`, `min_ade`, `min_fde`, `benchmark_min_ade`, `miss_rate`, `mean_average_precision`, `offroad_rate`, `MotionMetrics`, `SimAgentMetrics`, 10-feature `WosacMetametric`, and `MetricsDashboard` CSV/HTML exports.
- **External oracle & promotion gates**: Hermetic subprocess `run_wosac_oracle` interface for running the official Waymo scorer in an isolated environment, plus `evaluate_candidate_promotion` (paired Tango/McNemar binary guardrails and BCa/block bootstrap continuous metrics with Intersection-Union promotion and Holm FWER rollback).

## Architecture

DiffAV enforces a strict 6-layer dependency hierarchy, 4 domain-isolation `forbidden` contracts,
and an `acyclic_siblings` contract across all 11 subpackages via `import-linter`:

```text
src/diffav/
  core/         # Domain types, 3D FLU DrivingSceneBatch IR, SceneMaskBundle, geometry, Frenet, STL, validators
  data/         # Native CRC32C WODSource TFRecord streaming, datarax operators, multi-modal SceneTokenizer
  models/       # FactorizedSceneBackbone, TrajectoryDiffusionModel, TrajectoryFlowModel, trainer, checkpoints
  planners/     # Closed-loop ego planners (IDM, PDM-Closed, MPC/CBF-QP shield, CRC/RCPS MRM guard, SE(2) smoother)
  physics/      # Bicycle/Ackerman kinematic constraints and composite physics losses
  alignment/    # Safety & STL rewards, preference pairs, Diffusion-DPO, Flow-GRPO, steering, rewarded weight soups
  evaluation/   # Motion metrics, 10-feature WosacMetametric, subprocess oracle, promotion gates, runner, dashboard
  occupancy/    # Differentiable SceneRasterizer, MultiScaleFNO OccupancyFlowModel, continuity PDE loss
  sensor/       # Differentiable NeRF skeleton, LiDAR voxel ray caster, rain/fog/glare weather operators
  adapters/     # Dataset converters into DrivingSceneBatch and optional diffav[wod] TensorFlow reader
  api/          # Public ScenarioMiner SDK and MapConditionedTrajectoryModel training/evaluation workflows
```

### Avitai Ecosystem

DiffAV sits at the application layer of the open Avitai JAX/Flax NNX dependency chain:

```text
substrax → calibrax → datarax → avitai-artifex → opifex → diffav
```

| Package | Role | Components Used in DiffAV |
|---|---|---|
| [substrax](https://github.com/avitai/substrax) | JAX runtime, numerics & checkpoints | Singularity-safe `substrax.math`, `remat` `control_flow.scan`, `filter_custom_jvp`, `select_converged_or_fallback`, `DeviceMeshManager` & SPMD sharding, optimizers, Orbax V1 checkpoints, notebook tooling |
| [calibrax](https://github.com/avitai/calibrax) | Metrics, statistics & profiling | `average_precision`, Tango paired non-inferiority & BCa/block bootstrap (`promotion.py`), `area_under_risk_coverage`, `FlopsCounter`, `MetricsDashboard` export |
| [datarax](https://github.com/avitai/datarax) | Differentiable data pipelines | `DataSourceModule`, native CRC32C `iter_tfrecord_records`, `Pipeline`, `OperatorModule`, `CrossModalOperator`, `CompositeOperatorModule`, `ModalityOperator` |
| [avitai-artifex](https://github.com/avitai/artifex) | Generative models & RL | `NoiseSchedule`, `FlowMatchingModel`, `FlowTrainer`, `AdaptiveLayerNormModulation`, `flash_dot_product_attention`, DiT layers, `EGNNLayer`, `DPOTrainer`, `GRPOTrainer`, `PotentialGuidanceExtension`, `inference_view` |
| [opifex](https://github.com/avitai/opifex) | Scientific ML & optimization | `AdaptiveWeightScheduler`, `MultiScaleFourierNeuralOperator`, `continuity_residual_loss`, `SE2Group` & Coleman–Li `LevenbergMarquardt`, `PrimalDualQP` (`solve_qp`), RCPS/CRC conformal risk control, `StandardMLP` & `SinusoidalEmbedding` |

## Installation

```bash
# Clone and bootstrap the managed environment (auto-detects CUDA 12, Metal, or CPU)
git clone https://github.com/avitai/DiffAV.git
cd DiffAV
./setup.sh
source ./activate.sh

# Or manually with uv
uv sync --extra dev --extra test                 # CPU with dev & test tooling
uv sync --extra dev --extra test --extra cuda12  # Linux with NVIDIA GPU (CUDA 12)
uv sync --extra wod                              # Optional TensorFlow tf.data WOD converter
```

### Requirements

- Python 3.12 or 3.13
- JAX >= 0.12.1
- Flax >= 0.12.12
- Optax >= 0.2.9
- Optional: TensorFlow >= 2.20.0 via `diffav[wod]` (`WODSource` itself reads TFRecords natively without TensorFlow)
- Waymo Open Dataset access (requires [license agreement](https://waymo.com/open/)) for real WOD training/evaluation

## Quick Start

```python
import jax
from flax import nnx

from diffav.api import MinerConfig, create_scenario_miner

# Configure and create the scenario miner (model_path="" initializes random weights)
miner = create_scenario_miner(MinerConfig(), rngs=nnx.Rngs(0))

# Generate scenarios and evaluate a planner
scenarios = miner.generate(
    "unprotected_left_turn", density="high", count=16, key=jax.random.key(0)
)
report = miner.evaluate_planner(my_planner_fn, scenarios)
print(report.metric_values)  # {"ade": ..., "fde": ...}

# Search for safety-critical failure cases via gradient ascent on scene context
failures = miner.adversarial_search(my_planner_fn, budget=8, key=jax.random.key(1))
```

See the [Quick Start Guide](https://diffav.readthedocs.io/en/latest/getting-started/quickstart/) and
[Planners & Safety Guide](https://diffav.readthedocs.io/en/latest/user-guide/planners/) for WOD
loading, map-conditioned training, closed-loop MPC/CBF-QP planning, and statistical promotion gates.

## Development

DiffAV uses `uv` and enforces code quality, typing, documentation, and architecture contracts via
pre-commit hooks and GitHub Actions.

```bash
# Fast unit tests with branch coverage (default pytest addopts)
uv run --no-sync pytest

# Full suite including slow tests
uv run --no-sync pytest -m ""

# Lint, format, type check, import contracts, and all pre-commit hooks
uv run --no-sync ruff check --output-format=github
uv run --no-sync ruff format --check
uv run --no-sync pyright
uv run --no-sync lint-imports
uv run --no-sync pre-commit run --all-files
```

## License

DiffAV is licensed under the [MIT License](https://github.com/avitai/DiffAV/blob/main/LICENSE).
