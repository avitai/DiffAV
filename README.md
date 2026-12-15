# DiffAV

[![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.13-blue)](https://www.python.org/)
[![JAX](https://img.shields.io/badge/JAX-0.11-green)](https://github.com/jax-ml/jax)
[![Flax](https://img.shields.io/badge/Flax-NNX-orange)](https://github.com/google/flax)
[![License](https://img.shields.io/badge/License-MIT-yellow)](https://github.com/avitai/DiffAV/blob/main/LICENSE)

## Generative stress-testing for autonomous driving: diffusion world models, steered by physics and RL toward the scenarios that break AV stacks

*Diffusion models for autonomous vehicles*

---

> **Research preview.** The API will change while we iterate toward v1.0, so pin a version if you
> need stability, and do not put this in production yet. Results and benchmarks are reported as-is
> while training scale and trajectory quality are actively being improved.
>
> This is public this early on purpose. Issues, questions, and pull requests genuinely steer what
> gets built next, and a star tells us which layer to push on.

---

## Overview

DiffAV generates and evaluates adversarial driving scenarios to stress-test autonomous vehicle (AV) stacks. It combines generative trajectory prediction with physics constraints and reinforcement learning alignment to produce realistic yet safety-critical counterfactual scenarios, evaluated against the [Waymo Open Dataset Sim Agents Challenge (WOSAC)](https://waymo.com/open/challenges/sim-agents/) metrics.

### Why DiffAV?

- **Physics-Informed**: Bicycle model kinematics constraints ensure generated trajectories are physically plausible, with no teleporting vehicles or impossible accelerations
- **RL-Aligned**: Reinforcement learning fine-tuning steers generation toward safety-critical scenarios that expose AV stack weaknesses
- **JAX-Native**: Built entirely on JAX with Flax NNX modules for JIT compilation, automatic differentiation, and hardware acceleration
- **WOSAC-Compatible**: Computes fast in-process JAX-native trajectory and WOSAC-style proxy metrics (ADE, FDE, collision, off-road, and kinematic features) for training and iteration, alongside a hermetic subprocess oracle interface for running the official Waymo scorer in an isolated environment
- **Modular Architecture**: Clean protocol-based design with frozen dataclass configuration, which makes generative models, physics validators, and evaluation metrics easy to swap

## Status & Results

DiffAV is a working research scaffold: every pillar (diffusion and flow-matching world models, DPO/Flow-GRPO steering alignment, physics feasibility, occupancy flow, evaluation metrics) is built, and its core has been exercised on real Waymo Open Dataset data. It is not a leaderboard-tuned system, and results are reported honestly.

- **Trajectory prediction.** A map-conditioned diffusion baseline trained on real WOD reaches **minADE₆ ≈ 5.6 m** on held-out validation (`tracks_to_predict`, WOMD 2 Hz). It is scored with the JAX-native proxies above, so it is not comparable with the official WOSAC leaderboard. The model is **over-dispersed** (best-of-64 ≈ 2.5 m) and **under-fit**, trained on ~1.6% of WOMD. The map is load-bearing: zeroing the scene tokens degrades minADE ~8.6× (4.4 → 38 m).
- **Adversarial steering (the differentiator).** Test-time reward guidance on the frozen baseline steers a real scene's adversary from **7.30 m → 2.88 m** from its victim while *improving* off-road feasibility (0.21 → 0.08) and holding WOSAC realism (0.673 → 0.653). A map-conditioned Diffusion-DPO fine-tune reproduces this at training time.
- **Flow matching & Flow-GRPO.** Continuous-time flow matching (`TrajectoryFlowModel`, composing `FactorizedSceneBackbone` with `artifex` `FlowMatchingModel`) and online Flow-GRPO scenario steering (`FlowGRPOSteeringTrainer` in `flow_grpo_steering.py`, composing `artifex` `GRPOTrainer` with Dr.GRPO advantage estimation) are implemented and wired into `ScenarioMiner` (`SteeringStrategy.FLOW_GRPO`), alongside strided DDIM sampling on `TrajectoryDiffusionModel`.
- **Roadmap.** Close the trajectory-quality gap on real WOD (scale up, fix over-dispersion), run full-scale WOD Flow-GRPO training, and submit to the persistent WOSAC leaderboard.

The map-conditioned model (`MapConditionedTrajectoryModel`) and its trainer are driven end-to-end by [`scripts/train_wod.py`](https://github.com/avitai/DiffAV/blob/main/scripts/train_wod.py), with a warmup-cosine schedule, EMA, and held-out validation.

## Design

### Generative Trajectory Prediction

DiffAV models multi-agent future trajectories conditioned on scene context (ego state, surrounding agents, HD map features). Two generative backbones are implemented:

- **Diffusion Models (`TrajectoryDiffusionModel`)**: iterative DDPM denoising and strided DDIM sampling for multi-modal trajectory distributions
- **Flow Matching (`TrajectoryFlowModel`)**: continuous-time Rectified Flow / Conditional Flow Matching composing `FactorizedSceneBackbone` with `artifex` `FlowMatchingModel` and optional entropic Sinkhorn minibatch optimal-transport coupling

The protocol-based design leaves room for additional families (such as normalizing flows and score-based models) that are not yet implemented.

All models predict in the WOSAC state space: 11 history steps (1.1s) conditioning 80 future steps (8.0s) at 10Hz, with state dimension (x, y, heading, velocity).

### Physics Constraints

Generated trajectories pass through a differentiable physics validation layer based on the bicycle kinematic model. Constraints include maximum acceleration, curvature bounds, and collision detection. Physics violations feed back as a loss term during training, ensuring the generator learns to produce plausible trajectories without post-hoc rejection sampling.

### Adversarial Alignment

An RL fine-tuning stage (Diffusion-DPO and online Flow-GRPO via `flow_grpo_steering.py`) optimizes the generator to produce scenarios that are simultaneously realistic (high WOSAC scores) and challenging (expose planning failures). This closes the loop between generation quality and safety-critical scenario discovery.

## Architecture

```
src/diffav/
  core/         # Domain types, 3D FLU DrivingSceneBatch IR, Frenet math, masks, STL
  data/         # Datarax CRC32C TFRecord streaming and multi-modal scene tokenization
  models/       # Trajectory prediction models (diffusion with DDIM, continuous-time flow matching)
  planners/     # Closed-loop ego planners (IDM, PDM-Closed, differentiable MPC/CBF safety shield)
  physics/      # Multi-class kinematics and constraint validation
  alignment/    # RL fine-tuning (DPO, Flow-GRPO) and STL rewards for scenario generation
  evaluation/   # 10-feature WOSAC metrics, subprocess oracle, promotion.py statistical gates, and orchestration
  occupancy/    # Fourier Neural Operator occupancy flow prediction
  sensor/       # NeRF/LiDAR sensor simulation for perception testing
  adapters/     # Dataset converters into DrivingSceneBatch and optional diffav[wod]
  api/          # Public SDK for scenario mining and evaluation
```

### Sister Repositories

DiffAV builds on five companion libraries in the Avitai JAX ecosystem:

| Repository | Role | Key Components Used |
|---|---|---|
| [Substrax](https://github.com/avitai/substrax) | JAX runtime, numerics & checkpoints | Singularity-safe math (`substrax.math`), SPMD sharding, Orbax format-3 checkpoints, optimizers, managed environments, notebook tooling |
| [Calibrax](https://github.com/avitai/calibrax) | Profiling, statistics & benchmarking | Roofline/FLOPs analysis, Pareto fronts, statistical verification |
| [Datarax](https://github.com/avitai/datarax) | Data pipelines | Operators, cross-modal fusion operators, streaming sources |
| [Artifex](https://github.com/avitai/artifex) | Generative models & RL | Diffusion schedules, flow matching, DiT layers, EGNN, DPO/GRPO alignment trainers and constraint extensions |
| [Opifex](https://github.com/avitai/opifex) | Scientific ML & physics | Adaptive physics-weight scheduling, multi-scale Fourier neural operators, Lie groups (`SE2Group`), Coleman-Li `LevenbergMarquardt`, `PrimalDualQP` (`solve_qp`), RCPS/CRC conformal risk control, selective abstention, and error recovery |

## Installation

```bash
# Clone and set up the environment (auto-detects CUDA/Metal/CPU)
git clone https://github.com/avitai/DiffAV.git
cd DiffAV
./setup.sh

# Or manually with uv
uv sync --extra dev --extra test                # CPU with dev & test tooling
uv sync --extra dev --extra test --extra cuda12 # Linux with NVIDIA GPU (CUDA 12)
uv sync --extra wod                             # Optional TensorFlow tf.data WOD converter
```

### Requirements

- Python 3.12 or 3.13
- JAX >= 0.11.1, < 0.11.2
- Flax >= 0.12.12
- Optax >= 0.2.9
- Optional: TensorFlow >= 2.20.0 via `diffav[wod]` (`WODSource` itself reads TFRecords natively without TensorFlow)
- Waymo Open Dataset access (requires [license agreement](https://waymo.com/open/))

## Quick Start

```python
import jax
from flax import nnx

from diffav.api import MinerConfig, create_scenario_miner

# Configure and create the scenario miner (model_path="" initializes random weights)
config = MinerConfig()
miner = create_scenario_miner(config, rngs=nnx.Rngs(0))

# Generate scenarios and evaluate a planner
scenarios = miner.generate(
    "unprotected_left_turn", density="high", count=100, key=jax.random.key(0)
)
report = miner.evaluate_planner(my_planner_fn, scenarios)
print(report.metric_values)  # {"ade": ..., "fde": ...}
```

## Development

DiffAV uses `uv` as its package manager and enforces code quality via pre-commit hooks.

### Running Tests

```bash
# Core unit tests (disable global coverage threshold for a single-directory run)
uv run pytest tests/core/ --no-cov -v

# Full test suite with coverage
uv run pytest -v --cov=src/diffav --cov-report=term-missing

# Fast unit test gate (matches CI)
uv run pytest -m "not slow"
```

### Code Quality

```bash
# All pre-commit hooks
uv run pre-commit run --all-files

# Individual checks
uv run ruff check src/          # Lint
uv run ruff format src/         # Format
uv run pyright src/             # Type check
```

## License

DiffAV is licensed under the [MIT License](https://github.com/avitai/DiffAV/blob/main/LICENSE).
