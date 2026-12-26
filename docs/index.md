# DiffAV: Autonomous Driving Computation, Planning & Evaluation Engine

DiffAV is a physics-informed, RL-aligned autonomous driving computation,
closed-loop planning, and evaluation engine in JAX and Flax NNX. It unifies
differentiable multi-modal scene tokenization, generative trajectory world
models (diffusion and flow matching), formal STL and physics constraints,
RL alignment and rewarded weight soups, pure-JAX closed-loop ego planners
with certified safety shields, and statistical WOSAC evaluation.

Built on the open Avitai JAX stack:
[substrax](https://github.com/avitai/substrax),
[calibrax](https://github.com/avitai/calibrax),
[datarax](https://github.com/avitai/datarax),
[avitai-artifex](https://github.com/avitai/artifex), and
[opifex](https://github.com/avitai/opifex).

## Key Capabilities

- **Zero-TensorFlow Data Pipeline & 3D FLU IR** — ingest WOD TFRecords natively
  via `datarax.sources.iter_tfrecord_records` (C-accelerated Castagnoli CRC32C)
  and NumPy into the dataset-agnostic 3D FLU `DrivingSceneBatch` IR and
  `SceneMaskBundle` PyTrees, or tokenize multi-modal scenes with `SceneTokenizer`.
- **Dual Generative World Models** — shared `FactorizedSceneBackbone`
  (temporal + social attention with `AdaptiveLayerNormModulation` and
  `flash_dot_product_attention`) powering both DDPM/DDIM diffusion
  (`TrajectoryDiffusionModel`, `MapConditionedTrajectoryModel`) and continuous-time
  flow matching (`TrajectoryFlowModel`).
- **Differentiable Physics & Occupancy Flow** — bicycle and Ackerman kinematic
  constraints, WOSAC signed road-edge distance, rounded-OBB clearances, and
  multi-scale Fourier Neural Operator occupancy flow with continuity-equation
  regularization.
- **Closed-Loop Planners & Certified Safety Shields** — pure-JAX `IDMRoutePlanner`,
  `PDMClosedPlanner`, `DifferentiableMPCShieldPlanner` (piecewise-jerk speed QP +
  exact-curvature multi-obstacle CBF-QP with fail-closed MRM fallback),
  Conformal Risk Control / RCPS `SelectiveMRMGuard`, and on-manifold `SE(2)`
  Lie-group trajectory smoothing.
- **Formal Specs, RL Alignment & Weight Soups** — parallel masked Signal Temporal
  Logic (STL) quantitative robustness, Diffusion-DPO / SimPO, compiled online
  `FlowGRPOSteeringTrainer`, test-time reward guidance, N-model `make_rewarded_soup`
  Pareto sweeps, and gradient-based `ScenarioMiner.adversarial_search`.
- **WOSAC Realism & Statistical Promotion Gates** — 10-feature JAX-native
  `WosacMetametric`, hermetic subprocess `wosac_oracle` interface for the official
  Waymo scorer, paired Tango/McNemar + BCa bootstrap promotion/rollback gates,
  and CSV/HTML `MetricsDashboard` reporting.

## Quick Install

```bash
# Clone and set up the environment (auto-detects CUDA 12, Metal, or CPU)
git clone https://github.com/avitai/DiffAV.git
cd DiffAV
./setup.sh
source ./activate.sh
```

## Quick Navigation

<div class="grid cards" markdown>

-   :material-rocket-launch: **Getting Started**

    ---

    Installation, quick start, and core concepts.

    [:octicons-arrow-right-24: Get started](getting-started/installation.md)

-   :material-compass-outline: **User Guide**

    ---

    Models, planners & safety shields, physics, alignment, evaluation, and SDK guides.

    [:octicons-arrow-right-24: User Guide](user-guide/models.md)

-   :material-book-open-variant: **Examples**

    ---

    Hands-on runnable examples from WOD loading to planners and alignment.

    [:octicons-arrow-right-24: Browse examples](examples.md)

-   :material-api: **API Reference**

    ---

    Complete API documentation for all 11 subpackages.

    [:octicons-arrow-right-24: API docs](api/index.md)

-   :material-hammer-wrench: **Development**

    ---

    Contributing guide, enforced import-linter contracts, and architecture overview.

    [:octicons-arrow-right-24: Architecture](development/architecture.md)

</div>
