# Examples Overview

DiffAV examples follow a three-tier system.

<div class="grid cards" markdown>

-   :material-speedometer:{ .lg .middle } **Quick Start**

    ---

    Load WOD data and generate trajectories in under 10 minutes.

    [:octicons-arrow-right-24: WOD Data Loading](examples/core/wod_loading.md)

-   :material-robot-outline:{ .lg .middle } **Physics-Informed Training**

    ---

    Train a trajectory diffusion model with bicycle model constraints and adaptive weighting.

    [:octicons-arrow-right-24: Physics-Informed Training](examples/models/physics_informed_training.md)

-   :material-tune:{ .lg .middle } **DPO Alignment**

    ---

    Fine-tune a trajectory model toward safer behaviour using Direct Preference Optimization.

    [:octicons-arrow-right-24: DPO Fine-Tuning](examples/alignment/dpo_finetuning.md)

</div>

---

## Documentation Tiers

| Tier | Name | Runtime | Audience | Code ratio |
|------|------|---------|----------|------------|
| **1** | Quick Reference | ~5–10 min | All levels | 70% code / 30% explanation |
| **2** | Tutorial | ~15–30 min | Beginner / Intermediate | 50% code / 50% explanation |
| **3** | Advanced Guide | ~30–60 min | Advanced / Production | 40% code / 60% explanation |

---

## Available Examples

### Core

| Example | Tier | Runtime | Description |
|---------|------|---------|-------------|
| [WOD Data Loading](examples/core/wod_loading.md) | Quick Reference | CPU-compatible | Load WOD scenarios, iterate Elements, parse to `SceneContext` |
| [Scene Tokenization](examples/core/scene_tokenization.md) | Tutorial | CPU-compatible | Multi-modal embedding pipeline: agents, map, ego, lidar, camera |
| [End-to-End Scenario Mining](examples/core/end_to_end.md) | Quick Reference | CPU-compatible | Generate scenarios, evaluate a planner, run adversarial search |

### Models

| Example | Tier | Devices | Description |
|---------|------|---------|-------------|
| [Trajectory Diffusion](examples/models/trajectory_diffusion.md) | Quick Reference | CPU-compatible | Build, train, and sample from the trajectory diffusion model |
| [Physics-Informed Training](examples/models/physics_informed_training.md) | Tutorial | CPU-compatible | Training with bicycle model constraints, adaptive weighting, JIT |

### Physics

| Example | Tier | Devices | Description |
|---------|------|---------|-------------|
| [Bicycle Model Kinematics](examples/physics/bicycle_model.md) | Quick Reference | CPU-compatible | Kinematic constraints, trajectory validation, Ackerman steering |

### Alignment

| Example | Tier | Devices | Description |
|---------|------|---------|-------------|
| [Preference Construction](examples/alignment/preference_construction.md) | Quick Reference | CPU-compatible | Score candidates with safety rewards, build chosen/rejected pairs |
| [DPO Fine-Tuning](examples/alignment/dpo_finetuning.md) | Quick Reference | CPU-compatible | Fine-tune trajectory diffusion with Diffusion-DPO alignment |
| [DPO and Scenario Steering](examples/alignment/dpo_and_scenario_steering.md) | Tutorial | GPU-optional | Full DPO pipeline plus ranked-pair STL scenario steering |

### Evaluation

| Example | Tier | Devices | Description |
|---------|------|---------|-------------|
| [WOD Motion Metrics](examples/evaluation/wod_metrics.md) | Quick Reference | CPU-compatible | ADE/FDE/miss-rate functions and the MotionMetrics aggregator |
| [Evaluation Pipeline](examples/evaluation/evaluation_pipeline.md) | Tutorial | CPU-compatible | Runner orchestration, sim-agent realism, WosacMetametric, dashboard |

### Advanced

| Example | Tier | Devices | Description |
|---------|------|---------|-------------|
| [Occupancy Flow](examples/advanced/occupancy_flow.md) | Advanced Guide | GPU-optional | FNO occupancy prediction with continuity-loss regularisation |
| [Planners and Safety](examples/advanced/planners_and_safety.md) | Advanced Guide | CPU-compatible | CRC MRM calibration, differentiable MPC/CBF-QP shield, and SE(2) smoothing |
| [ScenarioMiner SDK](examples/advanced/scenario_miner.md) | Advanced Guide | CPU-compatible | SDK deep dive: generation, evaluation, adversarial search |
| [Sensor Simulation](examples/advanced/sensor_simulation.md) | Advanced Guide | GPU-optional | Differentiable LiDAR, NeRF rendering, weather augmentation |

---

## Running Examples

All examples are Jupytext percent-format Python scripts with paired `.ipynb` notebooks.

```bash
# Run as a Python script
uv run python examples/core/wod_loading.py

# Open as a Jupyter notebook
jupyter lab examples/core/wod_loading.ipynb
```

To regenerate notebooks from source after editing the `.py` file:

```bash
uv run --no-sync substrax-notebooks convert examples/core/wod_loading.py
```

---

## Example Format

Each example includes:

1. **Metadata table** — level, runtime, prerequisites, format
2. **Overview** — what the example demonstrates and why it matters
3. **Learning goals** — measurable objectives (action verbs: Create, Build, Verify)
4. **Files** — links to both the Python script and the Jupyter notebook
5. **Quick Start** — copy-paste bash commands to run immediately
6. **Key Concepts** — step-by-step code with explanations and terminal output
7. **Sister Repo Components** — datarax / artifex / opifex building blocks used
8. **Related** — next steps, API references, and linked examples

---

## For Contributors

<div class="grid cards" markdown>

-   :material-language-python:{ .lg .middle } **Example Template**

    ---

    Jupytext percent-format template with all required sections pre-filled.

    [:octicons-arrow-right-24: examples/_templates/example_template.py](https://github.com/avitai/DiffAV/blob/main/examples/_templates/example_template.py)

</div>
