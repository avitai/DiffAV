# Development Examples & Utilities

> **Looking for tutorials?** Browse `docs/examples.md` and `docs/examples/` directly.

This directory contains runnable examples for the DiffAV autonomous driving
computation and evaluation engine. Examples are Jupytext percent-format Python
scripts paired with `.ipynb` notebooks managed by `substrax-notebooks`.

## Directory Structure

```
examples/
├── core/
│   ├── wod_loading.py                     # WOD data loading quick reference
│   ├── scene_tokenization.py              # Multi-modal embedding pipeline
│   └── end_to_end.py                      # Generate -> evaluate -> adversarial search
├── models/
│   ├── trajectory_diffusion.py            # Trajectory diffusion at WOD scale
│   └── physics_informed_training.py       # Physics-constrained training
├── physics/
│   └── bicycle_model.py                   # Kinematic constraint validation
├── alignment/
│   ├── preference_construction.py         # Reward-ranked preference pairs
│   ├── dpo_finetuning.py                  # Diffusion-DPO fine-tuning
│   └── dpo_and_scenario_steering.py       # DPO + ranked-pair STL steering
├── evaluation/
│   ├── wod_metrics.py                     # ADE/FDE/miss-rate + MotionMetrics
│   └── evaluation_pipeline.py             # Runner + WosacMetametric + dashboard
├── advanced/
│   ├── occupancy_flow.py                  # FNO occupancy flow
│   ├── planners_and_safety.py             # CRC MRM guard, MPC/CBF-QP shield, SE(2) smoother
│   ├── scenario_miner.py                  # ScenarioMiner SDK deep dive
│   └── sensor_simulation.py               # LiDAR / NeRF / weather
└── README.md
```

## Running and Checking Examples

```bash
# Run an example as a Python script
uv run --no-sync python examples/core/wod_loading.py

# Write a clean paired notebook from a script
uv run --no-sync substrax-notebooks convert examples/advanced/occupancy_flow.py

# Check example source rules without executing
uv run --no-sync substrax-notebooks check examples/advanced/occupancy_flow.py

# Run the shared example test suite
uv run --no-sync python -m substrax.notebooks test
```
