# %% [markdown]
"""
# Bicycle Model Kinematics

| Metadata | Value |
| --- | --- |
| **Tier** | Quick Reference |
| **Devices** | CPU-compatible |
| **Prerequisites** | WOD Data Loading example and JAX arrays |

## Overview

`BicycleModelConstraint` validates vehicle trajectories against division-free
bicycle kinematics derived from finite-differenced positions and headings, and
`AckermanSteeringConstraint` checks curvature against minimum turning radius.
This example filters real WOD Motion validation trajectories to moving,
fully-observed vehicles (`state/type == 1`, mean speed above `0.6 m/s`),
compares residuals against a 5 m position-corrupted control, and verifies
differentiability for physics-informed training.

## Learning Goals

1. Filter WOD agents to moving, full-horizon-valid vehicles
2. Compare `BicycleModelConstraint` residual percentiles for real vs corrupted vehicles
3. Inspect position, heading, acceleration, steering, and velocity violation terms
4. Check `AckermanSteeringConstraint` and compute gradients through `compute_residuals()`
"""

# %% [markdown]
"""
## Setup

Set `WOD_MOTION_TFRECORD_PATH` in your environment to a directory holding WOD
Motion validation TFRecords.
"""

# %%
import jax
import jax.numpy as jnp
import numpy as np

from diffav.core.types import DatasetMode
from diffav.data import resolve_wod_tfrecord_path
from diffav.data.wod_source import WODSource, WODSourceConfig
from diffav.physics.kinematics import (
    AckermanSteeringConstraint,
    BicycleModelConfig,
    BicycleModelConstraint,
)


HIST_STEPS = 11
FUTURE_STEPS = 80
MAX_AGENTS = 128
DT = 0.1
N_SCENARIOS = 30
MIN_MEAN_SPEED = 0.6
VEHICLE_TYPE = 1


# %% [markdown]
"""
## Implementation

### Step 1: Pool moving, fully-observed WOD vehicle trajectories

Restrict the population to vehicles (`state/type == 1`) valid at all 80 future
steps with mean speed above `0.6 m/s` (the low-speed steering inversion guard).
"""


# %%
def load_moving_vehicles() -> tuple[jax.Array, int]:
    """Load real moving WOD vehicle trajectories of shape ``(V, 80, 4)``."""
    source = WODSource(
        WODSourceConfig(
            wod_path=resolve_wod_tfrecord_path(),
            split="val",
            mode=DatasetMode.STREAMING,
            max_agents=MAX_AGENTS,
            history_steps=HIST_STEPS,
            future_steps=FUTURE_STEPS,
        )
    )
    vehicle_trajectories = []
    n_vehicles_total = 0
    for i, elem in enumerate(source):
        if i >= N_SCENARIOS:
            break
        raw = elem.data
        sl = (slice(None), slice(HIST_STEPS, HIST_STEPS + FUTURE_STEPS))
        x = np.asarray(raw["state/all/x"])[sl]
        y = np.asarray(raw["state/all/y"])[sl]
        heading = np.asarray(raw["state/all/bbox_yaw"])[sl]
        vx = np.asarray(raw["state/all/velocity_x"])[sl]
        vy = np.asarray(raw["state/all/velocity_y"])[sl]
        speed = np.sqrt(vx**2 + vy**2)
        valid = np.asarray(raw["state/all/valid"])[sl]
        obj_type = np.asarray(raw["state/type"]).reshape(-1)
        is_vehicle = obj_type == VEHICLE_TYPE
        n_vehicles_total += int(is_vehicle.sum())
        keep = (
            is_vehicle & (valid.sum(axis=1) == FUTURE_STEPS) & (speed.mean(axis=1) > MIN_MEAN_SPEED)
        )
        if keep.any():
            vehicle_trajectories.append(
                np.stack([x[keep], y[keep], heading[keep], speed[keep]], axis=-1)
            )
    return jnp.asarray(
        np.concatenate(vehicle_trajectories, axis=0), dtype=jnp.float32
    ), n_vehicles_total


# %% [markdown]
"""
### Step 2: Configure BicycleModelConstraint and AckermanSteeringConstraint

Use standard passenger-car geometry (`wheelbase=2.7 m`, `max_steering_angle=0.7 rad`,
`max_acceleration=6.0 m/s^2`, `dt=0.1 s`).
"""


# %%
def build_constraints() -> tuple[
    BicycleModelConfig, BicycleModelConstraint, AckermanSteeringConstraint
]:
    """Construct bicycle and Ackerman kinematic constraints."""
    config = BicycleModelConfig(
        wheelbase=2.7,
        dt=DT,
        max_acceleration=6.0,
        max_steering_angle=0.7,
        max_velocity=40.0,
    )
    return config, BicycleModelConstraint(config), AckermanSteeringConstraint(config)


# %% [markdown]
"""
## Results

### Real vs corrupted residuals, Ackerman steering, and differentiability

Running `main()` compares real WOD vehicle residuals against a 5 m corrupted
control, breaks down each violation channel, checks Ackerman steering limits,
and verifies finite gradients with respect to trajectories.
"""


# %%
def main() -> dict[str, float]:
    """Validate real WOD vehicles against bicycle and Ackerman constraints."""
    trajectories, n_vehicles_total = load_moving_vehicles()
    config, constraint, ackerman = build_constraints()
    print(f"Total vehicles across {N_SCENARIOS} scenarios: {n_vehicles_total}")
    print(f"Moving full-horizon vehicles kept: {trajectories.shape[0]}")

    key = jax.random.key(0)
    corrupted = trajectories.at[:, :, :2].set(
        trajectories[:, :, :2] + jax.random.normal(key, trajectories[:, :, :2].shape) * 5.0
    )

    real_result = constraint.validate(trajectories)
    corrupted_result = constraint.validate(corrupted)
    real_res = float(constraint.compute_residuals(trajectories))
    corr_res = float(constraint.compute_residuals(corrupted))
    ratio = corr_res / (real_res + 1e-6)
    print(f"Real residual: {real_res:.4f}, corrupted: {corr_res:.4f} (ratio={ratio:.1f}x)")

    print(f"{'percentile':>12} {'real':>12} {'corrupted':>12}")
    for pct in (50, 90, 99):
        rp = float(jnp.percentile(real_result.position_residual, pct))
        cp = float(jnp.percentile(corrupted_result.position_residual, pct))
        print(f"{pct:>11d}% {rp:>12.4f} {cp:>12.4f}")

    print(f"Real population valid: {bool(real_result.is_valid)}")
    print(f"  position_residual:      {float(jnp.mean(real_result.position_residual)):.6f}")
    print(f"  heading_residual:       {float(jnp.mean(real_result.heading_residual)):.6f}")
    print(f"  acceleration_violation: {float(jnp.mean(real_result.acceleration_violation)):.6f}")
    print(f"  steering_violation:     {float(jnp.mean(real_result.steering_violation)):.6f}")
    print(f"  velocity_violation:     {float(jnp.mean(real_result.velocity_violation)):.6f}")

    min_radius = float(ackerman.compute_min_turning_radius())
    ack_violation = float(jnp.mean(ackerman.compute_violation(trajectories)))
    print(f"Ackerman min turning radius: {min_radius:.2f} m, mean violation: {ack_violation:.6f}")

    grads = jax.grad(constraint.compute_residuals)(trajectories[:4])
    grad_norm = float(jnp.linalg.norm(grads))
    is_fin = bool(jnp.all(jnp.isfinite(grads)))
    print(f"Gradient norm on 4 vehicles: {grad_norm:.6f} (finite={is_fin})")
    return {"real_residual": real_res, "corrupted_residual": corr_res, "ratio": ratio}


if __name__ == "__main__":
    main()

# %% [markdown]
"""
## Next Steps

- [Physics-Informed Training](../models/physics_informed_training.md): physics loss in training
- [Physics User Guide](../../user-guide/physics.md): multi-class kinematics configuration
"""
