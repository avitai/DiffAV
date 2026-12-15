# %% [markdown]
"""
# Closed-Loop Planners, SE(2) Smoothing, and Conformal Risk Control

| Metadata | Value |
| --- | --- |
| **Tier** | Advanced Guide |
| **Devices** | CPU-compatible |
| **Prerequisites** | Bicycle Model example and JAX basics |

## Overview

This guide demonstrates DiffAV's pure-JAX closed-loop planning and safety stack:

1. Calibrating a `SelectiveMRMGuard` with exact finite-sample Conformal Risk Control
   (`calibrate_mrm_guard(..., method="crc")`).
2. Running `DifferentiableMPCShieldPlanner` (piecewise-jerk speed QP + exact-curvature
   multi-obstacle CBF-QP + closed-loop Pure-Pursuit rollout).
3. Refining trajectories intrinsically on the `SE(2)` Lie group manifold with
   `smooth_se2_trajectory` across the `+-pi` heading branch cut.

## Learning Goals

1. Calibrate an abstention-triggered Minimum Risk Maneuver guard via Conformal Risk Control
2. Compile and execute the differentiable MPC-Shield planner under `jax.jit`
3. Smooth noisy multi-step poses on `SE(2)` without angle-wrapping discontinuities
"""

# %% [markdown]
"""
## Setup
"""

# %%
import jax
import jax.numpy as jnp
import numpy as np

from diffav.planners import (
    calibrate_mrm_guard,
    DifferentiableMPCShieldPlanner,
    MPCShieldPlannerConfig,
    PlannerObservation,
    SE2SmootherConfig,
    SelectiveMRMGuard,
    smooth_se2_trajectory,
)


# %% [markdown]
"""
## Core Concepts

DiffAV separates planning safety into three composable pure-JAX stages:

- `calibrate_mrm_guard` computes a finite-sample risk-controlled confidence
  threshold (`method="crc"` or `"hoeffding"`) that triggers braking abstention.
- `DifferentiableMPCShieldPlanner` combines a piecewise-jerk speed QP with an
  exact-curvature multi-obstacle CBF-QP safety filter that fails closed into
  controlled MRM braking if the inner QP does not converge.
- `smooth_se2_trajectory` optimizes pose increments in the `se(2)` tangent space
  via `opifex` Levenberg-Marquardt with translation-gauge centering.
"""

# %% [markdown]
"""
## Implementation

### Step 1: Calibrate a Conformal Risk Control MRM guard
"""


# %%
def build_crc_guard() -> SelectiveMRMGuard:
    """Calibrate a selective MRM guard at risk level alpha = 0.1."""
    n_cal = 120
    cal_conf = np.linspace(0.05, 0.98, n_cal, dtype=np.float32)
    cal_loss = np.where(cal_conf > 0.6, 0.02, 0.65).astype(np.float32)
    return calibrate_mrm_guard(
        calibration_confidences=jnp.asarray(cal_conf),
        calibration_losses=jnp.asarray(cal_loss),
        alpha=0.1,
        method="crc",
        require_beats_random=True,
    )


# %% [markdown]
"""
### Step 2: Build a curved-route observation and noisy SE(2) arc
"""


# %%
def build_demo_observation() -> PlannerObservation:
    """Create a curved centerline with a slower lead vehicle."""
    s_grid = jnp.linspace(0.0, 50.0, 51, dtype=jnp.float32)
    route = jnp.stack([s_grid, 0.01 * (s_grid**2)], axis=-1)
    return PlannerObservation(
        ego_state=jnp.array([0.0, 0.0, 0.0, 8.0], dtype=jnp.float32),
        route_waypoints=route,
        route_valid=jnp.ones((51,), dtype=bool),
        agent_states=jnp.array([[18.0, 0.2, 0.0, 5.0]], dtype=jnp.float32),
        agent_valid=jnp.array([True]),
        ego_uncertainty=jnp.asarray(0.1, dtype=jnp.float32),
    )


def build_noisy_se2_arc() -> jax.Array:
    """Create a noisy circular arc crossing the +-pi heading branch cut."""
    rng = np.random.default_rng(7)
    angles = jnp.linspace(2.6, 3.7, 16, dtype=jnp.float32)
    wrapped = jnp.arctan2(jnp.sin(angles), jnp.cos(angles))
    arc = jnp.stack([15.0 * jnp.sin(angles), -15.0 * jnp.cos(angles), wrapped], axis=-1)
    noise = jnp.asarray(rng.normal(scale=[0.12, 0.12, 0.04], size=(16, 3)), dtype=jnp.float32)
    return arc + noise.at[0].set(0.0)


# %% [markdown]
"""
## Results

### Calibrated guard, JIT-compiled MPC-Shield action, and SE(2) smoothing
"""


# %%
def main() -> dict[str, float]:
    """Run closed-loop planning, CRC MRM calibration, and SE(2) trajectory smoothing."""
    guard = build_crc_guard()
    print(f"Calibrated CRC MRM threshold: {float(guard.confidence_threshold):.3f}")

    planner = DifferentiableMPCShieldPlanner(
        MPCShieldPlannerConfig(horizon_steps=12, mrm_guard=guard)
    )
    obs = build_demo_observation()
    action = jax.jit(planner.plan)(obs)
    print(
        f"MPC-Shield action: a={float(action.acceleration):.2f} m/s^2, "
        f"steer={float(action.steering_angle):.3f} rad, mrm={bool(action.is_fallback_mrm)}"
    )

    noisy_arc = build_noisy_se2_arc()
    smoothed = smooth_se2_trajectory(noisy_arc, SE2SmootherConfig())
    print(
        f"SE(2) smoother converged={bool(smoothed.converged)}, "
        f"status={int(smoothed.status)}, cost={float(smoothed.cost):.4f}"
    )
    return {
        "threshold": float(guard.confidence_threshold),
        "acceleration": float(action.acceleration),
        "smoother_cost": float(smoothed.cost),
    }


if __name__ == "__main__":
    main()

# %% [markdown]
"""
## Next Steps

### Experiments to Try

1. Raise `ego_uncertainty` above `1.0 - guard.confidence_threshold` to observe MRM abstention.
2. Supply `ego_box_dimensions` and `agent_box_dimensions` on `PlannerObservation` for
   rounded-OBB clearance.
3. Enable `max_position_correction_m` on `SE2SmootherConfig` to enforce Coleman-Li corridor bounds.

- [ScenarioMiner SDK](scenario_miner.md): high-level scenario generation and adversarial search
- [MPC-Shield API Reference](../../api/planners/mpc_shield.md): planner and safety filter docs
- [SE(2) Smoother API Reference](../../api/planners/se2_smoother.md): Lie-group trajectory smoothing
"""
