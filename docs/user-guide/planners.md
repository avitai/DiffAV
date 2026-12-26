# Planners & Safety Shields

DiffAV provides a pure-JAX, end-to-end differentiable closed-loop planning and
safety stack under `diffav.planners`. Every planner, quadratic program, conformal
abstention guard, and Lie-group trajectory smoother traces cleanly through
`jax.jit`, `jax.vmap`, and `jax.grad`.

## Closed-Loop Protocol

All planners satisfy the consumer-side `ClosedLoopPlanner` protocol over immutable
PyTree dataclasses (`PlannerObservation` -> `PlannerAction`):

```python
import jax
import jax.numpy as jnp

from diffav.planners import (
    DifferentiableMPCShieldPlanner,
    IDMConfig,
    IDMRoutePlanner,
    MPCShieldPlannerConfig,
    PDMClosedConfig,
    PDMClosedPlanner,
    PlannerObservation,
)

s = jnp.linspace(0.0, 80.0, 41, dtype=jnp.float32)
obs = PlannerObservation(
    ego_state=jnp.array([0.0, 0.0, 0.0, 10.0], dtype=jnp.float32),
    route_waypoints=jnp.stack([s, jnp.zeros_like(s)], axis=-1),
    route_valid=jnp.ones((41,), dtype=bool),
    agent_states=jnp.array([[25.0, 0.0, 0.0, 7.0]], dtype=jnp.float32),
    agent_valid=jnp.array([True]),
)
```

- **`PlannerObservation`**: Current ego state `[x, y, heading, speed]`, route
  centerline waypoints and validity mask, surrounding agent states and validity,
  optional `RoadEdges`, optional bounding-box dimensions (for rounded-OBB
  clearance), and optional scalar `ego_uncertainty`.
- **`PlannerAction`**: First-step `acceleration` and `steering_angle`, the
  closed-loop `planned_trajectory` `(H, 4)`, and a boolean `is_fallback_mrm` flag.

## Built-In Planners

| Planner | Class | Design |
|---|---|---|
| Intelligent Driver Model | `IDMRoutePlanner` | IDM longitudinal car-following paired with Pure-Pursuit path tracking. |
| Predictive Driver Model | `PDMClosedPlanner` | Structured `(target_speed, lateral_offset)` proposal grid rolled out with IDM + Pure-Pursuit + first-order actuator lag, scored against constant-velocity neighbour forecasts, progress, comfort, and optional road edges. |
| Differentiable MPC + CBF-QP Shield | `DifferentiableMPCShieldPlanner` | Piecewise-jerk speed QP + exact-curvature multi-obstacle HOCBF-QP safety filter + optional `SelectiveMRMGuard` abstention + closed-loop Pure-Pursuit rollout. |

## Piecewise-Jerk Speed QP & Multi-Obstacle CBF-QP Shield

`DifferentiableMPCShieldPlanner` delegates both convex quadratic programs to
`opifex.solvers.qp.solve_qp` (Ruiz equilibration, restarted PDHG, reduced KKT
polish, and implicit adjoint differentiation) with `substrax.solver.select_converged_or_fallback`:

1. **`solve_piecewise_jerk_speed_qp`** optimizes longitudinal position, velocity,
   acceleration, and jerk over the horizon subject to speed/acceleration/jerk
   bounds and a lead-vehicle corridor.
2. **`cbf_qp_safety_filter`** selects the top-$K$ closest obstacles by barrier
   margin and enforces exact-curvature higher-order Control Barrier Function
   constraints with slack-lifted feasibility. If the inner QP does not converge,
   the filter fails closed into controlled Minimum Risk Maneuver (MRM) braking
   with exact fallback gradients.

## Conformal Risk Control & RCPS MRM Guard

`calibrate_mrm_guard` builds a `SelectiveMRMGuard` backed by
`opifex.uncertainty.{conformal,selective}` and `calibrax` risk-coverage scoring:

- **`method="crc"`**: Exact finite-sample Conformal Risk Control threshold.
- **`method="rcps"`**: Risk-Controlling Prediction Sets with configurable
  finite-sample concentration `bound` (`"hoeffding"`, `"hoeffding_bentkus"`, or `"wsr"`).

```python
import jax.numpy as jnp
from diffav.planners import calibrate_mrm_guard

guard = calibrate_mrm_guard(
    calibration_confidences=jnp.linspace(0.05, 0.98, 120, dtype=jnp.float32),
    calibration_losses=jnp.where(
        jnp.linspace(0.05, 0.98, 120, dtype=jnp.float32) > 0.6, 0.02, 0.65
    ),
    alpha=0.1,
    method="crc",
    require_beats_random=True,
)
planner = DifferentiableMPCShieldPlanner(
    MPCShieldPlannerConfig(horizon_steps=12, mrm_guard=guard)
)
action = jax.jit(planner.plan)(obs)
```

When `obs.ego_uncertainty` triggers abstention (`should_abstain`), the planner
engages bounded MRM deceleration and sets `action.is_fallback_mrm = True`.

## On-Manifold SE(2) Trajectory Smoothing

`smooth_se2_trajectory` refines noisy `[x, y, heading]` pose sequences directly on
the planar rigid-body Lie group $\mathrm{SE}(2)^H$ using `opifex.geometry.algebra.SE2Group`
and `opifex.solvers.nonlinear_least_squares.LevenbergMarquardt`:

- Avoids $\pm\pi$ heading branch-cut discontinuities by optimizing increments in
  the $\mathfrak{se}(2)$ tangent space.
- Penalizes non-holonomic lateral slip, curvature, and second-difference twist.
- Supports optional Coleman–Li box bounds (`max_position_correction_m`,
  `max_heading_correction_rad`) and implicit differentiation through the converged
  optimum.

```python
from diffav.planners import SE2SmootherConfig, smooth_se2_trajectory

result = smooth_se2_trajectory(
    reference_poses,
    SE2SmootherConfig(max_position_correction_m=1.5),
)
# result.poses: (H, 3), result.converged, result.status, result.cost
```

## Related

- [Planners and Safety Example](../examples/advanced/planners_and_safety.md)
- [Planner Protocol API](../api/planners/protocol.md)
- [IDM Planner API](../api/planners/idm.md)
- [PDM-Closed Planner API](../api/planners/pdm_closed.md)
- [MPC-Shield & MRM Guard API](../api/planners/mpc_shield.md)
- [SE(2) Smoother API](../api/planners/se2_smoother.md)
