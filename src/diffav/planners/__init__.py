"""Pure-JAX closed-loop ego planners and differentiable safety shields.

Provides:
- :class:`ClosedLoopPlanner`, :class:`PlannerObservation`, :class:`PlannerAction`,
  and shared kinematic bicycle rollout utilities.
- :class:`IDMRoutePlanner` (Intelligent Driver Model + Pure-Pursuit tracking).
- :class:`PDMClosedPlanner` (PDM-Closed candidate-set scoring with actuator lag).
- :class:`DifferentiableMPCShieldPlanner`, :func:`cbf_qp_safety_filter`,
  :func:`solve_piecewise_jerk_speed_qp`, and :class:`SelectiveMRMGuard` built on
  ``opifex.solvers.qp`` and ``opifex.uncertainty.{selective,conformal}``.
"""

from diffav.planners.idm import idm_acceleration, IDMConfig, IDMRoutePlanner
from diffav.planners.mpc_shield import (
    calibrate_mrm_guard,
    cbf_qp_safety_filter,
    CBFShieldConfig,
    DifferentiableMPCShieldPlanner,
    MPCShieldPlannerConfig,
    PiecewiseJerkSpeedConfig,
    PiecewiseJerkSpeedSolution,
    SelectiveMRMGuard,
    solve_piecewise_jerk_speed_qp,
)
from diffav.planners.pdm_closed import PDMClosedConfig, PDMClosedPlanner, PDMScoringWeights
from diffav.planners.protocol import (
    bicycle_rollout_step,
    ClosedLoopPlanner,
    PlannerAction,
    PlannerObservation,
    pure_pursuit_steering,
    rollout_bicycle_controls,
)
from diffav.planners.se2_smoother import (
    SE2SmootherConfig,
    SE2SmootherResult,
    smooth_se2_trajectory,
)


__all__ = [
    "CBFShieldConfig",
    "ClosedLoopPlanner",
    "DifferentiableMPCShieldPlanner",
    "IDMConfig",
    "IDMRoutePlanner",
    "MPCShieldPlannerConfig",
    "PDMClosedConfig",
    "PDMClosedPlanner",
    "PDMScoringWeights",
    "PiecewiseJerkSpeedConfig",
    "PiecewiseJerkSpeedSolution",
    "PlannerAction",
    "PlannerObservation",
    "SE2SmootherConfig",
    "SE2SmootherResult",
    "SelectiveMRMGuard",
    "bicycle_rollout_step",
    "calibrate_mrm_guard",
    "cbf_qp_safety_filter",
    "idm_acceleration",
    "pure_pursuit_steering",
    "rollout_bicycle_controls",
    "smooth_se2_trajectory",
    "solve_piecewise_jerk_speed_qp",
]
