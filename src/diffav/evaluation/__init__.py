"""WOD metrics integration and evaluation orchestration.

Public API::

    from diffav.evaluation import (
        ade, fde, min_ade, min_fde, miss_rate, mean_average_precision,
        MotionMetrics, MotionMetricsConfig,
        SimAgentMetrics, SimAgentMetricsConfig, SimAgentMetricsResult,
        histogram_log_likelihood, bernoulli_log_likelihood,
        log_likelihood_estimate_timeseries,
        log_likelihood_estimate_scenario_level,
        compute_metametric_features, MetametricFeatures,
        WosacMetametric, WosacMetametricResult,
        EvaluationRunner,
        MetricsDashboard,
    )
"""

from diffav.evaluation.clustering import (
    adaptive_nms_radius,
    select_representative_modes,
    select_representative_modes_with_probs,
)
from diffav.evaluation.dashboard import MetricsDashboard
from diffav.evaluation.estimators import (
    bernoulli_log_likelihood,
    histogram_log_likelihood,
    log_likelihood_estimate_scenario_level,
    log_likelihood_estimate_timeseries,
)
from diffav.evaluation.map_conditioned_evaluator import (
    MapConditionedEvaluator,
    MapConditionedSampler,
    ValidationEvalConfig,
    ValidationMetrics,
    ValidationScene,
    WosacSceneMetadata,
)
from diffav.evaluation.metrics import (
    ade,
    fde,
    mean_average_precision,
    min_ade,
    min_fde,
    miss_rate,
    MotionMetrics,
    MotionMetricsConfig,
    offroad_rate,
    SimAgentMetrics,
    SimAgentMetricsConfig,
    SimAgentMetricsResult,
    wod_object_type_to_motion_index,
)
from diffav.evaluation.promotion import (
    BinaryGuardrailEvaluation,
    BinaryGuardrailSpec,
    CandidatePromotionReport,
    ContinuousMetricEvaluation,
    ContinuousMetricSpec,
    evaluate_candidate_promotion,
)
from diffav.evaluation.runner import EvaluationRunner, TrajectorySampler
from diffav.evaluation.wosac_metametric import (
    compute_metametric_features,
    compute_red_light_violation,
    compute_time_to_collision,
    MetametricFeatures,
    OBJECT_TYPE_VEHICLE,
    OptionalMetametricFeatures,
    sim_validity_from_log,
    TrafficSignalTrack,
    WosacMetametric,
    WosacMetametricResult,
)
from diffav.evaluation.wosac_oracle import (
    build_oracle_command,
    default_oracle_runner,
    OracleCommandRunner,
    run_oracle_worker,
    run_wosac_oracle,
    WosacOracleError,
)


__all__ = [
    "ade",
    "bernoulli_log_likelihood",
    "build_oracle_command",
    "compute_metametric_features",
    "compute_red_light_violation",
    "compute_time_to_collision",
    "default_oracle_runner",
    "fde",
    "histogram_log_likelihood",
    "log_likelihood_estimate_scenario_level",
    "log_likelihood_estimate_timeseries",
    "min_ade",
    "min_fde",
    "miss_rate",
    "mean_average_precision",
    "MetametricFeatures",
    "MotionMetrics",
    "MotionMetricsConfig",
    "OBJECT_TYPE_VEHICLE",
    "OptionalMetametricFeatures",
    "OracleCommandRunner",
    "run_oracle_worker",
    "run_wosac_oracle",
    "sim_validity_from_log",
    "SimAgentMetrics",
    "SimAgentMetricsConfig",
    "SimAgentMetricsResult",
    "TrafficSignalTrack",
    "WosacMetametric",
    "WosacMetametricResult",
    "WosacOracleError",
    "EvaluationRunner",
    "TrajectorySampler",
    "MetricsDashboard",
    "offroad_rate",
    "MapConditionedEvaluator",
    "MapConditionedSampler",
    "ValidationEvalConfig",
    "ValidationMetrics",
    "ValidationScene",
    "WosacSceneMetadata",
    "BinaryGuardrailEvaluation",
    "BinaryGuardrailSpec",
    "CandidatePromotionReport",
    "ContinuousMetricEvaluation",
    "ContinuousMetricSpec",
    "evaluate_candidate_promotion",
    "adaptive_nms_radius",
    "select_representative_modes",
    "select_representative_modes_with_probs",
    "wod_object_type_to_motion_index",
]
