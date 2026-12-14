"""Statistical candidate promotion gates and multi-objective Pareto selection.

Composes ``calibrax.statistics.noninferiority`` (Tango paired non-inferiority,
Berger's 1982 Intersection-Union Test for promotion, Holm's 1979 FWER step-down
for rollback) and ``calibrax.statistics.bootstrap`` (i.i.d. and block bootstrap
intervals) to gate model, soup, and planner promotions without ad-hoc thresholds.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from calibrax.statistics.bootstrap import bootstrap_interval, BootstrapInterval, DEFAULT_RESAMPLES
from calibrax.statistics.noninferiority import (
    evaluate_promotion_policy,
    PopulationMetricOutcome,
    PromotionPolicyResult,
    tango_paired_noninferiority,
    TangoNoninferiorityResult,
)
from jax.typing import ArrayLike


def _require_bounded(
    name: str,
    value: float,
    *,
    low: float,
    high: float | None = None,
    strict_low: bool = False,
) -> None:
    """Validate that a float scalar is finite and within specified bounds."""
    above_low = value > low if strict_low else value >= low
    below_high = True if high is None else value < high
    if not (math.isfinite(value) and above_low and below_high):
        msg = f"{name} is out of valid finite bounds: {value}"
        raise ValueError(msg)


def _require_min_int(name: str, value: int, minimum: int = 1) -> None:
    """Validate that an integer parameter is at least ``minimum``."""
    if value < minimum:
        msg = f"{name} must be >= {minimum}, got {value}"
        raise ValueError(msg)


def _check_metric_key(kind: str, key_name: str, spec_name: str) -> None:
    """Ensure a metrics-dict key matches the attached specification's name."""
    if key_name != spec_name:
        msg = f"{kind} key '{key_name}' must match spec.name '{spec_name}'"
        raise ValueError(msg)


@dataclass(frozen=True, slots=True, kw_only=True)
class BinaryGuardrailSpec:
    """Specification for a paired binary compliance or safety guardrail.

    Attributes:
        name: Unique metric identifier.
        margin: Non-inferiority margin ``delta >= 0`` (allowed drop in pass rate).
        alpha: One-sided significance level in ``(0, 1)``.
        exact_discordant_threshold: Discordant-pair count below which Tango
            falls back to exact McNemar testing.
    """

    name: str
    margin: float
    alpha: float = 0.05
    exact_discordant_threshold: int = 10

    def __post_init__(self) -> None:
        """Validate margin and significance level."""
        _require_bounded("margin", self.margin, low=0.0, high=1.0)
        _require_bounded("alpha", self.alpha, low=0.0, high=1.0, strict_low=True)


@dataclass(frozen=True, slots=True, kw_only=True)
class ContinuousMetricSpec:
    """Specification for a paired continuous evaluation metric.

    Attributes:
        name: Unique metric identifier.
        margin: Non-inferiority margin ``delta >= 0`` on signed improvement.
        higher_is_better: Whether larger metric values are better.
        alpha: One-sided significance level in ``(0, 0.5)``.
        num_resamples: Number of bootstrap resamples for interval and p-value.
        block_length: Contiguous block length for serially dependent series
            (``1`` for i.i.d. scenarios).
        block_method: Block boundary convention (``"circular"`` or ``"moving"``).
        bootstrap_method: Bootstrap interval method (``"percentile"`` or ``"bca"``;
            ``"bca"`` requires ``block_length == 1``).
        batch_size: Optional ``jax.lax.map`` chunk size for memory-bounded resamples.
    """

    name: str
    margin: float
    higher_is_better: bool = True
    alpha: float = 0.05
    num_resamples: int = DEFAULT_RESAMPLES
    block_length: int = 1
    block_method: Literal["moving", "circular"] = "circular"
    bootstrap_method: Literal["percentile", "bca"] = "percentile"
    batch_size: int | None = None

    def __post_init__(self) -> None:
        """Validate margin, alpha, and bootstrap parameters."""
        _require_bounded("margin", self.margin, low=0.0)
        _require_bounded("alpha", self.alpha, low=0.0, high=0.5, strict_low=True)
        _require_min_int("num_resamples", self.num_resamples)
        _require_min_int("block_length", self.block_length)
        if self.bootstrap_method == "bca" and self.block_length > 1:
            msg = "bootstrap_method='bca' requires block_length == 1"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True, kw_only=True)
class BinaryGuardrailEvaluation:
    """Diagnostic outcome for one paired binary guardrail.

    Attributes:
        name: Metric identifier.
        tango: Full ``calibrax`` Tango paired non-inferiority result.
        regression_p_value: One-sided paired p-value for strict regression.
    """

    name: str
    tango: TangoNoninferiorityResult
    regression_p_value: float


@dataclass(frozen=True, slots=True, kw_only=True)
class ContinuousMetricEvaluation:
    """Diagnostic outcome for one paired continuous metric.

    Attributes:
        name: Metric identifier.
        mean_improvement: Sample mean of signed paired improvements
            (positive favours candidate).
        interval: Two-sided ``(1 - 2*alpha)`` bootstrap interval whose lower
            endpoint is the one-sided ``(1 - alpha)`` lower confidence bound.
        p_value: One-sided finite-sample bootstrap non-inferiority p-value.
        regression_p_value: One-sided finite-sample bootstrap regression p-value.
        passed_noninferiority: Whether lower confidence bound exceeds ``-margin``.
    """

    name: str
    mean_improvement: float
    interval: BootstrapInterval
    p_value: float
    regression_p_value: float
    passed_noninferiority: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class CandidatePromotionReport:
    """Joint promotion policy decision and per-metric diagnostics.

    Attributes:
        policy: Composite Berger IUT / Holm FWER policy result from ``calibrax``.
        binary_results: Per-guardrail Tango and regression diagnostics.
        continuous_results: Per-metric bootstrap and regression diagnostics.
    """

    policy: PromotionPolicyResult
    binary_results: Mapping[str, BinaryGuardrailEvaluation]
    continuous_results: Mapping[str, ContinuousMetricEvaluation]


def _validate_paired_1d(
    name: str,
    candidate: ArrayLike,
    baseline: ArrayLike,
    *,
    require_finite: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert paired observations to 1-D NumPy arrays and validate matching lengths."""
    cand_arr = np.asarray(candidate)
    base_arr = np.asarray(baseline)
    if cand_arr.ndim != 1 or base_arr.ndim != 1:
        msg = (
            f"Metric '{name}' expects 1-D paired arrays, got {cand_arr.shape} and {base_arr.shape}"
        )
        raise ValueError(msg)
    if cand_arr.shape[0] != base_arr.shape[0] or cand_arr.shape[0] == 0:
        msg = (
            f"Metric '{name}' requires non-empty arrays of equal length, "
            f"got {cand_arr.shape[0]} and {base_arr.shape[0]}"
        )
        raise ValueError(msg)
    if require_finite and not (np.all(np.isfinite(cand_arr)) and np.all(np.isfinite(base_arr))):
        msg = f"Metric '{name}' requires all paired values to be finite"
        raise ValueError(msg)
    return cand_arr, base_arr


def _evaluate_binary_guardrail(
    spec: BinaryGuardrailSpec,
    candidate: ArrayLike,
    baseline: ArrayLike,
) -> tuple[BinaryGuardrailEvaluation, PopulationMetricOutcome]:
    """Evaluate a paired binary guardrail via Tango non-inferiority and regression test."""
    cand_raw, base_raw = _validate_paired_1d(spec.name, candidate, baseline)
    cand_bool = cand_raw.astype(bool)
    base_bool = base_raw.astype(bool)

    n_11 = int(np.sum(cand_bool & base_bool))
    n_10 = int(np.sum(cand_bool & ~base_bool))
    n_01 = int(np.sum(~cand_bool & base_bool))
    n_00 = int(np.sum(~cand_bool & ~base_bool))

    ni_result = tango_paired_noninferiority(
        n_11,
        n_10,
        n_01,
        n_00,
        margin=spec.margin,
        alpha=spec.alpha,
        exact_discordant_threshold=spec.exact_discordant_threshold,
    )
    # Swapping discordant cells tests H_1: p_baseline - p_candidate > 0 (strict regression).
    reg_result = tango_paired_noninferiority(
        n_11,
        n_01,
        n_10,
        n_00,
        margin=0.0,
        alpha=spec.alpha,
        exact_discordant_threshold=spec.exact_discordant_threshold,
    )
    evaluation = BinaryGuardrailEvaluation(
        name=spec.name,
        tango=ni_result,
        regression_p_value=float(reg_result.p_value),
    )
    outcome = PopulationMetricOutcome(
        population_id=spec.name,
        p_value=float(ni_result.p_value),
        passed_noninferiority=bool(ni_result.is_noninferior),
        regression_p_value=float(reg_result.p_value),
    )
    return evaluation, outcome


def _evaluate_continuous_metric(
    spec: ContinuousMetricSpec,
    candidate: ArrayLike,
    baseline: ArrayLike,
    key: jax.Array,
) -> tuple[ContinuousMetricEvaluation, PopulationMetricOutcome]:
    """Evaluate a paired continuous metric via calibrax (block) bootstrap."""
    cand_raw, base_raw = _validate_paired_1d(spec.name, candidate, baseline, require_finite=True)
    if spec.block_length > cand_raw.shape[0]:
        msg = (
            f"Metric '{spec.name}' block_length ({spec.block_length}) "
            f"cannot exceed sample size ({cand_raw.shape[0]})"
        )
        raise ValueError(msg)
    cand_f32 = jnp.asarray(cand_raw, dtype=jnp.float32)
    base_f32 = jnp.asarray(base_raw, dtype=jnp.float32)
    diffs = cand_f32 - base_f32 if spec.higher_is_better else base_f32 - cand_f32

    is_constant = bool(np.all(np.asarray(diffs) == np.asarray(diffs)[0]))
    effective_method: Literal["percentile", "bca"] = (
        "percentile" if is_constant or cand_raw.shape[0] < 2 else spec.bootstrap_method
    )
    interval = bootstrap_interval(
        jnp.mean,
        diffs,
        key=key,
        num_resamples=spec.num_resamples,
        confidence=1.0 - 2.0 * spec.alpha,
        batch_size=spec.batch_size,
        method=effective_method,
        block_length=spec.block_length,
        block_method=spec.block_method,
    )
    samples = np.asarray(interval.samples, dtype=np.float64)
    num_samples = samples.shape[0]
    ni_p_value = float((1 + int(np.sum(samples <= -spec.margin))) / (num_samples + 1))
    reg_p_value = float((1 + int(np.sum(samples >= 0.0))) / (num_samples + 1))
    passed_ni = float(interval.lower) > -spec.margin and ni_p_value <= spec.alpha

    evaluation = ContinuousMetricEvaluation(
        name=spec.name,
        mean_improvement=float(interval.value),
        interval=interval,
        p_value=ni_p_value,
        regression_p_value=reg_p_value,
        passed_noninferiority=passed_ni,
    )
    outcome = PopulationMetricOutcome(
        population_id=spec.name,
        p_value=ni_p_value,
        passed_noninferiority=passed_ni,
        regression_p_value=reg_p_value,
    )
    return evaluation, outcome


def evaluate_candidate_promotion(
    *,
    binary_metrics: Mapping[str, tuple[BinaryGuardrailSpec, ArrayLike, ArrayLike]],
    continuous_metrics: Mapping[str, tuple[ContinuousMetricSpec, ArrayLike, ArrayLike]],
    key: jax.Array,
    alpha_promote: float = 0.05,
    alpha_rollback: float = 0.05,
) -> CandidatePromotionReport:
    """Run joint Berger IUT promotion and Holm FWER rollback across paired metrics.

    Args:
        binary_metrics: Mapping of metric name to ``(spec, candidate_bool, baseline_bool)``.
        continuous_metrics: Mapping of metric name to ``(spec, candidate_vals, baseline_vals)``.
        key: Explicit JAX PRNG key used for continuous metric bootstrap resamples.
        alpha_promote: Per-metric IUT promotion threshold in ``(0, 1)``.
        alpha_rollback: Family-wise Holm rollback threshold in ``(0, 1)``.

    Returns:
        :class:`CandidatePromotionReport` with the composite policy decision and
        per-metric statistical diagnostics.

    Raises:
        ValueError: If no metrics are supplied, metric keys collide, or paired
            arrays are empty or mismatched in length.
    """
    if not binary_metrics and not continuous_metrics:
        msg = "evaluate_candidate_promotion requires at least one binary or continuous metric"
        raise ValueError(msg)

    outcomes: list[PopulationMetricOutcome] = []
    binary_results: dict[str, BinaryGuardrailEvaluation] = {}
    continuous_results: dict[str, ContinuousMetricEvaluation] = {}

    for name, (spec, cand, base) in binary_metrics.items():
        _check_metric_key("binary_metrics", name, spec.name)
        evaluation, outcome = _evaluate_binary_guardrail(spec, cand, base)
        binary_results[name] = evaluation
        outcomes.append(outcome)

    for idx, (name, (spec, cand, base)) in enumerate(continuous_metrics.items()):
        _check_metric_key("continuous_metrics", name, spec.name)
        step_key = jax.random.fold_in(key, idx)
        evaluation, outcome = _evaluate_continuous_metric(spec, cand, base, step_key)
        continuous_results[name] = evaluation
        outcomes.append(outcome)

    policy = evaluate_promotion_policy(
        outcomes,
        alpha_promote=alpha_promote,
        alpha_rollback=alpha_rollback,
    )
    return CandidatePromotionReport(
        policy=policy,
        binary_results=binary_results,
        continuous_results=continuous_results,
    )


def _validate_pareto_matrix(
    objectives: ArrayLike,
    higher_is_better: Sequence[bool],
) -> np.ndarray:
    """Convert and validate the 2-D finite objective matrix for Pareto selection."""
    arr = np.asarray(objectives, dtype=np.float64)
    if arr.ndim != 2:
        msg = f"objectives must be a 2-D array, got shape {arr.shape}"
        raise ValueError(msg)
    if len(higher_is_better) != arr.shape[1]:
        msg = (
            f"higher_is_better length ({len(higher_is_better)}) must match "
            f"number of objectives ({arr.shape[1]})"
        )
        raise ValueError(msg)
    if arr.shape[0] > 0 and not np.all(np.isfinite(arr)):
        msg = "objectives must contain only finite numeric values"
        raise ValueError(msg)
    return arr


def pareto_nondominated_indices(
    objectives: ArrayLike,
    *,
    higher_is_better: Sequence[bool],
) -> tuple[int, ...]:
    """Return sorted indices of non-dominated points for an arbitrary ``M``-objective matrix.

    Point ``j`` strictly dominates point ``i`` if ``j`` is at least as good as ``i``
    in every objective and strictly better in at least one objective. Exact ties do
    not dominate one another.

    Args:
        objectives: 2-D numeric array of shape ``(num_points, num_objectives)``.
        higher_is_better: Boolean sequence of length ``num_objectives`` indicating
            the optimization direction of each column.

    Returns:
        Tuple of 0-based indices of non-dominated points in ascending order.

    Raises:
        ValueError: If ``objectives`` is not 2-D, contains non-finite entries, or
            ``higher_is_better`` length does not match ``objectives.shape[1]``.
    """
    arr = _validate_pareto_matrix(objectives, higher_is_better)
    if arr.shape[0] == 0:
        return ()

    signs = np.where(np.asarray(higher_is_better, dtype=bool), 1.0, -1.0)
    oriented = arr * signs[np.newaxis, :]  # Maximize every column.

    # Pairwise dominance: oriented[j] >= oriented[i] in all cols and > in >= 1 col.
    at_least = np.all(oriented[:, np.newaxis, :] >= oriented[np.newaxis, :, :], axis=-1)
    strictly = np.any(oriented[:, np.newaxis, :] > oriented[np.newaxis, :, :], axis=-1)
    dominated_by_any = np.any(at_least & strictly, axis=0)
    return tuple(int(idx) for idx in np.flatnonzero(~dominated_by_any))
