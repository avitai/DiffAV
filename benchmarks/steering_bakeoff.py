"""Steering bake-off: compare steering strategies on a fixed probe grid.

Runs every configured (strategy, steering strength) cell on the same probe
scenes with deterministic keys and scores three axes:

- **adversariality** — mean physics-violation loss of the steered scene
  trajectories themselves (scene-intrinsic violation intensity; the
  planner-specific severity variant lives in
  ``ScenarioMiner.adversarial_search``).
- **realism** — mean normalized WOSAC metametric of each steered rollout
  scored under the unsteered model's rollout distribution (how typical the
  steered behaviour remains).
- **feasibility** — mean off-road fraction of the steered trajectories
  against the probe road edges.

Results are written as CSV + HTML via calibrax's ``PublicationGenerator``
under ``<output_dir>/steering/`` and returned as ``BakeoffCell`` rows. Every
cell derives its keys as ``fold_in(base_key, cell_index)``, so a report is
reproducible from one seed.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from calibrax.analysis import pareto_nondominated_indices
from calibrax.core.models import Metric, Point, Run
from calibrax.exporters import PublicationGenerator
from calibrax.statistics.ladder import evaluate_baseline_ladder, LadderComparisonReport
from flax import nnx

from diffav.alignment.scenario_steering import ScenarioSteeringConfig, SteeringStrategy
from diffav.alignment.steering_spine import candidate_offroad_fractions
from diffav.api.config import MinerConfig, Scenario
from diffav.api.scenario_miner import create_scenario_miner
from diffav.core.geometry import RoadEdges
from diffav.evaluation.promotion import (
    CandidatePromotionReport,
    ContinuousMetricSpec,
    evaluate_candidate_promotion,
)
from diffav.evaluation.wosac_metametric import (
    compute_metametric_features,
    sim_validity_from_log,
    WosacMetametric,
)
from diffav.physics.losses import DiffAVPhysicsLoss


logger = logging.getLogger(__name__)

_PROBE_ROAD_HALF_WIDTH_M = 100.0


@dataclass(frozen=True, slots=True, kw_only=True)
class BakeoffConfig:
    """Configuration for the steering bake-off grid.

    Attributes:
        strategies: Steering strategies to compare.
        strengths: Steering strengths swept per strategy.
        target_scenario: Scenario label steered toward.
        num_rollouts: Steered rollouts per cell (also the unsteered
            reference count).
        num_candidates: Spine candidates for the training strategies.
        num_steering_steps: Gradient steps for the training strategies.
        miner_config: SDK configuration (model size, diffusion steps).
        seed: Base random seed; every cell folds its index into it.
        output_dir: Report root; tables land in ``<output_dir>/steering/``.
    """

    strategies: tuple[SteeringStrategy, ...] = (
        SteeringStrategy.RANKED_DPO,
        SteeringStrategy.WEIGHT_SOUP,
        SteeringStrategy.GUIDANCE,
        SteeringStrategy.FLOW_GRPO,
    )
    strengths: tuple[float, ...] = (0.1, 0.3, 0.5, 0.8)
    target_scenario: str = "forward"
    num_rollouts: int = 4
    num_candidates: int = 8
    num_steering_steps: int = 1
    miner_config: MinerConfig = MinerConfig(
        max_agents=8, prediction_horizon=20, context_dim=64, num_diffusion_steps=10
    )
    seed: int = 0
    output_dir: Path = Path("benchmarks/output")


@dataclass(frozen=True, slots=True, kw_only=True)
class BakeoffCell:
    """Scores for one (strategy, strength) grid cell.

    Attributes:
        strategy: Steering strategy of the cell.
        strength: Steering strength of the cell.
        adversariality: Mean physics-violation loss of the steered scenes.
        realism: Mean normalized metametric of steered rollouts under the
            unsteered distribution.
        feasibility: Mean off-road fraction (lower is more feasible).
    """

    strategy: SteeringStrategy
    strength: float
    adversariality: float
    realism: float
    feasibility: float


def _probe_road_edges() -> RoadEdges:
    """Large counterclockwise square as the probe drivable area."""
    half = _PROBE_ROAD_HALF_WIDTH_M
    square = np.array(
        [
            [-half, -half, 0.0],
            [half, -half, 0.0],
            [half, half, 0.0],
            [-half, half, 0.0],
            [-half, -half, 0.0],
        ]
    )
    return RoadEdges.from_polylines([square])


def _stack_rollouts(scenarios: list[Scenario]) -> jax.Array:
    """Stack scenario predictions into a ``(K, N, T, 4)`` rollout tensor."""
    return jnp.stack([s.predictions.trajectories for s in scenarios])


def _score_cell(
    steered: jax.Array,
    reference: jax.Array,
    road_edges: RoadEdges,
    physics_loss: DiffAVPhysicsLoss,
    metametric: WosacMetametric,
) -> tuple[float, float, float]:
    """Score one cell's steered rollouts on the three bake-off axes."""
    num_rollouts, num_agents, num_steps = steered.shape[:3]
    log_valid = jnp.ones((num_agents, num_steps), dtype=bool)
    sim_valid = sim_validity_from_log(log_valid)

    losses = [
        physics_loss.compute_loss(steered[k], 0, road_edges=road_edges)[0]
        for k in range(num_rollouts)
    ]
    adversariality = float(jnp.mean(jnp.stack(losses)))

    sim_features = compute_metametric_features(reference, sim_valid, road_edges)
    realism_scores = [
        metametric.compute(
            compute_metametric_features(steered[k : k + 1], log_valid, road_edges),
            sim_features,
        ).normalized_metametric
        for k in range(num_rollouts)
    ]
    realism = float(jnp.mean(jnp.stack(realism_scores)))

    feasibility = float(jnp.mean(candidate_offroad_fractions(steered, road_edges)))
    return adversariality, realism, feasibility


def run_steering_bakeoff(config: BakeoffConfig) -> list[BakeoffCell]:
    """Run the full bake-off grid and write the calibrax report.

    Args:
        config: Grid configuration.

    Returns:
        One ``BakeoffCell`` per (strategy, strength) pair, in grid order.
    """
    base_key = jax.random.key(config.seed)
    init_key, sample_key = jax.random.split(base_key)
    miner = create_scenario_miner(config.miner_config, rngs=nnx.Rngs(params=init_key))
    road_edges = _probe_road_edges()
    physics_loss = DiffAVPhysicsLoss()
    metametric = WosacMetametric()

    reference = _stack_rollouts(
        miner.generate(
            config.target_scenario,
            "medium",
            count=config.num_rollouts,
            key=jax.random.fold_in(sample_key, 0),
        )
    )

    cells: list[BakeoffCell] = []
    for cell_index, (strategy, strength) in enumerate(
        (s, w) for s in config.strategies for w in config.strengths
    ):
        steering_config = ScenarioSteeringConfig(
            target_scenario=config.target_scenario,
            strategy=strategy,
            steering_strength=strength,
            num_candidates=config.num_candidates,
            num_steering_steps=config.num_steering_steps,
        )
        steered_scenarios = miner.steer(
            config.target_scenario,
            "medium",
            steering_config=steering_config,
            count=config.num_rollouts,
            key=jax.random.fold_in(base_key, cell_index + 1),
        )
        adversariality, realism, feasibility = _score_cell(
            _stack_rollouts(steered_scenarios),
            reference,
            road_edges,
            physics_loss,
            metametric,
        )
        cells.append(
            BakeoffCell(
                strategy=strategy,
                strength=strength,
                adversariality=adversariality,
                realism=realism,
                feasibility=feasibility,
            )
        )
        logger.info(
            "bakeoff cell %s @ %.2f: adversariality=%.4f realism=%.4f feasibility=%.4f",
            strategy,
            strength,
            adversariality,
            realism,
            feasibility,
        )

    write_report(cells, config.output_dir)
    return cells


def pareto_front_cells(cells: list[BakeoffCell]) -> list[BakeoffCell]:
    """Return the non-dominated cells maximizing adversariality/realism and minimizing offroad.

    Args:
        cells: Evaluated bake-off grid cells.

    Returns:
        Subset of ``cells`` on the 3-objective Pareto skyline.
    """
    if not cells:
        return []
    objectives = np.array(
        [[cell.adversariality, cell.realism, cell.feasibility] for cell in cells],
        dtype=np.float64,
    )
    front_indices = pareto_nondominated_indices(
        objectives,
        higher_is_better=(True, True, False),
    )
    return [cells[idx] for idx in front_indices]


def evaluate_bakeoff_promotion(
    baseline_scores: dict[str, np.ndarray],
    candidate_scores: dict[str, np.ndarray],
    *,
    adversariality_margin: float = 0.05,
    realism_margin: float = 0.05,
    feasibility_margin: float = 0.02,
    num_resamples: int = 500,
    seed: int = 0,
) -> CandidatePromotionReport:
    """Gate a steered candidate against an unsteered baseline on paired rollout scores.

    Args:
        baseline_scores: Paired per-rollout baseline arrays for ``"adversariality"``,
            ``"realism"``, and ``"feasibility"``.
        candidate_scores: Paired per-rollout candidate arrays matching ``baseline_scores``.
        adversariality_margin: Non-inferiority margin on adversariality (higher is better).
        realism_margin: Non-inferiority margin on WOSAC realism (higher is better).
        feasibility_margin: Non-inferiority margin on off-road fraction (lower is better).
        num_resamples: Number of bootstrap resamples for continuous promotion intervals.
        seed: Deterministic seed for bootstrap key generation.

    Returns:
        Paired :class:`CandidatePromotionReport` with IUT promotion and Holm rollback decisions.
    """
    continuous_metrics = {
        "adversariality": (
            ContinuousMetricSpec(
                name="adversariality",
                margin=adversariality_margin,
                higher_is_better=True,
                num_resamples=num_resamples,
            ),
            candidate_scores["adversariality"],
            baseline_scores["adversariality"],
        ),
        "realism": (
            ContinuousMetricSpec(
                name="realism",
                margin=realism_margin,
                higher_is_better=True,
                num_resamples=num_resamples,
            ),
            candidate_scores["realism"],
            baseline_scores["realism"],
        ),
        "feasibility": (
            ContinuousMetricSpec(
                name="feasibility",
                margin=feasibility_margin,
                higher_is_better=False,
                num_resamples=num_resamples,
            ),
            candidate_scores["feasibility"],
            baseline_scores["feasibility"],
        ),
    }
    return evaluate_candidate_promotion(
        binary_metrics={},
        continuous_metrics=continuous_metrics,
        key=jax.random.key(seed),
    )


def evaluate_bakeoff_ladder(
    fold_scores_by_strategy: Mapping[str, np.ndarray],
    *,
    n_folds: int | None = None,
    test_fraction: float | None = None,
    higher_is_better: bool = True,
    alpha: float = 0.05,
    rope: float = 0.0,
) -> LadderComparisonReport:
    """Rank multiple steering strategies across paired folds via Tukey HSD and Nadeau-Bengio.

    Composes :func:`calibrax.statistics.ladder.evaluate_baseline_ladder` so
    multi-strategy steering bake-offs share the same repeated-measures tiering
    and correlated cross-validation inference as sibling Avitai benchmarks.

    Args:
        fold_scores_by_strategy: Ordered mapping from strategy name to 1D array
            of per-fold metric scores (identical split ordering across rungs).
        n_folds: Optional fold count ``K`` for Nadeau-Bengio variance correction.
        test_fraction: Optional held-out fraction per split (mutually exclusive
            with ``n_folds``).
        higher_is_better: Whether larger metric values are preferred.
        alpha: Family-wise and pairwise significance level.
        rope: Practical equivalence half-width.

    Returns:
        :class:`LadderComparisonReport` with Tukey HSD tiers and ordered
        pairwise Nadeau-Bengio t-tests.
    """
    return evaluate_baseline_ladder(
        fold_scores_by_strategy,
        n_folds=n_folds,
        test_fraction=test_fraction,
        higher_is_better=higher_is_better,
        alpha=alpha,
        rope=rope,
    )


def write_report(cells: list[BakeoffCell], output_dir: Path) -> Path:
    """Write the bake-off table as CSV and HTML via calibrax with Pareto skyline tags.

    Args:
        cells: Evaluated bake-off grid cells.
        output_dir: Parent directory where the ``steering/`` report folder is created.

    Returns:
        Path to the created ``steering/`` report directory.
    """
    pareto_indices = set(
        pareto_nondominated_indices(
            np.array(
                [[cell.adversariality, cell.realism, cell.feasibility] for cell in cells],
                dtype=np.float64,
            ),
            higher_is_better=(True, True, False),
        )
        if cells
        else ()
    )
    points = tuple(
        Point(
            name=f"{cell.strategy.value}@{cell.strength:.2f}",
            scenario="steering_bakeoff",
            tags={"cell": f"{cell.strategy.value}@{cell.strength:.2f}"},
            metrics={
                "adversariality": Metric(value=cell.adversariality),
                "realism": Metric(value=cell.realism),
                "feasibility": Metric(value=cell.feasibility),
                "strength": Metric(value=cell.strength),
                "is_pareto": Metric(value=1.0 if idx in pareto_indices else 0.0),
            },
        )
        for idx, cell in enumerate(cells)
    )
    run = Run(points=points)
    report_dir = output_dir / "steering"
    report_dir.mkdir(parents=True, exist_ok=True)
    generator = PublicationGenerator(report_dir)
    generator.generate_table(run, output_format="csv", group_by_tag="cell")
    generator.generate_table(run, output_format="html", group_by_tag="cell")
    logger.info("Steering bake-off report written to %s.", report_dir)
    return report_dir


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: run the bake-off grid and write the report.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code (0 on success).
    """
    parser = argparse.ArgumentParser(description="Run the steering bake-off grid.")
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=[member.value for member in SteeringStrategy],
        choices=[member.value for member in SteeringStrategy],
        help="Steering strategies to compare.",
    )
    parser.add_argument(
        "--strengths",
        nargs="+",
        type=float,
        default=[0.1, 0.3, 0.5, 0.8],
        help="Steering strengths swept per strategy.",
    )
    parser.add_argument("--rollouts", type=int, default=4, help="Rollouts per cell.")
    parser.add_argument("--seed", type=int, default=0, help="Base random seed.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmarks/output"),
        help="Report root directory.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO)
    config = BakeoffConfig(
        strategies=tuple(SteeringStrategy(s) for s in args.strategies),
        strengths=tuple(args.strengths),
        num_rollouts=args.rollouts,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    cells = run_steering_bakeoff(config)
    print(f"Bake-off complete: {len(cells)} cells -> {args.output_dir / 'steering'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
