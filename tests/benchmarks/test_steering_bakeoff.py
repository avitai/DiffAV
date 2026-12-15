"""Smoke tests for the steering bake-off harness."""

from __future__ import annotations

from pathlib import Path

import pytest

from benchmarks.steering_bakeoff import (
    BakeoffCell,
    BakeoffConfig,
    evaluate_bakeoff_ladder,
    evaluate_bakeoff_promotion,
    pareto_front_cells,
    run_steering_bakeoff,
    write_report,
)
from diffav.alignment.scenario_steering import SteeringStrategy
from diffav.api.config import MinerConfig


pytestmark = [pytest.mark.slow, pytest.mark.benchmark]


def _tiny_config(tmp_path: Path) -> BakeoffConfig:
    return BakeoffConfig(
        strategies=(SteeringStrategy.GUIDANCE,),
        strengths=(0.0, 0.5),
        num_rollouts=2,
        num_candidates=2,
        miner_config=MinerConfig(
            max_agents=4, prediction_horizon=12, context_dim=32, num_diffusion_steps=10
        ),
        output_dir=tmp_path,
    )


class TestSteeringBakeoff:
    def test_grid_produces_one_cell_per_pair(self, tmp_path: Path) -> None:
        cells = run_steering_bakeoff(_tiny_config(tmp_path))
        assert len(cells) == 2
        assert all(isinstance(cell, BakeoffCell) for cell in cells)
        assert [cell.strength for cell in cells] == [0.0, 0.5]

    def test_scores_are_finite_and_in_range(self, tmp_path: Path) -> None:
        cells = run_steering_bakeoff(_tiny_config(tmp_path))
        for cell in cells:
            assert cell.adversariality >= 0.0
            assert 0.0 <= cell.realism <= 1.0
            assert 0.0 <= cell.feasibility <= 1.0

    def test_report_written(self, tmp_path: Path) -> None:
        run_steering_bakeoff(_tiny_config(tmp_path))
        csv_path = tmp_path / "steering" / "table.csv"
        assert csv_path.exists()
        content = csv_path.read_text()
        assert "adversariality" in content
        assert "is_pareto" in content
        assert "guidance@0.50" in content

    def test_pareto_front_cells_and_report_tags(self, tmp_path: Path) -> None:
        cells = [
            BakeoffCell(
                strategy=SteeringStrategy.GUIDANCE,
                strength=0.0,
                adversariality=0.9,
                realism=0.6,
                feasibility=0.05,
            ),
            BakeoffCell(
                strategy=SteeringStrategy.GUIDANCE,
                strength=0.5,
                adversariality=0.5,
                realism=0.9,
                feasibility=0.02,
            ),
            BakeoffCell(
                strategy=SteeringStrategy.RANKED_DPO,
                strength=1.0,
                adversariality=0.4,
                realism=0.5,
                feasibility=0.20,
            ),
        ]
        front = pareto_front_cells(cells)
        assert front == cells[:2]
        assert pareto_front_cells([]) == []

        report_dir = write_report(cells, tmp_path)
        csv_text = (report_dir / "table.csv").read_text()
        assert "is_pareto" in csv_text

    def test_evaluate_bakeoff_promotion_gates_steered_candidate(self) -> None:
        import numpy as np

        rng = np.random.default_rng(5)
        n = 32
        baseline = {
            "adversariality": rng.normal(0.4, 0.05, size=n),
            "realism": rng.normal(0.7, 0.03, size=n),
            "feasibility": rng.normal(0.05, 0.01, size=n),
        }
        strong_candidate = {
            "adversariality": baseline["adversariality"] + 0.15,
            "realism": baseline["realism"] + 0.02,
            "feasibility": np.clip(baseline["feasibility"] - 0.02, 0.0, 1.0),
        }
        report = evaluate_bakeoff_promotion(baseline, strong_candidate, num_resamples=200, seed=0)
        assert set(report.continuous_results.keys()) == {"adversariality", "realism", "feasibility"}
        assert report.policy.decision.value == "promote"

    def test_evaluate_bakeoff_ladder_ranks_steering_strategies(self) -> None:
        import numpy as np

        scores = {
            "unsteered": np.array([0.50, 0.52, 0.49, 0.51, 0.50], dtype=np.float64),
            "guidance": np.array([0.62, 0.64, 0.61, 0.63, 0.62], dtype=np.float64),
            "flow_grpo": np.array([0.78, 0.80, 0.77, 0.79, 0.78], dtype=np.float64),
        }
        report = evaluate_bakeoff_ladder(scores, n_folds=5, higher_is_better=True)
        assert report.model_names == ("unsteered", "guidance", "flow_grpo")
        assert report.mean_scores["flow_grpo"] > report.mean_scores["guidance"]
        assert ("flow_grpo", "unsteered") in report.pairwise_nadeau_bengio
        assert report.pairwise_nadeau_bengio[("flow_grpo", "unsteered")].p_value < 0.05
