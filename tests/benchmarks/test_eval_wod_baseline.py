"""Offline integration tests for the held-out WOD baseline evaluator."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from benchmarks.eval_wod_baseline import (
    BaselineEvalConfig,
    run_baseline_eval_on_scenes,
    write_baseline_report,
)
from diffav.api.map_conditioned import build_map_conditioned_model, MapConditionedBuildSpec
from diffav.core.geometry import RoadEdges
from diffav.evaluation.map_conditioned_evaluator import ValidationScene


_RAW_AGENTS = 4
_SELECTED = 3
_FUTURE = 8


def _raw_scene(seed: int = 3) -> dict[str, Any]:
    """Synthetic WOD-Motion scenario dict consumable by ``SceneTokenizer``."""
    steps, n_rg = 91, 40
    rng = np.random.default_rng(seed)

    def normal(*shape: int) -> np.ndarray:
        return rng.standard_normal(shape).astype(np.float32)

    return {
        "state/all/x": normal(_RAW_AGENTS, steps),
        "state/all/y": normal(_RAW_AGENTS, steps),
        "state/all/bbox_yaw": normal(_RAW_AGENTS, steps),
        "state/all/velocity_x": normal(_RAW_AGENTS, steps),
        "state/all/velocity_y": normal(_RAW_AGENTS, steps),
        "state/all/valid": np.ones((_RAW_AGENTS, steps), dtype=np.int64),
        "state/is_sdc": np.array([1, 0, 0, 0]),
        "roadgraph_samples/xyz": normal(n_rg, 3),
        "roadgraph_samples/dir": normal(n_rg, 3),
        "roadgraph_samples/type": np.ones((n_rg, 1), dtype=np.int64),
        "roadgraph_samples/id": np.repeat(np.arange(4), 10).reshape(-1, 1),
        "roadgraph_samples/valid": np.ones((n_rg, 1), dtype=np.int64),
    }


def _square_road() -> RoadEdges:
    """Counterclockwise 40x40 m square centred at the origin."""
    half = 20.0
    square = np.array(
        [
            [-half, -half, 0.0],
            [half, -half, 0.0],
            [half, half, 0.0],
            [-half, half, 0.0],
            [-half, -half, 0.0],
        ],
        dtype=np.float32,
    )
    return RoadEdges.from_polylines([square])


def _scene() -> ValidationScene:
    """Synthetic validation scene with a tracked agent and real road edges."""
    reference_pose = jnp.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    return ValidationScene(
        scene={key: jnp.asarray(value) for key, value in _raw_scene().items()},
        trajectories=jax.random.normal(jax.random.key(1), (_SELECTED, _FUTURE, 4)),
        agent_rows=jnp.array([0, 1, 2]),
        valid=jnp.ones((_SELECTED, _FUTURE), dtype=jnp.float32),
        tracks_to_predict=jnp.array([False, True, False]),
        reference_pose=reference_pose,
        road_edges=_square_road(),
    )


def _tiny_model() -> Any:
    spec = MapConditionedBuildSpec(
        hidden_dim=16,
        num_heads=2,
        num_blocks=1,
        num_temporal_layers=1,
        num_social_layers=1,
        max_agents=_RAW_AGENTS,
        future_steps=_FUTURE,
        diffusion_steps=4,
        kinematic_weight=0.1,
        collision_weight=0.1,
    )
    return build_map_conditioned_model(spec, rngs=nnx.Rngs(0))


class TestRunBaselineEvalOnScenes:
    """Verify clustered minADE, best-of-K, map-zeroed ablation, realism, and reports."""

    def test_produces_finite_metrics_and_writes_reports(self, tmp_path: Path) -> None:
        """Strided DDIM evaluation produces finite metrics and round-trippable CSV/JSON."""
        config = BaselineEvalConfig(
            checkpoint_dir="unused",
            num_scenes=1,
            num_rollouts=4,
            num_modes=2,
            best_of_k_rollouts=4,
            realism_rollouts=2,
            num_sampling_steps=2,
            ddim_eta=0.0,
            max_agents=_RAW_AGENTS,
            future_steps=_FUTURE,
        )
        result = run_baseline_eval_on_scenes(
            _tiny_model(), [_scene()], config, key=jax.random.key(0)
        )
        assert result.num_scenes == 1
        assert result.num_sampling_steps == 2
        assert np.isfinite(result.min_ade_clustered) and result.min_ade_clustered >= 0.0
        assert np.isfinite(result.min_fde_clustered) and result.min_fde_clustered >= 0.0
        assert 0.0 <= result.miss_rate_clustered <= 1.0
        assert np.isfinite(result.best_of_k_min_ade) and result.best_of_k_min_ade >= 0.0
        assert np.isfinite(result.map_zeroed_min_ade) and result.map_zeroed_min_ade >= 0.0
        assert np.isfinite(result.map_degradation_ratio) and result.map_degradation_ratio >= 0.0
        assert 0.0 <= result.offroad_rate <= 1.0
        assert np.isfinite(result.kinematic_residual) and result.kinematic_residual >= 0.0
        assert 0.0 <= result.realism <= 1.0

        csv_path = write_baseline_report(result, tmp_path)
        assert csv_path.exists()
        with csv_path.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 1
        assert int(rows[0]["num_scenes"]) == 1
        assert int(rows[0]["num_sampling_steps"]) == 2
        json_payload = json.loads((tmp_path / "eval_wod_baseline.json").read_text(encoding="utf-8"))
        assert json_payload["min_ade_clustered"] == pytest.approx(result.min_ade_clustered)

    def test_rejects_empty_scenes(self) -> None:
        """Evaluating zero scenes fails fast with ValueError."""
        config = BaselineEvalConfig(checkpoint_dir="unused", num_scenes=0)
        with pytest.raises(ValueError, match="at least one validation scene"):
            run_baseline_eval_on_scenes(_tiny_model(), [], config, key=jax.random.key(0))
