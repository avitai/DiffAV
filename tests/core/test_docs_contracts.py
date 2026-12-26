"""Documentation syntax, import, public-hygiene, and live snippet execution contracts.

Scans ``README.md`` and all hand-authored pages under ``docs/`` (excluding
``docs/examples/``, which ``substrax-notebooks test`` verifies independently):

- Parses every fenced ``python`` block at any indentation and verifies every import.
- Checks public markdown files against workstation-path and internal-trace leaks.
- Executes documented code blocks in isolated page namespaces and asserts outputs.
"""

from __future__ import annotations

import ast
import contextlib
import re
import tempfile
import textwrap
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import pytest
from flax import nnx


_REPO_ROOT = Path(__file__).resolve().parents[2]
_DOCS_DIR = _REPO_ROOT / "docs"
_PYTHON_FENCE = re.compile(
    r"^[ \t]*```python[ \t]*\n(.*?)^[ \t]*```[ \t]*$",
    re.MULTILINE | re.DOTALL,
)
_LEAK_PATTERN = re.compile(
    r"(?:/mnt/|/home/|/Users/|file://|Co-Authored-By)",
    re.IGNORECASE,
)


def _doc_pages() -> list[Path]:
    """Return ``README.md`` plus every hand-authored Markdown page under ``docs/``."""
    return [_REPO_ROOT / "README.md"] + sorted(
        page
        for page in _DOCS_DIR.rglob("*.md")
        if page.relative_to(_DOCS_DIR).parts[0] != "examples"
    )


def _extract_python_blocks(page: Path) -> list[str]:
    """Extract dedented Python blocks from ``page`` in reading order."""
    text = page.read_text(encoding="utf-8")
    return [textwrap.dedent(match.group(1)) for match in _PYTHON_FENCE.finditer(text)]


def _extract_imports(code: str) -> list[str]:
    """Parse ``code`` and return top-level and nested absolute import statements."""
    tree = ast.parse(code)
    statements: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                statements.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            for alias in node.names:
                statements.append(f"from {node.module} import {alias.name}")
    return statements


def _run_page_blocks(
    rel_path: str,
    block_indices: tuple[int, ...],
    namespace: dict[str, Any],
    *,
    rewrites: dict[int, tuple[tuple[str, str], ...]] | None = None,
) -> dict[str, Any]:
    """Execute selected 1-based Python blocks from ``rel_path`` in a shared temp directory."""
    blocks = _extract_python_blocks(_REPO_ROOT / rel_path)
    with tempfile.TemporaryDirectory() as tmpdir, contextlib.chdir(tmpdir):
        for idx in block_indices:
            code = blocks[idx - 1]
            for old, new in (rewrites or {}).get(idx, ()):
                code = code.replace(old, new)
            exec(code, namespace)  # noqa: S102
    return namespace


class TestDocumentationImportsAndHygiene:
    """Fast static + import contracts across all public Markdown documentation."""

    def test_all_documented_python_blocks_parse_and_import(self) -> None:
        """Every Python fence parses cleanly and every documented import resolves."""
        # Positive controls: broken syntax and missing symbols must be caught.
        with pytest.raises(SyntaxError):
            _extract_imports("def broken(x) ->\n")
        with pytest.raises(ImportError):
            exec("from diffav.core import nonexistent_symbol_control", {})  # noqa: S102

        pages = _doc_pages()
        total_blocks = 0
        statements: dict[str, list[str]] = {}
        for page in pages:
            rel = page.relative_to(_REPO_ROOT).as_posix()
            for idx, code in enumerate(_extract_python_blocks(page), start=1):
                total_blocks += 1
                for stmt in _extract_imports(code):
                    statements.setdefault(stmt, []).append(f"{rel}#{idx}")

        assert total_blocks >= 50, f"Expected >= 50 Python fences, found {total_blocks}"
        assert len(statements) >= 80, f"Expected >= 80 unique imports, found {len(statements)}"

        failures: list[str] = []
        for stmt, locations in sorted(statements.items()):
            try:
                exec(stmt, {})  # noqa: S102
            except Exception as exc:  # noqa: BLE001
                failures.append(f"{stmt} ({', '.join(locations)}): {exc}")
        assert not failures, "\n".join(failures)

    def test_public_docs_have_no_workstation_paths_or_trailers(self) -> None:
        """Public docs contain no local workstation paths, file URIs, or commit trailers."""
        files = _doc_pages() + [
            _REPO_ROOT / "deploy" / "README.md",
            _REPO_ROOT / "examples" / "README.md",
        ]
        violations: list[str] = []
        for path in files:
            text = path.read_text(encoding="utf-8")
            match = _LEAK_PATTERN.search(text)
            if match is not None:
                rel = path.relative_to(_REPO_ROOT).as_posix()
                violations.append(f"{rel}: matched {match.group(0)!r}")
        assert violations == []


class TestDocumentedSnippetsExecute:
    """Live execution of documented user-guide snippets."""

    def test_onboarding_and_planner_snippets_execute(self) -> None:
        """Installation, quickstart, and planners user-guide blocks run and validate outputs."""
        _run_page_blocks("docs/getting-started/installation.md", (1,), {})
        qs = _run_page_blocks("docs/getting-started/quickstart.md", (5,), {})
        assert len(qs["submission"]["simulated_trajectories"]) == 2

        angles = jnp.linspace(2.6, 3.7, 10, dtype=jnp.float32)
        wrapped = jnp.arctan2(jnp.sin(angles), jnp.cos(angles))
        ref_poses = jnp.stack(
            [15.0 * jnp.sin(angles), -15.0 * jnp.cos(angles), wrapped],
            axis=-1,
        )
        planners_ns = _run_page_blocks(
            "docs/user-guide/planners.md",
            (1, 2, 3),
            {"reference_poses": ref_poses},
        )
        assert planners_ns["action"].planned_trajectory.shape == (12, 4)
        assert bool(jnp.all(jnp.isfinite(planners_ns["action"].planned_trajectory)))
        assert planners_ns["result"].poses.shape == (10, 3)
        assert bool(planners_ns["result"].converged)

    def test_physics_and_occupancy_snippets_execute(self) -> None:
        """Physics and occupancy user-guide blocks run and produce finite predictions."""
        from diffav.core.types import (
            AgentState,
            AgentType,
            MapFeature,
            MapFeatureType,
            SceneContext,
        )

        _run_page_blocks("docs/user-guide/physics.md", (1, 2), {})
        ego = AgentState(
            position=jnp.array([0.0, 0.0]),
            heading=0.0,
            velocity=10.0,
            acceleration=0.0,
            agent_type=AgentType.VEHICLE,
        )
        scene = SceneContext(
            ego_state=ego,
            agent_states=(
                AgentState(
                    position=jnp.array([10.0, 0.0]),
                    heading=0.0,
                    velocity=8.0,
                    acceleration=0.0,
                    agent_type=AgentType.VEHICLE,
                ),
            ),
            map_features=(
                MapFeature(
                    polyline_points=jnp.array([[0.0, 0.0], [10.0, 0.0]]),
                    feature_type=MapFeatureType.LANE,
                ),
            ),
            timestamps=jnp.arange(11, dtype=jnp.float32) * 0.1,
        )
        occ_ns = _run_page_blocks(
            "docs/user-guide/occupancy.md",
            (1, 2, 3),
            {"scene": scene, "reconstruction_loss": jnp.asarray(0.5, dtype=jnp.float32)},
            rewrites={
                1: (("grid_resolution=128", "grid_resolution=32"),),
                2: (("grid_resolution=128", "grid_resolution=32"),),
            },
        )
        assert occ_ns["prediction"].occupancy.shape == (1, 8, 3, 32, 32)
        assert bool(jnp.isfinite(occ_ns["total_loss"]))

    def test_evaluation_snippets_execute(self) -> None:
        """Evaluation metrics, MotionMetrics, SimAgentMetrics, and promotion blocks run."""
        shared_ns: dict[str, Any] = {
            "jax": jax,
            "jnp": jnp,
            "pred": jnp.zeros((10, 2), dtype=jnp.float32),
            "gt": jnp.ones((10, 2), dtype=jnp.float32),
            "valid": jnp.ones((10,), dtype=jnp.float32),
            "pred_k": jnp.zeros((6, 10, 2), dtype=jnp.float32),
            "pred_all": jnp.zeros((6, 2, 80, 2), dtype=jnp.float32),
            "ground_truth": jnp.zeros((2, 80, 7), dtype=jnp.float32),
            "gt_valid": jnp.ones((2, 80), dtype=jnp.float32),
            "object_type": jnp.zeros((2,), dtype=jnp.int32),
            "pred_traj": jnp.zeros((2, 2, 80, 4), dtype=jnp.float32),
            "road_edge_dists": -jnp.ones((2, 80), dtype=jnp.float32),
            "candidate_pass": jnp.ones((20,), dtype=jnp.float32),
            "baseline_pass": jnp.ones((20,), dtype=jnp.float32),
            "candidate_ade": jnp.linspace(1.0, 1.5, 20, dtype=jnp.float32),
            "baseline_ade": jnp.linspace(1.1, 1.6, 20, dtype=jnp.float32),
        }
        motion_ns = _run_page_blocks("docs/user-guide/evaluation.md", (1, 3), dict(shared_ns))
        assert "VEHICLE/minADE" in motion_ns["result"]
        assert bool(jnp.isfinite(motion_ns["ade_value"]))

        sim_ns = _run_page_blocks("docs/user-guide/evaluation.md", (4, 8), dict(shared_ns))
        assert 0.0 <= float(sim_ns["result"].metametric) <= 1.0
        assert sim_ns["report"].policy.decision in ("promote", "hold", "rollback")

    def test_sensor_alignment_and_tokenization_snippets_execute(self) -> None:
        """Sensor simulation, safety reward, and tokenization blocks run cleanly."""
        sensor_ns = _run_page_blocks(
            "docs/user-guide/sensor.md",
            (1, 2, 3, 4, 5),
            {"image": jnp.full((8, 8, 3), 0.5, dtype=jnp.float32)},
            rewrites={
                1: (
                    ("height=64, width=64", "height=8, width=8"),
                    ("num_samples=64", "num_samples=8"),
                ),
                4: (("num_beams=64", "num_beams=16"), ("num_steps=64", "num_steps=16")),
            },
        )
        assert sensor_ns["result"].pixels.shape == (8, 8, 3)
        assert sensor_ns["augmented_image"].shape == (8, 8, 3)
        assert sensor_ns["cloud"].points.shape == (16, 3)

        align_ns = _run_page_blocks(
            "docs/user-guide/alignment.md",
            (1, 2),
            {"trajectories": jnp.zeros((2, 4, 8, 4), dtype=jnp.float32)},
        )
        assert align_ns["collision_scores"].shape == (2,)
        assert align_ns["kinematic_scores"].shape == (2,)
        tok_ns = _run_page_blocks(
            "docs/user-guide/tokenization.md",
            (3,),
            {},
            rewrites={
                3: (("embed_dim=256", "embed_dim=32"), ("num_egnn_layers=3", "num_egnn_layers=1")),
            },
        )
        assert tok_ns["tokenizer"] is not None

    @pytest.mark.slow
    def test_model_alignment_and_sdk_snippets_execute(self) -> None:
        """Diffusion, Flow Matching, Flow-GRPO, Weight Soup, and ScenarioMiner blocks run."""
        from diffav.core.types import SceneContext, TrajectoryPrediction
        from diffav.models import (
            DiffusionScheduleConfig,
            FlowScheduleConfig,
            TrajectoryDiffusionConfig,
            TrajectoryDiffusionModel,
            TrajectoryFlowConfig,
            TrajectoryFlowModel,
        )

        # Models guide: diffusion loss + flow matching loss/sample.
        models_ns = _run_page_blocks(
            "docs/user-guide/models.md",
            (2, 4),
            {
                "trajectories": jnp.zeros((2, 8, 4), dtype=jnp.float32),
                "scene_context": jnp.ones((2, 64), dtype=jnp.float32),
            },
            rewrites={
                2: (
                    (
                        "hidden_dim=128, num_blocks=2, num_heads=4",
                        "hidden_dim=32, num_blocks=1, num_heads=2, "
                        "future_steps=8, num_agents_max=4",
                    ),
                ),
                4: (
                    ("hidden_dim=128,", "hidden_dim=32, future_steps=8, num_agents_max=4,"),
                    ("num_blocks=2,", "num_blocks=1,"),
                    ("num_steps=16,", "num_steps=4,"),
                ),
            },
        )
        assert bool(jnp.isfinite(models_ns["loss"]))
        assert models_ns["prediction"].trajectories.shape == (2, 8, 4)

        # Alignment guide: weight soup + Flow-GRPO steering.
        diff_cfg = TrajectoryDiffusionConfig(
            hidden_dim=32,
            num_blocks=1,
            num_heads=2,
            future_steps=8,
            num_agents_max=4,
            context_dim=16,
            schedule=DiffusionScheduleConfig(num_timesteps=4),
        )
        base = TrajectoryDiffusionModel(diff_cfg, rngs=nnx.Rngs(params=jax.random.key(0)))
        flow_cfg = TrajectoryFlowConfig(
            hidden_dim=32,
            num_blocks=1,
            num_heads=2,
            future_steps=8,
            num_agents_max=4,
            context_dim=16,
            schedule=FlowScheduleConfig(num_steps=4),
        )
        flow_model = TrajectoryFlowModel(flow_cfg, rngs=nnx.Rngs(params=jax.random.key(1)))
        align_ns = _run_page_blocks(
            "docs/user-guide/alignment.md",
            (8, 9),
            {
                "base": base,
                "safety_expert": nnx.clone(base, arrays=True),
                "adversary_expert": nnx.clone(base, arrays=True),
                "flow_model": flow_model,
                "scene_contexts": jnp.ones((2, 2, 16), dtype=jnp.float32),
            },
        )
        assert isinstance(align_ns["soup_model"], TrajectoryDiffusionModel)
        assert bool(jnp.isfinite(align_ns["metrics"].total_loss))

        # README Quick Start & SDK steer().
        def my_planner_fn(context: SceneContext) -> TrajectoryPrediction:
            n = len(context.agent_states)
            return TrajectoryPrediction(
                trajectories=jnp.zeros((n, 80, 4)),
                agent_ids=tuple(f"agent_{i}" for i in range(n)),
            )

        readme_ns = _run_page_blocks(
            "README.md",
            (1,),
            {"my_planner_fn": my_planner_fn},
            rewrites={
                1: (
                    ("MinerConfig()", "MinerConfig(num_diffusion_steps=2, max_agents=4)"),
                    ('density="high", count=16', 'density="low", count=2'),
                    ("budget=8", "budget=1, perturbation_steps=1"),
                ),
            },
        )
        assert "ade" in readme_ns["report"].metric_values
        sdk_ns = _run_page_blocks(
            "docs/user-guide/sdk.md",
            (4,),
            {"miner": readme_ns["miner"]},
            rewrites={4: (('"medium",', '"low",'), ("count=8,", "count=2,"))},
        )
        assert len(sdk_ns["steered"]) == 2
