"""Hermetic subprocess oracle protocol for external WOSAC reference scoring.

Invokes an isolated Python environment containing the official Waymo Open
Dataset scorer over serialized ``.npz`` / ``.json`` artifacts without importing
TensorFlow or ``waymo_open_dataset`` into the ``diffav`` process.
"""

from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import jax
import numpy as np

from diffav.core.constants import WOD_STEP_DURATION_SECONDS
from diffav.core.geometry import RoadEdges


OracleCommandRunner = Callable[[Sequence[str]], int]
"""Callable executing an oracle command argv and returning its exit status."""


class WosacOracleError(RuntimeError):
    """Raised when the external WOSAC oracle subprocess fails or writes invalid output."""


def default_oracle_runner(command: Sequence[str]) -> int:
    """Execute ``command`` in a subprocess, raising :class:`WosacOracleError` on failure.

    Args:
        command: Complete command argument vector.

    Returns:
        ``0`` when the subprocess succeeds.

    Raises:
        WosacOracleError: If the subprocess exits with a non-zero return code.
    """
    completed = subprocess.run(  # noqa: S603
        list(command),
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        stderr_tail = completed.stderr[-2000:]
        msg = f"WOSAC oracle subprocess exited {completed.returncode}:\n{stderr_tail}"
        raise WosacOracleError(msg)
    return 0


def build_oracle_command(
    *,
    python_executable: Path,
    payload_path: Path,
    output_path: Path,
    driver_module: str = "diffav.evaluation.wosac_oracle",
) -> list[str]:
    """Construct the argv for invoking the external WOSAC oracle worker.

    Args:
        python_executable: Interpreter inside the isolated WOD oracle virtualenv.
        payload_path: Path to the serialized ``.npz`` scenario/rollout payload.
        output_path: Destination JSON file where the oracle writes scores.
        driver_module: Python module entrypoint accepting ``--payload`` and ``--output``.

    Returns:
        Command argument vector starting with ``str(python_executable)``.
    """
    return [
        str(python_executable),
        "-m",
        driver_module,
        "--payload",
        str(payload_path),
        "--output",
        str(output_path),
    ]


def run_wosac_oracle(
    *,
    log_trajectories: jax.Array,
    sim_trajectories: jax.Array,
    valid: jax.Array,
    road_edges: RoadEdges,
    workdir: Path,
    python_executable: Path,
    box_dimensions: jax.Array | None = None,
    runner: OracleCommandRunner = default_oracle_runner,
) -> dict[str, Any]:
    """Serialize rollouts to ``workdir``, invoke the external oracle, and parse scores.

    Args:
        log_trajectories: Logged rollout array ``(1, num_agents, num_steps, 4)``.
        sim_trajectories: Simulated rollout array ``(num_rollouts, num_agents, num_steps, 4)``.
        valid: Per-agent, per-step boolean validity ``(num_agents, num_steps)``.
        road_edges: Oriented road-edge polylines.
        workdir: Directory for ``payload.npz`` and ``scores.json`` artifacts.
        python_executable: External Python interpreter with WOD installed.
        box_dimensions: Optional per-agent ``(num_agents, 2)`` ``[length, width]``.
        runner: Subprocess runner (injectable for hermetic unit testing and cgroup wrappers).

    Returns:
        Parsed JSON score mapping produced by the oracle subprocess.

    Raises:
        WosacOracleError: If the runner fails, returns non-zero, or produces no output JSON.
    """
    workdir.mkdir(parents=True, exist_ok=True)
    payload_path = workdir / "wosac_oracle_payload.npz"
    output_path = workdir / "wosac_oracle_scores.json"

    log_arr = np.asarray(log_trajectories, dtype=np.float32)
    sim_arr = np.asarray(sim_trajectories, dtype=np.float32)
    valid_arr = np.asarray(valid, dtype=bool)
    poly_arr = np.asarray(road_edges.polylines, dtype=np.float32)
    cyclic_arr = np.asarray(road_edges.is_cyclic, dtype=bool)
    if box_dimensions is None:
        np.savez(
            payload_path,
            log_trajectories=log_arr,
            sim_trajectories=sim_arr,
            valid=valid_arr,
            road_edge_polylines=poly_arr,
            road_edge_is_cyclic=cyclic_arr,
        )
    else:
        np.savez(
            payload_path,
            log_trajectories=log_arr,
            sim_trajectories=sim_arr,
            valid=valid_arr,
            road_edge_polylines=poly_arr,
            road_edge_is_cyclic=cyclic_arr,
            box_dimensions=np.asarray(box_dimensions, dtype=np.float32),
        )

    command = build_oracle_command(
        python_executable=python_executable,
        payload_path=payload_path,
        output_path=output_path,
    )
    # Remove any stale score artifact before launching the worker so a runner
    # that exits 0 without writing fresh output cannot silently reuse old scores.
    output_path.unlink(missing_ok=True)
    returncode = runner(command)
    if returncode != 0:
        msg = f"WOSAC oracle runner returned non-zero exit status {returncode}"
        raise WosacOracleError(msg)
    if not output_path.exists():
        msg = f"WOSAC oracle did not write expected output file {output_path}"
        raise WosacOracleError(msg)

    parsed: dict[str, Any] = json.loads(output_path.read_text(encoding="utf-8"))
    return parsed


def _proto_metrics_to_dict(metrics_obj: Any) -> dict[str, Any]:
    """Convert an upstream ``SimAgentMetrics`` protobuf or mapping into a JSON dict."""
    if isinstance(metrics_obj, dict):
        return dict(metrics_obj)
    if hasattr(metrics_obj, "ListFields"):
        return {
            field.name: float(value) if isinstance(value, (int, float)) else value
            for field, value in metrics_obj.ListFields()
        }
    return {
        key: float(getattr(metrics_obj, key))
        for key in dir(metrics_obj)
        if not key.startswith("_") and isinstance(getattr(metrics_obj, key), (int, float))
    }


def _populate_scenario_tracks(
    scenario: Any,
    log_traj: np.ndarray,
    valid: np.ndarray,
    dims: np.ndarray,
) -> None:
    """Populate logged agent tracks and per-step kinematic states on ``scenario``."""
    num_agents, num_steps = log_traj.shape[1], log_traj.shape[2]
    for agent_idx in range(num_agents):
        track = scenario.tracks.add()
        track.id = agent_idx + 1
        track.object_type = 1
        length = float(dims[agent_idx, 0])
        width = float(dims[agent_idx, 1])
        for step in range(num_steps):
            state = track.states.add()
            state.center_x = float(log_traj[0, agent_idx, step, 0])
            state.center_y = float(log_traj[0, agent_idx, step, 1])
            state.center_z = 0.0
            state.heading = float(log_traj[0, agent_idx, step, 2])
            speed = float(log_traj[0, agent_idx, step, 3])
            state.velocity_x = speed * float(np.cos(state.heading))
            state.velocity_y = speed * float(np.sin(state.heading))
            state.length = length
            state.width = width
            state.height = 1.6
            state.valid = bool(valid[agent_idx, step])


def _populate_rollouts(
    rollouts: Any,
    sim_traj: np.ndarray,
) -> None:
    """Populate simulated ``JointScene`` trajectories on ``rollouts``."""
    num_rollouts, num_agents, num_steps = sim_traj.shape[:3]
    for rollout_idx in range(num_rollouts):
        joint = rollouts.joint_scenes.add()
        for agent_idx in range(num_agents):
            traj = joint.simulated_trajectories.add()
            traj.object_id = agent_idx + 1
            traj.center_x.extend(float(v) for v in sim_traj[rollout_idx, agent_idx, :, 0])
            traj.center_y.extend(float(v) for v in sim_traj[rollout_idx, agent_idx, :, 1])
            traj.center_z.extend(0.0 for _ in range(num_steps))
            traj.heading.extend(float(v) for v in sim_traj[rollout_idx, agent_idx, :, 2])


def _build_wod_protos(
    payload: Any,
    scenario_pb2: Any,
    sim_agents_submission_pb2: Any,
) -> tuple[Any, Any]:
    """Assemble minimal ``Scenario`` and ``ScenarioRollouts`` protos from an ``.npz`` payload."""
    log_traj = np.asarray(payload["log_trajectories"], dtype=np.float32)  # (1, N, T, 4)
    sim_traj = np.asarray(payload["sim_trajectories"], dtype=np.float32)  # (K, N, T, 4)
    valid = np.asarray(payload["valid"], dtype=bool)  # (N, T)
    polylines = np.asarray(payload["road_edge_polylines"], dtype=np.float32)  # (P, M, 3 or 4)
    _, num_agents, num_steps = sim_traj.shape[:3]
    dims = (
        np.asarray(payload["box_dimensions"], dtype=np.float32)
        if "box_dimensions" in payload
        else np.tile(np.array([[4.5, 2.0]], dtype=np.float32), (num_agents, 1))
    )

    scenario = scenario_pb2.Scenario(scenario_id="diffav_oracle_scenario")
    scenario.timestamps_seconds.extend(
        float(step * WOD_STEP_DURATION_SECONDS) for step in range(num_steps)
    )
    scenario.current_time_index = 0
    _populate_scenario_tracks(scenario, log_traj, valid, dims)

    has_valid_channel = polylines.ndim == 3 and polylines.shape[-1] >= 4
    next_feature_id = 1
    for poly_idx in range(polylines.shape[0]):
        poly = polylines[poly_idx]
        valid_pts = poly[poly[:, 3] > 0.5] if has_valid_channel else poly
        if valid_pts.shape[0] < 2:
            continue
        feature = scenario.map_features.add()
        feature.id = next_feature_id
        next_feature_id += 1
        for point in valid_pts:
            pt = feature.road_edge.polyline.add()
            pt.x = float(point[0])
            pt.y = float(point[1])
            pt.z = float(point[2])

    rollouts = sim_agents_submission_pb2.ScenarioRollouts(scenario_id=scenario.scenario_id)
    _populate_rollouts(rollouts, sim_traj)
    return scenario, rollouts


def run_oracle_worker(payload_path: Path, output_path: Path) -> dict[str, Any]:
    """Execute upstream WOD sim-agents scoring on ``payload_path`` and write JSON scores."""
    try:
        wod_metrics = importlib.import_module(
            "waymo_open_dataset.wdl_limited.sim_agents_metrics.metrics"
        )
        scenario_pb2 = importlib.import_module("waymo_open_dataset.protos.scenario_pb2")
        sim_agents_submission_pb2 = importlib.import_module(
            "waymo_open_dataset.protos.sim_agents_submission_pb2"
        )
    except ImportError as exc:
        msg = (
            "WOSAC oracle worker requires the upstream 'waymo_open_dataset' package "
            "in the isolated oracle Python environment."
        )
        raise WosacOracleError(msg) from exc

    with np.load(payload_path) as payload:
        scenario, rollouts = _build_wod_protos(payload, scenario_pb2, sim_agents_submission_pb2)

    config = wod_metrics.load_metrics_config()
    raw_metrics = wod_metrics.compute_scenario_metrics_for_bundle(config, scenario, rollouts)
    scores = _proto_metrics_to_dict(raw_metrics)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(scores, indent=2, sort_keys=True), encoding="utf-8")
    return scores


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``python -m diffav.evaluation.wosac_oracle``."""
    parser = argparse.ArgumentParser(
        description="Run the isolated Waymo Open Dataset WOSAC oracle worker."
    )
    parser.add_argument("--payload", type=Path, required=True, help="Input .npz payload path.")
    parser.add_argument("--output", type=Path, required=True, help="Output .json scores path.")
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        run_oracle_worker(args.payload, args.output)
    except WosacOracleError as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
