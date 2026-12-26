"""Tests for 10/10 WOSAC 2025 metametric features, neighbor masking, and hermetic oracle."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest
from substrax.testing.accuracy import assert_forward_error

from diffav.core.geometry import compute_rounded_box_distances, RoadEdges
from diffav.evaluation.wosac_metametric import (
    compute_metametric_features,
    compute_red_light_violation,
    compute_time_to_collision,
    MetametricFeatures,
    OBJECT_TYPE_VEHICLE,
    sim_validity_from_log,
    TrafficSignalTrack,
    WosacMetametric,
)
from diffav.evaluation.wosac_oracle import (
    build_oracle_command,
    default_oracle_runner,
    main as oracle_main,
    run_wosac_oracle,
    WosacOracleError,
)


def _simple_road_edges() -> RoadEdges:
    poly = np.array(
        [[-100.0, -20.0, 0.0], [200.0, -20.0, 0.0], [200.0, 20.0, 0.0], [-100.0, 20.0, 0.0]],
        dtype=np.float32,
    )
    return RoadEdges.from_polylines([poly])


class TestWosacTenFeatureAndNeighborMasking:
    """Neighbor-validity masking, rounded-OBB SDF, two-tier TTC, red-light, and 1.0 weight sum."""

    def test_invalid_neighbor_cannot_cause_phantom_collision_or_dilute_indication(self) -> None:
        # Agent 0 is valid at (0, 0); Agent 1 is INVALID and also placed at (0, 0);
        # Agent 2 is valid at (10, 0). Nearest object for Agent 0 MUST be 10.0, not 0.0!
        traj = jnp.zeros((2, 3, 5, 4), dtype=jnp.float32)
        traj = traj.at[:, 2, :, 0].set(10.0)
        valid = jnp.array(
            [
                [True, True, True, True, True],
                [False, False, False, False, False],
                [True, True, True, True, True],
            ]
        )
        feats = compute_metametric_features(traj, valid, _simple_road_edges())
        assert_forward_error(
            feats.distance_to_nearest_object[:, 0, :],
            np.full((2, 5), 10.0, dtype=np.float64),
            condition=1.0,
            what="nearest distance ignoring invalid overlapping slot",
        )
        assert not bool(jnp.any(feats.collision_per_step[:, 0, :]))

    def test_rounded_box_signed_distance_exact_clearance_and_overlap(self) -> None:
        # Two 4.0m x 2.0m vehicles facing +x at (0, 0) and (5.0, 0) -> gap is 5.0 - 4.0 = 1.0m.
        centers = jnp.array([[0.0, 0.0], [5.0, 0.0]], dtype=jnp.float32)
        headings = jnp.array([0.0, 0.0], dtype=jnp.float32)
        dims = jnp.array([[4.0, 2.0], [4.0, 2.0]], dtype=jnp.float32)
        valid = jnp.array([True, True])
        dists = compute_rounded_box_distances(centers, headings, dims, valid)
        assert_forward_error(
            dists,
            np.array([1.0, 1.0], dtype=np.float64),
            condition=1.0,
            what="bumper-to-bumper rounded OBB clearance",
        )

        # Overlapping at (0, 0) and (2.0, 0) -> negative signed distance.
        overlap_dists = compute_rounded_box_distances(
            jnp.array([[0.0, 0.0], [2.0, 0.0]], dtype=jnp.float32),
            headings,
            dims,
            valid,
        )
        assert bool(jnp.all(overlap_dists < 0.0))

    def test_two_tier_ttc_rear_end_and_diverging(self) -> None:
        # Follower at x=0 moving +10 m/s, leader stationary at x=14 (4m boxes -> 10m gap).
        steps = 6
        t_grid = jnp.arange(steps, dtype=jnp.float32) * 0.1
        follower_x = 10.0 * t_grid
        leader_x = jnp.full((steps,), 14.0)
        traj = jnp.zeros((1, 2, steps, 4), dtype=jnp.float32)
        traj = traj.at[0, 0, :, 0].set(follower_x).at[0, 0, :, 3].set(10.0)
        traj = traj.at[0, 1, :, 0].set(leader_x)
        dims = jnp.array([[4.0, 2.0], [4.0, 2.0]], dtype=jnp.float32)
        valid = jnp.ones((2, steps), dtype=bool)

        ttc = compute_time_to_collision(traj, dims, valid)
        assert_forward_error(
            ttc[0, 0, 2],
            np.float64(0.8),
            condition=1.0,
            what="follower longitudinal TTC",
        )
        np.testing.assert_array_equal(np.asarray(ttc[0, 1, 2]), np.float32(5.0))

    def test_red_light_violation_and_full_10_feature_weight_sum_one(self) -> None:
        # Agent 0 crosses stop point x=2.0 from x=0 to x=5 while signal state is RED (1);
        # Agent 1 stays behind stop point at x=-3.0.
        steps = 6
        x0 = jnp.linspace(0.0, 5.0, steps)
        x1 = jnp.full((steps,), -3.0)
        traj = jnp.zeros((4, 2, steps, 4), dtype=jnp.float32)
        traj = traj.at[:, 0, :, 0].set(x0[None, :])
        traj = traj.at[:, 1, :, 0].set(x1[None, :])
        valid = jnp.ones((2, steps), dtype=bool)
        dims = jnp.array([[4.5, 2.0], [4.5, 2.0]], dtype=jnp.float32)
        signals = TrafficSignalTrack(
            stop_points=jnp.broadcast_to(
                jnp.array([[[2.0, 0.0]]], dtype=jnp.float32), (1, steps, 2)
            ),
            directions=jnp.broadcast_to(
                jnp.array([[[1.0, 0.0]]], dtype=jnp.float32), (1, steps, 2)
            ),
            states=jnp.ones((1, steps), dtype=jnp.int32),  # 1 = LANE_STATE_ARROW_STOP / RED
            valid=jnp.ones((1, steps), dtype=bool),
            lane_polylines=jnp.array([[[-5.0, 0.0], [10.0, 0.0]]], dtype=jnp.float32),
            lane_valid=jnp.ones((1, 2), dtype=bool),
            signal_lane_indices=jnp.array([0], dtype=jnp.int32),
        )

        violations = compute_red_light_violation(traj, valid, signals)
        assert bool(jnp.any(violations[:, 0, :]))
        assert not bool(jnp.any(violations[:, 1, :]))

        log_feats = compute_metametric_features(
            traj[:1], valid, _simple_road_edges(), box_dimensions=dims, traffic_signals=signals
        )
        sim_feats = compute_metametric_features(
            traj, valid, _simple_road_edges(), box_dimensions=dims, traffic_signals=signals
        )
        result = WosacMetametric().compute(log_feats, sim_feats)
        assert len(result.per_feature) == 10
        assert result.active_weight_sum == pytest.approx(1.0)
        assert set(result.per_feature) >= {"time_to_collision", "traffic_light_violation"}
        # as_dict and concat round-trip cleanly with both optional and omitted fields.
        assert "time_to_collision" in sim_feats.as_dict()
        merged = MetametricFeatures.concat([sim_feats, sim_feats])
        assert merged.linear_speed.shape[0] == 2 * sim_feats.linear_speed.shape[0]

    def test_adjacent_go_through_lane_not_flagged_by_red_turn_pocket(self) -> None:
        """Vehicle in adjacent GO through-lane (y=0) beside ARROW_STOP pocket (y=3.0) scores 0."""
        steps = 6
        x0 = jnp.linspace(0.0, 5.0, steps)
        traj = jnp.zeros((1, 1, steps, 4), dtype=jnp.float32).at[0, 0, :, 0].set(x0)
        valid = jnp.ones((1, steps), dtype=bool)
        # Lane 0 is the GO through lane at y=0; Lane 1 is the RED left-turn pocket at y=3.0.
        lane_polys = jnp.array(
            [
                [[-5.0, 0.0], [10.0, 0.0]],
                [[-5.0, 3.0], [10.0, 3.0]],
            ],
            dtype=jnp.float32,
        )
        signals = TrafficSignalTrack(
            stop_points=jnp.broadcast_to(
                jnp.array([[[2.0, 3.0]]], dtype=jnp.float32), (1, steps, 2)
            ),
            directions=jnp.broadcast_to(
                jnp.array([[[1.0, 0.0]]], dtype=jnp.float32), (1, steps, 2)
            ),
            states=jnp.ones((1, steps), dtype=jnp.int32),  # ARROW_STOP on lane 1
            valid=jnp.ones((1, steps), dtype=bool),
            lane_polylines=lane_polys,
            lane_valid=jnp.ones((2, 2), dtype=bool),
            signal_lane_indices=jnp.array([1], dtype=jnp.int32),
        )
        violations = compute_red_light_violation(traj, valid, signals)
        assert not bool(jnp.any(violations))

        # Empty lane_polylines is rejected rather than silently falling back to corridor matching.
        empty_lanes = TrafficSignalTrack(
            stop_points=signals.stop_points,
            directions=signals.directions,
            states=signals.states,
            valid=signals.valid,
            lane_polylines=jnp.zeros((0, 2, 2), dtype=jnp.float32),
            lane_valid=jnp.zeros((0, 2), dtype=bool),
            signal_lane_indices=jnp.array([0], dtype=jnp.int32),
        )
        with pytest.raises(ValueError, match="lane_polylines"):
            compute_red_light_violation(traj, valid, empty_lanes)

    def test_traffic_signal_track_from_wod_dict_populates_lanes_and_ignores_through_lane(
        self,
    ) -> None:
        """WOD adapter extracts all lane centerlines and binds signals to controlled lanes."""
        from diffav.adapters.wod import traffic_signal_track_from_wod_dict

        steps = 6
        # Lane 10: uncontrolled through lane at y=0.0; Lane 20: red left-turn pocket at y=3.0
        # with stop line set back by 5 m at x=-3.0.
        rg_xyz = np.array(
            [
                [-10.0, 0.0, 0.0],
                [10.0, 0.0, 0.0],
                [-10.0, 3.0, 0.0],
                [10.0, 3.0, 0.0],
            ],
            dtype=np.float32,
        )
        rg_dir = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (4, 1))
        tl_id = np.zeros((steps, 16), dtype=np.int64)
        tl_state = np.zeros((steps, 16), dtype=np.int32)
        tl_valid = np.zeros((steps, 16), dtype=np.int64)
        tl_x = np.zeros((steps, 16), dtype=np.float32)
        tl_y = np.zeros((steps, 16), dtype=np.float32)
        tl_id[:, 0] = 20
        tl_state[:, 0] = 1  # ARROW_STOP on lane 20 only
        tl_valid[:, 0] = 1
        tl_x[:, 0] = -3.0
        tl_y[:, 0] = 3.0

        wod_dict = {
            "roadgraph_samples/xyz": rg_xyz,
            "roadgraph_samples/dir": rg_dir,
            "roadgraph_samples/type": np.array([[1], [1], [1], [1]], dtype=np.int64),
            "roadgraph_samples/id": np.array([[10], [10], [20], [20]], dtype=np.int64),
            "roadgraph_samples/valid": np.ones((4, 1), dtype=np.int64),
            "traffic_light_state/future/id": tl_id,
            "traffic_light_state/future/state": tl_state,
            "traffic_light_state/future/valid": tl_valid,
            "traffic_light_state/future/x": tl_x,
            "traffic_light_state/future/y": tl_y,
        }
        track = traffic_signal_track_from_wod_dict(wod_dict, num_steps=steps)
        assert track.lane_polylines.shape == (2, 2, 2)
        assert track.stop_points.shape == (1, steps, 2)
        assert int(track.signal_lane_indices[0]) == 1

        # Vehicle 0 drives through y=0.0 past x=-3.0 -> no violation;
        # Vehicle 1 runs red turn pocket at y=3.0 past x=-3.0 -> violation.
        xs = jnp.linspace(-6.0, 2.0, steps)
        traj = jnp.zeros((1, 2, steps, 4), dtype=jnp.float32)
        traj = traj.at[0, 0, :, 0].set(xs)
        traj = traj.at[0, 1, :, 0].set(xs).at[0, 1, :, 1].set(3.0)
        valid = jnp.ones((2, steps), dtype=bool)
        violations = compute_red_light_violation(traj, valid, track)
        assert not bool(jnp.any(violations[0, 0]))
        assert bool(jnp.any(violations[0, 1]))

    def test_post_dropout_sim_collision_detected_and_pedestrian_excluded_from_ttc(self) -> None:
        """Post-dropout simulated collisions stay scored; pedestrians excluded from TTC."""
        steps = 6
        # Logged track 0 drops out after t=2; simulated rollout collides at t=4!
        log_valid = jnp.array(
            [
                [True, True, True, False, False, False],
                [True, True, True, True, True, True],
            ]
        )
        sim_valid = sim_validity_from_log(log_valid)
        log_traj = jnp.zeros((1, 2, steps, 4), dtype=jnp.float32).at[0, 1, :, 0].set(20.0)
        sim_traj = jnp.broadcast_to(log_traj, (4, 2, steps, 4)).at[:, 0, 4, 0].set(20.0)
        object_types = jnp.array([OBJECT_TYPE_VEHICLE, 2], dtype=jnp.int32)  # vehicle, pedestrian
        dims = jnp.array([[4.5, 2.0], [0.8, 0.8]], dtype=jnp.float32)

        log_f = compute_metametric_features(
            log_traj,
            log_valid,
            _simple_road_edges(),
            box_dimensions=dims,
            object_types=object_types,
        )
        sim_f = compute_metametric_features(
            sim_traj,
            sim_valid,
            _simple_road_edges(),
            box_dimensions=dims,
            object_types=object_types,
        )
        assert bool(jnp.all(sim_f.collision_per_step[:, 0, 4]))
        assert sim_f.time_to_collision is not None
        # Non-vehicle agent 1 gets sentinel max_ttc=5.0 everywhere.
        np.testing.assert_array_equal(
            np.asarray(sim_f.time_to_collision[:, 1, :]),
            np.full((4, steps), 5.0, dtype=np.float32),
        )
        res = WosacMetametric().compute(log_f, sim_f)
        # Simulated collision disagrees with logged non-collision -> collision likelihood < 0.5.
        assert res.per_feature["collision_indication"] < 0.5


class TestWosacHermeticSubprocessOracle:
    """Hermetic subprocess oracle protocol without in-process WOD/TF imports."""

    def test_run_wosac_oracle_roundtrip_and_nonzero_exit_error(self, tmp_path: Path) -> None:
        cmd = build_oracle_command(
            python_executable=Path("/usr/bin/python3"),
            payload_path=tmp_path / "payload.npz",
            output_path=tmp_path / "scores.json",
        )
        assert cmd[0] == "/usr/bin/python3"

        def fake_runner(argv: Sequence[str]) -> int:
            out_idx = list(argv).index("--output") + 1
            Path(argv[out_idx]).write_text(
                json.dumps({"metametric": 0.8125, "active_weight_sum": 1.0}),
                encoding="utf-8",
            )
            return 0

        traj = jnp.zeros((2, 2, 5, 4), dtype=jnp.float32)
        valid = jnp.ones((2, 5), dtype=bool)
        scored = run_wosac_oracle(
            log_trajectories=traj[:1],
            sim_trajectories=traj,
            valid=valid,
            road_edges=_simple_road_edges(),
            workdir=tmp_path,
            python_executable=Path("/usr/bin/python3"),
            box_dimensions=jnp.ones((2, 2), dtype=jnp.float32),
            runner=fake_runner,
        )
        assert scored["metametric"] == pytest.approx(0.8125)

        assert default_oracle_runner([sys.executable, "-c", "pass"]) == 0
        with pytest.raises(WosacOracleError, match="exited 3"):
            default_oracle_runner([sys.executable, "-c", "import sys; sys.exit(3)"])

        with pytest.raises(WosacOracleError, match="non-zero exit status 2"):
            run_wosac_oracle(
                log_trajectories=traj[:1],
                sim_trajectories=traj,
                valid=valid,
                road_edges=_simple_road_edges(),
                workdir=tmp_path / "rc2",
                python_executable=Path("/usr/bin/python3"),
                runner=lambda _argv: 2,
            )

        with pytest.raises(WosacOracleError, match="did not write expected output file"):
            run_wosac_oracle(
                log_trajectories=traj[:1],
                sim_trajectories=traj,
                valid=valid,
                road_edges=_simple_road_edges(),
                workdir=tmp_path / "missing_out",
                python_executable=Path("/usr/bin/python3"),
                runner=lambda _argv: 0,
            )

        # Stale output JSON from an earlier run must be unlinked before runner executes.
        stale_dir = tmp_path / "stale_out"
        stale_dir.mkdir(parents=True, exist_ok=True)
        (stale_dir / "wosac_oracle_scores.json").write_text(
            '{"metametric": 0.99}', encoding="utf-8"
        )
        with pytest.raises(WosacOracleError, match="did not write expected output file"):
            run_wosac_oracle(
                log_trajectories=traj[:1],
                sim_trajectories=traj,
                valid=valid,
                road_edges=_simple_road_edges(),
                workdir=stale_dir,
                python_executable=Path("/usr/bin/python3"),
                runner=lambda _argv: 0,
            )


def _make_mock_wod_modules() -> tuple[Any, Any, Any]:
    """Build lightweight stub modules mimicking ``waymo_open_dataset`` protos and metrics."""
    import types

    class _ListWithAdd(list[Any]):
        def __init__(self, factory: Any) -> None:
            super().__init__()
            self._factory = factory

        def add(self) -> Any:
            item = self._factory()
            self.append(item)
            return item

    class _AttrObj:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)

    def _make_track() -> Any:
        return _AttrObj(id=0, object_type=1, states=_ListWithAdd(_AttrObj))

    def _make_feature() -> Any:
        return _AttrObj(id=0, road_edge=_AttrObj(polyline=_ListWithAdd(_AttrObj)))

    def _make_scenario(scenario_id: str = "") -> Any:
        return _AttrObj(
            scenario_id=scenario_id,
            timestamps_seconds=[],
            current_time_index=0,
            tracks=_ListWithAdd(_make_track),
            map_features=_ListWithAdd(_make_feature),
        )

    def _make_sim_traj() -> Any:
        return _AttrObj(object_id=0, center_x=[], center_y=[], center_z=[], heading=[])

    def _make_joint_scene() -> Any:
        return _AttrObj(simulated_trajectories=_ListWithAdd(_make_sim_traj))

    def _make_rollouts(scenario_id: str = "") -> Any:
        return _AttrObj(scenario_id=scenario_id, joint_scenes=_ListWithAdd(_make_joint_scene))

    fake_metrics = types.ModuleType("waymo_open_dataset.wdl_limited.sim_agents_metrics.metrics")
    fake_metrics.load_metrics_config = lambda: {"version": "2025"}  # type: ignore[attr-defined]
    fake_metrics.compute_scenario_metrics_for_bundle = (  # type: ignore[attr-defined]
        lambda _cfg, sc, ro: _AttrObj(
            metametric=0.75,
            num_tracks=float(len(sc.tracks)),
            num_rollouts=float(len(ro.joint_scenes)),
        )
    )
    fake_scenario_pb2 = types.ModuleType("waymo_open_dataset.protos.scenario_pb2")
    fake_scenario_pb2.Scenario = _make_scenario  # type: ignore[attr-defined]
    fake_sub_pb2 = types.ModuleType("waymo_open_dataset.protos.sim_agents_submission_pb2")
    fake_sub_pb2.ScenarioRollouts = _make_rollouts  # type: ignore[attr-defined]
    return fake_metrics, fake_scenario_pb2, fake_sub_pb2


class TestWosacOracleWorkerCLI:
    """Tests for the isolated WOSAC oracle worker CLI entry point."""

    def test_oracle_worker_cli_executes_with_mocked_wod_module(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``python -m diffav.evaluation.wosac_oracle`` parses payload and writes scores JSON."""
        import types

        fake_metrics, fake_sc_pb2, fake_sub_pb2 = _make_mock_wod_modules()

        for mod_name, mod in (
            ("waymo_open_dataset", types.ModuleType("waymo_open_dataset")),
            ("waymo_open_dataset.wdl_limited", types.ModuleType("waymo_open_dataset.wdl_limited")),
            (
                "waymo_open_dataset.wdl_limited.sim_agents_metrics",
                types.ModuleType("waymo_open_dataset.wdl_limited.sim_agents_metrics"),
            ),
            ("waymo_open_dataset.wdl_limited.sim_agents_metrics.metrics", fake_metrics),
            ("waymo_open_dataset.protos", types.ModuleType("waymo_open_dataset.protos")),
            ("waymo_open_dataset.protos.scenario_pb2", fake_sc_pb2),
            ("waymo_open_dataset.protos.sim_agents_submission_pb2", fake_sub_pb2),
        ):
            monkeypatch.setitem(sys.modules, mod_name, mod)

        traj = jnp.zeros((2, 2, 5, 4), dtype=jnp.float32)
        valid = jnp.ones((2, 5), dtype=bool)
        payload = tmp_path / "payload.npz"
        output = tmp_path / "scores.json"
        edges = _simple_road_edges()
        np.savez(
            payload,
            log_trajectories=np.asarray(traj[:1], dtype=np.float32),
            sim_trajectories=np.asarray(traj, dtype=np.float32),
            valid=np.asarray(valid, dtype=bool),
            road_edge_polylines=np.asarray(edges.polylines, dtype=np.float32),
            road_edge_is_cyclic=np.asarray(edges.is_cyclic, dtype=bool),
        )
        rc = oracle_main(["--payload", str(payload), "--output", str(output)])
        assert rc == 0
        parsed = json.loads(output.read_text(encoding="utf-8"))
        assert parsed == {"metametric": 0.75, "num_tracks": 2, "num_rollouts": 2}

    def test_build_wod_protos_filters_padded_polyline_vertices_and_empty_rows(self) -> None:
        """Channel-3 padded (0, 0, 0) vertices and <2-point polylines are excluded from protos."""
        from diffav.evaluation.wosac_oracle import (
            _build_wod_protos,  # pyright: ignore[reportPrivateUsage]
        )

        _, fake_sc_pb2, fake_sub_pb2 = _make_mock_wod_modules()
        # Polyline 0: 3 valid vertices + 2 padded (0, 0, 0, 0) vertices.
        # Polyline 1: only 1 valid vertex -> must be omitted.
        # Polyline 2: all-padded row -> must be omitted.
        # Polyline 3: 2 valid vertices + 3 padded vertices -> kept with sequential feature.id=2.
        polylines = np.array(
            [
                [
                    [10.0, 20.0, 1.0, 1.0],
                    [15.0, 20.0, 1.0, 1.0],
                    [20.0, 20.0, 1.0, 1.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                ],
                [
                    [30.0, 40.0, 0.0, 1.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                ],
                np.zeros((5, 4), dtype=np.float32),
                [
                    [-5.0, 2.0, 0.5, 1.0],
                    [-1.0, 2.0, 0.5, 1.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                ],
            ],
            dtype=np.float32,
        )
        traj = np.zeros((1, 1, 3, 4), dtype=np.float32)
        payload = {
            "log_trajectories": traj,
            "sim_trajectories": traj,
            "valid": np.ones((1, 3), dtype=bool),
            "road_edge_polylines": polylines,
        }
        scenario, _ = _build_wod_protos(payload, fake_sc_pb2, fake_sub_pb2)
        assert len(scenario.map_features) == 2
        assert [feat.id for feat in scenario.map_features] == [1, 2]
        assert len(scenario.map_features[0].road_edge.polyline) == 3
        assert len(scenario.map_features[1].road_edge.polyline) == 2
        for feat in scenario.map_features:
            for pt in feat.road_edge.polyline:
                assert (pt.x, pt.y, pt.z) != (0.0, 0.0, 0.0)


class TestWosacHistoryCornersAndEvaluatedSubset:
    """History prepend, 4 upright 3D bottom corners, and evaluated_agents masking."""

    def test_history_prepend_eliminates_left_edge_kinematic_nans(self) -> None:
        """Prepending history yields finite t=0,1 speeds and accelerations."""
        hist_t = jnp.arange(-5, 0, dtype=jnp.float32) * 0.1
        fut_t = jnp.arange(0, 8, dtype=jnp.float32) * 0.1
        speed = 5.0

        hist = jnp.zeros((1, 5, 4), dtype=jnp.float32)
        hist = hist.at[0, :, 0].set(speed * hist_t)
        fut = jnp.zeros((2, 1, 8, 4), dtype=jnp.float32)
        fut = fut.at[:, 0, :, 0].set(speed * fut_t[None, :])
        valid = jnp.ones((1, 8), dtype=bool)

        without_hist = compute_metametric_features(fut, valid, _simple_road_edges())
        with_hist = compute_metametric_features(
            fut, valid, _simple_road_edges(), history_trajectories=hist
        )
        assert bool(jnp.all(jnp.isnan(without_hist.linear_speed[:, 0, 0])))
        assert bool(jnp.all(jnp.isfinite(with_hist.linear_speed[:, 0, :2])))
        assert bool(jnp.all(jnp.isfinite(with_hist.linear_acceleration[:, 0, :2])))
        assert bool(jnp.all(jnp.isfinite(with_hist.angular_speed[:, 0, :2])))
        assert bool(jnp.all(jnp.isfinite(with_hist.angular_acceleration[:, 0, :2])))
        np.testing.assert_allclose(np.asarray(with_hist.linear_speed[:, 0, 0]), speed, atol=1e-4)

    def test_four_corner_box_offroad_detects_overhang_beyond_center(self) -> None:
        """A box whose center is inside the road but corner overhangs is marked off-road."""
        # Road is [-100, 200] x [-20, 20]. Place a 4.0m x 2.0m car at y = 19.5 facing +y (pi/2):
        # center is 0.5m inside road, but front bumper corners lie at y = 21.5 -> +1.5m off-road.
        traj = jnp.zeros((1, 1, 3, 4), dtype=jnp.float32)
        traj = traj.at[0, 0, :, 1].set(19.5).at[0, 0, :, 2].set(jnp.pi / 2.0)
        valid = jnp.ones((1, 3), dtype=bool)
        dims = jnp.array([[4.0, 2.0]], dtype=jnp.float32)

        center_only = compute_metametric_features(traj, valid, _simple_road_edges())
        with_corners = compute_metametric_features(
            traj, valid, _simple_road_edges(), box_dimensions=dims
        )
        assert not bool(jnp.any(center_only.offroad_per_step))
        assert bool(jnp.all(with_corners.offroad_per_step))
        np.testing.assert_allclose(
            np.asarray(with_corners.distance_to_road_edge), 1.5, rtol=1e-4, atol=1e-4
        )

    def test_evaluated_agents_restricts_scoring_while_preserving_obstacles(self) -> None:
        """Non-evaluated agents drop out of likelihoods while remaining obstacles."""
        # Agent 0 drives smoothly on-road; Agent 1 is parked off-road in log & on-road in sim.
        steps = 8
        t = jnp.arange(steps, dtype=jnp.float32) * 0.1
        log_traj = jnp.zeros((1, 2, steps, 4), dtype=jnp.float32)
        log_traj = log_traj.at[0, 0, :, 0].set(5.0 * t).at[0, 1, :, 1].set(30.0)
        sim_traj = jnp.broadcast_to(log_traj, (4, 2, steps, 4)).at[:, 1, :, 1].set(0.0)
        valid = jnp.ones((2, steps), dtype=bool)

        log_feats = compute_metametric_features(log_traj, valid, _simple_road_edges())
        sim_feats = compute_metametric_features(sim_traj, valid, _simple_road_edges())

        score_all = WosacMetametric().compute(log_feats, sim_feats)
        score_eval = WosacMetametric().compute(
            log_feats, sim_feats, evaluated_agents=jnp.array([True, False])
        )
        # Evaluating only Agent 0 (perfect match) raises offroad_indication likelihood.
        assert (
            score_eval.per_feature["offroad_indication"]
            > score_all.per_feature["offroad_indication"]
        )
