"""Tests for pure-JAX closed-loop ego planners and differentiable CBF-QP / MRM safety shield."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.testing.accuracy import assert_forward_error

from diffav.core.geometry import RoadEdges
from diffav.physics.kinematics import BicycleModelConfig
from diffav.planners import (
    calibrate_mrm_guard,
    cbf_qp_safety_filter,
    CBFShieldConfig,
    ClosedLoopPlanner,
    DifferentiableMPCShieldPlanner,
    IDMConfig,
    IDMRoutePlanner,
    MPCShieldPlannerConfig,
    PDMClosedConfig,
    PDMClosedPlanner,
    PiecewiseJerkSpeedConfig,
    PlannerAction,
    PlannerObservation,
    rollout_bicycle_controls,
    SelectiveMRMGuard,
    solve_piecewise_jerk_speed_qp,
)


def _straight_route(length_m: float = 120.0, num_points: int = 41) -> tuple[jax.Array, jax.Array]:
    xs = jnp.linspace(0.0, length_m, num_points, dtype=jnp.float32)
    ys = jnp.zeros_like(xs)
    return jnp.stack([xs, ys], axis=-1), jnp.ones((num_points,), dtype=bool)


def _obs(
    *,
    ego_speed: float = 10.0,
    agents: list[list[float]] | None = None,
    agent_valid: list[bool] | None = None,
    road_edges: RoadEdges | None = None,
    ego_uncertainty: float | None = None,
) -> PlannerObservation:
    route, route_valid = _straight_route()
    ego_state = jnp.array([0.0, 0.0, 0.0, ego_speed], dtype=jnp.float32)
    if agents is None:
        agent_arr = jnp.zeros((2, 4), dtype=jnp.float32)
        valid_arr = jnp.zeros((2,), dtype=bool)
    else:
        agent_arr = jnp.asarray(agents, dtype=jnp.float32)
        valid_arr = (
            jnp.ones((len(agents),), dtype=bool)
            if agent_valid is None
            else jnp.asarray(agent_valid, dtype=bool)
        )
    unc_arr = None if ego_uncertainty is None else jnp.asarray(ego_uncertainty, dtype=jnp.float32)
    return PlannerObservation(
        ego_state=ego_state,
        route_waypoints=route,
        route_valid=route_valid,
        agent_states=agent_arr,
        agent_valid=valid_arr,
        road_edges=road_edges,
        ego_uncertainty=unc_arr,
    )


class TestBicycleRolloutAndProtocol:
    """Shared kinematic bicycle integrator and PyTree contracts."""

    def test_constant_acceleration_matches_analytical_kinematics(self) -> None:
        """Zero-steering constant acceleration integrates exactly over H steps."""
        cfg = BicycleModelConfig(dt=0.1, max_velocity=40.0, max_acceleration=8.0)
        init = jnp.array([0.0, 0.0, 0.0, 5.0], dtype=jnp.float32)
        steps = 10
        acc = jnp.full((steps,), 2.0, dtype=jnp.float32)
        steer = jnp.zeros((steps,), dtype=jnp.float32)
        traj = rollout_bicycle_controls(init, acc, steer, config=cfg)

        # Exact discrete Euler-midpoint/trapezoidal positions in float64.
        dt = 0.1
        v = 5.0
        x = 0.0
        expected_x = []
        expected_v = []
        for _ in range(steps):
            x = x + v * dt + 0.5 * 2.0 * dt * dt
            v = v + 2.0 * dt
            expected_x.append(x)
            expected_v.append(v)

        assert traj.shape == (steps, 4)
        assert_forward_error(
            traj[:, 0],
            np.asarray(expected_x, dtype=np.float64),
            condition=1.0,
            what="constant-acceleration longitudinal position",
        )
        assert_forward_error(
            traj[:, 3],
            np.asarray(expected_v, dtype=np.float64),
            condition=1.0,
            what="constant-acceleration speed",
        )

    def test_actuator_lag_damps_step_input(self) -> None:
        """Positive actuator_tau smooths sudden acceleration step commands."""
        cfg = BicycleModelConfig(dt=0.1)
        init = jnp.array([0.0, 0.0, 0.0, 5.0], dtype=jnp.float32)
        acc = jnp.full((8,), 4.0, dtype=jnp.float32)
        steer = jnp.zeros((8,), dtype=jnp.float32)
        instant = rollout_bicycle_controls(init, acc, steer, config=cfg, actuator_tau=0.0)
        lagged = rollout_bicycle_controls(init, acc, steer, config=cfg, actuator_tau=0.3)
        assert float(lagged[0, 3]) < float(instant[0, 3])
        assert float(lagged[-1, 3]) > float(init[3])

    def test_observation_and_action_are_pytrees(self) -> None:
        obs = _obs()
        assert len(jax.tree_util.tree_leaves(obs)) >= 5
        planner = IDMRoutePlanner()
        assert isinstance(planner, ClosedLoopPlanner)
        action = planner.plan(obs)
        assert isinstance(action, PlannerAction)
        assert len(jax.tree_util.tree_leaves(action)) == 4


class TestIDMRoutePlanner:
    """Pure-JAX Intelligent Driver Model + Pure-Pursuit route follower."""

    def test_accelerates_on_free_road_and_brakes_for_slow_lead(self) -> None:
        planner = IDMRoutePlanner(IDMConfig(target_speed=15.0, horizon_steps=15))
        free_action = planner.plan(_obs(ego_speed=5.0))
        assert float(free_action.acceleration) > 1.0
        assert float(free_action.planned_trajectory[-1, 3]) > 5.0

        # Close slow lead directly ahead at x=8m, v=2m/s -> must brake hard.
        blocked_action = planner.plan(
            _obs(ego_speed=12.0, agents=[[8.0, 0.0, 0.0, 2.0]], agent_valid=[True])
        )
        assert float(blocked_action.acceleration) < -1.0

    def test_ignores_invalid_and_adjacent_lane_agents(self) -> None:
        planner = IDMRoutePlanner(IDMConfig(target_speed=15.0, lateral_corridor_m=2.0))
        free = planner.plan(_obs(ego_speed=8.0))
        invalid_lead = planner.plan(
            _obs(ego_speed=8.0, agents=[[6.0, 0.0, 0.0, 0.0]], agent_valid=[False])
        )
        adjacent_lane = planner.plan(
            _obs(ego_speed=8.0, agents=[[6.0, 4.5, 0.0, 0.0]], agent_valid=[True])
        )
        assert float(invalid_lead.acceleration) == pytest.approx(float(free.acceleration), abs=1e-6)
        assert float(adjacent_lane.acceleration) == pytest.approx(
            float(free.acceleration), abs=1e-6
        )

    def test_jit_vmap_and_grad_compatible(self) -> None:
        planner = IDMRoutePlanner(IDMConfig(horizon_steps=10))
        obs = _obs(ego_speed=10.0, agents=[[15.0, 0.0, 0.0, 6.0]], agent_valid=[True])

        jitted_action = jax.jit(planner.plan)(obs)
        assert bool(jnp.all(jnp.isfinite(jitted_action.planned_trajectory)))

        # Batch via vmap over ego states.
        ego_batch = jnp.stack([obs.ego_state, obs.ego_state.at[3].set(6.0)], axis=0)
        batched = jax.vmap(
            lambda ego: (
                planner.plan(
                    PlannerObservation(
                        ego_state=ego,
                        route_waypoints=obs.route_waypoints,
                        route_valid=obs.route_valid,
                        agent_states=obs.agent_states,
                        agent_valid=obs.agent_valid,
                    )
                ).acceleration
            )
        )(ego_batch)
        assert batched.shape == (2,)
        assert bool(jnp.all(jnp.isfinite(batched)))

        # Differentiable w.r.t. ego_state.
        grad_ego = jax.grad(
            lambda ego: (
                planner.plan(
                    PlannerObservation(
                        ego_state=ego,
                        route_waypoints=obs.route_waypoints,
                        route_valid=obs.route_valid,
                        agent_states=obs.agent_states,
                        agent_valid=obs.agent_valid,
                    )
                ).acceleration
            )
        )(obs.ego_state)
        assert bool(jnp.all(jnp.isfinite(grad_ego)))

    @pytest.mark.parametrize("speed", [0.0, -1.0])
    def test_idm_grad_finite_at_nonpositive_speed_with_fractional_delta(self, speed: float) -> None:
        """Fractional delta_exponent (< 1) keeps IDM ego gradients finite at v <= 0."""
        from diffav.planners.idm import idm_acceleration

        cfg = IDMConfig(delta_exponent=0.5, target_speed=15.0)
        ego = jnp.array([0.0, 0.0, 0.0, speed], dtype=jnp.float32)
        agents = jnp.zeros((1, 4), dtype=jnp.float32)
        valid = jnp.zeros((1,), dtype=bool)
        grad_ego = jax.grad(lambda e: idm_acceleration(e, agents, valid, config=cfg))(ego)
        assert bool(jnp.all(jnp.isfinite(grad_ego)))


class TestPDMClosedPlanner:
    """Pure-JAX PDM-Closed candidate-set scoring planner."""

    def test_advances_on_clear_road_and_avoids_blocked_centerline(self) -> None:
        planner = PDMClosedPlanner(
            PDMClosedConfig(
                target_speeds=(0.0, 6.0, 12.0),
                lateral_offsets=(-2.5, 0.0, 2.5),
                horizon_steps=15,
                collision_radius_m=2.0,
            )
        )
        clear = planner.plan(_obs(ego_speed=8.0))
        assert float(clear.planned_trajectory[-1, 0]) > 10.0
        assert abs(float(clear.planned_trajectory[-1, 1])) < 0.5

        # Stationary obstacle squarely on centerline ahead -> should steer laterally or stop safely.
        blocked_obs = _obs(
            ego_speed=8.0,
            agents=[[12.0, 0.0, 0.0, 0.0]],
            agent_valid=[True],
        )
        avoid = planner.plan(blocked_obs)
        obs_xy = jnp.array([12.0, 0.0], dtype=jnp.float32)
        min_dist = float(
            jnp.min(jnp.linalg.norm(avoid.planned_trajectory[:, :2] - obs_xy, axis=-1))
        )
        assert min_dist >= 1.8

    def test_respects_road_edges_and_compiles_under_jit(self) -> None:
        # Narrow road corridor y in [-1.5, 1.5] around x in [-10, 150].
        corridor = np.array(
            [
                [-10.0, -1.5, 0.0],
                [150.0, -1.5, 0.0],
                [150.0, 1.5, 0.0],
                [-10.0, 1.5, 0.0],
                [-10.0, -1.5, 0.0],
            ],
            dtype=np.float32,
        )
        edges = RoadEdges.from_polylines([corridor])
        planner = PDMClosedPlanner(
            PDMClosedConfig(
                target_speeds=(0.0, 8.0),
                lateral_offsets=(-3.0, 0.0, 3.0),
                horizon_steps=12,
            )
        )
        action = jax.jit(planner.plan)(_obs(ego_speed=6.0, road_edges=edges))
        assert abs(float(action.planned_trajectory[-1, 1])) < 1.5
        assert bool(jnp.all(jnp.isfinite(action.planned_trajectory)))

    def test_offroad_scoring_uses_road_edge_z_stretch_for_overpasses(self) -> None:
        """An elevated overpass edge does not override a ground-level corridor."""
        ground_corridor = np.array(
            [
                [-10.0, -5.0, 0.0],
                [150.0, -5.0, 0.0],
                [150.0, 5.0, 0.0],
                [-10.0, 5.0, 0.0],
                [-10.0, -5.0, 0.0],
            ],
            dtype=np.float32,
        )
        # Directed +x edge at y=1.0, z=3.0 places y=0 to its right (off-road).
        # Under z_stretch=1.0 its 3D distance sqrt(1+9) ~= 3.16 < 5.0 would beat the ground
        # corridor; under ROAD_EDGE_Z_STRETCH=3.0 its distance sqrt(1+81) ~= 9.06 > 5.0.
        overpass_edge = np.array(
            [[-10.0, 1.0, 3.0], [150.0, 1.0, 3.0]],
            dtype=np.float32,
        )
        edges_ground = RoadEdges.from_polylines([ground_corridor])
        edges_with_overpass = RoadEdges.from_polylines([ground_corridor, overpass_edge])
        planner = PDMClosedPlanner(
            PDMClosedConfig(
                target_speeds=(6.0,),
                lateral_offsets=(0.0,),
                horizon_steps=8,
            )
        )
        scores_ground = planner.score_candidates(_obs(ego_speed=6.0, road_edges=edges_ground))[0]
        scores_overpass = planner.score_candidates(
            _obs(ego_speed=6.0, road_edges=edges_with_overpass)
        )[0]
        assert float(scores_overpass[0]) == pytest.approx(float(scores_ground[0]), abs=1e-6)


class TestCBFQPAndPiecewiseJerkAndMRM:
    """opifex.solvers.qp CBF-QP safety shield, piecewise-jerk QP, and RCPS MRM guard."""

    def test_cbf_qp_passes_safe_control_and_shields_imminent_collision(self) -> None:
        cfg = CBFShieldConfig(safe_distance_m=5.0, k0=1.0, k1=2.0)
        ego_safe = jnp.array([0.0, 0.0, 0.0, 8.0], dtype=jnp.float32)
        far_agents = jnp.array([[60.0, 0.0, 0.0, 8.0]], dtype=jnp.float32)
        valid = jnp.array([True])

        safe_a, safe_d, ok = cbf_qp_safety_filter(
            jnp.asarray(1.5, dtype=jnp.float32),
            jnp.asarray(0.05, dtype=jnp.float32),
            ego_safe,
            far_agents,
            valid,
            config=cfg,
        )
        assert bool(ok)
        assert float(safe_a) == pytest.approx(1.5, abs=1e-2)
        assert float(safe_d) == pytest.approx(0.05, abs=1e-2)

        # Imminent collision: obstacle 6m ahead moving at 0 m/s, ego at 10 m/s requesting a=+3.
        close_agents = jnp.array([[6.0, 0.0, 0.0, 0.0]], dtype=jnp.float32)
        shield_a, shield_d, ok_shield = cbf_qp_safety_filter(
            jnp.asarray(3.0, dtype=jnp.float32),
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.array([0.0, 0.0, 0.0, 10.0], dtype=jnp.float32),
            close_agents,
            valid,
            config=cfg,
        )
        assert bool(ok_shield)
        assert float(shield_a) < 0.0
        assert abs(float(shield_a)) <= cfg.bicycle.max_acceleration + 1e-3
        assert abs(float(shield_d)) <= cfg.bicycle.max_steering_angle + 1e-3

    def test_cbf_qp_supports_jit_vmap_grad_and_jvp(self) -> None:
        cfg = CBFShieldConfig(safe_distance_m=5.0)
        ego = jnp.array([0.0, 0.0, 0.0, 10.0], dtype=jnp.float32)
        agents = jnp.array([[7.0, 0.0, 0.0, 2.0]], dtype=jnp.float32)
        valid = jnp.array([True])

        def _shield_accel(a_nom: jax.Array) -> jax.Array:
            a_out, _, _ = cbf_qp_safety_filter(
                a_nom,
                jnp.asarray(0.0, dtype=jnp.float32),
                ego,
                agents,
                valid,
                config=cfg,
            )
            return a_out

        a0 = jnp.asarray(2.0, dtype=jnp.float32)
        jitted = jax.jit(_shield_accel)(a0)
        grad_a = jax.grad(_shield_accel)(a0)
        primal, tangent = jax.jvp(_shield_accel, (a0,), (jnp.asarray(1.0, dtype=jnp.float32),))
        batched = jax.vmap(_shield_accel)(jnp.array([-1.0, 2.0], dtype=jnp.float32))

        assert bool(jnp.isfinite(jitted))
        assert bool(jnp.isfinite(grad_a))
        assert bool(jnp.isfinite(primal))
        assert bool(jnp.isfinite(tangent))
        assert batched.shape == (2,)
        assert bool(jnp.all(jnp.isfinite(batched)))

    def test_piecewise_jerk_speed_qp_satisfies_dynamics_and_corridor_bounds(self) -> None:
        cfg = PiecewiseJerkSpeedConfig(horizon_steps=10, dt=0.2, max_speed=15.0, max_accel=4.0)
        lead_s = jnp.linspace(12.0, 20.0, cfg.horizon_steps, dtype=jnp.float32)
        sol = solve_piecewise_jerk_speed_qp(
            initial_speed=jnp.asarray(8.0, dtype=jnp.float32),
            target_speed=jnp.asarray(12.0, dtype=jnp.float32),
            lead_positions=lead_s,
            config=cfg,
        )
        assert bool(sol.converged)
        assert sol.positions.shape == (cfg.horizon_steps,)
        assert sol.speeds.shape == (cfg.horizon_steps,)
        assert sol.accelerations.shape == (cfg.horizon_steps,)
        # Kinematic consistency: v_{k+1} = v_k + dt * a_k
        v_next = sol.speeds[:-1] + cfg.dt * sol.accelerations[:-1]
        assert_forward_error(
            sol.speeds[1:],
            np.asarray(v_next, dtype=np.float64),
            condition=1.0,
            what="piecewise-jerk speed QP kinematic consistency",
        )
        # Longitudinal clearance: s_k <= lead_s_k - safe_distance
        assert bool(jnp.all(sol.positions <= lead_s - cfg.safe_distance_m + 5e-2))

        # Differentiable w.r.t. target_speed.
        grad_v = jax.grad(
            lambda v_ref: jnp.sum(
                solve_piecewise_jerk_speed_qp(
                    initial_speed=jnp.asarray(8.0, dtype=jnp.float32),
                    target_speed=v_ref,
                    lead_positions=lead_s,
                    config=cfg,
                ).speeds
            )
        )(jnp.asarray(10.0, dtype=jnp.float32))
        assert bool(jnp.isfinite(grad_v))

    def test_selective_mrm_guard_preflight_and_abstention(self) -> None:
        # Underfilled calibration set must raise ValueError (no silent +inf).
        with pytest.raises(ValueError, match="minimum_calibration_size"):
            calibrate_mrm_guard(
                calibration_confidences=jnp.linspace(0.1, 0.9, 5, dtype=jnp.float32),
                calibration_losses=jnp.zeros((5,), dtype=jnp.float32),
                alpha=0.1,
                delta=0.1,
            )

        # Valid calibration set: low confidence -> high loss, high confidence -> 0 loss.
        confs = jnp.linspace(0.0, 1.0, 60, dtype=jnp.float32)
        losses = (confs < 0.5).astype(jnp.float32)
        guard = calibrate_mrm_guard(
            calibration_confidences=confs,
            calibration_losses=losses,
            alpha=0.15,
            delta=0.15,
        )
        assert isinstance(guard, SelectiveMRMGuard)
        assert bool(jnp.isfinite(guard.confidence_threshold))

        planner = DifferentiableMPCShieldPlanner(
            MPCShieldPlannerConfig(mrm_guard=guard, horizon_steps=10)
        )
        assert isinstance(planner, ClosedLoopPlanner)

        # High confidence (low uncertainty = 0.0 -> conf = 1.0) -> no MRM fallback.
        normal_action = jax.jit(planner.plan)(_obs(ego_speed=8.0, ego_uncertainty=0.0))
        assert not bool(normal_action.is_fallback_mrm)

        # Very high uncertainty (= 10.0 -> conf = 1/(1+10) < threshold) -> MRM braking activates.
        mrm_action = jax.jit(planner.plan)(_obs(ego_speed=8.0, ego_uncertainty=10.0))
        assert bool(mrm_action.is_fallback_mrm)
        assert float(mrm_action.acceleration) <= 0.0

    def test_planner_config_and_guard_validation_and_unguarded_mode(self) -> None:
        """Invalid config parameters raise ValueError; unguarded MPC shield runs cleanly."""
        with pytest.raises(ValueError, match="actuator_tau"):
            rollout_bicycle_controls(
                jnp.zeros((4,), dtype=jnp.float32),
                jnp.zeros((2,), dtype=jnp.float32),
                jnp.zeros((2,), dtype=jnp.float32),
                config=BicycleModelConfig(),
                actuator_tau=-0.1,
            )
        with pytest.raises(ValueError, match="horizon_steps"):
            IDMConfig(horizon_steps=0)
        with pytest.raises(ValueError, match="target_speeds"):
            PDMClosedConfig(target_speeds=())
        with pytest.raises(ValueError, match="lateral_offsets"):
            PDMClosedConfig(lateral_offsets=())
        with pytest.raises(ValueError, match="horizon_steps"):
            PDMClosedConfig(horizon_steps=0)
        with pytest.raises(ValueError, match="actuator_tau"):
            PDMClosedConfig(actuator_tau=-0.1)
        with pytest.raises(ValueError, match="qp_max_iterations"):
            CBFShieldConfig(qp_max_iterations=0)
        with pytest.raises(ValueError, match="horizon_steps"):
            PiecewiseJerkSpeedConfig(horizon_steps=1)
        with pytest.raises(ValueError, match="horizon_steps"):
            MPCShieldPlannerConfig(horizon_steps=0)
        with pytest.raises(ValueError, match="matching shape"):
            calibrate_mrm_guard(
                calibration_confidences=jnp.ones((20,), dtype=jnp.float32),
                calibration_losses=jnp.zeros((19,), dtype=jnp.float32),
            )

        unguarded = DifferentiableMPCShieldPlanner(MPCShieldPlannerConfig(horizon_steps=6))
        action = unguarded.plan(_obs(ego_speed=6.0))
        assert not bool(action.is_fallback_mrm)
        assert action.planned_trajectory.shape == (6, 4)

    def test_mrm_guard_rejects_underfilled_hoeffding_nan_and_unachievable_risk(self) -> None:
        """RCPS guard enforces Hoeffding floor, [0,1] finiteness, and fail-closed risk."""
        # Hoeffding floor at alpha=0.1, delta=0.1 is ceil(ln(10)/0.02) = 116 > 50.
        with pytest.raises(ValueError, match="Hoeffding"):
            calibrate_mrm_guard(
                calibration_confidences=jnp.linspace(0.0, 1.0, 50, dtype=jnp.float32),
                calibration_losses=jnp.zeros((50,), dtype=jnp.float32),
                alpha=0.1,
                delta=0.1,
            )
        # NaN losses must raise rather than silently returning threshold=0.0.
        with pytest.raises(ValueError, match="finite"):
            calibrate_mrm_guard(
                calibration_confidences=jnp.linspace(0.0, 1.0, 140, dtype=jnp.float32),
                calibration_losses=jnp.full((140,), jnp.nan, dtype=jnp.float32),
                alpha=0.1,
                delta=0.1,
            )
        # Losses outside [0, 1] violate Hoeffding boundedness.
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            calibrate_mrm_guard(
                calibration_confidences=jnp.linspace(0.0, 1.0, 140, dtype=jnp.float32),
                calibration_losses=jnp.full((140,), 1.5, dtype=jnp.float32),
                alpha=0.1,
                delta=0.1,
            )
        # Constant conf=1.0, loss=1.0 cannot meet alpha = 0.1 at any threshold -> must fail closed.
        with pytest.raises(ValueError, match="No RCPS threshold"):
            calibrate_mrm_guard(
                calibration_confidences=jnp.ones((140,), dtype=jnp.float32),
                calibration_losses=jnp.ones((140,), dtype=jnp.float32),
                alpha=0.1,
                delta=0.1,
            )
        # Inverted confidences fail optional selective_aurc < mean_risk warrant.
        confs = jnp.linspace(0.0, 1.0, 140, dtype=jnp.float32)
        inverted_losses = (confs > 0.92).astype(jnp.float32)
        with pytest.raises(ValueError, match="AURC"):
            calibrate_mrm_guard(
                calibration_confidences=confs,
                calibration_losses=inverted_losses,
                alpha=0.25,
                delta=0.1,
                require_beats_random=True,
            )

        # Conformal Risk Control (CRC) succeeds on n=50 where Hoeffding RCPS is underfilled.
        small_confs = jnp.linspace(0.0, 1.0, 50, dtype=jnp.float32)
        small_losses = (small_confs < 0.6).astype(jnp.float32)
        crc_guard = calibrate_mrm_guard(
            calibration_confidences=small_confs,
            calibration_losses=small_losses,
            alpha=0.1,
            method="crc",
        )
        assert 0.4 <= float(crc_guard.confidence_threshold) <= 0.7
        assert bool(crc_guard.should_abstain(jnp.asarray(4.0)))
        assert not bool(crc_guard.should_abstain(jnp.asarray(0.05)))

        # Infeasible CRC (constant conf=1.0, loss=1.0) fails closed.
        with pytest.raises(ValueError, match="No CRC threshold"):
            calibrate_mrm_guard(
                calibration_confidences=jnp.ones((50,), dtype=jnp.float32),
                calibration_losses=jnp.ones((50,), dtype=jnp.float32),
                alpha=0.1,
                method="crc",
            )

        # Tighter RCPS bounds: Hoeffding-Bentkus succeeds at n=30 (floor 22 vs Hoeffding 116),
        # while rejecting n=20 < 22.
        hb_confs = jnp.linspace(0.0, 1.0, 30, dtype=jnp.float32)
        hb_losses = jnp.zeros((30,), dtype=jnp.float32)
        hb_guard = calibrate_mrm_guard(
            calibration_confidences=hb_confs,
            calibration_losses=hb_losses,
            alpha=0.1,
            delta=0.1,
            bound="hoeffding_bentkus",
        )
        assert bool(jnp.isfinite(hb_guard.confidence_threshold))
        with pytest.raises(ValueError, match="Hoeffding-Bentkus"):
            calibrate_mrm_guard(
                calibration_confidences=jnp.linspace(0.0, 1.0, 20, dtype=jnp.float32),
                calibration_losses=jnp.zeros((20,), dtype=jnp.float32),
                alpha=0.1,
                delta=0.1,
                bound="hoeffding_bentkus",
            )

        # WSR betting bound succeeds at n=55 where Hoeffding rejects, and fails closed on loss=1.
        wsr_guard = calibrate_mrm_guard(
            calibration_confidences=jnp.linspace(0.0, 1.0, 55, dtype=jnp.float32),
            calibration_losses=jnp.zeros((55,), dtype=jnp.float32),
            alpha=0.1,
            delta=0.1,
            bound="wsr",
        )
        assert bool(jnp.isfinite(wsr_guard.confidence_threshold))
        with pytest.raises(ValueError, match="No RCPS threshold"):
            calibrate_mrm_guard(
                calibration_confidences=jnp.ones((55,), dtype=jnp.float32),
                calibration_losses=jnp.ones((55,), dtype=jnp.float32),
                alpha=0.1,
                delta=0.1,
                bound="wsr",
            )
        with pytest.raises(ValueError, match="bound"):
            calibrate_mrm_guard(
                calibration_confidences=hb_confs,
                calibration_losses=hb_losses,
                alpha=0.1,
                delta=0.1,
                bound="invalid",  # type: ignore[arg-type]
            )

    def test_multi_obstacle_exact_curvature_cbf_and_receding_horizon_tracking(self) -> None:
        """CBF-QP handles multiple obstacles simultaneously with exact curvature kappa=tan(d)/L."""
        # Two simultaneous close obstacles: one ahead (+x) and one ahead-left (+x, +y).
        cfg = CBFShieldConfig(safe_distance_m=5.0, max_constraints=4)
        ego = jnp.array([0.0, 0.0, 0.0, 10.0], dtype=jnp.float32)
        agents = jnp.array(
            [
                [6.0, 0.0, 0.0, 0.0],
                [5.5, 2.5, 0.0, 0.0],
            ],
            dtype=jnp.float32,
        )
        valid = jnp.array([True, True])
        safe_a, safe_d, ok = cbf_qp_safety_filter(
            jnp.asarray(3.0, dtype=jnp.float32),
            jnp.asarray(0.55, dtype=jnp.float32),
            ego,
            agents,
            valid,
            config=cfg,
        )
        assert bool(ok)
        assert float(safe_a) < 0.0
        # Steering left (+0.55 rad) toward the left obstacle must be damped/redirected.
        assert float(safe_d) < 0.55

        # Receding-horizon DifferentiableMPCShieldPlanner tracks a curved route instead of
        # rolling out constant open-loop controls.
        s_grid = jnp.linspace(0.0, 40.0, 41, dtype=jnp.float32)
        curved_route = jnp.stack([s_grid, 0.02 * (s_grid**2)], axis=-1)
        curved_obs = PlannerObservation(
            ego_state=jnp.array([0.0, 0.0, 0.0, 8.0], dtype=jnp.float32),
            route_waypoints=curved_route,
            route_valid=jnp.ones((41,), dtype=bool),
            agent_states=jnp.zeros((0, 4), dtype=jnp.float32),
            agent_valid=jnp.zeros((0,), dtype=bool),
        )
        planner = DifferentiableMPCShieldPlanner(MPCShieldPlannerConfig(horizon_steps=12))
        action = jax.jit(planner.plan)(curved_obs)
        assert action.planned_trajectory.shape == (12, 4)
        assert float(action.planned_trajectory[-1, 1]) > 0.5
        assert bool(jnp.all(jnp.isfinite(action.planned_trajectory)))

    def test_degenerate_routes_and_empty_agents_do_not_crash_or_leak(self) -> None:
        """1-waypoint routes, all-invalid routes, and N=0 agents are safe across all planners."""
        from diffav.planners.protocol import pure_pursuit_steering

        ego = jnp.array([0.0, 0.0, 0.0, 5.0], dtype=jnp.float32)
        zero_wp = pure_pursuit_steering(
            ego,
            jnp.zeros((0, 2), dtype=jnp.float32),
            jnp.zeros((0,), dtype=bool),
            wheelbase=2.7,
            lookahead_distance=8.0,
            max_steering_angle=0.7,
        )
        assert float(zero_wp) == 0.0

        with pytest.raises(ValueError, match="max_constraints"):
            CBFShieldConfig(max_constraints=0)

        one_wp = pure_pursuit_steering(
            ego,
            jnp.array([[10.0, 2.0]], dtype=jnp.float32),
            jnp.array([True]),
            wheelbase=2.7,
            lookahead_distance=8.0,
            max_steering_angle=0.7,
        )
        assert bool(jnp.isfinite(one_wp))
        assert float(one_wp) > 0.0

        invalid_steer = pure_pursuit_steering(
            ego,
            jnp.array([[5.0, 10.0], [10.0, 10.0]], dtype=jnp.float32),
            jnp.array([False, False]),
            wheelbase=2.7,
            lookahead_distance=8.0,
            max_steering_angle=0.7,
        )
        assert float(invalid_steer) == 0.0

        empty_obs = PlannerObservation(
            ego_state=ego,
            route_waypoints=jnp.array([[0.0, 0.0], [20.0, 0.0]], dtype=jnp.float32),
            route_valid=jnp.array([True, True]),
            agent_states=jnp.zeros((0, 4), dtype=jnp.float32),
            agent_valid=jnp.zeros((0,), dtype=bool),
        )
        for planner in (
            IDMRoutePlanner(IDMConfig(horizon_steps=6)),
            PDMClosedPlanner(
                PDMClosedConfig(target_speeds=(0.0, 8.0), lateral_offsets=(0.0,), horizon_steps=6)
            ),
            DifferentiableMPCShieldPlanner(MPCShieldPlannerConfig(horizon_steps=6)),
        ):
            act = planner.plan(empty_obs)
            assert act.planned_trajectory.shape == (6, 4)
            assert bool(jnp.all(jnp.isfinite(act.planned_trajectory)))

    def test_unconverged_cbf_qp_fails_closed_into_braking_mrm(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An unconverged CBF-QP triggers fail-closed MRM braking instead of raw output."""
        import diffav.planners.mpc_shield as shield_mod

        def _failing_cbf(*args: object, **kwargs: object) -> tuple[jax.Array, jax.Array, jax.Array]:
            del args, kwargs
            return (
                jnp.asarray(2.5, dtype=jnp.float32),
                jnp.asarray(0.4, dtype=jnp.float32),
                jnp.asarray(False),
            )

        monkeypatch.setattr(shield_mod, "cbf_qp_safety_filter", _failing_cbf)
        obs = _obs(ego_speed=10.0)
        planner = DifferentiableMPCShieldPlanner(MPCShieldPlannerConfig(horizon_steps=6))
        action = planner.plan(obs)
        assert bool(action.is_fallback_mrm)
        assert float(action.acceleration) <= -planner.config.bicycle.max_acceleration + 1e-5
        # Planned trajectory slows down smoothly rather than accelerating at +2.5.
        assert float(action.planned_trajectory[-1, 3]) < float(obs.ego_state[3])

    def test_pdm_closed_uses_rounded_obb_clearance_when_box_dimensions_provided(self) -> None:
        """PDMClosedPlanner accounts for rounded-OBB clearances when box dimensions are set."""
        obs_boxes = PlannerObservation(
            ego_state=jnp.array([0.0, 0.0, 0.0, 8.0], dtype=jnp.float32),
            route_waypoints=jnp.array([[0.0, 0.0], [50.0, 0.0]], dtype=jnp.float32),
            route_valid=jnp.array([True, True]),
            agent_states=jnp.array([[7.0, 0.0, 0.0, 2.0]], dtype=jnp.float32),
            agent_valid=jnp.array([True]),
            ego_box_dimensions=jnp.array([4.8, 2.0], dtype=jnp.float32),
            agent_box_dimensions=jnp.array([[10.0, 2.5]], dtype=jnp.float32),
        )
        planner = PDMClosedPlanner(
            PDMClosedConfig(
                target_speeds=(0.0, 4.0, 10.0),
                lateral_offsets=(-2.5, 0.0, 2.5),
                horizon_steps=8,
            )
        )
        action = jax.jit(planner.plan)(obs_boxes)
        assert action.planned_trajectory.shape == (8, 4)
        assert bool(jnp.all(jnp.isfinite(action.planned_trajectory)))
        # With a 10m-long lead truck only 7m centre-to-centre ahead, ego must brake or swerve.
        assert (
            float(action.acceleration) < 0.0 or abs(float(action.planned_trajectory[-1, 1])) > 0.5
        )

    def test_planner_primitives_double_where_block_masked_nan_gradients(self) -> None:
        """IDM, CBF-QP, and Pure Pursuit must keep ego gradients finite with masked NaN inputs."""
        from diffav.planners.idm import idm_acceleration
        from diffav.planners.protocol import pure_pursuit_steering

        ego = jnp.array([0.0, 0.0, 0.0, 10.0], dtype=jnp.float32)
        nan_agents = jnp.array([[jnp.nan, jnp.nan, jnp.nan, jnp.nan]], dtype=jnp.float32)
        agent_invalid = jnp.array([False])

        g_idm = jax.grad(
            lambda e: idm_acceleration(e, nan_agents, agent_invalid, config=IDMConfig())
        )(ego)
        assert bool(jnp.all(jnp.isfinite(g_idm)))

        g_cbf = jax.grad(
            lambda e: sum(
                cbf_qp_safety_filter(
                    jnp.asarray(0.5, dtype=jnp.float32),
                    jnp.asarray(0.0, dtype=jnp.float32),
                    e,
                    nan_agents,
                    agent_invalid,
                    config=CBFShieldConfig(),
                )[:2]
            )
        )(ego)
        assert bool(jnp.all(jnp.isfinite(g_cbf)))

        wps = jnp.array([[jnp.nan, jnp.nan], [10.0, 1.0], [20.0, 1.0]], dtype=jnp.float32)
        wmask = jnp.array([False, True, True])
        g_pp = jax.grad(
            lambda e: pure_pursuit_steering(
                e,
                wps,
                wmask,
                wheelbase=2.8,
                lookahead_distance=8.0,
                max_steering_angle=0.5,
                lateral_offset=1.0,
            )
        )(ego)
        assert bool(jnp.all(jnp.isfinite(g_pp)))

        # All-invalid waypoints also preserve finite zero gradients.
        g_pp_empty = jax.grad(
            lambda e: pure_pursuit_steering(
                e,
                jnp.full((3, 2), jnp.nan, dtype=jnp.float32),
                jnp.zeros((3,), dtype=bool),
                wheelbase=2.8,
                lookahead_distance=8.0,
                max_steering_angle=0.5,
            )
        )(ego)
        assert bool(jnp.all(jnp.isfinite(g_pp_empty)))

        # PDMClosed _proposal_collision_penalty keeps trajectory gradients finite with masked NaNs.
        from diffav.planners.pdm_closed import (
            _proposal_collision_penalty,  # pyright: ignore[reportPrivateUsage]
        )

        pdm_cfg = PDMClosedConfig(horizon_steps=5)
        ego_traj = jnp.zeros((5, 4), dtype=jnp.float32)
        nan_agent_states = jnp.array(
            [[20.0, 0.0, 0.0, 5.0], [jnp.nan, jnp.nan, jnp.nan, jnp.nan]], dtype=jnp.float32
        )
        agent_fc = jnp.broadcast_to(nan_agent_states[None, :, :], (5, 2, 4))
        obs_centre = PlannerObservation(
            ego_state=ego,
            agent_states=nan_agent_states,
            agent_valid=jnp.array([True, False]),
            route_waypoints=jnp.array([[0.0, 0.0], [50.0, 0.0]], dtype=jnp.float32),
            route_valid=jnp.array([True, True]),
        )
        g_pdm_centre = jax.grad(
            lambda t: _proposal_collision_penalty(t, agent_fc, obs_centre, config=pdm_cfg)
        )(ego_traj)
        assert bool(jnp.all(jnp.isfinite(g_pdm_centre)))

        obs_obb = PlannerObservation(
            ego_state=ego,
            agent_states=nan_agent_states,
            agent_valid=jnp.array([True, False]),
            route_waypoints=jnp.array([[0.0, 0.0], [50.0, 0.0]], dtype=jnp.float32),
            route_valid=jnp.array([True, True]),
            ego_box_dimensions=jnp.array([4.5, 2.0], dtype=jnp.float32),
            agent_box_dimensions=jnp.array([[4.5, 2.0], [jnp.nan, jnp.nan]], dtype=jnp.float32),
        )
        g_pdm_obb = jax.grad(
            lambda t: _proposal_collision_penalty(t, agent_fc, obs_obb, config=pdm_cfg)
        )(ego_traj)
        assert bool(jnp.all(jnp.isfinite(g_pdm_obb)))

        # PDMClosed.score_candidates and IDMRoutePlanner.plan keep agent_states gradients finite
        # when invalid agent slots carry NaNs.
        pdm = PDMClosedPlanner(
            PDMClosedConfig(horizon_steps=4, lateral_offsets=(0.0,), target_speeds=(10.0,))
        )
        g_pdm_agents = jax.grad(
            lambda ag: jnp.sum(
                pdm.score_candidates(
                    PlannerObservation(
                        ego_state=ego,
                        agent_states=ag,
                        agent_valid=jnp.array([True, False]),
                        route_waypoints=jnp.array([[0.0, 0.0], [50.0, 0.0]], dtype=jnp.float32),
                        route_valid=jnp.array([True, True]),
                    )
                )[0]
            )
        )(nan_agent_states)
        assert bool(jnp.all(jnp.isfinite(g_pdm_agents)))

        idm_planner = IDMRoutePlanner(IDMConfig(horizon_steps=4))
        g_idm_agents = jax.grad(
            lambda ag: jnp.sum(
                idm_planner.plan(
                    PlannerObservation(
                        ego_state=ego,
                        agent_states=ag,
                        agent_valid=jnp.array([True, False]),
                        route_waypoints=jnp.array([[0.0, 0.0], [50.0, 0.0]], dtype=jnp.float32),
                        route_valid=jnp.array([True, True]),
                    )
                ).planned_trajectory
            )
        )(nan_agent_states)
        assert bool(jnp.all(jnp.isfinite(g_idm_agents)))

    def test_mpc_shield_unconverged_qp_emits_exact_fallback_gradients(self) -> None:
        """Unconverged internal speed/CBF QPs yield finite fallback-branch gradients under AD."""
        from diffav.planners.mpc_shield import (
            _speed_qp_or_fallback,  # pyright: ignore[reportPrivateUsage]
            PiecewiseJerkSpeedConfig,
        )

        unconv_cfg = PiecewiseJerkSpeedConfig(horizon_steps=5, qp_max_iterations=1)

        def _fallback_loss(v0: jax.Array) -> jax.Array:
            fb = jnp.full((5,), -0.5 * v0)
            out = _speed_qp_or_fallback(
                v0,
                jnp.asarray(10.0, dtype=jnp.float32),
                jnp.full((5,), -100.0, dtype=jnp.float32),
                fb,
                unconv_cfg,
            )
            return jnp.sum(out)

        grad_rev = jax.grad(_fallback_loss)(jnp.asarray(10.0, dtype=jnp.float32))
        grad_fwd = jax.jacfwd(_fallback_loss)(jnp.asarray(10.0, dtype=jnp.float32))
        assert_forward_error(
            grad_rev,
            np.float64(-2.5),
            condition=1.0,
            what="unconverged speed QP reverse-mode fallback gradient",
        )
        assert_forward_error(
            grad_fwd,
            np.float64(-2.5),
            condition=1.0,
            what="unconverged speed QP forward-mode fallback gradient",
        )

    def test_hoisted_route_normals_and_zero_offset_match_pure_pursuit(self) -> None:
        """Precomputed shifted_route and static zero offset match pure_pursuit_steering."""
        from diffav.planners.protocol import compute_route_left_normals, pure_pursuit_steering

        route = jnp.array(
            [[0.0, 0.0], [5.0, 0.5], [10.0, 2.0], [15.0, 4.5], [0.0, 0.0]],
            dtype=jnp.float32,
        )
        valid = jnp.array([True, True, True, True, False])
        ego = jnp.array([1.0, -0.2, 0.1, 8.0], dtype=jnp.float32)

        # Degenerate single-waypoint route produces zero normals.
        assert jnp.array_equal(
            compute_route_left_normals(route[:1], valid[:1]),
            jnp.zeros((1, 2), dtype=jnp.float32),
        )

        normals = compute_route_left_normals(route, valid)
        safe_route = jnp.where(valid[:, None], route, jnp.asarray(0.0, dtype=jnp.float32))
        lat_offset = jnp.asarray(1.5, dtype=jnp.float32)
        shifted = safe_route + lat_offset * normals

        steer_direct = pure_pursuit_steering(
            ego,
            route,
            valid,
            wheelbase=2.9,
            lookahead_distance=8.0,
            max_steering_angle=0.6,
            lateral_offset=lat_offset,
        )
        steer_hoisted = pure_pursuit_steering(
            ego,
            route,
            valid,
            wheelbase=2.9,
            lookahead_distance=8.0,
            max_steering_angle=0.6,
            lateral_offset=lat_offset,
            shifted_route=shifted,
        )
        assert_forward_error(
            steer_hoisted,
            np.float64(float(steer_direct)),
            condition=1.0,
            what="pure_pursuit_steering with hoisted shifted_route",
        )

        # Static lateral_offset=0.0 short-circuit matches traced 0.0 offset.
        steer_static_zero = pure_pursuit_steering(
            ego,
            route,
            valid,
            wheelbase=2.9,
            lookahead_distance=8.0,
            max_steering_angle=0.6,
            lateral_offset=0.0,
        )
        steer_traced_zero = pure_pursuit_steering(
            ego,
            route,
            valid,
            wheelbase=2.9,
            lookahead_distance=8.0,
            max_steering_angle=0.6,
            lateral_offset=jnp.asarray(0.0, dtype=jnp.float32),
        )
        assert_forward_error(
            steer_static_zero,
            np.float64(float(steer_traced_zero)),
            condition=1.0,
            what="pure_pursuit_steering static zero-offset short-circuit",
        )

    def test_planners_strict_float32_promotion(self) -> None:
        """IDM, PDM-Closed, and DifferentiableMPCShield preserve float32 under strict promotion."""
        obs = _obs(agents=[[25.0, 0.0, 0.0, 8.0], [50.0, 3.5, 0.0, 10.0]])
        idm = IDMRoutePlanner(IDMConfig(horizon_steps=4))
        pdm = PDMClosedPlanner(
            PDMClosedConfig(horizon_steps=4, lateral_offsets=(0.0,), target_speeds=(10.0,))
        )
        mpc = DifferentiableMPCShieldPlanner(MPCShieldPlannerConfig(horizon_steps=4))

        with jax.numpy_dtype_promotion("strict"):
            act_idm = idm.plan(obs)
            act_pdm = pdm.plan(obs)
            act_mpc = mpc.plan(obs)

        for action in (act_idm, act_pdm, act_mpc):
            assert action.acceleration.dtype == jnp.float32
            assert action.steering_angle.dtype == jnp.float32
            assert action.planned_trajectory.dtype == jnp.float32
            assert bool(jnp.all(jnp.isfinite(action.planned_trajectory)))
