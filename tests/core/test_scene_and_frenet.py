"""Tests for dataset-agnostic DrivingSceneBatch IR, frame transforms, and guarded Frenet math."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from diffav.core.geometry import (
    cartesian_to_frenet,
    frenet_to_cartesian,
    FrenetReferencePoint,
    FrenetState,
)
from diffav.core.masks import SceneMaskBundle
from diffav.core.scene import (
    AGENT_KINEMATIC_CHANNELS,
    AgentClass,
    AgentTrajectoryBatch,
    ControlActionBatch,
    CoordinateFrame,
    DrivingSceneBatch,
    flu_to_rdf,
    quaternion_wxyz_to_yaw,
    rdf_to_flu,
    ScenarioClock,
    TrafficSignalBatch,
    VectorMapBatch,
    yaw_to_quaternion_wxyz,
)


class TestDrivingSceneBatchAndFrames:
    """Dataset-agnostic FLU/RDF/wxyz conventions and PyTree transformations."""

    def test_flu_rdf_bijection_and_proper_rotation_determinant(self) -> None:
        pts_flu = jnp.array(
            [[10.0, 2.5, 1.2], [-3.0, -4.5, 0.0], [0.0, 1.0, -2.0]],
            dtype=jnp.float32,
        )
        # Forward (+x FLU) maps to +z RDF; Left (+y FLU) maps to -x RDF; Up (+z FLU) maps to -y RDF.
        pts_rdf = flu_to_rdf(pts_flu)
        np.testing.assert_array_equal(
            np.asarray(pts_rdf[0]),
            np.array([-2.5, -1.2, 10.0], dtype=np.float32),
        )
        recovered = rdf_to_flu(pts_rdf)
        np.testing.assert_array_equal(np.asarray(recovered), np.asarray(pts_flu))

        jac = jax.jacfwd(flu_to_rdf)(pts_flu[0])
        assert_forward_error(
            jnp.linalg.det(jac),
            np.float64(1.0),
            condition=1.0,
            what="SO(3) unit determinant for FLU->RDF",
        )

    def test_wxyz_quaternion_unit_norm_and_yaw_roundtrip(self) -> None:
        yaws = jnp.array([-2.7, -1.2, 0.0, 0.85, 3.05], dtype=jnp.float32)
        quats = yaw_to_quaternion_wxyz(yaws)
        assert quats.shape == (5, 4)
        np.testing.assert_array_equal(
            np.asarray(quats[2]),
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        )
        assert_forward_error(
            jnp.linalg.norm(quats, axis=-1),
            np.ones((5,), dtype=np.float64),
            condition=1.0,
            what="unit quaternion norm",
        )
        recovered = quaternion_wxyz_to_yaw(quats)
        with jax.enable_x64(True):
            yaws64 = jnp.asarray(np.asarray(yaws, dtype=np.float64))
            ref_yaws = quaternion_wxyz_to_yaw(yaw_to_quaternion_wxyz(yaws64))
        cond = mixed_condition_number(
            lambda y: quaternion_wxyz_to_yaw(yaw_to_quaternion_wxyz(y)), yaws
        )
        assert_forward_error(
            recovered, ref_yaws, condition=cond, what="yaw -> wxyz -> yaw roundtrip"
        )

    def test_driving_scene_batch_pytree_jit_and_planar_projection(self) -> None:
        assert len(AGENT_KINEMATIC_CHANNELS) == 11
        clock = ScenarioClock(dt=0.1, history_steps=3, future_steps=4)
        assert clock.total_steps == 7
        assert clock.current_time_index == 2

        with pytest.raises(ValueError, match="dt"):
            ScenarioClock(dt=0.0, history_steps=3, future_steps=4)

        kin = jnp.zeros((2, 7, 11), dtype=jnp.float32)
        # Agent 0 moves at (vx=3, vy=4) -> speed=5, yaw=atan2(4, 3) -> sin=0.8, cos=0.6.
        kin = (
            kin.at[0, :, 0]
            .set(2.0)
            .at[0, :, 1]
            .set(-1.0)
            .at[0, :, 3]
            .set(0.8)
            .at[0, :, 4]
            .set(0.6)
            .at[0, :, 5]
            .set(3.0)
            .at[0, :, 6]
            .set(4.0)
        )
        masks = SceneMaskBundle.from_step_valid(
            jnp.ones((2, 7), dtype=bool),
            evaluated_mask=jnp.array([True, True]),
            scene_token_valid=jnp.array([True, False]),
        )
        agents = AgentTrajectoryBatch(
            kinematics=kin,
            dimensions=jnp.array([[4.5, 2.0, 1.6], [0.8, 0.8, 1.7]], dtype=jnp.float32),
            agent_classes=jnp.array([int(AgentClass.VEHICLE), 99], dtype=jnp.int32),
            is_ego=jnp.array([True, False]),
            is_eval_target=jnp.array([True, True]),
            masks=masks,
        )
        vmap_batch = VectorMapBatch(
            polylines_xyz=jnp.zeros((2, 4, 3), dtype=jnp.float32),
            polyline_directions=jnp.zeros((2, 4, 3), dtype=jnp.float32),
            polyline_types=jnp.array([1, 0], dtype=jnp.int32),
            polyline_valid=jnp.array([[True, True, True, True], [False, False, False, False]]),
        )
        controls = ControlActionBatch(
            accelerations=jnp.zeros((2, 7), dtype=jnp.float32),
            steering_curvatures=jnp.zeros((2, 7), dtype=jnp.float32),
            valid=jnp.ones((2, 7), dtype=bool),
        )
        signals = TrafficSignalBatch(
            stop_points_xyz=jnp.zeros((1, 7, 3), dtype=jnp.float32),
            directions_xy=jnp.ones((1, 7, 2), dtype=jnp.float32),
            states=jnp.ones((1, 7), dtype=jnp.int32),
            valid=jnp.ones((1, 7), dtype=bool),
        )
        scene = DrivingSceneBatch(
            agents=agents,
            vector_map=vmap_batch,
            timestamps_s=jnp.arange(7, dtype=jnp.float32) * 0.1,
            clock=clock,
            controls=controls,
            traffic_signals=signals,
            frame=CoordinateFrame.FLU,
            source_dataset="synthetic",
        )

        trace_count = 0

        @jax.jit
        def shift_scene(batch: DrivingSceneBatch) -> DrivingSceneBatch:
            nonlocal trace_count
            trace_count += 1
            moved = batch.agents.kinematics.at[..., 0].add(5.0)
            new_agents = AgentTrajectoryBatch(
                kinematics=moved,
                dimensions=batch.agents.dimensions,
                agent_classes=batch.agents.agent_classes,
                is_ego=batch.agents.is_ego,
                is_eval_target=batch.agents.is_eval_target,
                masks=batch.agents.masks,
            )
            return DrivingSceneBatch(
                agents=new_agents,
                vector_map=batch.vector_map,
                timestamps_s=batch.timestamps_s,
                clock=batch.clock,
                controls=batch.controls,
                traffic_signals=batch.traffic_signals,
                frame=batch.frame,
                source_dataset=batch.source_dataset,
            )

        shifted = shift_scene(scene)
        shifted_2 = shift_scene(shifted)
        assert trace_count == 1, "DrivingSceneBatch must compile once across distinct scenes"
        stacked = jax.tree.map(lambda a, b: jnp.stack([a, b], axis=0), scene, shifted_2)
        assert stacked.agents.kinematics.shape == (2, 2, 7, 11)
        planar = shifted.agents.planar_trajectories_xyhv
        assert planar.shape == (2, 7, 4)
        assert_forward_error(
            planar[0, 0],
            np.array([7.0, -1.0, np.arctan2(0.8, 0.6), 5.0], dtype=np.float64),
            condition=1.0,
            what="planar [x, y, heading, speed] projection under jax.jit",
        )


class TestGuardedThirdOrderFrenetConversion:
    """Third-order Cartesian <-> Frenet conversion and singularity guards."""

    def test_curved_clothoid_roundtrip_matches_float64_reference(self) -> None:
        ref = FrenetReferencePoint(
            s=jnp.array([12.5, 25.0], dtype=jnp.float32),
            x=jnp.array([10.0, 22.0], dtype=jnp.float32),
            y=jnp.array([3.0, -1.5], dtype=jnp.float32),
            theta=jnp.array([0.25, -0.4], dtype=jnp.float32),
            kappa=jnp.array([0.04, -0.03], dtype=jnp.float32),
            dkappa=jnp.array([0.002, -0.0015], dtype=jnp.float32),
        )
        # Points placed strictly along the reference normal x = rx - d*sin(rtheta),
        # y = ry + d*cos(rtheta) inside the valid Frenet tubular neighborhood.
        d_true = jnp.array([1.75, -2.2], dtype=jnp.float32)
        x_in = ref.x - d_true * jnp.sin(ref.theta)
        y_in = ref.y + d_true * jnp.cos(ref.theta)
        theta_in = jnp.array([0.38, -0.25], dtype=jnp.float32)
        kappa_in = jnp.array([0.055, -0.015], dtype=jnp.float32)
        v_in = jnp.array([14.0, 9.5], dtype=jnp.float32)
        a_in = jnp.array([1.2, -0.8], dtype=jnp.float32)

        frenet: FrenetState = cartesian_to_frenet(
            ref,
            x=x_in,
            y=y_in,
            v=v_in,
            a=a_in,
            theta=theta_in,
            kappa=kappa_in,
        )
        x_rec, y_rec, theta_rec, kappa_rec, v_rec, a_rec = frenet_to_cartesian(ref, frenet)

        with jax.enable_x64(True):
            ref64 = jax.tree.map(lambda z: jnp.asarray(np.asarray(z, dtype=np.float64)), ref)
            x64, y64, th64, k64, v64, a64 = (
                jnp.asarray(np.asarray(z, dtype=np.float64))
                for z in (x_in, y_in, theta_in, kappa_in, v_in, a_in)
            )
            frenet64 = cartesian_to_frenet(ref64, x=x64, y=y64, v=v64, a=a64, theta=th64, kappa=k64)
            rec64 = frenet_to_cartesian(ref64, frenet64)

        def _roundtrip(
            x: jax.Array, y: jax.Array, v: jax.Array, a: jax.Array, th: jax.Array, k: jax.Array
        ) -> tuple[jax.Array, ...]:
            ref_local = jax.tree.map(lambda z: jnp.asarray(z, dtype=x.dtype), ref)
            return frenet_to_cartesian(
                ref_local,
                cartesian_to_frenet(ref_local, x=x, y=y, v=v, a=a, theta=th, kappa=k),
            )

        conds = mixed_condition_number(_roundtrip, x_in, y_in, v_in, a_in, theta_in, kappa_in)
        assert_forward_error(
            (x_rec, y_rec, theta_rec, kappa_rec, v_rec, a_rec),
            rec64,
            condition=conds,
            what="Frenet roundtrip vs float64 oracle",
        )

    def test_zero_offset_and_chart_singularities_have_finite_gradients(self) -> None:
        # 1. Exact on-curve point (d = 0): lateral derivative wrt (x, y) must equal unit normal.
        ref0 = FrenetReferencePoint(
            s=jnp.array(0.0, dtype=jnp.float32),
            x=jnp.array(5.0, dtype=jnp.float32),
            y=jnp.array(-2.0, dtype=jnp.float32),
            theta=jnp.array(0.6, dtype=jnp.float32),
            kappa=jnp.array(0.05, dtype=jnp.float32),
            dkappa=jnp.array(0.0, dtype=jnp.float32),
        )
        grad_xy = jax.grad(
            lambda xy: cartesian_to_frenet(
                ref0,
                x=xy[0],
                y=xy[1],
                v=jnp.array(10.0),
                a=jnp.array(0.0),
                theta=jnp.array(0.6),
                kappa=jnp.array(0.05),
            ).d[0]
        )(jnp.array([5.0, -2.0], dtype=jnp.float32))
        assert_forward_error(
            grad_xy,
            np.array([-np.sin(0.6), np.cos(0.6)], dtype=np.float64),
            condition=1.0,
            what="unit-normal lateral gradient at d=0",
        )

        # 2. Focal singularity (1 - r_kappa * d = 0) and perpendicular heading (delta_theta = pi/2).
        ref_sing = FrenetReferencePoint(
            s=jnp.array(0.0, dtype=jnp.float32),
            x=jnp.array(0.0, dtype=jnp.float32),
            y=jnp.array(0.0, dtype=jnp.float32),
            theta=jnp.array(0.0, dtype=jnp.float32),
            kappa=jnp.array(0.5, dtype=jnp.float32),
            dkappa=jnp.array(0.01, dtype=jnp.float32),
        )

        def singular_loss(params: jax.Array) -> jax.Array:
            fr = cartesian_to_frenet(
                ref_sing,
                x=params[0],
                y=params[1],
                v=params[2],
                a=params[3],
                theta=params[4],
                kappa=params[5],
            )
            cx, cy, cth, ck, cv, ca = frenet_to_cartesian(ref_sing, fr)
            return jnp.sum(fr.s**2) + jnp.sum(fr.d**2) + cx + cy + cth + ck + cv + ca

        # y = 2.0 with r_kappa = 0.5 -> 1 - r_kappa * d = 0; theta = pi / 2 -> cos(delta_theta) ~ 0.
        p_sing = jnp.array([0.0, 2.0, 8.0, 1.0, jnp.pi / 2.0, 0.1], dtype=jnp.float32)
        val, grad = jax.value_and_grad(singular_loss)(p_sing)
        assert bool(jnp.isfinite(val))
        assert bool(jnp.all(jnp.isfinite(grad)))
