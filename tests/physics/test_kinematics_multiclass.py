"""Tests for singularity-safe math, division-free multi-class kinematics, and masked momentum."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from datarax.core.element_batch import Element
from flax import nnx

from diffav.core.constants import (
    STATE_BBOX_YAW,
    STATE_IS_SDC,
    STATE_VELOCITY_X,
    STATE_VELOCITY_Y,
    STATE_X,
    STATE_Y,
)
from diffav.core.types import AgentType
from diffav.data.operators import AgentNormalizationConfig, AgentNormalizationOperator
from diffav.physics.kinematics import (
    AckermanSteeringConstraint,
    BicycleModelConfig,
    BicycleModelConstraint,
)
from diffav.physics.losses import DiffAVPhysicsConfig, DiffAVPhysicsLoss
from diffav.sensor.lidar import LiDARConfig, LiDARRayCaster
from diffav.sensor.nerf_renderer import CameraPose, NeRFRenderer, NeRFRendererConfig


class TestDivisionFreeMultiClassKinematics:
    """Singularity-free gradients at rest and per-class kinematic dispatch."""

    def test_ackerman_and_bicycle_finite_zero_grad_at_rest_and_collinear(self) -> None:
        ackerman = AckermanSteeringConstraint(BicycleModelConfig())
        bicycle = BicycleModelConstraint(BicycleModelConfig())

        stationary = jnp.zeros((2, 6, 4), dtype=jnp.float32)
        straight_x = jnp.linspace(0.0, 5.0, 6)[None, :, None]
        straight = jnp.concatenate(
            [
                jnp.broadcast_to(straight_x, (2, 6, 1)),
                jnp.zeros((2, 6, 2)),
                jnp.ones((2, 6, 1)) * 10.0,
            ],
            axis=-1,
        )

        for traj in (stationary, straight):
            ack_val, ack_grad = jax.value_and_grad(ackerman.compute_violation)(traj)
            assert float(ack_val) == 0.0
            assert bool(jnp.all(jnp.isfinite(ack_grad)))
            assert float(jnp.max(jnp.abs(ack_grad))) == 0.0

            bic_val, bic_grad = jax.value_and_grad(bicycle.compute_residuals)(traj)
            assert bool(jnp.isfinite(bic_val))
            assert bool(jnp.all(jnp.isfinite(bic_grad)))

        val_res = bicycle.validate(stationary)
        assert bool(val_res.is_valid)
        assert float(jnp.max(val_res.steering_violation)) == 0.0

    def test_pedestrian_holonomic_turn_is_exempt_from_bicycle_steering_cap(self) -> None:
        cfg = BicycleModelConfig(dt=0.1, wheelbase=2.7, max_steering_angle=0.5)
        bicycle = BicycleModelConstraint(cfg)
        ackerman = AckermanSteeringConstraint(cfg)

        # Agent 0 (VEHICLE) and Agent 1 (PEDESTRIAN) execute identical sharp
        # heading steps at 1.5 m/s.
        headings = jnp.array([0.0, 0.8, 1.6, 2.4, 3.0], dtype=jnp.float32)
        speed = 1.5
        xs = jnp.concatenate([jnp.zeros((1,)), jnp.cumsum(speed * 0.1 * jnp.cos(headings[:-1]))])
        ys = jnp.concatenate([jnp.zeros((1,)), jnp.cumsum(speed * 0.1 * jnp.sin(headings[:-1]))])
        track = jnp.stack([xs, ys, headings, jnp.full_like(headings, speed)], axis=-1)
        trajectories = jnp.stack([track, track], axis=0)
        agent_types = (AgentType.VEHICLE, AgentType.PEDESTRIAN)

        res = bicycle.validate(trajectories, agent_types=agent_types)
        assert float(res.heading_residual[0]) > 0.0
        assert float(res.heading_residual[1]) == 0.0
        assert float(res.steering_violation[0]) > 0.0
        assert float(res.steering_violation[1]) == 0.0

        veh_only = ackerman.compute_violation(trajectories[:1], agent_types=(AgentType.VEHICLE,))
        ped_only = ackerman.compute_violation(trajectories[1:], agent_types=(AgentType.PEDESTRIAN,))
        assert float(veh_only) > 0.0
        assert float(ped_only) == 0.0

    def test_momentum_loss_masks_padded_agents(self) -> None:
        loss_fn = DiffAVPhysicsLoss(DiffAVPhysicsConfig(momentum_variation_weight=1.0))
        valid_agent = jnp.zeros((1, 5, 4), dtype=jnp.float32)
        # Padded agent oscillates wildly in speed.
        padded_speeds = jnp.array([0.0, 500.0, -500.0, 500.0, 0.0])[None, :, None]
        padded_agent = jnp.concatenate([jnp.zeros((1, 5, 3)), padded_speeds], axis=-1)
        trajectories = jnp.concatenate([valid_agent, padded_agent], axis=0)
        valid_mask = jnp.array(
            [[True, True, True, True, True], [False, False, False, False, False]]
        )

        _, components = loss_fn.compute_loss(trajectories, epoch=0, valid_mask=valid_mask)
        assert float(components["momentum_loss"]) == 0.0

    def test_transmittance_never_exceeds_one_at_zero_density(self) -> None:
        caster = LiDARRayCaster(LiDARConfig(num_beams=16, num_steps=8, noise_std=0.0))
        empty_voxel = jnp.zeros((8, 8, 8), dtype=jnp.float32)
        cloud = caster.cast_rays(
            empty_voxel,
            sensor_position=jnp.zeros(3),
            sensor_rotation=jnp.eye(3),
            key=jax.random.key(0),
        )
        assert bool(jnp.all(cloud.intensities == 0.0))

        renderer = NeRFRenderer(
            NeRFRendererConfig(height=2, width=2, num_samples=4, context_dim=8, hidden_dim=8),
            rngs=nnx.Rngs(params=jax.random.key(0)),
        )
        img = renderer.render_scene(
            jnp.zeros((2, 8)),
            CameraPose(position=jnp.zeros(3), rotation=jnp.eye(3)),
        )
        assert float(jnp.max(img.pixels)) <= 1.0

    def test_agent_normalization_wraps_relative_yaw(self) -> None:
        op = AgentNormalizationOperator(AgentNormalizationConfig(current_step_idx=0))
        data = {
            STATE_IS_SDC: np.array([1, 0]),
            STATE_X: np.zeros((2, 2), dtype=np.float32),
            STATE_Y: np.zeros((2, 2), dtype=np.float32),
            STATE_BBOX_YAW: np.array([[2.8, 2.8], [-2.8, -2.8]], dtype=np.float32),
            STATE_VELOCITY_X: np.zeros((2, 2), dtype=np.float32),
            STATE_VELOCITY_Y: np.zeros((2, 2), dtype=np.float32),
        }
        normed = op.apply(Element(data=data)).data
        yaws = np.asarray(normed[STATE_BBOX_YAW])
        assert np.all(yaws >= -np.pi - 1e-6)
        assert np.all(yaws <= np.pi + 1e-6)
