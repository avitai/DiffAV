"""Dataset-agnostic 3D driving scene intermediate representation (IR).

Standardizes coordinate frames, orientation encodings, and batched PyTree
containers across autonomous-driving datasets and closed-loop simulators:

- **Ego and world spatial frame**: right-handed **FLU** (``+x`` forward,
  ``+y`` left, ``+z`` up) in meters.
- **Camera optical frame**: right-handed OpenCV **RDF** (``+x`` right,
  ``+y`` down, ``+z`` forward).
- **3D orientation**: scalar-first unit quaternions ``wxyz`` (``[w, x, y, z]``)
  alongside smooth planar ``(sin_yaw, cos_yaw)`` channels.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
from substrax.math import safe_atan2, safe_hypot

from diffav.core.config import validate_positive
from diffav.core.geometry import RoadEdges
from diffav.core.masks import SceneMaskBundle


AGENT_KINEMATIC_CHANNELS: tuple[str, ...] = (
    "x",
    "y",
    "z",
    "sin_yaw",
    "cos_yaw",
    "vx",
    "vy",
    "vz",
    "ax",
    "ay",
    "yaw_rate",
)
"""Canonical 11-channel kinematic state layout in FLU meters, radians, and seconds."""


class CoordinateFrame(enum.StrEnum):
    """Spatial coordinate basis convention."""

    FLU = "flu"
    RDF = "rdf"


class AgentClass(enum.IntEnum):
    """Standardized traffic-participant integer codes (open to values ``>= 4``)."""

    UNSET = 0
    VEHICLE = 1
    PEDESTRIAN = 2
    CYCLIST = 3
    OTHER = 4


def flu_to_rdf(points_flu: jax.Array) -> jax.Array:
    """Map 3D vectors from right-handed FLU to OpenCV RDF camera coordinates.

    Under FLU (``+x`` forward, ``+y`` left, ``+z`` up) and RDF (``+x`` right,
    ``+y`` down, ``+z`` forward), ``(x_rdf, y_rdf, z_rdf) = (-y_flu, -z_flu, x_flu)``,
    an improper-reflection-free ``SO(3)`` rotation with ``det(R) = +1``.

    Args:
        points_flu: Array of shape ``(..., 3)`` in FLU coordinates.

    Returns:
        Array of shape ``(..., 3)`` in RDF coordinates.
    """
    return jnp.stack(
        [-points_flu[..., 1], -points_flu[..., 2], points_flu[..., 0]],
        axis=-1,
    )


def rdf_to_flu(points_rdf: jax.Array) -> jax.Array:
    """Invert :func:`flu_to_rdf`, mapping OpenCV RDF vectors back to FLU.

    Args:
        points_rdf: Array of shape ``(..., 3)`` in RDF coordinates.

    Returns:
        Array of shape ``(..., 3)`` in FLU coordinates.
    """
    return jnp.stack(
        [points_rdf[..., 2], -points_rdf[..., 0], -points_rdf[..., 1]],
        axis=-1,
    )


def yaw_to_quaternion_wxyz(yaw: jax.Array) -> jax.Array:
    """Convert planar FLU yaw angles (about ``+z``) to scalar-first ``wxyz`` unit quaternions.

    Args:
        yaw: Heading angles in radians, shape ``(...)``.

    Returns:
        Unit quaternions ``[cos(yaw/2), 0, 0, sin(yaw/2)]`` of shape ``(..., 4)``.
    """
    half = 0.5 * jnp.asarray(yaw)
    zeros = jnp.zeros_like(half)
    return jnp.stack([jnp.cos(half), zeros, zeros, jnp.sin(half)], axis=-1)


def quaternion_wxyz_to_yaw(quaternions_wxyz: jax.Array) -> jax.Array:
    """Extract wrapped planar FLU yaw in ``[-pi, pi]`` from scalar-first ``wxyz`` quaternions.

    Args:
        quaternions_wxyz: Unit quaternions ``[w, x, y, z]`` of shape ``(..., 4)``.

    Returns:
        Planar yaw angles in radians with shape ``(...)``.
    """
    w = quaternions_wxyz[..., 0]
    x = quaternions_wxyz[..., 1]
    y = quaternions_wxyz[..., 2]
    z = quaternions_wxyz[..., 3]
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return safe_atan2(siny_cosp, cosy_cosp)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class ScenarioClock:
    """Static discretization clock shared across a driving scenario batch.

    Attributes:
        dt: Step duration in seconds (``> 0``).
        history_steps: Number of observed history steps including current (``>= 1``).
        future_steps: Number of predicted or rolled-out future steps (``>= 1``).
    """

    dt: float = field(default=0.1, metadata={"static": True})
    history_steps: int = field(default=11, metadata={"static": True})
    future_steps: int = field(default=80, metadata={"static": True})

    def __post_init__(self) -> None:
        """Validate positive step duration and horizon counts."""
        if self.dt <= 0.0:
            msg = f"dt must be positive, got {self.dt}"
            raise ValueError(msg)
        validate_positive("history_steps", self.history_steps)
        validate_positive("future_steps", self.future_steps)

    @property
    def current_time_index(self) -> int:
        """Zero-based index of the current decision timestep."""
        return self.history_steps - 1

    @property
    def total_steps(self) -> int:
        """Total temporal horizon ``history_steps + future_steps``."""
        return self.history_steps + self.future_steps


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class AgentTrajectoryBatch:
    """Batched 3D multi-agent trajectories, bounding-box extents, and masks.

    Attributes:
        kinematics: Float tensor ``(..., A, T, 11)`` ordered per
            :data:`AGENT_KINEMATIC_CHANNELS`.
        dimensions: Float tensor ``(..., A, 3)`` or ``(..., A, T, 3)`` holding
            ``(length, width, height)`` in meters.
        agent_classes: Integer tensor ``(..., A)`` holding :class:`AgentClass`
            or open dataset-specific class codes.
        is_ego: Boolean tensor ``(..., A)`` flagging the ego / self-driving slot.
        is_eval_target: Boolean tensor ``(..., A)`` flagging scored agents.
        masks: PyTree :class:`~diffav.core.masks.SceneMaskBundle` carrying
            history and future validity masks.
    """

    kinematics: jax.Array
    dimensions: jax.Array
    agent_classes: jax.Array
    is_ego: jax.Array
    is_eval_target: jax.Array
    masks: SceneMaskBundle

    @property
    def positions_xyz(self) -> jax.Array:
        """3D FLU positions ``(..., A, T, 3)``."""
        return self.kinematics[..., 0:3]

    @property
    def headings(self) -> jax.Array:
        """Planar FLU yaw angles ``(..., A, T)`` recovered from ``(sin_yaw, cos_yaw)``."""
        return safe_atan2(self.kinematics[..., 3], self.kinematics[..., 4])

    @property
    def quaternions_wxyz(self) -> jax.Array:
        """Scalar-first ``wxyz`` unit quaternions ``(..., A, T, 4)``."""
        return yaw_to_quaternion_wxyz(self.headings)

    @property
    def speeds(self) -> jax.Array:
        """Planar scalar speeds ``(..., A, T)`` from ``(vx, vy)``."""
        return safe_hypot(self.kinematics[..., 5], self.kinematics[..., 6])

    @property
    def planar_trajectories_xyhv(self) -> jax.Array:
        """Planar ``[x, y, heading, speed]`` projection ``(..., A, T, 4)``."""
        return jnp.stack(
            [
                self.kinematics[..., 0],
                self.kinematics[..., 1],
                self.headings,
                self.speeds,
            ],
            axis=-1,
        )


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class ControlActionBatch:
    """Closed-loop control action sequence aligned with agent timesteps.

    Attributes:
        accelerations: Longitudinal accelerations ``(..., A, T)`` in ``m/s^2``.
        steering_curvatures: Path curvatures or steering angles ``(..., A, T)``.
        valid: Boolean action validity mask ``(..., A, T)``.
    """

    accelerations: jax.Array
    steering_curvatures: jax.Array
    valid: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class VectorMapBatch:
    """Padded 3D vector-map polylines and optional drivable-boundary edges.

    Attributes:
        polylines_xyz: Polyline sample coordinates ``(..., P, S, 3)`` in FLU meters.
        polyline_directions: Unit tangent vectors ``(..., P, S, 3)``.
        polyline_types: Integer feature-type code per polyline ``(..., P)``.
        polyline_valid: Boolean sample validity mask ``(..., P, S)``.
        road_edges: Optional oriented :class:`~diffav.core.geometry.RoadEdges`
            container for signed off-road distance queries.
    """

    polylines_xyz: jax.Array
    polyline_directions: jax.Array
    polyline_types: jax.Array
    polyline_valid: jax.Array
    road_edges: RoadEdges | None = None


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class TrafficSignalBatch:
    """Dynamic traffic-signal stop points and phase states over time.

    Attributes:
        stop_points_xyz: Controlled lane stop points ``(..., L, T, 3)`` in FLU meters.
        directions_xy: Unit lane-approach directions ``(..., L, T, 2)``.
        states: Integer signal-state codes ``(..., L, T)``.
        valid: Boolean observation validity mask ``(..., L, T)``.
    """

    stop_points_xyz: jax.Array
    directions_xy: jax.Array
    states: jax.Array
    valid: jax.Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class DrivingSceneBatch:
    """Dataset-agnostic PyTree container representing one or a batch of driving scenes.

    Attributes:
        agents: Batched 3D agent trajectories, dimensions, classes, and masks.
        vector_map: Batched 3D vector-map polylines and optional road edges.
        timestamps_s: Scenario timestamps ``(..., T)`` in seconds.
        clock: Static discretization horizon metadata.
        controls: Optional control actions aligned with ``agents``.
        traffic_signals: Optional dynamic traffic-signal observations.
        frame: Spatial coordinate basis (defaults to :attr:`CoordinateFrame.FLU`).
        source_dataset: Canonical origin dataset name (e.g. ``"waymo_open_dataset"``).
    """

    agents: AgentTrajectoryBatch
    vector_map: VectorMapBatch
    timestamps_s: jax.Array
    clock: ScenarioClock = field(metadata={"static": True})
    controls: ControlActionBatch | None = None
    traffic_signals: TrafficSignalBatch | None = None
    frame: CoordinateFrame = field(default=CoordinateFrame.FLU, metadata={"static": True})
    source_dataset: str = field(default="unknown", metadata={"static": True})
