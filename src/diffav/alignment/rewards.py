"""Safety reward functions for preference-based trajectory alignment.

Provides domain-specific reward functions that satisfy the artifex
:class:`~artifex.generative_models.training.rl.rewards.RewardFunction`
protocol. Each reward quantifies a safety aspect of generated multi-agent
trajectories, returning negative penalties (higher = safer) following
standard RL convention.

The composite :class:`SafetyReward` wraps individual rewards via artifex's
:class:`~artifex.generative_models.training.rl.rewards.CompositeReward`
for weighted combination used by the preference pair builder.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from artifex.generative_models.training.rl.rewards import CompositeReward, RewardFunction
from substrax.math import safe_norm

from diffav.core.constants import WOD_STEP_DURATION_SECONDS
from diffav.core.geometry import (
    mean_offroad_penalty,
    pairwise_collision_penalty,
    pairwise_rounded_box_distances,
    wrap_angle,
)
from diffav.core.stl import Always, And, ApproxMethod, Eventually, minish, Predicate, STLFormula
from diffav.core.types import ScenarioType
from diffav.physics.kinematics import BicycleModelConfig, BicycleModelConstraint


@dataclass(frozen=True, slots=True, kw_only=True)
class SafetyRewardConfig:
    """Configuration for the composite safety reward.

    Attributes:
        collision_threshold: Minimum safe distance between agents (metres).
        collision_weight: Weight for collision penalty reward.
        kinematic_weight: Weight for kinematic residual reward.
        boundary_weight: Weight for road boundary violation reward.
        comfort_weight: Weight for jerk minimisation reward.
        bicycle_config: Optional bicycle model configuration.
        dt: Simulation timestep in seconds.
    """

    collision_threshold: float = 2.0
    collision_weight: float = 1.0
    kinematic_weight: float = 1.0
    boundary_weight: float = 1.0
    comfort_weight: float = 0.5
    bicycle_config: BicycleModelConfig | None = None
    dt: float = WOD_STEP_DURATION_SECONDS

    def __post_init__(self) -> None:
        """Validate that weights are non-negative."""
        for name in ("collision_weight", "kinematic_weight", "boundary_weight", "comfort_weight"):
            value = getattr(self, name)
            if value < 0:
                msg = f"{name} must be non-negative, got {value}"
                raise ValueError(msg)


def _resolve_optional_batch_arg(
    value: Any, *, batched_ndim: int
) -> tuple[jax.Array | None, int | None]:
    """Normalize an optional reward kwarg and return its ``jax.vmap`` ``in_axes`` entry."""
    if value is None:
        return None, None
    arr = jnp.asarray(value)
    return arr, (0 if arr.ndim == batched_ndim else None)


class CollisionReward:
    """Pairwise agent distance penalty, negated (higher = safer).

    Input shape: ``(batch, num_agents, future_steps, 4)``.
    Output shape: ``(batch,)``.

    Math: ``-mean(max(0, threshold - dist)^2)`` per sample. Uses centre-to-centre
    distance by default or rounded-OBB signed clearance when ``box_dimensions``
    is supplied via ``**kwargs``.
    """

    def __init__(self, threshold: float = 2.0) -> None:
        """Initialize with collision distance threshold.

        Args:
            threshold: Minimum safe distance between agents (metres).
        """
        self.threshold = threshold

    def __call__(
        self,
        samples: jax.Array,
        conditions: jax.Array | None = None,
        **kwargs: Any,
    ) -> jax.Array:
        """Compute collision reward for a batch of trajectories.

        Args:
            samples: Trajectories ``(batch, num_agents, future_steps, 4)``.
            conditions: Unused, present for protocol compatibility.
            **kwargs: Optional ``box_dimensions`` ``(num_agents, 2)`` or
                ``(batch, num_agents, 2)`` and ``valid_mask``
                ``(num_agents, future_steps)`` or
                ``(batch, num_agents, future_steps)``.

        Returns:
            Collision rewards ``(batch,)``, non-positive.
        """
        del conditions
        dims_arr, dims_axis = _resolve_optional_batch_arg(
            kwargs.get("box_dimensions"), batched_ndim=3
        )
        mask_arr, mask_axis = _resolve_optional_batch_arg(kwargs.get("valid_mask"), batched_ndim=3)
        return -jax.vmap(
            lambda traj, dims, mask: pairwise_collision_penalty(
                traj,
                self.threshold,
                valid_mask=mask,
                box_dimensions=dims,
            ),
            in_axes=(0, dims_axis, mask_axis),
        )(samples, dims_arr, mask_arr)


class KinematicReward:
    """Bicycle model kinematic residual, negated (higher = more plausible).

    Wraps :meth:`BicycleModelConstraint.compute_residuals` via ``jax.vmap``
    over the batch dimension.

    Input shape: ``(batch, num_agents, future_steps, 4)``.
    Output shape: ``(batch,)``.
    """

    def __init__(self, config: BicycleModelConfig | None = None) -> None:
        """Initialize with optional bicycle model configuration.

        Args:
            config: Bicycle model parameters. Uses defaults if ``None``.
        """
        self._constraint = BicycleModelConstraint(config)

    def __call__(
        self,
        samples: jax.Array,
        conditions: jax.Array | None = None,
        **kwargs: Any,
    ) -> jax.Array:
        """Compute kinematic reward for a batch of trajectories.

        Args:
            samples: Trajectories ``(batch, num_agents, future_steps, 4)``.
            conditions: Unused, present for protocol compatibility.
            **kwargs: Optional ``valid_mask`` ``(num_agents, future_steps)`` or
                ``(batch, num_agents, future_steps)``.

        Returns:
            Kinematic rewards ``(batch,)``, non-positive.
        """
        del conditions
        mask_arr, mask_axis = _resolve_optional_batch_arg(kwargs.get("valid_mask"), batched_ndim=3)
        return -jax.vmap(
            lambda traj, mask: self._constraint.compute_residuals(traj, valid_mask=mask),
            in_axes=(0, mask_axis),
        )(samples, mask_arr)


class BoundaryReward:
    """Off-road violation penalty, negated (higher = safer).

    Hinges on the signed distance to oriented road edges: on-road agents
    receive zero reward, off-road agents are penalized by their squared
    distance to the boundary. Expects ``road_edges`` as a keyword argument
    holding a :class:`~diffav.core.geometry.RoadEdges`; returns zero
    when no road edges are provided.

    Input shape: ``(batch, num_agents, future_steps, 4)``.
    Output shape: ``(batch,)``.
    """

    def __call__(
        self,
        samples: jax.Array,
        conditions: jax.Array | None = None,
        **kwargs: Any,
    ) -> jax.Array:
        """Compute boundary reward for a batch of trajectories.

        Args:
            samples: Trajectories ``(batch, num_agents, future_steps, 4)``.
            conditions: Unused, present for protocol compatibility.
            **kwargs: Must include ``road_edges`` (a :class:`RoadEdges`)
                or omit for zero. Accepts optional ``valid_mask``
                ``(num_agents, future_steps)`` or
                ``(batch, num_agents, future_steps)``.

        Returns:
            Boundary rewards ``(batch,)``, non-positive.
        """
        del conditions
        road_edges = kwargs.get("road_edges")
        if road_edges is None:
            return jnp.zeros(samples.shape[0])
        mask_arr, mask_axis = _resolve_optional_batch_arg(kwargs.get("valid_mask"), batched_ndim=3)
        return -jax.vmap(
            lambda traj, mask: mean_offroad_penalty(traj[:, :, :2], road_edges, valid_mask=mask),
            in_axes=(0, mask_axis),
        )(samples, mask_arr)


class ComfortReward:
    """Jerk minimisation reward (higher = smoother ride).

    Computes jerk as the second finite difference of velocity divided by
    ``dt^2``, returning ``-mean(|jerk|)`` per sample.

    Input shape: ``(batch, num_agents, future_steps, 4)``.
    Output shape: ``(batch,)``.
    """

    def __init__(self, dt: float = WOD_STEP_DURATION_SECONDS) -> None:
        """Initialize with simulation timestep.

        Args:
            dt: Simulation timestep in seconds.
        """
        self.dt = dt

    def __call__(
        self,
        samples: jax.Array,
        conditions: jax.Array | None = None,
        **kwargs: Any,
    ) -> jax.Array:
        """Compute comfort reward for a batch of trajectories.

        Args:
            samples: Trajectories ``(batch, num_agents, future_steps, 4)``.
            conditions: Unused, present for protocol compatibility.
            **kwargs: Optional ``valid_mask`` ``(num_agents, future_steps)`` or
                ``(batch, num_agents, future_steps)``.

        Returns:
            Comfort rewards ``(batch,)``, non-positive.
        """
        del conditions
        mask_arr, mask_axis = _resolve_optional_batch_arg(kwargs.get("valid_mask"), batched_ndim=3)
        return jax.vmap(self._compute_single, in_axes=(0, mask_axis))(samples, mask_arr)

    def _compute_single(
        self,
        trajectories: jax.Array,
        valid_mask: jax.Array | None = None,
    ) -> jax.Array:
        """Compute comfort reward for a single scene.

        Args:
            trajectories: Shape ``(num_agents, future_steps, 4)``.
            valid_mask: Optional boolean mask ``(num_agents, future_steps)``.

        Returns:
            Scalar comfort reward.
        """
        velocity = trajectories[:, :, 3]
        if valid_mask is None:
            # Second finite difference of velocity = jerk * dt^2
            jerk = jnp.diff(velocity, n=2, axis=-1) / (self.dt**2)
            return -jnp.mean(jnp.abs(jerk))
        valid = valid_mask.astype(bool)
        safe_velocity = jnp.where(valid, velocity, 0.0)
        jerk = jnp.diff(safe_velocity, n=2, axis=-1) / (self.dt**2)
        triple_valid = valid[:, :-2] & valid[:, 1:-1] & valid[:, 2:]
        safe_abs_jerk = jnp.where(triple_valid, jnp.abs(jerk), 0.0)
        denom = jnp.maximum(jnp.sum(triple_valid.astype(jerk.dtype)), 1.0)
        return -jnp.sum(safe_abs_jerk) / denom


type _RewardComponent = CollisionReward | KinematicReward | BoundaryReward | ComfortReward


class SafetyReward:
    """Composite safety reward combining collision, kinematic, boundary, and comfort.

    Wraps individual reward functions via artifex
    :class:`~artifex.generative_models.training.rl.rewards.CompositeReward`
    with configurable weights.
    """

    def __init__(self, config: SafetyRewardConfig | None = None) -> None:
        """Initialize with optional configuration.

        Args:
            config: Safety reward configuration. Uses defaults if ``None``.
        """
        self.config = config or SafetyRewardConfig()

        bicycle_cfg = self.config.bicycle_config
        self._components: dict[str, _RewardComponent] = {
            "collision": CollisionReward(threshold=self.config.collision_threshold),
            "kinematic": KinematicReward(config=bicycle_cfg),
            "boundary": BoundaryReward(),
            "comfort": ComfortReward(dt=self.config.dt),
        }

        reward_fns: list[RewardFunction] = list(self._components.values())
        weights = [
            self.config.collision_weight,
            self.config.kinematic_weight,
            self.config.boundary_weight,
            self.config.comfort_weight,
        ]
        self._composite = CompositeReward(reward_fns=reward_fns, weights=weights)

    @property
    def component_rewards(self) -> dict[str, _RewardComponent]:
        """Access individual reward components for diagnostics.

        Returns:
            Mapping from component name to reward function.
        """
        return dict(self._components)

    def __eq__(self, other: object) -> bool:
        """Compare reward instances by their immutable configuration.

        Args:
            other: Object to compare against.

        Returns:
            ``True`` when ``other`` has the same type and equal ``config``.
        """
        if not isinstance(other, SafetyReward) or type(self) is not type(other):
            return NotImplemented
        return self.config == other.config

    def __hash__(self) -> int:
        """Hash by immutable configuration for JAX static-argument caching.

        Returns:
            Hash derived from the class and frozen configuration.
        """
        return hash((type(self), self.config))

    def __call__(
        self,
        samples: jax.Array,
        conditions: jax.Array | None = None,
        **kwargs: Any,
    ) -> jax.Array:
        """Compute composite safety reward for a batch of trajectories.

        Args:
            samples: Trajectories ``(batch, num_agents, future_steps, 4)``.
            conditions: Unused, present for protocol compatibility.
            **kwargs: Passed to all component rewards (e.g. ``road_edges``).

        Returns:
            Combined safety rewards ``(batch,)``.
        """
        return self._composite(samples, conditions, **kwargs)


_LANE_WIDTH_M: float = 3.5
_STL_SMOOTH_TEMP: float = 4.0


def _build_stl_signal(
    trajectories: jax.Array,
    *,
    approx_method: ApproxMethod = "true",
    temperature: float = _STL_SMOOTH_TEMP,
    box_dimensions: jax.Array | None = None,
    include_min_dist: bool = True,
) -> jax.Array:
    """Assemble ``(num_agents, T, 6)`` STL trace ``[dx, dy, dh, speed, y, min_dist]``."""
    x = trajectories[..., 0]
    y = trajectories[..., 1]
    heading = trajectories[..., 2]
    velocity = trajectories[..., 3]
    dx = x - x[..., 0:1]
    dy = y - y[..., 0:1]
    dh = wrap_angle(heading - heading[..., 0:1])

    num_agents = trajectories.shape[0]
    if not include_min_dist:
        min_dist = jnp.zeros_like(x)
    elif num_agents >= 2:
        if box_dimensions is not None:
            # Evaluate rounded-OBB signed clearances per timestep, then transpose to (A, A, T).
            centers_t = jnp.swapaxes(trajectories[..., :2], 0, 1)  # (T, A, 2)
            headings_t = jnp.swapaxes(heading, 0, 1)  # (T, A)
            pairwise_t = jax.vmap(
                lambda c_t, h_t: pairwise_rounded_box_distances(c_t, h_t, box_dimensions)
            )(centers_t, headings_t)
            pairwise = jnp.moveaxis(pairwise_t, 0, -1)
        else:
            xy = trajectories[..., :2]
            pairwise = safe_norm(xy[:, None, :, :] - xy[None, :, :, :], axis=-1)
        not_self = ~jnp.eye(num_agents, dtype=bool)[:, :, None]
        min_dist = minish(
            pairwise,
            axis=1,
            approx_method=approx_method,
            temperature=temperature,
            mask=not_self,
        )
    else:
        min_dist = safe_norm(trajectories[..., :2], axis=-1)
    return jnp.stack([dx, dy, dh, velocity, y, min_dist], axis=-1)


def _scenario_stl_formula(
    scenario: ScenarioType,
    speed_ref: jax.Array,
    horizon_progress: jax.Array,
) -> STLFormula:
    """Return the Signal Temporal Logic specification for a ``ScenarioType``."""
    formulas: dict[ScenarioType, STLFormula] = {
        ScenarioType.FORWARD: And(
            left=Eventually(subformula=Predicate(fn=lambda s: s[..., 0] / horizon_progress - 0.15)),
            right=Always(subformula=Predicate(fn=lambda s: s[..., 3] / speed_ref - 0.1)),
        ),
        ScenarioType.LANE_CHANGE: And(
            left=Eventually(
                subformula=Predicate(
                    fn=lambda s: jnp.sqrt(s[..., 1] ** 2 + 0.01) / _LANE_WIDTH_M - 0.8
                )
            ),
            right=Always(subformula=Predicate(fn=lambda s: s[..., 0] / horizon_progress + 0.2)),
        ),
        ScenarioType.UNPROTECTED_LEFT_TURN: And(
            left=Eventually(subformula=Predicate(fn=lambda s: s[..., 2] / (jnp.pi / 3.0) - 0.5)),
            right=Eventually(subformula=Predicate(fn=lambda s: s[..., 1] / _LANE_WIDTH_M - 0.5)),
        ),
        ScenarioType.RIGHT_TURN: And(
            left=Eventually(subformula=Predicate(fn=lambda s: -s[..., 2] / (jnp.pi / 3.0) - 0.5)),
            right=Eventually(subformula=Predicate(fn=lambda s: -s[..., 1] / _LANE_WIDTH_M - 0.5)),
        ),
        ScenarioType.MERGING: And(
            left=Eventually(
                subformula=Predicate(
                    fn=lambda s: 0.5 - jnp.sqrt(s[..., 4] ** 2 + 0.01) / _LANE_WIDTH_M
                )
            ),
            right=Always(
                subformula=Predicate(
                    fn=lambda s: 1.0 - jnp.sqrt((s[..., 3] - speed_ref) ** 2 + 0.01) / speed_ref
                )
            ),
        ),
        ScenarioType.ROUNDABOUT: And(
            left=Eventually(subformula=Predicate(fn=lambda s: (s[..., 2] ** 2) / 1.5 - 0.4)),
            right=Always(
                subformula=Predicate(
                    fn=lambda s: (
                        1.0 - jnp.sqrt((s[..., 3] - 0.6 * speed_ref) ** 2 + 0.01) / speed_ref
                    )
                )
            ),
        ),
        ScenarioType.CROSSWALK_YIELD: And(
            left=Eventually(subformula=Predicate(fn=lambda s: 0.4 - s[..., 3] / speed_ref)),
            right=Always(
                subformula=Predicate(
                    fn=lambda s: 1.0 - jnp.sqrt(s[..., 1] ** 2 + 0.01) / (2.0 * _LANE_WIDTH_M)
                )
            ),
        ),
        ScenarioType.ADVERSARIAL: And(
            left=Eventually(subformula=Predicate(fn=lambda s: (4.0 - s[..., 5]) / 4.0)),
            right=Always(subformula=Predicate(fn=lambda s: 1.2 - s[..., 3] / (1.5 * speed_ref))),
        ),
    }
    return formulas[scenario]


def compute_scenario_reward(
    trajectories: jax.Array,
    target_scenario: str,
    *,
    reference_speed: float | jax.Array,
    approx_method: ApproxMethod = "true",
    temperature: float = _STL_SMOOTH_TEMP,
    box_dimensions: jax.Array | None = None,
) -> jax.Array:
    """Compute STL quantitative robustness reward in ``[-1.0, 1.0]``.

    Evaluates a Signal Temporal Logic specification tailored to each of the
    eight :class:`~diffav.core.types.ScenarioType` traffic rules, squashed via
    ``(2 / pi) * arctan(r)`` so values lie strictly in ``[-1.0, 1.0]`` while
    preserving exact sign and float32 rank ordering over large robustness
    magnitudes (avoiding the float32 saturation collapse of ``tanh`` for
    ``|r| >= 9``). Defaults to exact semantics (``approx_method="true"``) so
    ranking and preference labeling are free of horizon-dependent
    ``log(T) / temperature`` sign bias; smooth test-time guidance callers can
    pass ``approx_method="softmax"`` for simplex-bounded gradients across all
    timesteps.

    Args:
        trajectories: Predicted trajectories ``(num_agents, T, state_dim)``.
        target_scenario: Target scenario type label dispatched at trace time.
        reference_speed: Reference speed in m/s used to normalise progress and speed.
        approx_method: STL reduction mode (``"true"``, ``"softmax"``, or ``"logsumexp"``).
        temperature: Positive smoothing scale used when ``approx_method != "true"``.
        box_dimensions: Optional per-agent ``[length, width]`` in metres
            ``(num_agents, 2)`` enabling rounded-OBB clearance predicates instead
            of centre-to-centre distances.

    Returns:
        Scalar reward in ``[-1.0, 1.0]``; higher indicates stronger STL satisfaction.
    """
    try:
        scenario_enum = ScenarioType(target_scenario)
    except ValueError:
        all_finite = jnp.all(jnp.isfinite(trajectories))
        bounded = jnp.max(jnp.abs(trajectories[..., :2])) <= 200.0
        return jnp.where(all_finite & bounded, jnp.array(1.0), jnp.array(-1.0))

    speed_ref = jnp.maximum(jnp.abs(jnp.asarray(reference_speed, dtype=trajectories.dtype)), 1.0)
    num_steps = trajectories.shape[-2]
    horizon_progress = jnp.maximum(speed_ref * num_steps * WOD_STEP_DURATION_SECONDS, 1.0)

    signal = _build_stl_signal(
        trajectories,
        approx_method=approx_method,
        temperature=temperature,
        box_dimensions=box_dimensions,
        include_min_dist=scenario_enum is ScenarioType.ADVERSARIAL,
    )
    formula = _scenario_stl_formula(scenario_enum, speed_ref, horizon_progress)
    trace_rob = formula.robustness(
        signal,
        approx_method=approx_method,
        temperature=temperature,
    )
    return (2.0 / jnp.pi) * jnp.arctan(jnp.mean(trace_rob[..., 0]))
