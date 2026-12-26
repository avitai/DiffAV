"""Scenario preparation shared by training and examples.

Extracts fixed-size ``(trajectories, current-state)`` arrays from a raw
WOD-style state dict. Two extraction policies live here:

* :func:`prepare_full_horizon_scene` keeps only agents valid across the
  entire future horizon (strict, drops partially-tracked scenarios).
* :func:`prepare_padded_scene` keeps the top agents that are valid at the
  current step (so each has a defined reference pose), ranked by valid-step
  count, and zero-pads the rest, returning a per-step validity mask so the loss
  can be masked-averaged. Per-step masking mirrors the official WOD motion
  tutorial (weighting by ``gt_future_is_valid`` rather than filtering to
  fully-valid agents); the current-step requirement additionally gives every
  kept agent a well-defined local frame.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from substrax.math import safe_hypot

from diffav.core.masks import to_bool_mask


# Sentinel written into trajectory/current channels at padded (invalid)
# agent-step positions. Chosen to be an obviously out-of-range coordinate so
# a leak into a valid slot is detectable; the validity mask — never these
# values — is what the masked loss consumes.
PAD_SENTINEL: float = -1.0


def prepare_full_horizon_scene(
    raw: Mapping[str, Any],
    *,
    num_agents: int,
    history_steps: int,
    future_steps: int,
) -> tuple[jax.Array, jax.Array] | None:
    """Extract (trajectories, current states) for fully-valid agents.

    Args:
        raw: WOD-style state dict with ``state/all/{x, y, bbox_yaw,
            velocity_x, velocity_y, valid}`` arrays of shape
            ``(num_raw_agents, total_steps)``.
        num_agents: Exact number of agents to select. Scenarios with fewer
            full-horizon-valid agents are skipped.
        history_steps: Number of history steps preceding the future slice;
            the current step is ``history_steps - 1``.
        future_steps: Length of the future horizon to extract.

    Returns:
        ``(trajectories, current)`` where ``trajectories`` has shape
        ``(num_agents, future_steps, 4)`` with channels
        ``[x, y, heading, speed]`` and ``current`` has shape
        ``(num_agents, 4)`` with ``[x, y, vx, vy]`` at the current step —
        or ``None`` if the scenario lacks enough full-horizon-valid agents.

    Raises:
        ValueError: If ``num_agents`` is not positive.
    """
    if num_agents <= 0:
        msg = f"num_agents must be positive, got {num_agents}"
        raise ValueError(msg)

    future = (slice(None, None), slice(history_steps, history_steps + future_steps))
    valid = np.asarray(raw["state/all/valid"])[future] > 0
    rows = np.flatnonzero(valid.all(axis=1))[:num_agents]
    if rows.size < num_agents:
        return None

    x = np.asarray(raw["state/all/x"])[future][rows]
    y = np.asarray(raw["state/all/y"])[future][rows]
    heading = np.asarray(raw["state/all/bbox_yaw"])[future][rows]
    speed = np.hypot(
        np.asarray(raw["state/all/velocity_x"])[future][rows],
        np.asarray(raw["state/all/velocity_y"])[future][rows],
    )
    trajectories = jnp.asarray(np.stack([x, y, heading, speed], axis=-1), dtype=jnp.float32)

    current_step = history_steps - 1
    current = jnp.asarray(
        np.stack(
            [
                np.asarray(raw["state/all/x"])[rows, current_step],
                np.asarray(raw["state/all/y"])[rows, current_step],
                np.asarray(raw["state/all/velocity_x"])[rows, current_step],
                np.asarray(raw["state/all/velocity_y"])[rows, current_step],
            ],
            axis=-1,
        ),
        dtype=jnp.float32,
    )
    return trajectories, current


def prepare_padded_scene(
    raw: Mapping[str, Any],
    *,
    num_agents: int,
    history_steps: int,
    future_steps: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array] | None:
    """Extract padded ``(trajectories, validity, current)`` for masked loss.

    Selects the ``num_agents`` agents that are valid at the current step (each
    with at least one valid future step), ranked by valid-step count, and
    zero-pads remaining slots so the output is fixed-shape for every scenario.
    Agents absent at the current step have no defined reference pose — their
    future would be a large ego-frame offset rather than a small local
    displacement — so they are excluded, not framed at the identity pose.
    Invalid agent-step positions are filled
    with :data:`PAD_SENTINEL`; the returned validity mask — not the sentinel —
    is what the masked diffusion loss consumes. This is the WOD-tutorial
    ``sample_weight`` policy: keep partially-tracked agents and mask per step,
    rather than discarding scenarios that lack ``num_agents`` fully-valid
    agents.

    Args:
        raw: WOD-style state dict with ``state/all/{x, y, bbox_yaw,
            velocity_x, velocity_y, valid}`` arrays of shape
            ``(num_raw_agents, total_steps)``.
        num_agents: Number of agent slots in the fixed-shape output.
        history_steps: Number of history steps preceding the future slice;
            the current step is ``history_steps - 1``.
        future_steps: Length of the future horizon to extract.

    Returns:
        ``(trajectories, validity, reference_pose, agent_rows)`` where
        ``trajectories`` has shape ``(num_agents, future_steps, 4)`` with
        channels ``[x, y, heading, speed]``, ``validity`` has shape
        ``(num_agents, future_steps)`` (1.0 valid, 0.0 padded), ``reference_pose``
        has shape ``(num_agents, 3)`` with ``[x, y, heading]`` at the current step
        (the per-agent local-frame origin for
        :func:`~diffav.core.geometry.to_agent_frame`; only padded slots keep
        the identity pose ``[0, 0, 0]`` — every selected agent is valid at the
        current step), and
        ``agent_rows`` has shape ``(num_agents,)`` int32 — the source-agent index
        selected for each output slot (padded slots repeat index 0, whose
        trajectory is masked). ``agent_rows`` lets a caller gather the matching
        per-agent embedding from a scene encoder. Returns ``None`` if no agent
        has any valid future step.

    Raises:
        ValueError: If ``num_agents`` is not positive.
    """
    if num_agents <= 0:
        msg = f"num_agents must be positive, got {num_agents}"
        raise ValueError(msg)

    current_step = history_steps - 1
    future = (slice(None, None), slice(history_steps, history_steps + future_steps))
    valid_all = np.asarray(raw["state/all/valid"]) > 0
    valid = valid_all[future]  # (num_raw, future_steps)
    valid_counts = valid.sum(axis=1)
    # Keep only agents valid at the current step -- so each has a defined
    # reference pose and its future is a small local displacement rather than a
    # large ego-frame offset -- that also have at least one valid future step.
    # Rank the eligible agents by valid-step count (stable top-k), without
    # requiring the scenario to fill every slot.
    eligible = (valid_counts > 0) & valid_all[:, current_step]
    priority_bonus = np.zeros_like(valid_counts)
    stride = future_steps + 1
    if "state/is_sdc" in raw:
        priority_bonus = priority_bonus + (np.asarray(raw["state/is_sdc"]).reshape(-1) > 0) * (
            4 * stride
        )
    if "state/tracks_to_predict" in raw:
        priority_bonus = priority_bonus + (
            np.asarray(raw["state/tracks_to_predict"]).reshape(-1) > 0
        ) * (2 * stride)
    if "state/objects_of_interest" in raw:
        priority_bonus = (
            priority_bonus + (np.asarray(raw["state/objects_of_interest"]).reshape(-1) > 0) * stride
        )
    score = priority_bonus + valid_counts
    ranked = np.argsort(-score, kind="stable")
    rows = ranked[eligible[ranked]][:num_agents]
    if rows.size == 0:
        return None

    trajectories = np.full((num_agents, future_steps, 4), PAD_SENTINEL, dtype=np.float32)
    validity = np.zeros((num_agents, future_steps), dtype=np.float32)
    reference_pose = np.zeros((num_agents, 3), dtype=np.float32)

    row_valid = valid[rows]  # (selected, future_steps)
    speed = np.hypot(
        np.asarray(raw["state/all/velocity_x"])[future][rows],
        np.asarray(raw["state/all/velocity_y"])[future][rows],
    )
    stacked = np.stack(
        [
            np.asarray(raw["state/all/x"])[future][rows],
            np.asarray(raw["state/all/y"])[future][rows],
            np.asarray(raw["state/all/bbox_yaw"])[future][rows],
            speed,
        ],
        axis=-1,
    ).astype(np.float32)
    selected = rows.size
    # Write valid entries only; padded steps keep the sentinel and mask 0.
    mask_3d = row_valid[..., None]
    trajectories[:selected] = np.where(mask_3d, stacked, PAD_SENTINEL)
    validity[:selected] = row_valid.astype(np.float32)

    # Every selected agent is valid at the current step (enforced by ``eligible``
    # above), so its reference pose is always defined; padded slots keep the
    # zero-initialized identity pose.
    reference_pose[:selected] = np.stack(
        [
            np.asarray(raw["state/all/x"])[rows, current_step],
            np.asarray(raw["state/all/y"])[rows, current_step],
            np.asarray(raw["state/all/bbox_yaw"])[rows, current_step],
        ],
        axis=-1,
    ).astype(np.float32)

    # Source-agent index per output slot; padded slots repeat 0 (masked).
    agent_rows = np.zeros(num_agents, dtype=np.int32)
    agent_rows[:selected] = rows

    return (
        jnp.asarray(trajectories),
        jnp.asarray(validity),
        jnp.asarray(reference_pose),
        jnp.asarray(agent_rows),
    )


def prepare_padded_scene_jax(
    raw: Mapping[str, Any],
    *,
    num_agents: int,
    history_steps: int,
    future_steps: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Pure-JAX static-shape counterpart to :func:`prepare_padded_scene`.

    Executes inside ``jax.jit`` / ``jax.vmap`` / ``datarax.Pipeline`` compiled
    stages with zero Device-to-Host transfers. Scenarios with zero eligible
    agents return all-zero ``validity`` and ``has_usable = False`` rather than
    ``None`` so batch shapes stay static for XLA compilation.

    Args:
        raw: WOD-style state dict with ``state/all/{x, y, bbox_yaw,
            velocity_x, velocity_y, valid}`` arrays of shape
            ``(num_raw_agents, total_steps)``.
        num_agents: Number of agent slots in the fixed-shape output.
        history_steps: Number of history steps preceding the future slice.
        future_steps: Length of the future horizon to extract.

    Returns:
        Tuple ``(trajectories, validity, reference_pose, agent_rows, has_usable)``
        matching :func:`prepare_padded_scene` shapes and dtypes, plus a scalar
        boolean ``has_usable`` indicating whether at least one agent was selected.

    Raises:
        ValueError: If ``num_agents`` is not positive.
    """
    if num_agents <= 0:
        msg = f"num_agents must be positive, got {num_agents}"
        raise ValueError(msg)

    current_step = history_steps - 1
    end_step = history_steps + future_steps
    valid_all = to_bool_mask(raw["state/all/valid"])
    num_raw = valid_all.shape[0]
    valid_future = valid_all[:, history_steps:end_step]
    valid_counts = jnp.sum(valid_future.astype(jnp.int32), axis=1)
    eligible = (valid_counts > 0) & valid_all[:, current_step]
    priority_bonus = jnp.zeros_like(valid_counts)
    stride = future_steps + 1
    if "state/is_sdc" in raw:
        priority_bonus = priority_bonus + to_bool_mask(raw["state/is_sdc"]).reshape(-1).astype(
            jnp.int32
        ) * (4 * stride)
    if "state/tracks_to_predict" in raw:
        priority_bonus = priority_bonus + to_bool_mask(raw["state/tracks_to_predict"]).reshape(
            -1
        ).astype(jnp.int32) * (2 * stride)
    if "state/objects_of_interest" in raw:
        priority_bonus = (
            priority_bonus
            + to_bool_mask(raw["state/objects_of_interest"]).reshape(-1).astype(jnp.int32) * stride
        )
    score = jnp.where(eligible, priority_bonus + valid_counts, jnp.zeros_like(valid_counts))

    order = jnp.argsort(-score, stable=True)
    if num_raw >= num_agents:
        rows_raw = order[:num_agents]
        in_bounds = jnp.ones((num_agents,), dtype=bool)
    else:
        pad = num_agents - num_raw
        rows_raw = jnp.concatenate([order, jnp.zeros((pad,), dtype=order.dtype)], axis=0)
        in_bounds = jnp.arange(num_agents) < num_raw

    slot_selected = in_bounds & (score[rows_raw] > 0)
    has_usable = jnp.any(slot_selected)
    row_valid = valid_future[rows_raw] & slot_selected[:, jnp.newaxis]

    x_all = jnp.asarray(raw["state/all/x"], dtype=jnp.float32)
    y_all = jnp.asarray(raw["state/all/y"], dtype=jnp.float32)
    yaw_all = jnp.asarray(raw["state/all/bbox_yaw"], dtype=jnp.float32)
    vx_fut = jnp.asarray(raw["state/all/velocity_x"], dtype=jnp.float32)[
        rows_raw, history_steps:end_step
    ]
    vy_fut = jnp.asarray(raw["state/all/velocity_y"], dtype=jnp.float32)[
        rows_raw, history_steps:end_step
    ]
    safe_vx = jnp.where(row_valid, vx_fut, 0.0)
    safe_vy = jnp.where(row_valid, vy_fut, 0.0)
    speed = safe_hypot(safe_vx, safe_vy)

    stacked = jnp.stack(
        [
            jnp.where(row_valid, x_all[rows_raw, history_steps:end_step], 0.0),
            jnp.where(row_valid, y_all[rows_raw, history_steps:end_step], 0.0),
            jnp.where(row_valid, yaw_all[rows_raw, history_steps:end_step], 0.0),
            speed,
        ],
        axis=-1,
    )
    trajectories = jnp.where(
        row_valid[:, :, jnp.newaxis],
        stacked,
        jnp.asarray(PAD_SENTINEL, dtype=jnp.float32),
    )
    validity = row_valid.astype(jnp.float32)

    raw_pose = jnp.stack(
        [
            x_all[rows_raw, current_step],
            y_all[rows_raw, current_step],
            yaw_all[rows_raw, current_step],
        ],
        axis=-1,
    )
    reference_pose = jnp.where(
        slot_selected[:, jnp.newaxis],
        raw_pose,
        jnp.asarray(0.0, dtype=jnp.float32),
    )
    agent_rows = jnp.where(
        slot_selected,
        rows_raw.astype(jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
    )
    return trajectories, validity, reference_pose, agent_rows, has_usable
