"""Stream held-out WOD validation scenes for map-conditioned evaluation.

Shared by the training script's periodic validation and the offline
adversarial-steering benchmark: both need real, map-carrying
:class:`~diffav.evaluation.map_conditioned_evaluator.ValidationScene`
objects — logged futures, tokenizer keys, per-scene road edges, and the
``tracks_to_predict`` benchmark flags — extracted from the streamed TFRecords.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from diffav.core.constants import (
    ROADGRAPH_KEYS,
    STATE_BACKBONE_KEYS,
    STATE_BBOX_YAW,
    STATE_HEIGHT,
    STATE_IS_SDC,
    STATE_LENGTH,
    STATE_TRACKS_TO_PREDICT,
    STATE_TYPE,
    STATE_VALID,
    STATE_VELOCITY_X,
    STATE_VELOCITY_Y,
    STATE_WIDTH,
    STATE_X,
    STATE_Y,
    STATE_Z,
    TRAFFIC_LIGHT_KEYS,
    WOD_CURRENT_TIME_INDEX,
    WOD_HISTORY_STEPS,
)
from diffav.core.types import DatasetMode
from diffav.data import (
    fixed_shape_road_edges_from_wod_dict,
    prepare_padded_scene,
    resolve_wod_tfrecord_path,
)
from diffav.data.operators import AgentNormalizationOperator
from diffav.data.wod_source import WODSource, WODSourceConfig
from diffav.evaluation.map_conditioned_evaluator import ValidationScene, WosacSceneMetadata


# Numeric raw keys the SceneTokenizer reads (state + roadgraph); stacked into
# batched tensors and tokenized inside the differentiated step.
TOKENIZER_KEYS = tuple(sorted(STATE_BACKBONE_KEYS | {STATE_VALID} | ROADGRAPH_KEYS))

# Optional rich WOD keys forwarded to SceneTokenizer whenever present in a scene.
OPTIONAL_TOKENIZER_KEYS = tuple(
    sorted({STATE_Z, STATE_LENGTH, STATE_WIDTH, STATE_HEIGHT, STATE_TYPE} | TRAFFIC_LIGHT_KEYS)
)

PreparedScene = tuple[dict[str, np.ndarray], jax.Array, jax.Array, jax.Array, jax.Array]


def extract_tokenizer_scene(normalized: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Extract required and present optional numeric tokenizer keys from a scene dict."""
    scene = {key: np.asarray(normalized[key]) for key in TOKENIZER_KEYS}
    for key in OPTIONAL_TOKENIZER_KEYS:
        if key in normalized:
            scene[key] = np.asarray(normalized[key])
    return scene


def prepare_scene(
    normalized: Mapping[str, Any], num_agents: int, future_steps: int
) -> PreparedScene | None:
    """Extract ``(scene, trajectories, validity, reference_pose, agent_rows)``.

    The scene dict carries only the numeric keys the tokenizer reads; the
    trajectories/validity/reference_pose/agent_rows come from the padded,
    validity-masked extraction over the top ``num_agents`` agents. ``agent_rows``
    maps each trajectory slot to its source agent so the model can gather the
    matching per-agent embedding as the conditioning anchor, and
    ``reference_pose`` is each agent's current-step pose defining its local frame.

    Args:
        normalized: Ego-normalized WOD scenario dict.
        num_agents: Number of agent slots to extract (padded/masked).
        future_steps: Future horizon to extract.

    Returns:
        The prepared tuple, or ``None`` when no usable extraction exists.
    """
    prepared = prepare_padded_scene(
        normalized,
        num_agents=num_agents,
        history_steps=WOD_HISTORY_STEPS,
        future_steps=future_steps,
    )
    if prepared is None:
        return None
    trajectories, validity, reference_pose, agent_rows = prepared
    scene = extract_tokenizer_scene(normalized)
    return scene, trajectories, validity, reference_pose, agent_rows


def _extract_history_trajectories(
    normalized: Mapping[str, Any],
    agent_rows: np.ndarray,
) -> jax.Array:
    """Stack ego-normalized history ``(num_agents, history_steps, 4)`` for selected rows."""
    hist_end = WOD_HISTORY_STEPS
    hx = np.asarray(normalized[STATE_X], dtype=np.float32)[agent_rows, :hist_end]
    hy = np.asarray(normalized[STATE_Y], dtype=np.float32)[agent_rows, :hist_end]
    hyaw = np.asarray(normalized[STATE_BBOX_YAW], dtype=np.float32)[agent_rows, :hist_end]
    hvx = np.asarray(normalized[STATE_VELOCITY_X], dtype=np.float32)[agent_rows, :hist_end]
    hvy = np.asarray(normalized[STATE_VELOCITY_Y], dtype=np.float32)[agent_rows, :hist_end]
    return jnp.asarray(np.stack([hx, hy, hyaw, np.hypot(hvx, hvy)], axis=-1))


def _extract_optional_z(
    normalized: Mapping[str, Any],
    agent_rows: np.ndarray,
    future_steps: int,
) -> tuple[jax.Array | None, jax.Array | None]:
    """Return ego-centered ``(history_z, future_z)`` when ``state/all/z`` is present."""
    raw_z = normalized.get(STATE_Z)
    if raw_z is None:
        return None, None
    z_all = np.asarray(raw_z, dtype=np.float32)[agent_rows]
    hist_end = WOD_HISTORY_STEPS
    return jnp.asarray(z_all[:, :hist_end]), jnp.asarray(
        z_all[:, hist_end : hist_end + future_steps]
    )


def _extract_optional_boxes(
    normalized: Mapping[str, Any],
    agent_rows: np.ndarray,
) -> tuple[jax.Array | None, jax.Array | None]:
    """Return ``(box_dimensions, box_heights)`` at the current step when present."""
    raw_len = normalized.get(STATE_LENGTH)
    raw_wid = normalized.get(STATE_WIDTH)
    dims = (
        None
        if raw_len is None or raw_wid is None
        else jnp.asarray(
            np.stack(
                [
                    np.asarray(raw_len, dtype=np.float32)[agent_rows, WOD_CURRENT_TIME_INDEX],
                    np.asarray(raw_wid, dtype=np.float32)[agent_rows, WOD_CURRENT_TIME_INDEX],
                ],
                axis=-1,
            )
        )
    )
    raw_h = normalized.get(STATE_HEIGHT)
    heights = (
        None
        if raw_h is None
        else jnp.asarray(np.asarray(raw_h, dtype=np.float32)[agent_rows, WOD_CURRENT_TIME_INDEX])
    )
    return dims, heights


def _extract_wosac_scene_metadata(
    normalized: Mapping[str, Any],
    agent_rows: np.ndarray,
    future_steps: int,
) -> WosacSceneMetadata:
    """Extract optional WOSAC 2025 history, elevation, box, type, and SDC metadata."""
    history_z, future_z = _extract_optional_z(normalized, agent_rows, future_steps)
    box_dimensions, box_heights = _extract_optional_boxes(normalized, agent_rows)
    raw_type = normalized.get(STATE_TYPE)
    raw_sdc = normalized.get(STATE_IS_SDC)
    return WosacSceneMetadata(
        history_trajectories=_extract_history_trajectories(normalized, agent_rows),
        history_z=history_z,
        future_z=future_z,
        box_dimensions=box_dimensions,
        box_heights=box_heights,
        object_types=(
            None
            if raw_type is None
            else jnp.asarray(np.asarray(raw_type, dtype=np.int32)[agent_rows])
        ),
        is_sdc=(None if raw_sdc is None else jnp.asarray(np.asarray(raw_sdc)[agent_rows] > 0)),
    )


def stream_validation_scenes(
    norm: AgentNormalizationOperator,
    *,
    num_scenes: int,
    max_agents: int,
    future_steps: int,
    split: str = "val",
) -> list[ValidationScene]:
    """Stream held-out validation scenes with fixed-shape road edges.

    Each scene carries the logged futures, the tokenizer keys, and fixed-shape
    per-scene road edges the off-road metric scores against. The uniform road-edge
    shape lets the evaluator stack all scenes and sample every rollout in one
    batched device pass; scenes without a usable extraction are skipped, and an
    edge-less scene keeps an all-invalid road-edge tensor rather than being
    dropped.

    Args:
        norm: Ego-normalization operator applied to each raw scene.
        num_scenes: Number of scenes to collect (non-positive returns empty).
        max_agents: Maximum agents per scene.
        future_steps: Future horizon to extract.
        split: Dataset split to stream (``"val"`` by default).

    Returns:
        The collected validation scenes.
    """
    if num_scenes <= 0:
        return []
    source = WODSource(
        WODSourceConfig(
            wod_path=resolve_wod_tfrecord_path(),
            split=split,
            mode=DatasetMode.STREAMING,
            max_agents=max_agents,
            history_steps=WOD_HISTORY_STEPS,
            future_steps=future_steps,
        )
    )
    scenes: list[ValidationScene] = []
    for element in source:
        if len(scenes) >= num_scenes:
            break
        raw = dict(element.data)
        tracks_flag = np.asarray(raw[STATE_TRACKS_TO_PREDICT])  # (max_objects,)
        normalized = dict(norm.apply(element).data)
        prepared = prepare_scene(normalized, max_agents, future_steps)
        if prepared is None:
            continue
        road_edges = fixed_shape_road_edges_from_wod_dict(normalized)
        scene, traj, valid, reference_pose, agent_rows = prepared
        # The benchmark scores its ``tracks_to_predict`` agents; map that per-object
        # flag onto the selected slots (padded slots repeat index 0 but are masked
        # out of minADE by their all-invalid validity regardless).
        rows_np = np.asarray(agent_rows)
        tracks_to_predict = tracks_flag[rows_np] > 0  # (num_agents,)
        wosac_meta = _extract_wosac_scene_metadata(normalized, rows_np, future_steps)
        scenes.append(
            ValidationScene(
                scene={key: jnp.asarray(val) for key, val in scene.items()},
                trajectories=jnp.asarray(traj),
                agent_rows=jnp.asarray(agent_rows),
                valid=jnp.asarray(valid),
                tracks_to_predict=jnp.asarray(tracks_to_predict),
                reference_pose=jnp.asarray(reference_pose),
                road_edges=road_edges,
                wosac_metadata=wosac_meta,
            )
        )
    return scenes
