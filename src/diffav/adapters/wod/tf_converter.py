"""Optional TensorFlow TFRecord converter for Waymo Open Dataset Motion shards.

Requires the ``diffav[wod]`` extra (``tensorflow>=2.20.0``). Isolated in its
own top-level module so pure-JAX installs and core ``diffav`` imports never
pull TensorFlow.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from diffav.core.constants import SCENARIO_ID
from diffav.data.wod_source import WODSource


_MAX_NUM_OBJECTS = 128
_MAX_NUM_RG_POINTS = 30000


def get_tf_wod_features_description(
    *,
    max_num_objects: int = _MAX_NUM_OBJECTS,
    max_num_rg_points: int = _MAX_NUM_RG_POINTS,
) -> dict[str, tf.io.FixedLenFeature]:
    """Build the ``tf.io.FixedLenFeature`` schema from :class:`WODSource` specs.

    Args:
        max_num_objects: Maximum agent slots per record.
        max_num_rg_points: Maximum roadgraph sample points per record.

    Returns:
        Dict of feature keys to ``tf.io.FixedLenFeature`` specs.
    """
    numpy_schema = WODSource._get_features_description(  # pyright: ignore[reportPrivateUsage]
        max_num_objects=max_num_objects,
        max_num_rg_points=max_num_rg_points,
    )
    return {
        name: tf.io.FixedLenFeature(
            list(shape),
            tf.float32 if dtype == np.float32 else tf.int64,
        )
        for name, (shape, dtype) in numpy_schema.items()
    }


def parse_wod_tfrecord_with_tf(
    raw_record: Any,
    features_desc: Mapping[str, tf.io.FixedLenFeature],
    *,
    max_agents: int = 32,
) -> dict[str, np.ndarray]:
    """Parse one serialized WOD ``Example`` record using ``tf.io.parse_single_example``.

    Args:
        raw_record: Serialized ``Example`` tensor or ``bytes``.
        features_desc: Schema from :func:`get_tf_wod_features_description`.
        max_agents: Agent row slice cap.

    Returns:
        Aggregated scenario dict with ``state/all/*`` NumPy arrays.
    """
    sid_spec = {SCENARIO_ID: tf.io.FixedLenFeature([], tf.string, default_value="")}
    scenario_id = tf.io.parse_single_example(raw_record, sid_spec)[SCENARIO_ID].numpy()
    parsed_tensors = tf.io.parse_single_example(raw_record, dict(features_desc))
    parsed_arrays = {key: tensor.numpy() for key, tensor in parsed_tensors.items()}
    aggregated = WODSource._aggregate_time_tensors(parsed_arrays)  # pyright: ignore[reportPrivateUsage]

    should_slice = max_agents < _MAX_NUM_OBJECTS
    out = {
        key: (arr[:max_agents] if should_slice and key.startswith("state/") else arr)
        for key, arr in aggregated.items()
    }
    out[SCENARIO_ID] = np.array([scenario_id])
    return out


def load_wod_tfrecords_with_tf(
    tfrecord_files: Sequence[Path | str],
    *,
    max_agents: int = 32,
    max_num_rg_points: int = _MAX_NUM_RG_POINTS,
) -> list[dict[str, np.ndarray]]:
    """Load WOD TFRecord shard files on CPU via ``tf.data.TFRecordDataset``.

    Args:
        tfrecord_files: Sequence of TFRecord shard paths.
        max_agents: Maximum agent rows retained per scenario.
        max_num_rg_points: Maximum roadgraph points per scenario.

    Returns:
        List of aggregated scenario dicts.
    """
    tf.config.set_visible_devices([], "GPU")
    features_desc = get_tf_wod_features_description(max_num_rg_points=max_num_rg_points)
    dataset = tf.data.TFRecordDataset([str(p) for p in tfrecord_files], compression_type="")
    return [
        parse_wod_tfrecord_with_tf(raw_record, features_desc, max_agents=max_agents)
        for raw_record in dataset
    ]
