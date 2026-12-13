"""Waymo Open Dataset (WOD) adapter into :class:`~diffav.core.scene.DrivingSceneBatch`.

Top-level exports are pure JAX/NumPy with zero TensorFlow dependency. For the
optional TensorFlow ``tf.data`` / ``tf.io.parse_single_example`` converter,
import :mod:`diffav.adapters.wod.tf_converter` with ``diffav[wod]`` installed.
"""

from diffav.adapters.wod.scene_converter import (
    traffic_signal_track_from_wod_dict,
    wod_dict_to_driving_scene_batch,
)


__all__ = ["traffic_signal_track_from_wod_dict", "wod_dict_to_driving_scene_batch"]
