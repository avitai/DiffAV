"""Dataset adapters translating external driving logs into :mod:`diffav.core.scene`."""

from diffav.adapters.wod import wod_dict_to_driving_scene_batch


__all__ = ["wod_dict_to_driving_scene_batch"]
