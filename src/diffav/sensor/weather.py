"""Weather augmentation operators for sensor simulation.

Provides JAX-native weather effects that can be composed into realistic
sensor degradation pipelines for autonomous-driving data augmentation:

- Rain streaks (sinusoidal alpha-blend mask)
- Fog/haze (Beer-Lambert atmospheric scattering)
- Glare/bloom (Gaussian radial bloom at a configurable position)

All operators extend :class:`datarax.core.modality.ModalityOperator` and
follow the standard ``apply()`` pattern: extract -> transform -> clip -> remap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
from datarax.core.element_batch import Element
from datarax.core.modality import ModalityOperator, ModalityOperatorConfig
from datarax.core.operator import require_key
from flax import nnx
from substrax.math import safe_divide

from diffav.core.constants import FOG_EXTINCTION_COEFFICIENT


def _intensity(
    operator: ModalityOperator, key: jax.Array | None, configured: float
) -> jax.Array | float:
    """Return the record's effect intensity."""
    if not operator.config.stochastic:
        return configured
    return jax.random.uniform(require_key(key, operator), (), minval=0.0, maxval=configured)


@dataclass(frozen=True, slots=True, kw_only=True)
class RainConfig(ModalityOperatorConfig):
    """Configuration for :class:`RainAugmentation`.

    Attributes:
        clip_range: Output value range; defaults to ``(0.0, 1.0)``.
        intensity: Alpha-blend strength of rain streaks in ``[0, 1]``.
        streak_density: Number of streak bands across the image.
        streak_length: Relative streak length as a fraction of image diagonal.
        streak_angle_deg: Streak inclination from vertical in degrees.
    """

    clip_range: tuple[float, float] | None = field(default=(0.0, 1.0), kw_only=True)
    intensity: float = field(default=0.5, kw_only=True)
    streak_density: float = field(default=20.0, kw_only=True)
    streak_length: float = field(default=0.1, kw_only=True)
    streak_angle_deg: float = field(default=15.0, kw_only=True)

    def __post_init__(self) -> None:
        """Validate rain configuration parameters."""
        super(RainConfig, self).__post_init__()
        if not 0.0 <= self.intensity <= 1.0:
            raise ValueError(f"intensity must be in [0, 1], got {self.intensity}")
        if self.streak_density <= 0.0:
            raise ValueError(f"streak_density must be > 0, got {self.streak_density}")
        if not 0.0 < self.streak_length <= 1.0:
            raise ValueError(f"streak_length must be in (0, 1], got {self.streak_length}")


class RainAugmentation(ModalityOperator):
    """Rain-streak image augmentation operator."""

    def __init__(self, config: RainConfig, *, rngs: nnx.Rngs) -> None:
        """Initialise RainAugmentation.

        Args:
            config: Rain augmentation configuration.
            rngs: Flax NNX random number generators.
        """
        super().__init__(config, rngs=rngs)
        self._cfg = config

    def apply(
        self,
        element: Element,
        key: jax.Array | None = None,
        stats: dict[str, Any] | None = None,
    ) -> Element:
        """Apply rain-streak augmentation to the configured image field."""
        del stats
        data = element.data
        image = self._extract_field(data, self._cfg.field_key)
        intensity = _intensity(self, key, self._cfg.intensity)

        height, width = image.shape[0], image.shape[1]
        y_coords = jnp.linspace(0.0, 1.0, height)
        x_coords = jnp.linspace(0.0, 1.0, width)
        xx, yy = jnp.meshgrid(x_coords, y_coords)

        angle_rad = self._cfg.streak_angle_deg * math.pi / 180.0
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)
        rotated = cos_a * xx + sin_a * yy

        mask = (jnp.sin(rotated * self._cfg.streak_density * 2.0 * math.pi) + 1.0) * 0.5
        threshold = 1.0 - self._cfg.streak_length
        mask = jnp.where(mask > threshold, safe_divide(mask - threshold, 1.0 - threshold), 0.0)

        if image.ndim == 3:
            mask = mask[..., None]

        augmented = image * (1.0 - intensity * mask) + intensity * mask
        clipped = self._apply_clip_range(augmented)
        return element.replace(data=self._remap_field(data, clipped))


@dataclass(frozen=True, slots=True, kw_only=True)
class FogConfig(ModalityOperatorConfig):
    """Configuration for :class:`FogAugmentation`.

    Attributes:
        clip_range: Output value range; defaults to ``(0.0, 1.0)``.
        intensity: Fog density in ``[0, 1]``.
        fog_color: RGB fog colour as a 3-tuple of floats in ``[0, 1]``.
    """

    clip_range: tuple[float, float] | None = field(default=(0.0, 1.0), kw_only=True)
    intensity: float = field(default=0.4, kw_only=True)
    fog_color: tuple[float, float, float] = field(default=(0.9, 0.9, 0.95), kw_only=True)

    def __post_init__(self) -> None:
        """Validate fog configuration parameters."""
        super(FogConfig, self).__post_init__()
        if not 0.0 <= self.intensity <= 1.0:
            raise ValueError(f"intensity must be in [0, 1], got {self.intensity}")
        if len(self.fog_color) != 3:
            raise ValueError(f"fog_color must be a 3-tuple, got {self.fog_color}")


class FogAugmentation(ModalityOperator):
    """Fog / haze image augmentation operator."""

    def __init__(self, config: FogConfig, *, rngs: nnx.Rngs) -> None:
        """Initialise FogAugmentation.

        Args:
            config: Fog augmentation configuration.
            rngs: Flax NNX random number generators.
        """
        super().__init__(config, rngs=rngs)
        self._cfg = config

    def apply(
        self,
        element: Element,
        key: jax.Array | None = None,
        stats: dict[str, Any] | None = None,
    ) -> Element:
        """Apply fog augmentation to the configured image field."""
        del stats
        data = element.data
        image = self._extract_field(data, self._cfg.field_key)
        intensity = _intensity(self, key, self._cfg.intensity)

        optical_depth = intensity * FOG_EXTINCTION_COEFFICIENT
        transmission = jnp.exp(-optical_depth)
        fog_weight = -jnp.expm1(-optical_depth)
        fog_color = jnp.array(self._cfg.fog_color, dtype=image.dtype)
        if image.ndim == 3:
            fog_color = fog_color[None, None, :]

        augmented = image * transmission + fog_color * fog_weight
        clipped = self._apply_clip_range(augmented)
        return element.replace(data=self._remap_field(data, clipped))


@dataclass(frozen=True, slots=True, kw_only=True)
class GlareConfig(ModalityOperatorConfig):
    """Configuration for :class:`GlareAugmentation`.

    Attributes:
        clip_range: Output value range; defaults to ``(0.0, 1.0)``.
        intensity: Peak bloom brightness added at the glare centre, in ``[0, 1]``.
        glare_position: Normalised (x, y) position of the glare centre.
        glare_radius: Bloom radius as a fraction of the image diagonal.
    """

    clip_range: tuple[float, float] | None = field(default=(0.0, 1.0), kw_only=True)
    intensity: float = field(default=0.3, kw_only=True)
    glare_position: tuple[float, float] = field(default=(0.5, 0.2), kw_only=True)
    glare_radius: float = field(default=0.3, kw_only=True)

    def __post_init__(self) -> None:
        """Validate glare configuration parameters."""
        super(GlareConfig, self).__post_init__()
        if not 0.0 <= self.intensity <= 1.0:
            raise ValueError(f"intensity must be in [0, 1], got {self.intensity}")
        if self.glare_radius <= 0.0:
            raise ValueError(f"glare_radius must be > 0, got {self.glare_radius}")


class GlareAugmentation(ModalityOperator):
    """Glare / bloom image augmentation operator."""

    def __init__(self, config: GlareConfig, *, rngs: nnx.Rngs) -> None:
        """Initialise GlareAugmentation.

        Args:
            config: Glare augmentation configuration.
            rngs: Flax NNX random number generators.
        """
        super().__init__(config, rngs=rngs)
        self._cfg = config

    def apply(
        self,
        element: Element,
        key: jax.Array | None = None,
        stats: dict[str, Any] | None = None,
    ) -> Element:
        """Apply glare / bloom augmentation to the configured image field."""
        del stats
        data = element.data
        image = self._extract_field(data, self._cfg.field_key)
        intensity = _intensity(self, key, self._cfg.intensity)

        height, width = image.shape[0], image.shape[1]
        diagonal = math.sqrt(height**2 + width**2)
        sigma = self._cfg.glare_radius * diagonal

        y_coords = jnp.arange(height, dtype=jnp.float32)
        x_coords = jnp.arange(width, dtype=jnp.float32)
        xx, yy = jnp.meshgrid(x_coords, y_coords)

        cx = self._cfg.glare_position[0] * (width - 1)
        cy = self._cfg.glare_position[1] * (height - 1)
        dist_sq = (xx - cx) ** 2 + (yy - cy) ** 2
        bloom = intensity * jnp.exp(-safe_divide(dist_sq, 2.0 * sigma**2))

        if image.ndim == 3:
            bloom = bloom[..., None]

        augmented = image + bloom
        clipped = self._apply_clip_range(augmented)
        return element.replace(data=self._remap_field(data, clipped))
