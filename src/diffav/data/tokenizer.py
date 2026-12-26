"""Differentiable scene tokenization pipeline.

Composes the modality encoders from :mod:`diffav.data.encoders` and
the preprocessing operators from :mod:`diffav.data.operators` into a
sequential datarax DAG. Modalities are capability-negotiated: each one is
``auto`` (enabled when the data source provides its required keys),
``required`` (construction fails when they are missing), or ``off``
(always excluded), validated against the source's element spec.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import jax
from datarax.core.element_batch import Element
from datarax.core.operator import OperatorModule, statistics_for_child
from datarax.operators.composite_operator import (
    CompositeOperatorConfig,
    CompositeOperatorModule,
    CompositionStrategy,
)
from flax import nnx

from diffav.core.constants import (
    CAMERA_IMAGES,
    LIDAR_POINTS,
    MODALITY_EMBEDDING_KEYS,
    MODALITY_TOKEN_POSE_KEYS,
    MODALITY_TOKEN_VALID_KEYS,
    ROADGRAPH_KEYS,
    SCENE_EMBEDDING,
    STATE_BACKBONE_KEYS,
    STATE_VALID,
    STATE_X,
    STATE_Y,
    TRAFFIC_LIGHT_KEYS,
    WOD_HISTORY_STEPS,
)
from diffav.core.types import FusionStrategy, Modality, ModalityMode
from diffav.data.encoders import (
    AgentEncoder,
    AgentEncoderConfig,
    CameraEncoder,
    CameraEncoderConfig,
    EgoEncoder,
    EgoEncoderConfig,
    LiDAREncoder,
    LiDAREncoderConfig,
    MapEncoder,
    MapEncoderConfig,
    SceneFusionConfig,
    SceneFusionOperator,
    TrafficLightEncoder,
    TrafficLightEncoderConfig,
)
from diffav.data.operators import (
    AgentNormalizationConfig,
    AgentNormalizationOperator,
    MapCroppingConfig,
    MapCroppingOperator,
    TemporalStackingConfig,
    TemporalStackingOperator,
)


def required_keys_for(
    modality: Modality,
    feature_fields: tuple[str, ...],
) -> frozenset[str]:
    """Return the raw scenario keys a modality's pipeline leg reads.

    Args:
        modality: Modality to look up.
        feature_fields: Temporal fields stacked for agent/ego encoding.

    Returns:
        Frozen set of required data-dict keys.
    """
    match modality:
        case Modality.AGENT:
            return STATE_BACKBONE_KEYS | set(feature_fields) | {STATE_VALID}
        case Modality.EGO:
            return STATE_BACKBONE_KEYS | set(feature_fields)
        case Modality.MAP:
            return STATE_BACKBONE_KEYS | ROADGRAPH_KEYS
        case Modality.TRAFFIC_LIGHT:
            return STATE_BACKBONE_KEYS | TRAFFIC_LIGHT_KEYS
        case Modality.LIDAR:
            return frozenset({LIDAR_POINTS})
        case Modality.CAMERA:
            return frozenset({CAMERA_IMAGES})


@dataclass(frozen=True, slots=True, kw_only=True)
class ModalitySelectionConfig:
    """Per-modality capability-negotiation modes for scene tokenization.

    Attributes:
        agent: Negotiation mode for the agent encoder.
        map: Negotiation mode for the map encoder.
        ego: Negotiation mode for the ego encoder.
        traffic_light: Negotiation mode for the traffic-light encoder.
        lidar: Negotiation mode for the LiDAR encoder.
        camera: Negotiation mode for the camera encoder.
    """

    agent: ModalityMode = ModalityMode.AUTO
    map: ModalityMode = ModalityMode.AUTO
    ego: ModalityMode = ModalityMode.AUTO
    traffic_light: ModalityMode = ModalityMode.AUTO
    lidar: ModalityMode = ModalityMode.AUTO
    camera: ModalityMode = ModalityMode.AUTO

    def __post_init__(self) -> None:
        """Validate enum-typed fields."""
        for mode in self.as_dict().values():
            ModalityMode(mode)

    def as_dict(self) -> dict[Modality, ModalityMode]:
        """Return modes in canonical fusion token order."""
        return {
            Modality.AGENT: self.agent,
            Modality.MAP: self.map,
            Modality.EGO: self.ego,
            Modality.TRAFFIC_LIGHT: self.traffic_light,
            Modality.LIDAR: self.lidar,
            Modality.CAMERA: self.camera,
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class ModalityBudgetConfig:
    """Spatial and token capacity limits for map, signal, and LiDAR tokenization.

    Attributes:
        crop_radius: Map cropping radius in meters.
        max_polylines: Fixed polyline count for MapEncoder.
        max_traffic_lights: Fixed signal-slot count for TrafficLightEncoder.
        num_lidar_points: LiDAR subsampling target count.
        pad_scene_tokens_to_even: When ``True``, pad an odd fused token count
            by one zero-masked invalid token for cuDNN FlashAttention
            compatibility.
    """

    crop_radius: float = 150.0
    max_polylines: int = 256
    max_traffic_lights: int = 16
    num_lidar_points: int = 1024
    pad_scene_tokens_to_even: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class TokenizerConfig:
    """Configuration for the complete scene tokenization pipeline.

    Attributes:
        embed_dim: Shared embedding dimension for all encoders.
        num_heads: Attention heads for encoders and fusion.
        num_egnn_layers: EGNN layers in MapEncoder.
        fusion_strategy: Fusion method ("cross_attention", "early", "additive").
        history_steps: History timesteps for temporal stacking.
        dropout_rate: Global encoder dropout rate (default 0.0).
        feature_fields: Temporal fields to stack for agent encoding.
        budgets: Spatial/token capacity limits for map and LiDAR legs.
        modalities: Negotiation modes per modality.
        normalize_ego: When ``True`` (default), prepend
            :class:`AgentNormalizationOperator` inside the tokenizer. Set
            ``False`` when callers already normalized scenes upstream to avoid
            redundant per-step roadgraph rotation.
    """

    embed_dim: int = 256
    num_heads: int = 8
    num_egnn_layers: int = 3
    fusion_strategy: FusionStrategy = FusionStrategy.CROSS_ATTENTION
    history_steps: int = WOD_HISTORY_STEPS
    dropout_rate: float = 0.0
    feature_fields: tuple[str, ...] = (STATE_X, STATE_Y)
    budgets: ModalityBudgetConfig = field(default_factory=ModalityBudgetConfig)
    modalities: ModalitySelectionConfig = field(default_factory=ModalitySelectionConfig)
    normalize_ego: bool = True

    def __post_init__(self) -> None:
        """Validate enum-typed fields."""
        FusionStrategy(self.fusion_strategy)

    def modality_modes(self) -> dict[Modality, ModalityMode]:
        """Map each modality to its configured negotiation mode.

        Returns:
            Dict in fusion token order (agent, map, ego, lidar, camera).
        """
        return self.modalities.as_dict()


def resolve_active_modalities(
    config: TokenizerConfig,
    element_spec: Mapping[str, object] | None,
) -> tuple[Modality, ...]:
    """Negotiate the active modality set against a source's element spec.

    Args:
        config: Tokenizer configuration carrying per-modality modes.
        element_spec: Per-key contract from the data source; None when
            the source cannot provide one.

    Returns:
        Active modalities in fusion token order.

    Raises:
        ValueError: When a required modality's keys are missing from the
            spec, or when negotiation leaves no modality active.
    """
    active: list[Modality] = []
    for modality, configured_mode in config.modality_modes().items():
        mode = ModalityMode(configured_mode)
        if mode is ModalityMode.OFF:
            continue
        if element_spec is None:
            active.append(modality)
            continue
        missing = sorted(required_keys_for(modality, config.feature_fields) - element_spec.keys())
        if not missing:
            active.append(modality)
        elif mode is ModalityMode.REQUIRED:
            raise ValueError(
                f"Modality '{modality}' is required but the element spec is missing keys: {missing}"
            )
    if not active:
        raise ValueError(
            "No tokenizer modality is active after negotiation; enable at "
            "least one modality or provide a source that supplies its keys."
        )
    return tuple(active)


def _build_preprocessing_operators(
    config: TokenizerConfig,
    active: tuple[Modality, ...],
    rngs: nnx.Rngs,
) -> list[OperatorModule]:
    """Build the preprocessing operators the active modalities need."""
    current_step = config.history_steps - 1
    operators: list[OperatorModule] = []
    if config.normalize_ego and (
        {Modality.AGENT, Modality.MAP, Modality.EGO, Modality.TRAFFIC_LIGHT} & set(active)
    ):
        operators.append(
            AgentNormalizationOperator(
                AgentNormalizationConfig(current_step_idx=current_step),
                rngs=rngs,
            )
        )
    if Modality.MAP in active:
        operators.append(
            MapCroppingOperator(
                MapCroppingConfig(
                    crop_radius=config.budgets.crop_radius,
                    current_step_idx=current_step,
                ),
                rngs=rngs,
            )
        )
    if {Modality.AGENT, Modality.EGO} & set(active):
        operators.append(
            TemporalStackingOperator(
                TemporalStackingConfig(
                    history_steps=config.history_steps,
                    feature_fields=config.feature_fields,
                ),
                rngs=rngs,
            )
        )
    return operators


def _build_encoder(
    modality: Modality,
    config: TokenizerConfig,
    rngs: nnx.Rngs,
) -> OperatorModule:
    """Build the encoder operator for one active modality."""
    mlp_hidden = config.history_steps * len(config.feature_fields)
    match modality:
        case Modality.AGENT:
            return AgentEncoder(
                AgentEncoderConfig(
                    embed_dim=config.embed_dim,
                    num_heads=config.num_heads,
                    mlp_hidden=mlp_hidden,
                    dropout_rate=config.dropout_rate,
                ),
                rngs=rngs,
            )
        case Modality.MAP:
            return MapEncoder(
                MapEncoderConfig(
                    embed_dim=config.embed_dim,
                    num_egnn_layers=config.num_egnn_layers,
                    max_polylines=config.budgets.max_polylines,
                    dropout_rate=config.dropout_rate,
                ),
                rngs=rngs,
            )
        case Modality.EGO:
            return EgoEncoder(
                EgoEncoderConfig(
                    embed_dim=config.embed_dim,
                    mlp_hidden=mlp_hidden,
                ),
                rngs=rngs,
            )
        case Modality.TRAFFIC_LIGHT:
            return TrafficLightEncoder(
                TrafficLightEncoderConfig(
                    embed_dim=config.embed_dim,
                    max_signals=config.budgets.max_traffic_lights,
                    current_step_idx=config.history_steps - 1,
                    dropout_rate=config.dropout_rate,
                ),
                rngs=rngs,
            )
        case Modality.LIDAR:
            return LiDAREncoder(
                LiDAREncoderConfig(
                    embed_dim=config.embed_dim,
                    num_points=config.budgets.num_lidar_points,
                    dropout_rate=config.dropout_rate,
                ),
                rngs=rngs,
            )
        case Modality.CAMERA:
            return CameraEncoder(
                CameraEncoderConfig(
                    embed_dim=config.embed_dim,
                ),
                rngs=rngs,
            )


class SceneTokenizer(CompositeOperatorModule):
    """Differentiable scene tokenization pipeline via datarax DAG.

    Exposes ``active_modalities`` (negotiated modality set in fusion token
    order) and ``tokenizer_config`` (the configuration the pipeline was built
    from).
    """

    def __init__(
        self,
        config: TokenizerConfig,
        *,
        element_spec: Mapping[str, object] | None = None,
        rngs: nnx.Rngs,
    ) -> None:
        """Initialize scene tokenizer with the negotiated sub-operators.

        Args:
            config: Pipeline configuration.
            element_spec: Data source contract to negotiate modalities against.
            rngs: Flax NNX RNGs for parameter initialization.

        Raises:
            ValueError: When negotiation fails.
        """
        active = resolve_active_modalities(config, element_spec)

        operators: list[OperatorModule] = _build_preprocessing_operators(config, active, rngs)
        operators.extend(_build_encoder(modality, config, rngs) for modality in active)
        operators.append(
            SceneFusionOperator(
                SceneFusionConfig(
                    embed_dim=config.embed_dim,
                    fusion_strategy=config.fusion_strategy,
                    num_heads=config.num_heads,
                    dropout_rate=config.dropout_rate,
                    input_fields=[MODALITY_EMBEDDING_KEYS[m] for m in active],
                    output_fields=[SCENE_EMBEDDING],
                    validity_fields=tuple(MODALITY_TOKEN_VALID_KEYS[m] for m in active),
                    pose_fields=tuple(MODALITY_TOKEN_POSE_KEYS[m] for m in active),
                    pad_to_even=config.budgets.pad_scene_tokens_to_even,
                ),
                rngs=rngs,
            )
        )

        composite_config = CompositeOperatorConfig(
            strategy=CompositionStrategy.SEQUENTIAL,
        )
        super().__init__(composite_config, operators)
        self.tokenizer_config = config
        self.active_modalities = active

    def apply_deterministic(
        self,
        element: Element,
        stats: dict[str, Any] | None = None,
    ) -> Element:
        """Apply every sequential stage deterministically (dropout disabled)."""
        current = element
        for idx, operator in enumerate(self.operators):
            child_stats = statistics_for_child(stats, idx)
            if operator.stochastic:
                current = operator.apply_deterministic(current, child_stats)
            else:
                current = operator.apply(current, None, child_stats)
        return current

    def apply(
        self,
        element: Element,
        key: jax.Array | None = None,
        stats: dict[str, Any] | None = None,
    ) -> Element:
        """Apply sequential scene tokenization with optional explicit call-time PRNG key.

        When ``key`` is supplied, stochastic child encoders in train mode draw from
        independent ``jax.random.fold_in(key, idx)`` keys without mutating state.
        When ``key is None``, delegates to :meth:`CompositeOperatorModule.apply`
        (using ``apply_deterministic`` in eval mode or record-identity keys in train mode).
        """
        if key is None:
            if self.deterministic:
                return self.apply_deterministic(element, stats)
            return super().apply(element, None, stats)
        current = element
        for idx, operator in enumerate(self.operators):
            child_stats = statistics_for_child(stats, idx)
            if not operator.stochastic:
                current = operator.apply(current, None, child_stats)
            elif operator.deterministic:
                current = operator.apply_deterministic(current, child_stats)
            else:
                current = operator.apply(current, jax.random.fold_in(key, idx), child_stats)
        return current
