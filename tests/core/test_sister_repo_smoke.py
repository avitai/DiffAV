"""Smoke checks for sister-repo APIs consumed by DiffAV."""

from __future__ import annotations


def test_datarax_symbols_importable() -> None:
    """Critical datarax interfaces used by DiffAV should be importable."""
    from datarax.core.config import OperatorConfig, StructuralConfig
    from datarax.core.cross_modal import CrossModalOperator, CrossModalOperatorConfig
    from datarax.core.data_source import DataSourceModule
    from datarax.core.operator import OperatorModule
    from datarax.operators.composite_operator import CompositeOperatorModule

    assert OperatorConfig is not None
    assert StructuralConfig is not None
    assert CrossModalOperator is not None
    assert CrossModalOperatorConfig is not None
    assert DataSourceModule is not None
    assert OperatorModule is not None
    assert CompositeOperatorModule is not None


def test_artifex_symbols_importable() -> None:
    """Critical artifex interfaces used by DiffAV should be importable."""
    from artifex.generative_models.core.configuration import NoiseScheduleConfig
    from artifex.generative_models.core.layers.egnn import EGNNLayer
    from artifex.generative_models.core.layers.transformers import (
        TransformerDecoderBlock,
        TransformerEncoderBlock,
    )
    from artifex.generative_models.core.noise_schedule import create_noise_schedule
    from artifex.generative_models.modalities.multi_modal.representations import (
        CrossModalAttention,
    )
    from artifex.generative_models.training.rl.rewards import CompositeReward

    assert NoiseScheduleConfig is not None
    assert EGNNLayer is not None
    assert TransformerDecoderBlock is not None
    assert TransformerEncoderBlock is not None
    assert create_noise_schedule is not None
    assert CrossModalAttention is not None
    assert CompositeReward is not None


def test_opifex_symbols_importable() -> None:
    """Critical opifex interfaces used by DiffAV should be importable."""
    from opifex.core.physics.losses import AdaptiveWeightScheduler
    from opifex.core.training.components.recovery import ErrorRecoveryManager

    assert AdaptiveWeightScheduler is not None
    assert ErrorRecoveryManager is not None


def test_substrax_symbols_importable() -> None:
    """Critical substrax interfaces used by DiffAV should be importable."""
    from substrax.checkpoint import OrbaxCheckpointStore
    from substrax.devices import detect_devices
    from substrax.mesh import DeviceMeshManager
    from substrax.optim import create_optimizer, create_transformation, current_learning_rate
    from substrax.spmd import create_data_parallel_sharding, place_batch_on_shards

    assert OrbaxCheckpointStore is not None
    assert create_optimizer is not None
    assert create_transformation is not None
    assert current_learning_rate is not None
    assert detect_devices is not None
    assert DeviceMeshManager is not None
    assert create_data_parallel_sharding is not None
    assert place_batch_on_shards is not None


def test_calibrax_symbols_importable() -> None:
    """Representative calibrax interfaces should remain importable."""
    from calibrax.exporters import PublicationGenerator
    from calibrax.profiling import ResourceMonitor, TimingCollector
    from calibrax.statistics.bootstrap import bootstrap_p_value_from_interval

    assert PublicationGenerator is not None
    assert TimingCollector is not None
    assert ResourceMonitor is not None
    assert bootstrap_p_value_from_interval is not None


def test_sister_repo_module_graphdefs_are_hashable() -> None:
    """Wrappers around CrossModalOperator and MultiScaleFNO have hashable GraphDefs."""
    import jax
    from flax import nnx

    from diffav.core.types import FusionStrategy
    from diffav.data.encoders import SceneFusionConfig, SceneFusionOperator
    from diffav.occupancy.flow_model import OccupancyFlowConfig, OccupancyFlowModel

    fusion_op = SceneFusionOperator(
        SceneFusionConfig(
            input_fields=["agent_emb", "ego_emb"],
            output_fields=["scene_embedding"],
            embed_dim=16,
            fusion_strategy=FusionStrategy.EARLY,
            num_heads=2,
        ),
        rngs=nnx.Rngs(params=jax.random.key(0)),
    )
    flow_model = OccupancyFlowModel(
        OccupancyFlowConfig(
            grid_resolution=32,
            modes_per_scale=(2, 1, 1),
            num_layers_per_scale=(1, 1, 1),
            hidden_channels=4,
            use_gradient_checkpointing=False,
        ),
        rngs=nnx.Rngs(params=jax.random.key(1)),
    )
    assert isinstance(hash(nnx.graphdef(fusion_op)), int)
    assert isinstance(hash(nnx.graphdef(flow_model)), int)
