"""Tests for empty-scene-token gating and padded-token masking in map and fusion encoders."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from datarax.core.element_batch import Element
from flax import nnx

from diffav.core.constants import (
    MAP_EMBEDDING,
    ROADGRAPH_DIR,
    ROADGRAPH_ID,
    ROADGRAPH_TYPE,
    ROADGRAPH_VALID,
    ROADGRAPH_XYZ,
    SCENE_EMBEDDING,
)
from diffav.core.types import FusionStrategy
from diffav.data.encoders.fusion import SceneFusionConfig, SceneFusionOperator
from diffav.data.encoders.map import MapEncoder, MapEncoderConfig
from diffav.models.factorized_backbone import (
    FactorizedSceneBackbone,
    FactorizedSceneBackboneConfig,
)


class TestEmptySceneTokenAndPaddingIsolation:
    """Padded or all-invalid scene tokens must have zero forward and gradient influence."""

    def test_backbone_gates_all_false_scene_tokens_to_exact_zero(self) -> None:
        cfg = FactorizedSceneBackboneConfig(
            hidden_dim=16,
            num_heads=4,
            num_blocks=2,
            num_temporal_layers=1,
            num_social_layers=1,
            state_dim=4,
            num_agents_max=2,
            future_steps=4,
            context_dim=16,
            use_map_cross_attention=True,
            scene_token_dim=16,
        )
        rngs = nnx.Rngs(params=jax.random.key(0))
        backbone = FactorizedSceneBackbone(cfg, rngs=rngs)
        for idx, block in enumerate(backbone.blocks):
            assert block.adaln.proj.bias is not None
            block.adaln.proj.bias[...] = jax.random.normal(
                jax.random.key(10 + idx), block.adaln.proj.bias[...].shape
            )
        assert backbone.output_adaln.proj.bias is not None
        backbone.output_adaln.proj.bias[...] = jax.random.normal(
            jax.random.key(99), backbone.output_adaln.proj.bias[...].shape
        )
        backbone.eval()

        x = jax.random.normal(jax.random.key(1), (2, 4, 4))
        t = jnp.array(3, dtype=jnp.int32)
        ctx = jax.random.normal(jax.random.key(2), (2, 16))
        all_false = jnp.zeros((6,), dtype=bool)

        tokens_a = jnp.zeros((6, 16), dtype=jnp.float32)
        tokens_b = jnp.full((6, 16), 1000.0, dtype=jnp.float32)

        out_a = backbone(x, t, ctx, scene_tokens=tokens_a, scene_token_valid=all_false)
        out_b = backbone(x, t, ctx, scene_tokens=tokens_b, scene_token_valid=all_false)
        np.testing.assert_array_equal(np.asarray(out_a), np.asarray(out_b))

        grad_tokens = jax.grad(
            lambda tok: jnp.sum(
                backbone(x, t, ctx, scene_tokens=tok, scene_token_valid=all_false) ** 2
            )
        )(tokens_b)
        assert float(jnp.max(jnp.abs(grad_tokens))) == 0.0

    def test_map_encoder_excludes_invalid_polyline_slots_from_egnn_graph(self) -> None:
        encoder = MapEncoder(
            MapEncoderConfig(embed_dim=16, num_egnn_layers=2, max_polylines=4, edge_radius=50.0),
            rngs=nnx.Rngs(params=jax.random.key(0)),
        )
        encoder.eval()
        data = {
            ROADGRAPH_XYZ: np.array(
                [[1.0, 1.0, 0.0], [1.5, 1.0, 0.0], [2.0, 2.0, 0.0]], dtype=np.float32
            ),
            ROADGRAPH_DIR: np.ones((3, 3), dtype=np.float32),
            ROADGRAPH_TYPE: np.ones((3, 1), dtype=np.int32),
            ROADGRAPH_ID: np.array([[0], [0], [99]], dtype=np.int32),
            ROADGRAPH_VALID: np.array([[1], [1], [0]], dtype=np.int32),
        }
        adj = encoder._build_adjacency(  # pyright: ignore[reportPrivateUsage]
            jnp.zeros((4, 2)),
            valid=jnp.array([True, False, False, False]),
        )
        assert float(jnp.sum(adj)) == 0.0
        out = encoder.apply_deterministic(Element(data=data)).data
        assert out[MAP_EMBEDDING].shape == (4, 16)

    def test_scene_fusion_masks_padded_tokens_across_all_strategies(self) -> None:
        for strategy in (
            FusionStrategy.ADDITIVE,
            FusionStrategy.CROSS_ATTENTION,
            FusionStrategy.EARLY,
        ):
            fusion = SceneFusionOperator(
                SceneFusionConfig(
                    embed_dim=16,
                    num_heads=4,
                    fusion_strategy=strategy,
                    input_fields=["a_emb", "b_emb"],
                    output_fields=[SCENE_EMBEDDING],
                    validity_fields=("a_valid", "b_valid"),
                ),
                rngs=nnx.Rngs(params=jax.random.key(0)),
            )
            fusion.eval()
            valid_a = jnp.ones((2, 16), dtype=jnp.float32) * 0.5
            base_a = fusion.apply_deterministic(
                Element(
                    data={
                        "a_emb": valid_a,
                        "b_emb": jnp.zeros((2, 16), dtype=jnp.float32),
                        "a_valid": jnp.array([True, True]),
                        "b_valid": jnp.array([False, False]),
                    }
                )
            ).data
            perturbed_b = fusion.apply_deterministic(
                Element(
                    data={
                        "a_emb": valid_a,
                        "b_emb": jnp.full((2, 16), 500.0, dtype=jnp.float32),
                        "a_valid": jnp.array([True, True]),
                        "b_valid": jnp.array([False, False]),
                    }
                )
            ).data
            np.testing.assert_array_equal(
                np.asarray(base_a[SCENE_EMBEDDING][:2]),
                np.asarray(perturbed_b[SCENE_EMBEDDING][:2]),
            )
