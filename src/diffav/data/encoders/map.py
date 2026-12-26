"""Distance-prioritized masked PointNet + SE(2) map encoder.

Replaces dense ``O(P^2 * D)`` equivariant graph layers with a two-stage masked
PointNet polyline subgraph encoder (modeled on MTR++ / PointNet++) followed by
lightweight SE(2)-relative-pose-biased global polyline attention:

1. **Distance-prioritized selection**: when a scene contains more unique
   polylines than ``max_polylines``, selects the ``max_polylines`` polylines
   closest to the ego origin rather than truncating by arbitrary WOD IDs.
2. **Two-stage masked PointNet subgraph**: embeds categorical roadgraph
   ``type`` via ``nnx.Embed``, expresses points in each polyline's local
   centroid/heading frame, and applies two ``Linear -> LayerNorm -> ReLU``
   stages with empty-safe ``segment_max`` pooling and local-global feature
   concatenation.
3. **Global SE(2) polyline refinement**: applies ``num_egnn_layers`` lightweight
   Pre-Norm residual :class:`~diffav.core.se2_attention.SE2PairBiasAttention`
   layers over valid polyline tokens using each polyline's ``[cx, cy, yaw]``
   pose.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from datarax.core.config import OperatorConfig
from datarax.core.element_batch import Element
from datarax.core.operator import OperatorModule
from flax import nnx
from substrax.math import safe_atan2, safe_norm

from diffav.core.constants import (
    MAP_EMBEDDING,
    MAP_TOKEN_POSE,
    MAP_TOKEN_VALID,
    ROADGRAPH_DIR,
    ROADGRAPH_ID,
    ROADGRAPH_TYPE,
    ROADGRAPH_VALID,
    ROADGRAPH_XYZ,
)
from diffav.core.se2_attention import SE2PairBiasAttention, SE2PairBiasAttentionConfig
from diffav.data.encoders._dropout import (
    enable_dropout_stream_if_needed,
    resolve_dropout_key,
)


_NUM_ROADGRAPH_TYPES = 32
_TYPE_EMBED_DIM = 16
_LOCAL_COORD_SCALE_M = 20.0
_GLOBAL_ATTN_HEADS = 4
_UNIQUE_POOL_MULTIPLIER = 4
_MIN_UNIQUE_POOL = 1024


def _resolve_num_heads(embed_dim: int) -> int:
    """Choose the largest head count dividing ``embed_dim`` up to ``_GLOBAL_ATTN_HEADS``."""
    for heads in (_GLOBAL_ATTN_HEADS, 2, 1):
        if embed_dim % heads == 0:
            return heads
    return 1


@dataclass(frozen=True, slots=True, kw_only=True)
class MapEncoderConfig(OperatorConfig):
    """Configuration for PointNet + SE(2) hierarchical map encoding.

    Attributes:
        embed_dim: Output embedding dimension.
        num_egnn_layers: Number of global SE(2) polyline refinement layers
            (retained under this config name for compatibility with existing
            tokenizer specs).
        polyline_mlp_hidden: Hidden dim for the two-stage PointNet subgraph MLP.
        max_polylines: Fixed number of polyline slots (for JIT).
        edge_radius: Max centroid distance (metres) for local polyline
            interaction and SE(2) pairwise cutoff.
        dropout_rate: Dropout rate.
    """

    embed_dim: int = 256
    num_egnn_layers: int = 3
    polyline_mlp_hidden: int = 128
    max_polylines: int = 256
    edge_radius: float = 50.0
    dropout_rate: float = 0.0

    def __post_init__(self) -> None:
        """Configure the datarax dropout stream when ``dropout_rate > 0``."""
        enable_dropout_stream_if_needed(self, self.dropout_rate)
        super(MapEncoderConfig, self).__post_init__()


class _GlobalPolylineBlock(nnx.Module):
    """Pre-Norm residual SE(2) attention block over encoded polyline tokens."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        cutoff: float,
        dropout_rate: float,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        """Initialize Pre-Norm SE(2) pair-bias attention layer."""
        self.norm = nnx.LayerNorm(embed_dim, use_fast_variance=False, rngs=rngs)
        self.attn = SE2PairBiasAttention(
            SE2PairBiasAttentionConfig(
                embed_dim=embed_dim,
                num_heads=num_heads,
                cutoff=cutoff,
                dropout_rate=dropout_rate,
                use_output_gate=True,
                zero_init_output=True,
            ),
            rngs=rngs,
        )

    def __call__(
        self,
        tokens: jax.Array,
        poses: jax.Array,
        mask: jax.Array,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Apply residual SE(2)-biased self-attention over polyline tokens."""
        normed = self.norm(tokens)
        delta = self.attn(
            normed[jnp.newaxis, ...],
            query_pose=poses,
            mask=mask,
            rngs=rngs,
        )[0]
        return tokens + delta


def _safe_segment_max(
    values: jax.Array,
    seg_ids: jax.Array,
    poly_valid: jax.Array,
    max_poly: int,
) -> jax.Array:
    """Segment max-pool over ``0..max_poly-1`` replacing empty ``-inf`` slots with zeros."""
    raw = jax.ops.segment_max(values, seg_ids, num_segments=max_poly + 1)[:max_poly]
    zero = jnp.asarray(0.0, dtype=values.dtype)
    return jnp.where(poly_valid[:, jnp.newaxis] & jnp.isfinite(raw), raw, zero)


def _select_nearest_polyline_slots(
    xyz: jax.Array,
    flat_ids: jax.Array,
    valid_flat: jax.Array,
    max_poly: int,
) -> jax.Array:
    """Map every point to its distance-prioritized polyline slot or discard bucket ``max_poly``."""
    num_points = flat_ids.shape[0]
    pool_size = min(max(max_poly * _UNIQUE_POOL_MULTIPLIER, _MIN_UNIQUE_POOL), num_points)
    sentinel = jnp.iinfo(jnp.int32).max
    masked_ids = jnp.where(valid_flat, flat_ids, sentinel)
    _, inv_pool = jnp.unique(
        masked_ids,
        size=pool_size,
        fill_value=sentinel,
        return_inverse=True,
    )
    pool_seg = jnp.where(valid_flat, inv_pool, pool_size)

    dtype = xyz.dtype
    pt_dist2 = jnp.where(
        valid_flat,
        xyz[:, 0] * xyz[:, 0] + xyz[:, 1] * xyz[:, 1],
        jnp.asarray(jnp.inf, dtype=dtype),
    )
    poly_min_dist2 = jax.ops.segment_min(pt_dist2, pool_seg, num_segments=pool_size + 1)[:pool_size]
    # Keep at most max_poly nearest valid polylines; if pool_size < max_poly, all slots survive.
    keep_count = min(max_poly, pool_size)
    nearest_pool = jnp.argsort(poly_min_dist2, stable=True)[:keep_count]
    pool_to_slot = (
        jnp.full((pool_size + 1,), max_poly, dtype=jnp.int32)
        .at[nearest_pool]
        .set(jnp.arange(keep_count, dtype=jnp.int32))
    )
    return pool_to_slot[pool_seg]


def _polyline_poses_and_local_features(
    xyz: jax.Array,
    dirs: jax.Array,
    seg_ids: jax.Array,
    valid_flat: jax.Array,
    max_poly: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute per-polyline ``[cx, cy, yaw]`` poses, validity, and polyline-local point coords."""
    dtype = xyz.dtype
    num_buckets = max_poly + 1
    zero = jnp.asarray(0.0, dtype=dtype)
    valid_f = valid_flat.astype(dtype)

    poly_count = jax.ops.segment_sum(valid_f, seg_ids, num_segments=num_buckets)[
        :max_poly, jnp.newaxis
    ]
    poly_valid = poly_count[:, 0] > zero
    safe_count = jnp.maximum(poly_count, jnp.asarray(1.0, dtype=dtype))

    safe_xyz = jnp.where(valid_flat[:, jnp.newaxis], xyz, zero)
    safe_dirs = jnp.where(valid_flat[:, jnp.newaxis], dirs, zero)
    centroids_3d = (
        jax.ops.segment_sum(safe_xyz, seg_ids, num_segments=num_buckets)[:max_poly] / safe_count
    )
    mean_dirs = (
        jax.ops.segment_sum(safe_dirs, seg_ids, num_segments=num_buckets)[:max_poly] / safe_count
    )
    poly_yaw = safe_atan2(mean_dirs[:, 1], mean_dirs[:, 0])
    poses = jnp.where(
        poly_valid[:, jnp.newaxis],
        jnp.stack([centroids_3d[:, 0], centroids_3d[:, 1], poly_yaw], axis=-1),
        zero,
    )

    clamped_seg = jnp.minimum(seg_ids, max_poly - 1)
    pt_centroid = centroids_3d[clamped_seg]
    pt_yaw = poly_yaw[clamped_seg]
    cos_y = jnp.cos(pt_yaw)
    sin_y = jnp.sin(pt_yaw)

    rel_xyz = safe_xyz - pt_centroid
    scale = jnp.asarray(_LOCAL_COORD_SCALE_M, dtype=dtype)
    local_x = (cos_y * rel_xyz[:, 0] + sin_y * rel_xyz[:, 1]) / scale
    local_y = (-sin_y * rel_xyz[:, 0] + cos_y * rel_xyz[:, 1]) / scale
    local_z = rel_xyz[:, 2] / scale
    local_dx = cos_y * safe_dirs[:, 0] + sin_y * safe_dirs[:, 1]
    local_dy = -sin_y * safe_dirs[:, 0] + cos_y * safe_dirs[:, 1]
    local_geom = jnp.stack(
        [local_x, local_y, local_z, local_dx, local_dy, safe_dirs[:, 2]], axis=-1
    )
    local_geom = jnp.where(valid_flat[:, jnp.newaxis], local_geom, zero)
    return poses, poly_valid, local_geom


class MapEncoder(OperatorModule):
    """Distance-prioritized two-stage masked PointNet + SE(2) map encoder.

    Output: Per-polyline embeddings ``[max_polylines, embed_dim]``, validity
    ``[max_polylines]``, and SE(2) poses ``[max_polylines, 3]``.
    """

    def __init__(
        self,
        config: MapEncoderConfig,
        *,
        rngs: nnx.Rngs,
        name: str | None = None,
    ) -> None:
        """Initialize map encoder."""
        super().__init__(config, rngs=rngs, name=name)
        self._cfg = config
        hidden = config.polyline_mlp_hidden

        self.type_embed = nnx.Embed(
            num_embeddings=_NUM_ROADGRAPH_TYPES,
            features=_TYPE_EMBED_DIM,
            rngs=rngs,
        )
        self.stage1_proj = nnx.Linear(6 + _TYPE_EMBED_DIM, hidden, rngs=rngs)
        self.stage1_norm = nnx.LayerNorm(hidden, use_fast_variance=False, rngs=rngs)
        self.stage2_proj = nnx.Linear(2 * hidden, hidden, rngs=rngs)
        self.stage2_norm = nnx.LayerNorm(hidden, use_fast_variance=False, rngs=rngs)
        self.polyline_out = nnx.Linear(hidden, config.embed_dim, rngs=rngs)

        num_heads = _resolve_num_heads(config.embed_dim)
        self.global_layers = nnx.List(
            [
                _GlobalPolylineBlock(
                    embed_dim=config.embed_dim,
                    num_heads=num_heads,
                    cutoff=config.edge_radius,
                    dropout_rate=config.dropout_rate,
                    rngs=rngs,
                )
                for _ in range(config.num_egnn_layers)
            ]
        )

    def _encode(self, element: Element, dropout_key: jax.Array | None) -> Element:
        """Encode map polylines via masked PointNet + global SE(2) attention."""
        data = element.data
        max_poly = self._cfg.max_polylines

        xyz = jnp.asarray(data[ROADGRAPH_XYZ])
        dirs = jnp.asarray(data[ROADGRAPH_DIR])
        types = jnp.asarray(data[ROADGRAPH_TYPE]).reshape(-1).astype(jnp.int32)
        ids = jnp.asarray(data[ROADGRAPH_ID]).reshape(-1).astype(jnp.int32)
        valid_flat = jnp.asarray(data[ROADGRAPH_VALID]).astype(bool).reshape(-1)
        dtype = xyz.dtype
        zero = jnp.asarray(0.0, dtype=dtype)

        seg_ids = _select_nearest_polyline_slots(xyz, ids, valid_flat, max_poly)
        poses, poly_valid, local_geom = _polyline_poses_and_local_features(
            xyz, dirs, seg_ids, valid_flat, max_poly
        )

        safe_types = jnp.where(
            valid_flat,
            jnp.clip(types, 0, _NUM_ROADGRAPH_TYPES - 1),
            jnp.asarray(0, dtype=jnp.int32),
        )
        type_emb = self.type_embed(safe_types).astype(dtype)
        pt_in = jnp.where(
            valid_flat[:, jnp.newaxis],
            jnp.concatenate([local_geom, type_emb], axis=-1),
            zero,
        )

        # Stage 1 PointNet: per-point MLP -> segment max-pool -> local-global concat.
        h1 = nnx.relu(self.stage1_norm(self.stage1_proj(pt_in)))
        pooled_1 = _safe_segment_max(h1, seg_ids, poly_valid, max_poly)
        clamped_seg = jnp.minimum(seg_ids, max_poly - 1)
        global_per_pt = pooled_1[clamped_seg]
        h2_in = jnp.where(
            valid_flat[:, jnp.newaxis],
            jnp.concatenate([h1, global_per_pt], axis=-1),
            zero,
        )

        # Stage 2 PointNet: per-point MLP -> segment max-pool -> embed_dim projection.
        h2 = nnx.relu(self.stage2_norm(self.stage2_proj(h2_in)))
        pooled_2 = _safe_segment_max(h2, seg_ids, poly_valid, max_poly)
        node_feats = jnp.where(poly_valid[:, jnp.newaxis], self.polyline_out(pooled_2), zero)

        # Global polyline SE(2) attention masked to valid polylines (and self-loop safety).
        eye = jnp.eye(max_poly, dtype=bool)
        attn_mask = (
            jnp.broadcast_to(poly_valid[jnp.newaxis, jnp.newaxis, :], (1, max_poly, max_poly))
            | eye[jnp.newaxis, :, :]
        )[:, jnp.newaxis, :, :]

        for idx, layer in enumerate(self.global_layers):
            layer_rngs = (
                nnx.Rngs(dropout=jax.random.fold_in(dropout_key, idx))
                if dropout_key is not None
                else None
            )
            node_feats = layer(node_feats, poses, attn_mask, rngs=layer_rngs)

        return element.update_data(
            {
                MAP_EMBEDDING: jnp.where(poly_valid[:, jnp.newaxis], node_feats, zero),
                MAP_TOKEN_VALID: poly_valid,
                MAP_TOKEN_POSE: poses,
            }
        )

    def apply(
        self,
        element: Element,
        key: jax.Array | None = None,
        stats: dict[str, Any] | None = None,
    ) -> Element:
        """Encode map features via PointNet + SE(2) hierarchy."""
        del stats
        dropout_key = resolve_dropout_key(self, self._cfg.dropout_rate, key)
        return self._encode(element, dropout_key)

    def apply_deterministic(
        self,
        element: Element,
        stats: dict[str, Any] | None = None,
    ) -> Element:
        """Encode map features deterministically in eval mode."""
        del stats
        return self._encode(element, dropout_key=None)

    def _build_adjacency(
        self,
        centroids: jnp.ndarray,
        *,
        valid: jnp.ndarray | None = None,
    ) -> jnp.ndarray:
        """Build proximity-based adjacency matrix over valid polyline centroids.

        Args:
            centroids: Polyline centroids ``[num_polylines, 2]``.
            valid: Optional per-polyline boolean validity ``[num_polylines]``.

        Returns:
            Adjacency matrix ``[num_polylines, num_polylines]``.
        """
        n = centroids.shape[0]
        radius = self._cfg.edge_radius

        diff = centroids[:, jnp.newaxis, :] - centroids[jnp.newaxis, :, :]
        dists = safe_norm(diff, axis=-1)
        connected = (dists < radius) & (~jnp.eye(n, dtype=bool))
        if valid is not None:
            valid_bool = jnp.asarray(valid).astype(bool)
            connected = connected & valid_bool[:, jnp.newaxis] & valid_bool[jnp.newaxis, :]
        return connected.astype(jnp.float32)
