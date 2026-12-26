"""SE(2)-invariant pairwise attention bias primitive.

Composes :class:`opifex.geometry.algebra.groups.SE2Group` relative pose
composition with :class:`opifex.neural.equivariant.radial.GaussianBasis` radial
basis functions, gated pair-bias attention (modeled on AlphaFold 3 / Boltz-2
``AttentionPairBias``: LayerNorm pair projection, ``-2.0``-bias sigmoid output
gate, and zero-initialized output projection), and ``artifex``'s
:func:`~artifex.generative_models.core.layers.flash_attention.flash_dot_product_attention`.

Lives in ``diffav.core`` so both the map/scene tokenization layer
(``diffav.data.encoders``) and the factorized trajectory backbone
(``diffav.models``) can share it without violating downward-only architecture
layering.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from artifex.generative_models.core.layers.flash_attention import flash_dot_product_attention
from artifex.generative_models.core.layers.transformers import attention_dropout_rngs
from flax import nnx
from opifex.geometry.algebra.groups import SE2Group
from opifex.neural.equivariant.radial import GaussianBasis
from substrax.math import safe_norm


_SE2_GROUP = SE2Group()
_DEFAULT_RBF_COUNT = 16
_DEFAULT_CUTOFF_M = 80.0
_GATE_BIAS_INIT = -2.0


def strict_cosine_cutoff(radius: jax.Array, cutoff: float) -> jax.Array:
    """Smooth cosine cutoff in ``[0, 1]`` safe under ``jax.numpy_dtype_promotion('strict')``.

    Args:
        radius: Non-negative pairwise distances, arbitrary shape.
        cutoff: Cutoff distance in metres beyond which the envelope is zero.

    Returns:
        Smooth envelope matching ``radius.shape`` and ``radius.dtype``.
    """
    dtype = radius.dtype
    cutoff_val = jnp.asarray(cutoff, dtype=dtype)
    pi_val = jnp.asarray(jnp.pi, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    clamped = jnp.minimum(radius, cutoff_val)
    envelope = half * (one + jnp.cos(pi_val * clamped / cutoff_val))
    return jnp.where(radius < cutoff_val, envelope, zero)


def compute_se2_relative_features(
    query_pose: jax.Array,
    key_pose: jax.Array,
    *,
    rbf: GaussianBasis,
    cutoff: float = _DEFAULT_CUTOFF_M,
) -> jax.Array:
    """Compute roto-translation-invariant SE(2) pairwise features between poses.

    For each query ``i`` with pose ``(x_i, y_i, theta_i)`` and key ``j`` with
    pose ``(x_j, y_j, theta_j)``, evaluates ``T_i^{-1} ∘ T_j`` via
    :class:`opifex.geometry.algebra.groups.SE2Group` to obtain the key's
    displacement ``(dx_loc, dy_loc)`` and relative heading ``dtheta`` expressed
    in query ``i``'s local frame, then concatenates normalized local
    displacement, ``(cos dtheta, sin dtheta)``, and cosine-enveloped Gaussian
    radial basis features of the Euclidean distance.

    Args:
        query_pose: Query SE(2) poses ``[x, y, heading]``, shape ``(N_q, 3)``.
        key_pose: Key SE(2) poses ``[x, y, heading]``, shape ``(N_k, 3)``.
        rbf: :class:`opifex.neural.equivariant.radial.GaussianBasis` module.
        cutoff: Spatial scale / cutoff radius in metres.

    Returns:
        Invariant pairwise feature tensor of shape ``(N_q, N_k, 4 + num_basis)``.
    """
    dtype = query_pose.dtype
    q_mat = _SE2_GROUP.from_angle_translation(query_pose[:, 2], query_pose[:, :2])  # (N_q, 3, 3)
    k_mat = _SE2_GROUP.from_angle_translation(key_pose[:, 2], key_pose[:, :2])  # (N_k, 3, 3)
    q_inv = _SE2_GROUP.inverse(q_mat)  # (N_q, 3, 3)
    rel_mat = _SE2_GROUP.compose(q_inv[:, jnp.newaxis, :, :], k_mat[jnp.newaxis, :, :, :])
    rel_angle, rel_xy = _SE2_GROUP.to_angle_translation(rel_mat)  # (N_q, N_k), (N_q, N_k, 2)

    dist = safe_norm(rel_xy, axis=-1)  # (N_q, N_k)
    cutoff_val = jnp.asarray(cutoff, dtype=dtype)
    scaled_xy = jnp.clip(
        rel_xy / cutoff_val, -jnp.asarray(2.0, dtype=dtype), jnp.asarray(2.0, dtype=dtype)
    )
    envelope = strict_cosine_cutoff(dist, cutoff)
    rbf_feats = rbf(dist.astype(jnp.float32)).astype(dtype) * envelope[..., jnp.newaxis]
    return jnp.concatenate(
        [
            scaled_xy,
            jnp.cos(rel_angle)[..., jnp.newaxis],
            jnp.sin(rel_angle)[..., jnp.newaxis],
            rbf_feats,
        ],
        axis=-1,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class SE2PairBiasAttentionConfig:
    """Configuration for :class:`SE2PairBiasAttention`.

    Attributes:
        embed_dim: Query/key/value and output channel width.
        num_heads: Number of attention heads (must divide ``embed_dim``).
        num_rbf: Number of Gaussian radial basis functions (>= 2).
        cutoff: Spatial cutoff radius in metres for pairwise features.
        dropout_rate: Attention dropout rate (default ``0.0``).
        use_output_gate: Apply ``sigmoid(gate(q) - 2.0)`` output gating.
        zero_init_output: Zero-initialize the output projection for stable
            residual injection.
    """

    embed_dim: int
    num_heads: int
    num_rbf: int = _DEFAULT_RBF_COUNT
    cutoff: float = _DEFAULT_CUTOFF_M
    dropout_rate: float = 0.0
    use_output_gate: bool = True
    zero_init_output: bool = True

    def __post_init__(self) -> None:
        """Validate dimensions and radial basis constraints."""
        if self.embed_dim <= 0 or self.num_heads <= 0:
            msg = f"embed_dim ({self.embed_dim}) and num_heads ({self.num_heads}) must be positive"
            raise ValueError(msg)
        if self.embed_dim % self.num_heads != 0:
            msg = f"embed_dim ({self.embed_dim}) must be divisible by num_heads ({self.num_heads})"
            raise ValueError(msg)
        if self.num_rbf < 2:
            msg = f"num_rbf must be at least 2 for GaussianBasis, got {self.num_rbf}"
            raise ValueError(msg)
        if self.cutoff <= 0.0:
            msg = f"cutoff must be positive, got {self.cutoff}"
            raise ValueError(msg)


class SE2PairBiasAttention(nnx.Module):
    """Multi-head attention with SE(2)-invariant pairwise logit bias and gating.

    Uses :class:`flax.nnx.MultiHeadAttention` Q/K/V/out projections directly
    with :func:`flash_dot_product_attention` so ``bias=`` is passed natively
    while preserving ``nnx.view`` / ``inference_view`` deterministic toggling.
    """

    def __init__(self, config: SE2PairBiasAttentionConfig, *, rngs: nnx.Rngs) -> None:
        """Initialize SE(2) pair-bias attention projections and radial basis."""
        self.config = config
        self.rbf = GaussianBasis(num_basis=config.num_rbf, cutoff=config.cutoff)
        pair_dim = 4 + config.num_rbf
        self.pair_norm = nnx.LayerNorm(
            num_features=pair_dim, use_bias=False, use_fast_variance=False, rngs=rngs
        )
        self.pair_proj = nnx.Linear(pair_dim, config.num_heads, use_bias=False, rngs=rngs)

        out_kernel_init = (
            nnx.initializers.zeros_init()
            if config.zero_init_output
            else nnx.initializers.lecun_normal()
        )
        self.attn = nnx.MultiHeadAttention(
            num_heads=config.num_heads,
            in_features=config.embed_dim,
            qkv_features=config.embed_dim,
            out_features=config.embed_dim,
            dropout_rate=config.dropout_rate,
            decode=False,
            deterministic=False,
            keep_rngs=False,
            attention_fn=flash_dot_product_attention,
            use_bias=False,
            out_kernel_init=out_kernel_init,
            rngs=rngs,
        )
        self.gate_proj: nnx.Linear | None = (
            nnx.Linear(
                config.embed_dim,
                config.embed_dim,
                bias_init=nnx.initializers.constant(_GATE_BIAS_INIT),
                rngs=rngs,
            )
            if config.use_output_gate
            else None
        )

    def compute_bias(self, query_pose: jax.Array, key_pose: jax.Array) -> jax.Array:
        """Compute additive attention logit bias ``(num_heads, N_q, N_k)`` from SE(2) poses."""
        pair_feats = compute_se2_relative_features(
            query_pose, key_pose, rbf=self.rbf, cutoff=self.config.cutoff
        )
        bias = self.pair_proj(self.pair_norm(pair_feats))  # (N_q, N_k, H)
        return jnp.moveaxis(bias, -1, 0)  # (H, N_q, N_k)

    def __call__(
        self,
        inputs_q: jax.Array,
        inputs_kv: jax.Array | None = None,
        *,
        query_pose: jax.Array | None = None,
        key_pose: jax.Array | None = None,
        mask: jax.Array | None = None,
        rngs: nnx.Rngs | None = None,
    ) -> jax.Array:
        """Run SE(2)-biased multi-head attention over ``inputs_q`` and ``inputs_kv``.

        Args:
            inputs_q: Query tokens, shape ``(batch..., N_q, embed_dim)``.
            inputs_kv: Optional key/value tokens, shape ``(batch..., N_k, embed_dim)``.
                Defaults to ``inputs_q`` (self-attention).
            query_pose: Optional query SE(2) poses ``(N_q, 3)``.
            key_pose: Optional key SE(2) poses ``(N_k, 3)``. Defaults to
                ``query_pose`` when ``inputs_kv is None``.
            mask: Optional boolean attention mask broadcastable to
                ``(batch..., num_heads, N_q, N_k)``.
            rngs: Optional call-time NNX RNGs (``dropout`` stream when active).

        Returns:
            Attended output with the same shape as ``inputs_q``.
        """
        kv = inputs_q if inputs_kv is None else inputs_kv
        q = self.attn.query(inputs_q)
        k = self.attn.key(kv)
        v = self.attn.value(kv)

        bias: jax.Array | None = None
        if query_pose is not None:
            resolved_key_pose = query_pose if key_pose is None else key_pose
            raw_bias = self.compute_bias(query_pose, resolved_key_pose)  # (H, N_q, N_k)
            lead_dims = inputs_q.ndim - 2
            bias = raw_bias.reshape((1,) * lead_dims + raw_bias.shape)

        is_deterministic = bool(self.attn.deterministic)
        dropout_rng: jax.Array | None = None
        if not is_deterministic and self.attn.dropout_rate > 0.0:
            dropout_rngs = attention_dropout_rngs(self.attn, rngs)
            if dropout_rngs is not None:
                dropout_rng = dropout_rngs.dropout()

        attn_out = flash_dot_product_attention(
            q,
            k,
            v,
            bias=bias,
            mask=mask,
            dropout_rng=dropout_rng,
            dropout_rate=self.attn.dropout_rate,
            deterministic=is_deterministic,
        )
        if self.gate_proj is not None:
            gate = jax.nn.sigmoid(self.gate_proj(inputs_q))
            flat_out = attn_out.reshape(*inputs_q.shape[:-1], self.config.embed_dim)
            gated = (gate * flat_out).reshape(attn_out.shape)
            return self.attn.out(gated)
        return self.attn.out(attn_out)
