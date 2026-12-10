# Scene Tokenization

> Ran in 24.7 s on 1 cpu (python 3.12.14, jax 0.11.1, substrax 0.1.45, diffav 0.1.2), from [`examples/core/scene_tokenization.py`](https://github.com/avitai/DiffAV/blob/main/examples/core/scene_tokenization.py) ([notebook](https://github.com/avitai/DiffAV/blob/main/examples/core/scene_tokenization.ipynb)). Run it from the repository root:

```bash
source ./activate.sh
uv run python examples/core/scene_tokenization.py
```

| Metadata | Value |
| --- | --- |
| **Tier** | Tutorial |
| **Devices** | CPU-compatible |
| **Prerequisites** | WOD Data Loading example and JAX/Flax NNX basics |

## Overview

`SceneTokenizer` chains preprocessing operators (`AgentNormalizationOperator`,
`MapCroppingOperator`, `TemporalStackingOperator`), five modality encoders
(agent, ego, map, LiDAR, camera), and `SceneFusionOperator` into a single
differentiable datarax `CompositeOperatorModule`. This tutorial walks through
each stage on a real WOD Motion scenario, compares fusion strategies, and
verifies end-to-end gradient flow and `nnx.jit` compilation.

## Learning Goals

1. Run preprocessing operators on real WOD `Element` records using datarax 0.1.18
2. Encode agent, ego, map, LiDAR, and camera modalities into fixed-width tokens
3. Compare `cross_attention`, `early`, and `additive` fusion strategies
4. Verify end-to-end gradients and deterministic `nnx.jit` execution

## Setup

Set `WOD_MOTION_TFRECORD_PATH` in your environment to a directory holding WOD
Motion validation TFRecords.


```python
import jax
import jax.numpy as jnp
import numpy as np
from datarax.core.element_batch import Element
from flax import nnx

from diffav.core.types import DatasetMode, FusionStrategy
from diffav.data import resolve_wod_tfrecord_path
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
)
from diffav.data.operators import (
    AgentNormalizationConfig,
    AgentNormalizationOperator,
    MapCroppingConfig,
    MapCroppingOperator,
    TemporalStackingConfig,
    TemporalStackingOperator,
)
from diffav.data.tokenizer import ModalityBudgetConfig, SceneTokenizer, TokenizerConfig
from diffav.data.wod_source import WODSource, WODSourceConfig


MAX_AGENTS = 32
HIST_STEPS = 11
FUTURE_STEPS = 80
NUM_CAMERAS = 5
```

## Implementation

### Step 1: Load a real WOD scenario and attach synthetic sensor placeholders

WOD Motion carries agent trajectories and roadgraph polylines; we attach small
synthetic LiDAR and camera arrays so all five modality encoders execute in one
unified pipeline.


```python
def load_sample_element() -> tuple[dict[str, jax.Array], int]:
    """Load scenario 0 from WOD validation and return pure-array dict + roadgraph size."""
    source = WODSource(
        WODSourceConfig(
            wod_path=resolve_wod_tfrecord_path(),
            split="val",
            mode=DatasetMode.STREAMING,
            max_agents=MAX_AGENTS,
            history_steps=HIST_STEPS,
            future_steps=FUTURE_STEPS,
        )
    )
    elem = next(iter(source))
    raw = dict(elem.data)
    raw["lidar/points"] = np.zeros((128, 3), dtype=np.float32)
    raw["camera/images"] = np.zeros((NUM_CAMERAS, 32, 32, 3), dtype=np.float32)
    jnp_dict = {
        k: jnp.asarray(v, dtype=jnp.int32) if v.dtype == np.int64 else jnp.asarray(v)
        for k, v in raw.items()
        if not k.startswith("scenario/")
    }
    return jnp_dict, int(raw["roadgraph_samples/xyz"].shape[0])
```

### Step 2: Run preprocessing and individual modality encoders

Each operator transforms a datarax `Element` and returns a new `Element` whose
`.data` dictionary holds the added or normalized arrays.


```python
def run_stage_by_stage(jnp_dict: dict[str, jax.Array], num_rg_points: int) -> None:
    """Inspect preprocessing outputs and each individual modality encoder."""
    norm_op = AgentNormalizationOperator(
        AgentNormalizationConfig(current_step_idx=10), rngs=nnx.Rngs(0)
    )
    normed = norm_op.apply(Element(data=jnp_dict)).data
    sdc_rows = np.where(np.asarray(jnp_dict["state/is_sdc"]) == 1)[0]
    sdc_idx = int(sdc_rows[0]) if sdc_rows.size > 0 else 0
    print(
        f"SDC x before/after norm: {float(jnp_dict['state/all/x'][sdc_idx, 10]):.2f} m -> "
        f"{float(normed['state/all/x'][sdc_idx, 10]):.6f} m"
    )

    crop_op = MapCroppingOperator(
        MapCroppingConfig(crop_radius=150.0, current_step_idx=10), rngs=nnx.Rngs(0)
    )
    cropped = crop_op.apply(Element(data=normed)).data
    print(
        f"Valid roadgraph points before/after 150 m crop: "
        f"{int(jnp_dict['roadgraph_samples/valid'].sum())} -> "
        f"{int(cropped['roadgraph_samples/valid'].sum())} / {num_rg_points}"
    )

    stack_op = TemporalStackingOperator(
        TemporalStackingConfig(
            history_steps=HIST_STEPS,
            feature_fields=["state/all/x", "state/all/y"],
        ),
        rngs=nnx.Rngs(0),
    )
    stacked = stack_op.apply(Element(data=cropped)).data
    print(
        f"stacked_history: {stacked['stacked_history'].shape}, "
        f"future_x: {stacked['future_x'].shape}"
    )

    agent_enc = AgentEncoder(
        AgentEncoderConfig(embed_dim=64, num_heads=4, mlp_hidden=22), rngs=nnx.Rngs(0)
    )
    ego_enc = EgoEncoder(EgoEncoderConfig(embed_dim=64, mlp_hidden=22), rngs=nnx.Rngs(0))
    map_enc = MapEncoder(
        MapEncoderConfig(embed_dim=64, num_egnn_layers=2, max_polylines=16), rngs=nnx.Rngs(0)
    )
    lidar_enc = LiDAREncoder(
        LiDAREncoderConfig(embed_dim=64, num_points=64, num_layers=2, num_heads=4), rngs=nnx.Rngs(0)
    )
    cam_enc = CameraEncoder(CameraEncoderConfig(embed_dim=64), rngs=nnx.Rngs(0))
    for enc in (agent_enc, ego_enc, map_enc, lidar_enc, cam_enc):
        enc.eval()

    agent_emb = agent_enc.apply_deterministic(Element(data=stacked)).data["agent_emb"]
    ego_emb = ego_enc.apply(Element(data=stacked)).data["ego_emb"]
    map_emb = map_enc.apply_deterministic(Element(data=cropped)).data["map_emb"]
    lidar_emb = lidar_enc.apply_deterministic(Element(data=jnp_dict)).data["lidar_emb"]
    cam_emb = cam_enc.apply(Element(data=jnp_dict)).data["camera_emb"]
    print(f"agent_emb:  {agent_emb.shape}")
    print(f"ego_emb:    {ego_emb.shape}")
    print(f"map_emb:    {map_emb.shape}")
    print(f"lidar_emb:  {lidar_emb.shape}")
    print(f"camera_emb: {cam_emb.shape}")
```

### Step 3: Compare fusion strategies, verify gradients, and JIT compile

`SceneTokenizer` runs the full nine-stage DAG deterministically in eval mode,
supports `nnx.grad`, and compiles cleanly under `nnx.jit`.


```python
def run_full_tokenizer_checks(jnp_dict: dict[str, jax.Array]) -> tuple[int, int]:
    """Compare fusion modes and verify gradient flow and JIT determinism."""
    config = TokenizerConfig(
        embed_dim=64,
        num_heads=4,
        num_egnn_layers=2,
        fusion_strategy=FusionStrategy.CROSS_ATTENTION,
        history_steps=HIST_STEPS,
        budgets=ModalityBudgetConfig(max_polylines=16, num_lidar_points=64),
    )
    tokenizer = SceneTokenizer(config, rngs=nnx.Rngs(0))
    tokenizer.eval()
    result = tokenizer.apply_deterministic(Element(data=jnp_dict)).data
    expected_tokens = (
        MAX_AGENTS
        + 1
        + config.budgets.max_polylines
        + config.budgets.num_lidar_points
        + NUM_CAMERAS
    )
    assert result["scene_embedding"].shape == (expected_tokens, config.embed_dim)
    print(f"Full scene_embedding: {result['scene_embedding'].shape}")

    for strategy in ("cross_attention", "early", "additive"):
        cfg = TokenizerConfig(
            embed_dim=64,
            num_heads=4,
            num_egnn_layers=2,
            fusion_strategy=FusionStrategy(strategy),
            history_steps=HIST_STEPS,
            budgets=ModalityBudgetConfig(max_polylines=16, num_lidar_points=64),
        )
        tok = SceneTokenizer(cfg, rngs=nnx.Rngs(0))
        tok.eval()
        emb = tok.apply_deterministic(Element(data=jnp_dict)).data["scene_embedding"]
        print(f"  {strategy:>16}: {emb.shape}, finite={bool(jnp.isfinite(emb).all())}")

    def loss_fn(model: SceneTokenizer) -> jax.Array:
        out = model.apply_deterministic(Element(data=jnp_dict)).data
        return jnp.sum(out["scene_embedding"])

    grads = nnx.grad(loss_fn)(tokenizer)
    grad_leaves = [g for g in jax.tree_util.tree_leaves(grads) if hasattr(g, "shape")]
    nonzero = sum(1 for g in grad_leaves if float(jnp.any(jnp.abs(g) > 0)))
    print(f"Parameter groups with nonzero gradients: {nonzero}/{len(grad_leaves)}")

    @nnx.jit
    def tokenize_jit(model: SceneTokenizer) -> jax.Array:
        return model.apply_deterministic(Element(data=jnp_dict)).data["scene_embedding"]

    emb1 = tokenize_jit(tokenizer)
    emb2 = tokenize_jit(tokenizer)
    print(f"JIT deterministic: {bool(jnp.allclose(emb1, emb2))}")
    return nonzero, len(grad_leaves)
```

## Results

### Token shapes, fusion strategies, and end-to-end differentiability

Running `main()` executes every preprocessing and encoding stage on a real WOD
scenario and confirms full gradient propagation and deterministic JIT outputs.


```python
def main() -> dict[str, int]:
    """Run the full scene tokenization tutorial and return gradient group counts."""
    jnp_dict, num_rg_points = load_sample_element()
    run_stage_by_stage(jnp_dict, num_rg_points)
    nonzero, total = run_full_tokenizer_checks(jnp_dict)
    return {"nonzero_grad_groups": nonzero, "total_grad_groups": total}


if __name__ == "__main__":
    main()
```

    SDC x before/after norm: 2720.50 m -> 0.000000 m


    <env>/lib/python3.12/site-packages/jax/_src/numpy/array_methods.py:125: UserWarning: Explicitly requested dtype int64 requested in astype is not available, and will be truncated to dtype int32. To enable more dtypes, set the jax_enable_x64 configuration option or the JAX_ENABLE_X64 shell environment variable. See https://github.com/jax-ml/jax#current-gotchas for more.
      return lax_numpy.astype(self, dtype, copy=copy, device=device)


    Valid roadgraph points before/after 150 m crop: 9505 -> 9272 / 30000
    stacked_history: (32, 22), future_x: (32, 80)
    agent_emb:  (32, 64)
    ego_emb:    (64,)
    map_emb:    (16, 64)
    lidar_emb:  (64, 64)
    camera_emb: (5, 64)
    Full scene_embedding: (118, 64)
       cross_attention: (118, 64), finite=True
                 early: (118, 64), finite=True
              additive: (118, 64), finite=True
    Parameter groups with nonzero gradients: 90/128
    JIT deterministic: True


## Next Steps

- [WOD Data Loading](wod_loading.md): raw WOD scenarios and provenance helpers
- [Trajectory Diffusion](../models/trajectory_diffusion.md): condition diffusion on scene tokens
- [Tokenization User Guide](../../user-guide/tokenization.md): modality negotiation reference

<!-- substrax-notebooks: {"page": {"body": "aa4f29be60e1c889989d25804f736b1a46849fd1ae32d82e6d36377e6c5200fd", "figures": {}, "record": "db83af43cae0e1dd57f395b5d993c1e689746f8a69b1657ed10946b756742b1a"}, "provenance": {"device": "1 cpu", "outputs": [[], [], [], [], ["text"]], "seconds": 24.7, "sha256": "8cf5445bd043dbfd32c273a1e3754941f0de498f556ea01bc176d3ffdc21d65b", "source": "examples/core/scene_tokenization.py", "versions": {"diffav": "0.1.2", "jax": "0.11.1", "python": "3.12.14", "substrax": "0.1.45"}}} -->
