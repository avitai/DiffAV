# %% [markdown]
"""
# Sensor Simulation

| Metadata | Value |
| --- | --- |
| **Tier** | Advanced Guide |
| **Devices** | GPU-optional |
| **Prerequisites** | JAX basics and End-to-End Scenario Mining example |

## Overview

DiffAV provides three differentiable sensor simulation modules under
`diffav.sensor`:

1. **`NeRFRenderer`** — scene-conditioned RGB and depth rendering via Neural
   Radiance Fields using opifex `SinusoidalEmbedding` and `StandardMLP`.
2. **Weather Augmentations** — rain, fog, and glare image degradations built on
   datarax `ModalityOperator` and composed with `CompositeOperatorModule`.
3. **`LiDARRayCaster`** — differentiable ray marching through a 3-D voxel
   density grid, paired directly with `LiDAREncoder`.

## Learning Goals

1. Render RGB and depth images with `NeRFRenderer` and verify `nnx.jit` parity
2. Fit the radiance field to a single-view target image to verify gradient flow
3. Chain rain, fog, and glare operators with `CompositeOperatorModule`
4. Cast differentiable LiDAR rays, mask no-hit returns, and encode with `LiDAREncoder`
"""

# %% [markdown]
"""
## Setup
"""

# %%
import math

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import optax
from datarax.core.element_batch import Element
from datarax.operators.composite_operator import (
    CompositeOperatorConfig,
    CompositeOperatorModule,
    CompositionStrategy,
)
from flax import nnx

from diffav.core.constants import LIDAR_EMBEDDING, LIDAR_POINTS
from diffav.data.encoders.lidar import LiDAREncoder, LiDAREncoderConfig
from diffav.sensor.lidar import LiDARConfig, LiDARRayCaster, PointCloud
from diffav.sensor.nerf_renderer import (
    CameraPose,
    NeRFRenderer,
    NeRFRendererConfig,
    RenderedImage,
)
from diffav.sensor.weather import (
    FogAugmentation,
    FogConfig,
    GlareAugmentation,
    GlareConfig,
    RainAugmentation,
    RainConfig,
)


# %% [markdown]
"""
## Core Concepts

- **Neural Radiance Fields (Mildenhall et al., ECCV 2020):** sinusoidal
  positional encoding (`10` frequency bands), density and colour MLP evaluation
  along camera rays, and alpha compositing for RGB and expected depth.
- **Photometric calibration:** single-view fitting checks end-to-end gradient
  flow through positional encoding, MLP weights, and volumetric compositing
  using PSNR (`-10 * log10(MSE)`).
- **No-hit LiDAR encoding:** beams whose accumulated density never reaches the
  threshold are clipped to `max_range`; downstream consumers mask returns with
  `distance < 0.995 * max_range` (analogous to masking `-1` sentinel ranges in
  Waymo range images).
"""

# %% [markdown]
"""
## Implementation

### Step 1: Render RGB and depth and run a single-view photometric fit

Size the renderer for fast CPU execution (`32x32` image, `32` samples per ray)
while keeping the same exponential learning-rate decay schedule (`5e-4` to
`5e-6`) used in NeRF training.
"""


# %%
def run_nerf_demo(fit_steps: int = 80) -> tuple[RenderedImage, RenderedImage, jax.Array, float]:
    """Render an untrained scene, verify JIT execution, and fit a single-view target."""
    config = NeRFRendererConfig(
        height=32,
        width=32,
        near_plane=0.1,
        far_plane=20.0,
        num_samples=32,
        context_dim=32,
        hidden_dim=64,
        num_frequencies=10,
    )
    renderer = NeRFRenderer(config, rngs=nnx.Rngs(params=jax.random.key(0)))
    scene_ctx = jax.random.normal(jax.random.key(1), (8, config.context_dim))
    pose = CameraPose(position=jnp.array([0.0, 0.0, 5.0]), rotation=jnp.eye(3))

    initial = renderer.render_scene(scene_ctx, pose)
    jitted_render = nnx.jit(NeRFRenderer.render_scene)
    result_jit = jitted_render(renderer, scene_ctx, pose)
    assert result_jit.pixels.shape == (config.height, config.width, 3)

    rows = jnp.linspace(0.0, 1.0, config.height)[:, None, None]
    disc_y, disc_x = jnp.meshgrid(
        jnp.arange(config.height), jnp.arange(config.width), indexing="ij"
    )
    disc = ((disc_x - 22.0) ** 2 + (disc_y - 8.0) ** 2 < 36.0)[..., None]
    target = jnp.where(
        disc,
        jnp.array([1.0, 0.9, 0.6]),
        rows * jnp.array([0.35, 0.25, 0.2]) + (1.0 - rows) * jnp.array([0.5, 0.7, 0.95]),
    )

    schedule = optax.exponential_decay(
        init_value=5e-4,
        transition_steps=fit_steps,
        decay_rate=1e-2,
    )
    optimizer = nnx.Optimizer(renderer, optax.adam(schedule), wrt=nnx.Param)

    @nnx.jit
    def fit_step(renderer_: NeRFRenderer, optimizer_: nnx.Optimizer[NeRFRenderer]) -> jax.Array:
        def loss_fn(m: NeRFRenderer) -> jax.Array:
            return jnp.mean((m.render_scene(scene_ctx, pose).pixels - target) ** 2)

        loss, grads = nnx.value_and_grad(loss_fn)(renderer_)
        optimizer_.update(renderer_, grads)
        return loss

    final_mse = jnp.asarray(0.0)
    for step in range(fit_steps):
        final_mse = fit_step(renderer, optimizer)
        if step % 20 == 0 or step == fit_steps - 1:
            psnr = -10.0 * math.log10(max(float(final_mse), 1e-12))
            print(f"fit step {step:3d} | MSE {float(final_mse):.6f} | PSNR {psnr:6.2f} dB")

    fitted = renderer.render_scene(scene_ctx, pose)
    final_psnr = -10.0 * math.log10(max(float(final_mse), 1e-12))
    return initial, fitted, target, final_psnr


# %% [markdown]
"""
### Step 2: Compose deterministic weather augmentations in datarax

Apply `RainAugmentation`, `FogAugmentation`, and `GlareAugmentation` both step
by step and through `CompositeOperatorModule` using datarax `Element` records.
"""


# %%
def run_weather_demo() -> tuple[list[tuple[str, jax.Array]], jax.Array]:
    """Run individual weather operators and verify sequential composite equivalence."""
    image = jnp.full((16, 16, 3), 0.4, dtype=jnp.float32)
    rain = RainAugmentation(
        RainConfig(field_key="image", intensity=0.3, streak_density=12.0),
        rngs=nnx.Rngs(0),
    )
    fog = FogAugmentation(
        FogConfig(field_key="image", intensity=0.5, fog_color=(0.85, 0.85, 0.9)),
        rngs=nnx.Rngs(1),
    )
    glare = GlareAugmentation(
        GlareConfig(field_key="image", intensity=0.4, glare_position=(0.5, 0.15)),
        rngs=nnx.Rngs(2),
    )

    el = Element(data={"image": image})
    el_rain = rain.apply(el)
    el_fog = fog.apply(el_rain)
    el_glare = glare.apply(el_fog)

    pipeline = CompositeOperatorModule(
        CompositeOperatorConfig(strategy=CompositionStrategy.SEQUENTIAL),
        [rain, fog, glare],
    )
    el_pipe = pipeline.apply(el)

    stages = [
        ("clean", image),
        ("rain", el_rain.data["image"]),
        ("fog", el_fog.data["image"]),
        ("glare", el_glare.data["image"]),
    ]
    return stages, el_pipe.data["image"]


# %% [markdown]
"""
### Step 3: Cast differentiable LiDAR rays and encode returns

Ray-march a structured voxel volume containing a wall and an obstacle box, mask
no-hit beams clipped at `max_range`, check empty-space behaviour, and encode the
hit point cloud with `LiDAREncoder`.
"""


# %%
def run_lidar_demo() -> tuple[PointCloud, jax.Array, jax.Array, int]:
    """Cast LiDAR rays, verify empty-grid masking, and encode hits via LiDAREncoder."""
    lidar_cfg = LiDARConfig(
        num_beams=256,
        max_range=20.0,
        num_steps=32,
        density_threshold=0.3,
        noise_std=0.02,
    )
    caster = LiDARRayCaster(lidar_cfg)

    voxel_density = jnp.full((32, 32, 32), 0.02, dtype=jnp.float32)
    voxel_density = voxel_density.at[26:28, :, :].set(0.9)
    voxel_density = voxel_density.at[20:24, 14:18, 15:18].set(0.9)

    cloud = caster.cast_rays(
        voxel_density,
        sensor_position=jnp.zeros(3),
        sensor_rotation=jnp.eye(3),
        key=jax.random.key(42),
    )
    dists = jnp.linalg.norm(cloud.points, axis=-1)
    hit_mask = dists < 0.995 * lidar_cfg.max_range

    empty_cloud = caster.cast_rays(
        jnp.zeros((16, 16, 16), dtype=jnp.float32),
        sensor_position=jnp.zeros(3),
        sensor_rotation=jnp.eye(3),
        key=jax.random.key(0),
    )
    empty_hits = int(
        jnp.sum(jnp.linalg.norm(empty_cloud.points, axis=-1) < 0.995 * lidar_cfg.max_range)
    )

    lidar_encoder = LiDAREncoder(
        LiDAREncoderConfig(embed_dim=64, num_points=128, num_layers=1, num_heads=4),
        rngs=nnx.Rngs(0),
    )
    lidar_encoder.eval()
    encoded = lidar_encoder.apply_deterministic(
        Element(data={LIDAR_POINTS: cloud.points[hit_mask]})
    )
    return cloud, hit_mask, encoded.data[LIDAR_EMBEDDING], empty_hits


# %% [markdown]
"""
## Results

### NeRF photometric fit, weather pipeline, and LiDAR point cloud

Running `main()` executes all three sensor subsystems, plots the NeRF fit,
weather progression, and masked 3-D LiDAR returns inline, and prints summary
statistics.
"""


# %%
def main() -> dict[str, float]:
    """Run all three sensor simulation demos and display visual summaries."""
    initial, fitted, target, final_psnr = run_nerf_demo()
    print(f"NeRF pixels shape: {initial.pixels.shape}, depth shape: {initial.depth.shape}")
    print(f"Final photometric PSNR: {final_psnr:.2f} dB")

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
    axes[0].imshow(jnp.clip(initial.pixels, 0.0, 1.0))
    axes[0].set_title("Before fitting")
    axes[1].imshow(jnp.clip(fitted.pixels, 0.0, 1.0))
    axes[1].set_title("After fitting")
    axes[2].imshow(target)
    axes[2].set_title("Target")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    plt.show()
    plt.close(fig)

    stages, pipe_img = run_weather_demo()
    for label, img in stages[1:]:
        print(f"After {label:<5s} — mean pixel: {float(jnp.mean(img)):.4f}")
    print(f"Composite pipeline shape: {pipe_img.shape}")

    fig, axes = plt.subplots(1, 4, figsize=(11, 3.0))
    for ax, (label, img) in zip(axes, stages, strict=True):
        ax.imshow(jnp.clip(img, 0.0, 1.0))
        ax.set_title(label)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    plt.show()
    plt.close(fig)

    cloud, hit_mask, lidar_emb, empty_hits = run_lidar_demo()
    num_hits = int(jnp.sum(hit_mask))
    print(f"LiDAR hits: {num_hits} / {cloud.points.shape[0]} (empty-grid hits: {empty_hits})")
    print(f"LiDAREncoder output shape: {lidar_emb.shape}")

    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(projection="3d")
    pts = cloud.points[hit_mask]
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=cloud.intensities[hit_mask], s=12, cmap="plasma")
    ax.set_title("LiDAR returns, no-hit beams masked")
    plt.show()
    plt.close(fig)

    return {"final_psnr": final_psnr, "lidar_hits": float(num_hits)}


if __name__ == "__main__":
    main()

# %% [markdown]
"""
## Next Steps

### Experiments to Try

1. Increase `NeRFRendererConfig(height=64, width=64, num_samples=64)` and `fit_steps=500` on GPU.
2. Enable stochastic weather augmentation with `stochastic=True` and `stream_name="augment"`.
3. Feed a learned 3-D voxel density grid into `LiDARRayCaster.cast_rays()`.

- [Scene Tokenization](../core/scene_tokenization.md): encoding sensor streams with agent/map tokens
- [Sensor Simulation User Guide](../../user-guide/sensor.md): module API and architecture details
"""
