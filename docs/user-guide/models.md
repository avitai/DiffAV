# Trajectory Generation Models

DiffAV generates multi-agent future trajectories using denoising diffusion
probabilistic models (DDPM/DDIM via `TrajectoryDiffusionModel`) and
continuous-time flow matching (`TrajectoryFlowModel`). This guide explains the
architecture, how it connects to the rest of the pipeline, and how to configure
it for different use cases.

## Architecture Overview

The trajectory generation pipeline has two stages:

1. **Scene tokenization** — `SceneTokenizer` encodes agents, map,
   and sensor data into a fused scene context embedding
2. **Trajectory diffusion** — `TrajectoryDiffusionModel` generates
   future trajectories conditioned on the scene context

```mermaid
graph LR
    subgraph "Scene Tokenization"
        A[AgentEncoder] --> F[SceneFusionOperator]
        E[EgoEncoder] --> F
        M[MapEncoder] --> F
        L[LiDAREncoder] --> F
        C[CameraEncoder] --> F
        F --> SC["scene_context<br/>(N, 64)"]
    end

    subgraph "Trajectory Diffusion"
        SC --> ST[FactorizedSceneBackbone]
        N["x_T ~ N(0, I)"] --> ST
        T["timestep t"] --> ST
        ST --> DN["Denoise Loop<br/>t = T-1 ... 0"]
        DN --> TP["TrajectoryPrediction<br/>(agents, 80, 4)"]
    end
```

## Diffusion Models for Trajectory Prediction

Diffusion models learn to generate data by reversing a gradual noising process.
Applied to trajectory prediction, this means:

**Forward process (training):** Ground-truth future trajectories are progressively
corrupted with Gaussian noise over $T$ timesteps. At each step, a small amount
of noise is added according to a variance schedule $\beta_t$.

**Reverse process (inference):** Starting from pure noise $x_T \sim \mathcal{N}(0, I)$,
the model iteratively predicts and removes noise to recover clean trajectories.
The FactorizedSceneBackbone conditions this denoising on scene context, so the
generated trajectories reflect the road geometry, surrounding agents, and traffic
state.

**Why diffusion?** Unlike deterministic regressors that output a single "best"
trajectory, diffusion models are generative — they can produce diverse, multimodal
predictions capturing the inherent uncertainty of driving (e.g., turn left vs.
go straight vs. turn right). This is critical for realistic simulation.

## FactorizedSceneBackbone

The score network that predicts noise at each diffusion step is a factorized
temporal + social backbone with the following structure:

| Layer | Description |
|-------|-------------|
| Input projection | `state_dim` (4) to `hidden_dim` |
| Positional encoding | Learnable, up to `num_agents_max * future_steps` tokens |
| Conditioning | Per-agent scene context + timestep drive adaptive layer norm (adaLN) modulation |
| Factorized blocks | Temporal attention (per agent over time), then social attention (per timestep across agents), then feed-forward — all adaLN-gated |
| Output head | adaLN-modulated LayerNorm + linear projection back to `state_dim` |

The backbone processes each agent's future as a temporal sequence and, at every
timestep, lets agents attend across one another. For 32 agents with 80 future
steps, each temporal pass attends over 80 tokens per agent and each social pass
attends over 32 tokens per timestep.

Adaptive layer norm (adaLN) is the key conditioning mechanism: the per-agent
scene context and the diffusion timestep produce the shift, scale, and residual
gate applied inside every attention and feed-forward sublayer, so trajectory
generation reflects the full scene context (road layout, traffic signals, other
agents) without concatenating these heterogeneous inputs.

The factorized blocks optionally add a third axis — map cross-attention,
gated by `use_map_cross_attention` (default `False` in the base config) — so
each token can attend to map tokens directly; the map-conditioned entrypoint is
`MapConditionedTrajectoryModel`.

## Configuration

`TrajectoryDiffusionConfig` controls all model parameters:

```python
from diffav.core.types import LossType, NoiseScheduleType
from diffav.models.trajectory_diffusion import (
    DiffusionScheduleConfig,
    TrajectoryDiffusionConfig,
)

config = TrajectoryDiffusionConfig(
    # Backbone architecture
    hidden_dim=128,               # Hidden dimension
    num_blocks=2,                 # Factorized blocks
    num_temporal_layers=2,        # Temporal attention sublayers per block
    num_social_layers=1,          # Social attention sublayers per block
    use_social_interaction=True,  # Agents attend across one another
    num_heads=4,                  # Attention heads
    mlp_ratio=4.0,                # FFN expansion ratio

    # Trajectory dimensions
    future_steps=80,      # 8 seconds at 10 Hz
    num_agents_max=32,    # Maximum agents per scene
    state_dim=4,          # [x, y, heading, velocity]
    context_dim=64,       # Scene embedding dimension

    # Diffusion schedule and loss
    schedule=DiffusionScheduleConfig(
        noise_schedule_type=NoiseScheduleType.COSINE,
        num_timesteps=1000,
        beta_start=1e-4,
        beta_end=2e-2,
        loss_type=LossType.MSE,
    ),
    dropout_rate=0.0,
)
```

### Model Variants

| Variant | hidden_dim | num_blocks | num_heads | Parameters | Use Case |
|---------|-----------|------------|-----------|------------|----------|
| Small | 64 | 1 | 2 | ~167K | Unit tests, prototyping |
| Base | 128 | 2 | 4 | ~1.15M | Development, ablations |
| Large | 256 | 4 | 8 | ~8.7M | Full-scale training |

### Noise Schedules

The noise schedule controls how quickly signal is destroyed during forward
diffusion. Available options:

- **`cosine`** (recommended) — smooth degradation, better for shorter sequences
- **`linear`** — standard DDPM schedule
- **`quadratic`** — faster noise increase
- **`sqrt`** — slower initial noise increase

## Training

Training minimizes the epsilon-matching objective: predict the noise added to
a trajectory at a random timestep.

```python
import jax
from flax import nnx

from diffav.models.trajectory_diffusion import (
    TrajectoryDiffusionModel,
    TrajectoryDiffusionConfig,
)

config = TrajectoryDiffusionConfig(hidden_dim=128, num_blocks=2, num_heads=4)
model = TrajectoryDiffusionModel(config, rngs=nnx.Rngs(params=jax.random.key(0)))

# Single training step
def loss_fn(m):
    return m.compute_loss(trajectories, scene_context, key=jax.random.key(1))

loss, grads = nnx.value_and_grad(loss_fn)(model)
```

The loss is fully differentiable through the FactorizedSceneBackbone, enabling
standard gradient-based optimization with `optax`.

## Inference

Generate trajectories by running the full reverse diffusion process:

```python
prediction = model.sample(
    scene_context,
    key=jax.random.key(42),
)

# prediction.trajectories: (32, 80, 4) — [x, y, heading, velocity]
# prediction.agent_ids: ("agent_0", "agent_1", ..., "agent_31")
```

With 1000 diffusion steps, full DDPM inference requires 1000 sequential forward
passes through the backbone. The loop runs under `substrax.control_flow.scan`,
so JIT compile time stays constant in `num_timesteps`. For faster sampling, pass
`num_sampling_steps` to `sample()` for strided DDIM sampling (with configurable
`ddim_eta` — including a single-rounding `ddim_eta=0.0` ODE fast path — and
`ddim_skip_type="uniform"` or `"quadratic"`), or reduce `num_timesteps` in the
config (e.g., 50 steps for development).

The model consumes trajectories at whatever scale the data pipeline emits —
WOD scenarios are ego-centred metres, so the reverse process applies no
clamp to its clean-trajectory estimate by default. For data normalised to a
known range, set `x0_clip_bound` (e.g. `1.0` for unit-scale inputs) to gain
the standard DDPM stabilisation clamp.

`sample()` also accepts an optional test-time guidance seam: pass a
single `guidance=GuidanceSpec(reward_fn=R, scale=η)` argument (a
differentiable scalar reward `reward_fn` and non-zero `scale` η), and
each reverse step ascends the reward in x̂₀-space
(`x̂₀ + η·ᾱ_t·∇R(x̂₀)`, non-finite gradients skipped). The alignment
package builds steering rewards for this seam via
`make_steering_guidance`.

## Flow Matching (`TrajectoryFlowModel`)

For faster ODE sampling and online Flow-GRPO alignment, `TrajectoryFlowModel`
pairs the same `FactorizedSceneBackbone` with `artifex`'s `FlowMatchingModel`
and `FlowTrainer`:

```python
import jax
from flax import nnx

from diffav.models import (
    FlowScheduleConfig,
    TrajectoryFlowConfig,
    TrajectoryFlowModel,
)

flow_cfg = TrajectoryFlowConfig(
    hidden_dim=128,
    num_blocks=2,
    num_heads=4,
    schedule=FlowScheduleConfig(
        solver="midpoint",           # "euler" | "midpoint" | "rk4"
        num_steps=16,
        prediction_type="velocity",  # "velocity" | "x_start" | "noise"
        time_sampling="logit_normal",
        coupling="independent",      # or "sinkhorn" minibatch coupling
    ),
)
flow_model = TrajectoryFlowModel(flow_cfg, rngs=nnx.Rngs(params=jax.random.key(0)))

loss, aux = flow_model.compute_loss(trajectories, scene_context, key=jax.random.key(1))
prediction = flow_model.sample(scene_context, key=jax.random.key(2))
```

`TrajectoryFlowModel.sample()` accepts optional `x0_projection`
(`CleanEstimateProjection` / `CleanEstimateProjector`) for test-time clean-endpoint
projection and exposes analytical ODE-to-SDE rollout windows consumed by
`FlowGRPOSteeringTrainer`.

## Connection to Artifex

Both trajectory families compose `artifex` primitives directly:

- **`NoiseSchedule`** (`artifex.generative_models.core.noise_schedule`) —
  forward diffusion, posterior computation, and prediction conversion.
- **`FlowMatchingModel` & `FlowTrainer`** (`artifex.generative_models.models.flow`,
  `artifex.generative_models.training.trainers.flow_trainer`) — conditional flow
  matching losses, ODE solvers, and clean-estimate projection.
- **Backbone primitives** — `AdaptiveLayerNormModulation` (`SiLU -> Linear`,
  zero-initialized), `flash_dot_product_attention` inside `flax.nnx.MultiHeadAttention`,
  `FeedForwardNetwork`, DiT `TimestepEmbedder` / `modulate` / `get_1d_sincos_pos_embed`,
  and `nnx.LayerNorm(..., use_fast_variance=False)` for numerical accuracy under
  shifted coordinates and strict `float32` promotion.

`TrajectoryDiffusionModel` composes `artifex`'s `NoiseSchedule`, DiT layers, and
`PotentialGuidanceExtension` directly rather than inheriting from `DDPMModel`
because trajectory generation requires sampling `temperature` scaling,
`substrax.control_flow.scan`-rematerialized reverse scans for end-to-end
adversarial backpropagation, stateless `fold_in(key, t)` sampling across dynamic
unbatched `num_agents`, and structured `DiffusionLossOutputs` (`x_0_pred`,
`alpha_bar_t`) with stratified timestep sampling and masked-slot zeroing.

## Related

- [Trajectory Diffusion](../examples/models/trajectory_diffusion.md) — runnable example
- [TrajectoryDiffusionModel API](../api/models/trajectory_diffusion.md)
- [TrajectoryFlowModel API](../api/models/trajectory_flow.md)
- [FactorizedSceneBackbone API](../api/models/factorized_backbone.md)
- [TrajectoryPrediction](../api/core/types.md)
