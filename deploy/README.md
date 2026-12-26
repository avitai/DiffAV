# Running DiffAV on Modal

Launch GPU training and steering benchmarks on a Modal-managed A100/H100 when a
local GPU does not have enough memory. The container runs the repository's existing
entrypoints unchanged; only the data path and checkpoint directory move to
persistent Modal Volumes.

## Why Modal

Python-native launch (no custom Dockerfile or SSH), per-second billing with
scale-to-zero, and persistent network Volumes. An A100 80 GB or H100 handles
larger batch sizes and full-scene ablations; the same container setup also ports
to RunPod (network volumes) or vast.ai (interruptible instances, since training
runs are checkpoint-safe).

## One-time setup

```bash
uv pip install modal        # host-side launcher only; not a training dependency
modal setup                 # browser auth
```

## Stage the data and checkpoint (once)

A run-time function mount creates its Volume lazily, but the `modal volume put`
CLI needs the Volume to exist first — so create the two Volumes explicitly, then
upload the Waymo tfrecords and the reference checkpoint into them:

`deploy/modal_app.py` mounts the two Volume names shown below; update those
names in `deploy/modal_app.py` if you prefer different Volume identifiers.

```bash
modal volume create simulacrax-wod-data
modal volume create simulacrax-checkpoints

# WOD tfrecords — the DPO ablation reads ONLY the validation split (~8 GB, 16
# files). Upload just that; the container reads $DATA_MOUNT/tf_example/validation.
modal volume put simulacrax-wod-data \
  "$WOD_MOTION_TFRECORD_PATH/validation" tf_example/validation

# Reference v4 checkpoint (optional; needed only for eval/steering without training on Modal).
modal volume put simulacrax-checkpoints \
  ./checkpoints/wod-physics-v4 wod-physics-v4
```

The volume persists across runs, so staging is a one-time cost.

**Only for fresh training** (`--task train`, not the benchmarks) do you also need
the `training/` split. `train_wod.py` streams the shards in name order and stops
at `--max-scenarios`, so a run needs only the leading shards that hold that many
records: an 8,000-scenario run (`--max-scenarios 8000`) reads
shards `00000` to `00016` (8,126 records, about 14.5 GB), not the full ~104 GB
split. Upload them one at a time — and if a large-shard upload stalls, just re-run
the `put` (`--force` replaces a partial file):

```bash
for i in $(seq -f "%05g" 0 16); do
  f="training_tfexample.tfrecord-${i}-of-01000"
  modal volume put simulacrax-wod-data \
    "$WOD_MOTION_TFRECORD_PATH/training/$f" "tf_example/training/$f"
done
```

## Launch

```bash
# Train a FactorizedSceneBackbone v4 model into a new root on the Volume.
modal run deploy/modal_app.py --task train --checkpoint wod-physics-v4 \
  --extra "--steps 20000 --batch-size 8 --val-sampling-steps 50"

# Budget-conscious GPU overrides (L4 / A10G 24 GB, A100-40GB default, A100-80GB, H100):
modal run deploy/modal_app.py --task train --gpu L4 --checkpoint wod-physics-v4-l4 \
  --extra "--steps 20000 --batch-size 4 --val-sampling-steps 50"

# Held-out baseline evaluation (minADE_6, best-of-64, map-zeroed ablation, WOSAC realism):
modal run deploy/modal_app.py --task eval --checkpoint wod-physics-v4 \
  --extra "--num-scenes 32 --sampling-steps 50"

# Frozen-vs-learnable DPO ablation against the v4 checkpoint:
modal run deploy/modal_app.py --task ablation --checkpoint wod-physics-v4 \
  --extra "--num-scenes 12 --num-dpo-steps 20 --sampling-steps 50"

# Test-time guidance sweep against the v4 checkpoint:
modal run deploy/modal_app.py --task guidance --checkpoint wod-physics-v4 \
  --extra "--num-scenes 6 --num-rollouts 6 --guidance-scales 2 5 --sampling-steps 50"

# Run examples on the GPU (every example when --paths is empty) and fetch their
# logs and figures into temp/modal_examples/<run>/.
modal run deploy/modal_app.py --task examples --gpu L4 \
  --paths "examples/models/physics_informed_training.py"

# Download an examples run whose client detached or lost its connection.
modal run deploy/modal_app.py --task fetch --run <run name>
```

The examples default to an L4 (24 GB), the smallest card the WOD-scale ones are sized
for; the DPO tutorial, the largest, trains one pair per step. They read WOD from the data Volume, run with deterministic GPU kernels so a
quoted number reproduces, and write each script's log plus everything under
`AVITAI_OUTPUT_DIR` to the `diffav-example-outputs` volume, committed after every script.
The image excludes `checkpoints/`, so an example that restores `checkpoints/wod-mini`
runs its untrained fallback there.

`--checkpoint` names the checkpoint root on the Volume and defaults to
`wod-physics-v4`. The benchmarks read it; a training run writes it and needs an
unused root, since `train_wod.py` refuses a root that already holds checkpoints
rather than fail at its first save. Earlier `architecture_version: 3` checkpoints
(such as `wod-physics-tier0`) are rejected by the backbone architecture guard.

`--extra` forwards its contents verbatim to the entrypoint's argparse, so every
flag `scripts/train_wod.py`, `benchmarks/eval_wod_baseline.py`,
`benchmarks/steer_wod_dpo_ablation.py`, and `benchmarks/steer_wod_guidance.py`
accept is available (steps, batch size, `--sampling-steps`, beta, learning rate,
scene counts, guidance scales, …).

## Retrieve results

```bash
# A trained checkpoint root and the baseline/steering CSVs.
modal volume get simulacrax-checkpoints wod-physics-v4 ./checkpoints/
modal volume get simulacrax-checkpoints baseline ./temp/baseline/
modal volume get simulacrax-checkpoints ablation ./temp/steering/
modal volume get simulacrax-checkpoints guidance ./temp/steering/
```

## Notes

- **Data path**: the container sets `WOD_MOTION_TFRECORD_PATH=/data/tf_example`.
  The build deliberately excludes every local `.env*` file, because
  `train_wod.py` calls `load_dotenv(".env.data")` and a local file would
  otherwise point the container back at a host-local path instead of the mounted Volume.
- **CUDA**: JAX's `[cuda12]` wheels bundle their own CUDA/cuDNN, so the plain
  `debian_slim` image plus Modal's driver is enough — no CUDA base image needed.
  `XLA_CLIENT_MEM_FRACTION=0.9` caps XLA preallocation on the remote GPU.
- **Iterating on the image**: edit `deploy/modal_app.py`; Modal rebuilds only the
  changed layers. The `uv sync --extra cuda12 --frozen --no-dev` step re-runs
  when `pyproject.toml` or `uv.lock` change.
- **Cost control**: per-second billing means killing a run (`Ctrl-C`, or the
  Modal dashboard) stops the meter immediately. Prefer a short `--steps` smoke
  run before a long one.
