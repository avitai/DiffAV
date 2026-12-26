# Installation

## Prerequisites

- Python 3.12 or 3.13
- [uv](https://docs.astral.sh/uv/) (recommended package manager)
- Git

## Standard Installation

The setup script auto-detects the host (NVIDIA GPU, Apple Silicon, or CPU),
creates the uv-managed environment, and writes the generated backend file
`.diffav.env` consumed by `source ./activate.sh`:

=== "Linux (CUDA)"

    ```bash
    # Clone the repository
    git clone https://github.com/avitai/DiffAV.git
    cd DiffAV

    # Auto-detects the NVIDIA GPU and installs the CUDA 12 backend
    ./setup.sh
    ```

=== "Linux (CPU only)"

    ```bash
    git clone https://github.com/avitai/DiffAV.git
    cd DiffAV

    ./setup.sh --backend cpu
    ```

=== "macOS (Metal)"

    ```bash
    git clone https://github.com/avitai/DiffAV.git
    cd DiffAV

    ./setup.sh --backend metal
    ```

## Manual Installation with uv

`uv sync` installs the core runtime dependencies from `pyproject.toml`.
Development, test, documentation, and hardware-backend tooling are provided as
optional extras:

```bash
# CPU development and test environment
uv sync --extra dev --extra test

# Linux with NVIDIA GPU — JAX's pip-managed CUDA 12 runtime
uv sync --extra dev --extra test --extra cuda12

# macOS with Metal
uv sync --extra dev --extra test --extra metal

# Optional TensorFlow tf.data converter for Waymo Open Dataset shards
uv sync --extra wod
```

## GPU Setup

Core `diffav` and `WODSource` run purely on JAX, `datarax`'s native CRC32C
TFRecord reader (`datarax.sources.iter_tfrecord_records`), and NumPy with zero
runtime TensorFlow dependency.

### Verify JAX GPU Access

```python
import jax
print(jax.devices())
# [CudaDevice(id=0)]
```

### Optional `diffav[wod]` TensorFlow Converter

When `diffav[wod]` is installed for `diffav.adapters.wod.tf_converter`,
`load_wod_tfrecords_with_tf` hides GPUs from TensorFlow automatically:

```python
import tensorflow as tf
tf.config.set_visible_devices([], "GPU")
print(tf.config.get_visible_devices("GPU"))
# []
```

## Troubleshooting

### CUDA Version Mismatch

If JAX fails to detect your GPU, ensure your CUDA version matches the installed
`jaxlib`. Check with:

```bash
nvidia-smi          # Shows driver CUDA version
python -c "import jax; print(jax.devices())"
```

### Environment Configuration

DiffAV uses a `.env` file for dataset paths. Copy the template and edit:

```bash
cp .env.example .env
```

Set `WOD_MOTION_TFRECORD_PATH` to your local Waymo Open Dataset TFRecord directory:

```bash
# .env
WOD_MOTION_TFRECORD_PATH=/path/to/waymo/motion_v1.2.1/tf_example
```

The directory should contain `training/`, `validation/`, and/or `testing/` subdirectories
with `.tfrecord` files. See the [Quick Start](quickstart.md) for download instructions.

### Sister Repo Installation

DiffAV depends on five companion libraries published on PyPI (`substrax`,
`calibrax`, `datarax`, `avitai-artifex`, and `opifex`; the `avitai-artifex`
distribution imports as `artifex`):

```bash
# Installed automatically by `uv sync` from pyproject.toml.
uv sync --extra dev --extra test
```
