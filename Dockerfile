# =============================================================================
# DiffAV — GPU-capable, CPU-fallback runtime image
# =============================================================================
# One image for training, evaluation, benchmarks, and tests. GPU support comes
# from JAX's pip-managed CUDA wheels (the [gpu] extra), the only CUDA in the
# image; the host provides the NVIDIA driver through the NVIDIA Container
# Toolkit. On hosts without a GPU the same image runs on CPU (set
# JAX_PLATFORMS=cpu to force it).
#
# Build:  docker build -t diffav:latest .
# Run:    docker run --rm --gpus all diffav:latest \
#           python -c "import diffav, jax; print(jax.devices())"
# Test:   docker run --rm -e JAX_PLATFORMS=cpu diffav:latest \
#           python -m pytest tests/ -x -q -m "not slow"
# =============================================================================

# A plain OS base: a CUDA base image would add a second CUDA and cuDNN, of
# other versions than the wheels', that JAX does not use.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Tell the NVIDIA Container Toolkit to expose every GPU and the driver's compute
# libraries to launchers that do not pass `--gpus` (`--runtime=nvidia`,
# Kubernetes' device plugin), as a CUDA base image would.
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

# JAX runtime defaults — prevent full GPU memory preallocation
ENV XLA_PYTHON_CLIENT_PREALLOCATE=false
ENV XLA_PYTHON_CLIENT_MEM_FRACTION=0.75

# curl fetches uv; git stays available for git-sourced dependencies.
RUN apt-get update && apt-get install -y --no-install-recommends \
  git \
  curl \
  ca-certificates \
  && rm -rf /var/lib/apt/lists/*

# Install uv — pinned for reproducible builds. Update intentionally.
RUN curl -LsSf https://astral.sh/uv/0.12.21/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh

# The uv cache dies with each RUN layer anyway; disabling it halves the
# peak disk usage of the dependency layer (the CUDA wheels are large).
ENV UV_NO_CACHE=1

# Non-root runtime user, owning /app before anything is written there: every
# later layer is created with the right owner, so no `chown -R` layer copies
# the multi-gigabyte virtual environment a second time.
RUN useradd --create-home diffav && install -d -o diffav -g diffav /app
WORKDIR /app
USER diffav

# --- Layer 1: dependencies (cached unless pyproject.toml / uv.lock change) ---
# The interpreter is the project's own: pyproject.toml sets uv's
# python-preference to only-managed and .python-version pins the version, so
# uv installs that Python under the runtime user's home. A system interpreter
# would fail that preference, and the second `uv sync` below would replace the
# whole environment, leaving the image with two copies of it.
COPY --chown=diffav:diffav pyproject.toml uv.lock .python-version README.md LICENSE ./
RUN uv sync --frozen --extra gpu --no-install-project

ENV VIRTUAL_ENV=/app/.venv
ENV PATH="/app/.venv/bin:$PATH"

# --- Layer 2: source (changes frequently, invalidates only these layers) ---
COPY --chown=diffav:diffav src ./src
COPY --chown=diffav:diffav tests ./tests
COPY --chown=diffav:diffav scripts ./scripts
COPY --chown=diffav:diffav benchmarks ./benchmarks
COPY --chown=diffav:diffav examples ./examples

# Install the project itself now that the source is present
RUN uv sync --frozen --extra gpu

# Verify the package imports (CPU works on GPU-less build hosts)
RUN JAX_PLATFORMS=cpu python -c "import diffav, jax; print(f'JAX {jax.__version__} OK')"

# Default command — overridable at runtime
CMD ["python", "-m", "pytest", "tests/", "-x", "-q", "-m", "not slow"]
