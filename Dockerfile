# =============================================================================
# DiffAV — GPU-capable, CPU-fallback runtime image
# =============================================================================
# One image for training, evaluation, benchmarks, and tests. GPU support comes
# from JAX's pip-managed CUDA wheels (the [cuda12] extra), the only CUDA in the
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

FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

ENV XLA_PYTHON_CLIENT_PREALLOCATE=false
ENV XLA_CLIENT_MEM_FRACTION=0.75

RUN apt-get update && apt-get install -y --no-install-recommends \
  git \
  curl \
  ca-certificates \
  && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/0.13.1/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh

ENV UV_NO_CACHE=1

RUN useradd --create-home diffav && install -d -o diffav -g diffav /app
WORKDIR /app
USER diffav

COPY --chown=diffav:diffav pyproject.toml uv.lock .python-version README.md LICENSE ./
RUN uv sync --frozen --extra cuda12 --extra test --no-install-project

ENV VIRTUAL_ENV=/app/.venv
ENV PATH="/app/.venv/bin:$PATH"

COPY --chown=diffav:diffav src ./src
COPY --chown=diffav:diffav tests ./tests
COPY --chown=diffav:diffav scripts ./scripts
COPY --chown=diffav:diffav benchmarks ./benchmarks
COPY --chown=diffav:diffav examples ./examples

RUN uv sync --frozen --extra cuda12 --extra test

RUN JAX_PLATFORMS=cpu python -c "import diffav, jax; print(f'JAX {jax.__version__} OK')"

CMD ["python", "-m", "pytest", "tests/", "-x", "-q", "-m", "not slow"]
