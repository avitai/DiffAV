"""Root conftest: substrax test plugin and shared JAX fixtures.

JAX selects the best available backend automatically: GPU when the ``cuda12``
extra is installed (``./setup.sh`` handles this on CUDA hosts) and CPU
otherwise. ``[tool.pytest_env]`` in pyproject.toml only supplies defaults;
``source ./activate.sh`` layers the generated ``.diffav.env`` plus any
user-owned ``.env``/``.env.data`` overrides on top.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest


pytest_plugins = ("substrax.testing.pytest_plugin",)


@pytest.fixture(scope="session")
def jax_backend() -> str:
    """Return the active JAX backend name (cpu, gpu, tpu)."""
    return jax.default_backend()


@pytest.fixture(scope="session")
def has_gpu() -> bool:
    """Return True if a GPU device is available."""
    try:
        return any(d.platform == "gpu" for d in jax.devices())
    except RuntimeError:
        return False


@pytest.fixture()
def rng_key() -> jax.Array:
    """Provide a deterministic JAX PRNG key for reproducible tests."""
    return jax.random.key(42)


@pytest.fixture()
def sample_position() -> jax.Array:
    """Sample 2D position array (x, y)."""
    return jnp.array([10.0, 20.0], dtype=jnp.float32)


@pytest.fixture()
def sample_velocity() -> float:
    """Sample scalar velocity (m/s)."""
    return 5.0


@pytest.fixture()
def sample_heading() -> float:
    """Sample heading angle (radians)."""
    return 1.57
