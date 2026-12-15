"""The training script refuses a checkpoint root that already holds checkpoints.

A run trains from step 0 and saves every ``--checkpoint-every`` steps, and the checkpoint
store refuses a step that exists or lies below the latest. Into an occupied root the first
save would fail only after that much training, so the script refuses before loading data.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from flax import nnx

from diffav.models.checkpointing import CheckpointConfig, DiffAVCheckpointManager
from scripts import train_wod


class _Tiny(nnx.Module):
    def __init__(self, *, rngs: nnx.Rngs) -> None:
        self.linear = nnx.Linear(2, 2, rngs=rngs)


def test_an_occupied_checkpoint_root_is_refused_before_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "run"
    with DiffAVCheckpointManager(CheckpointConfig(checkpoint_dir=str(root))) as manager:
        manager.save(_Tiny(rngs=nnx.Rngs(0)), step=4_000, loss=0.5)
    before = sorted(path.name for path in root.iterdir())

    def _no_data(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("the refusal must come before any data is read")

    monkeypatch.setattr(train_wod, "WODSource", _no_data)

    with pytest.raises(FileExistsError, match=r"already holds checkpoints up to step 4000"):
        train_wod.main(["--checkpoint-dir", str(root)])

    assert sorted(path.name for path in root.iterdir()) == before


@pytest.mark.parametrize(
    ("total_steps", "every", "saved"),
    [(10, 4, [4, 8, 10]), (8, 4, [4, 8]), (3, 4, [3]), (1, 1, [1])],
)
def test_checkpoints_are_labelled_with_the_updates_they_hold(
    total_steps: int, every: int, saved: list[int]
) -> None:
    """Periodic saves fall on multiples of the interval, counted in completed updates, and
    the final save at the total is never a second save of a periodic one."""
    periodic = [
        completed
        for completed in range(1, total_steps + 1)
        if train_wod.is_periodic_checkpoint(completed, every=every, total_steps=total_steps)
    ]

    assert [*periodic, total_steps] == saved


def test_flatten_nested_dict_restores_slash_delimited_keys() -> None:
    """Nested materialized datarax dict trees flatten back to slash-delimited WOD keys."""
    nested = {
        "state": {"all": {"x": 1, "y": 2}, "id": 3},
        "roadgraph_samples": {"xyz": 4},
        "top": 5,
    }
    assert train_wod._flatten_nested_dict(nested) == {  # pyright: ignore[reportPrivateUsage]
        "state/all/x": 1,
        "state/all/y": 2,
        "state/id": 3,
        "roadgraph_samples/xyz": 4,
        "top": 5,
    }


def test_iter_source_elements_materializes_indexed_and_warns_for_stream(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Indexed WODSource materializes under --cache-dir; GZIP stream logs a warning and yields."""
    import gzip
    import logging

    from diffav.core.types import DatasetMode
    from diffav.data.wod_source import WODSource, WODSourceConfig
    from tests.adapters.test_wod_decoupling import (
        _write_synthetic_wod_tfrecord,  # pyright: ignore[reportPrivateUsage]
    )

    indexed_root = tmp_path / "indexed"
    val_dir = indexed_root / "validation"
    val_dir.mkdir(parents=True, exist_ok=True)
    tfrecord_path = val_dir / "part-00000.tfrecord"
    _write_synthetic_wod_tfrecord(tfrecord_path)

    indexed_source = WODSource(
        WODSourceConfig(
            wod_path=str(indexed_root),
            split="val",
            mode=DatasetMode.STREAMING,
            max_agents=4,
            max_num_rg_points=16,
        )
    )
    cache_dir = tmp_path / "cache"
    materialized = list(
        train_wod._iter_source_elements(indexed_source, cache_dir)  # pyright: ignore[reportPrivateUsage]
    )
    assert len(materialized) == 2
    assert "state/all/x" in materialized[0].data
    assert cache_dir.exists()

    stream_root = tmp_path / "gzip_stream"
    stream_val = stream_root / "validation"
    stream_val.mkdir(parents=True, exist_ok=True)
    with gzip.open(stream_val / "part-00000.tfrecord.gz", "wb") as gz_out:
        gz_out.write(tfrecord_path.read_bytes())

    stream_source = WODSource(
        WODSourceConfig(
            wod_path=str(stream_root),
            split="val",
            mode=DatasetMode.STREAMING,
            max_agents=4,
            max_num_rg_points=16,
        )
    )
    with caplog.at_level(logging.WARNING, logger="train_wod"):
        streamed = list(
            train_wod._iter_source_elements(  # pyright: ignore[reportPrivateUsage]
                stream_source, tmp_path / "ignored_cache"
            )
        )
    assert len(streamed) == 2
    assert any("--cache-dir" in rec.message and "ignored" in rec.message for rec in caplog.records)


def test_stream_pipeline_batches_yields_bounded_shuffled_train_batches(
    tmp_path: Path,
) -> None:
    """Out-of-core datarax.Pipeline streaming yields exact TrainBatch shapes across epochs."""
    import jax.numpy as jnp

    from diffav.core.constants import WOD_CURRENT_TIME_INDEX
    from diffav.core.types import DatasetMode
    from diffav.data.operators import AgentNormalizationConfig, AgentNormalizationOperator
    from diffav.data.wod_source import WODSource, WODSourceConfig
    from tests.adapters.test_wod_decoupling import (
        _write_synthetic_wod_tfrecord,  # pyright: ignore[reportPrivateUsage]
    )

    indexed_root = tmp_path / "indexed_stream"
    val_dir = indexed_root / "validation"
    val_dir.mkdir(parents=True, exist_ok=True)
    tfrecord_path = val_dir / "part-00000.tfrecord"
    _write_synthetic_wod_tfrecord(tfrecord_path)

    source = WODSource(
        WODSourceConfig(
            wod_path=str(indexed_root),
            split="val",
            mode=DatasetMode.STREAMING,
            max_agents=4,
            max_num_rg_points=16,
        )
    )
    norm = AgentNormalizationOperator(
        AgentNormalizationConfig(current_step_idx=WOD_CURRENT_TIME_INDEX),
        rngs=nnx.Rngs(0),
    )
    cache_dir = tmp_path / "pipeline_cache"
    batches = list(
        train_wod._stream_pipeline_batches(  # pyright: ignore[reportPrivateUsage]
            source,
            norm,
            cache_dir=cache_dir,
            batch_size=2,
            total_steps=3,
            max_agents=4,
            future_steps=4,
            seed=7,
        )
    )
    assert cache_dir.exists()
    assert len(batches) == 3
    for batch in batches:
        assert set(batch.scene.keys()) == set(train_wod.TOKENIZER_KEYS)
        assert batch.trajectories.shape == (2, 4, 4, 4)
        assert batch.valid.shape == (2, 4, 4)
        assert batch.agent_rows.shape == (2, 4)
        assert batch.reference_pose.shape == (2, 4, 3)
        assert bool(jnp.all(jnp.isfinite(batch.trajectories)))
        assert bool(jnp.all(jnp.isfinite(batch.reference_pose)))
