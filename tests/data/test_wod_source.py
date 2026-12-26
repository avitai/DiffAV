"""Tests for WOD data source configuration and loading.

Verifies WODSourceConfig validation, WODSource construction,
and datarax DataSourceModule contract. Uses mock data — no real
TFRecords required.
"""

from __future__ import annotations

import gzip
import pickle
import struct
from pathlib import Path
from typing import Any, cast

import google_crc32c
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from datarax.core.block_order import BlockOrder, buffer_bytes
from datarax.core.data_source import (
    has_indexed_host_read,
    HostRead,
    IndexedHostReadWithProvenance,
    RecordIdentity,
    SourceIdentified,
    StreamHostRead,
)
from datarax.core.element_batch import Batch, Element
from datarax.core.host_resources import available_cpus, HostResources
from datarax.core.index_words import low_words, to_words
from datarax.pipeline import materialize, Pipeline
from datarax.sources import StreamingDiskSource
from flax import nnx

from diffav.core.types import DatasetMode
from diffav.data.wod_source import (
    decode_example_wire_bytes,
    WODSource,
    WODSourceConfig,
)


# ---------------------------------------------------------------------------
# WODSourceConfig
# ---------------------------------------------------------------------------


class TestWODSourceConfig:
    """Tests for WODSourceConfig extending StructuralConfig."""

    def test_construction_with_defaults(self) -> None:
        """Config can be constructed with required fields and sensible defaults."""
        cfg = WODSourceConfig(
            wod_path="/data/waymo/v2",
            split="train",
            max_agents=32,
        )
        assert cfg.wod_path == "/data/waymo/v2"
        assert cfg.split == "train"
        assert cfg.max_agents == 32
        assert cfg.history_steps == 11
        assert cfg.future_steps == 80

    def test_construction_custom_steps(self) -> None:
        """Config accepts custom history and future steps."""
        cfg = WODSourceConfig(
            wod_path="/data/waymo",
            split="val",
            max_agents=16,
            history_steps=5,
            future_steps=40,
        )
        assert cfg.history_steps == 5
        assert cfg.future_steps == 40

    def test_frozen(self) -> None:
        """Config should be immutable after construction."""
        from datarax.core.config import FrozenInstanceError

        cfg = WODSourceConfig(wod_path="/data", split="train", max_agents=32)
        with pytest.raises(FrozenInstanceError):
            cfg.split = "val"  # type: ignore[misc]

    def test_invalid_split_rejected(self) -> None:
        """Config should reject invalid split values."""
        with pytest.raises(ValueError, match="split"):
            WODSourceConfig(wod_path="/data", split="invalid", max_agents=32)

    def test_empty_wod_path_rejected(self) -> None:
        """Config should reject empty wod_path."""
        with pytest.raises(ValueError, match="wod_path"):
            WODSourceConfig(wod_path="", split="train", max_agents=32)

    def test_max_agents_positive(self) -> None:
        """Config should reject non-positive max_agents."""
        with pytest.raises(ValueError, match="max_agents"):
            WODSourceConfig(wod_path="/data", split="train", max_agents=0)

    def test_history_steps_positive(self) -> None:
        """Config should reject non-positive history_steps."""
        with pytest.raises(ValueError, match="history_steps"):
            WODSourceConfig(wod_path="/data", split="train", max_agents=32, history_steps=0)

    def test_future_steps_positive(self) -> None:
        """Config should reject non-positive future_steps."""
        with pytest.raises(ValueError, match="future_steps"):
            WODSourceConfig(wod_path="/data", split="train", max_agents=32, future_steps=0)

    def test_total_steps_property(self) -> None:
        """total_steps should equal history_steps + future_steps."""
        cfg = WODSourceConfig(wod_path="/data", split="train", max_agents=32)
        assert cfg.total_steps == 91

    def test_mode_default_eager(self) -> None:
        """Default mode is eager."""
        cfg = WODSourceConfig(wod_path="/data", split="train", max_agents=32)
        assert cfg.mode == DatasetMode.EAGER

    def test_mode_streaming(self) -> None:
        """Mode can be set to streaming."""
        cfg = WODSourceConfig(
            wod_path="/data",
            split="train",
            max_agents=32,
            mode=DatasetMode.STREAMING,
        )
        assert cfg.mode == DatasetMode.STREAMING

    def test_invalid_mode_rejected(self) -> None:
        """Config should reject invalid mode values."""
        with pytest.raises(ValueError, match="is not a valid DatasetMode"):
            WODSourceConfig(
                wod_path="/data",
                split="train",
                max_agents=32,
                mode=cast(Any, "invalid"),
            )


# ---------------------------------------------------------------------------
# WODSource — datarax DataSourceModule contract
# ---------------------------------------------------------------------------


class TestWODSource:
    """Tests for WODSource extending datarax DataSourceModule."""

    def test_construction_from_dicts(
        self,
        raw_wod_dict: dict[str, Any],
    ) -> None:
        """WODSource can be constructed from pre-loaded raw dicts."""
        cfg = WODSourceConfig(wod_path="/mock", split="train", max_agents=32)
        source = WODSource(config=cfg, raw_scenarios=[raw_wod_dict])
        assert len(source) == 1

    def test_len(self, raw_wod_dict: dict[str, Any]) -> None:
        """__len__ returns the number of loaded scenarios."""
        cfg = WODSourceConfig(wod_path="/mock", split="train", max_agents=32)
        source = WODSource(config=cfg, raw_scenarios=[raw_wod_dict, raw_wod_dict])
        assert len(source) == 2

    def test_getitem_returns_element(self, raw_wod_dict: dict[str, Any]) -> None:
        """__getitem__ returns a datarax Element wrapping the scenario."""
        cfg = WODSourceConfig(wod_path="/mock", split="train", max_agents=32)
        source = WODSource(config=cfg, raw_scenarios=[raw_wod_dict])
        elem = source[0]
        assert isinstance(elem, Element)
        assert "state/all/x" in elem.data

    def test_getitem_index_and_host_provenance(self, raw_wod_dict: dict[str, Any]) -> None:
        """Element index and WODSource host provenance expose scenario index and ID."""
        cfg = WODSourceConfig(wod_path="/mock", split="train", max_agents=32)
        source = WODSource(config=cfg, raw_scenarios=[raw_wod_dict])
        elem = source[0]
        assert elem is not None
        assert elem.index is not None
        assert int(low_words(jnp.asarray(elem.index)[None, :], len(source))[0]) == 0
        assert source.scenario_id_for(0) == "test_scenario_001"
        assert source.record_identity is RecordIdentity.INDEXED

    def test_getitem_out_of_bounds(self, raw_wod_dict: dict[str, Any]) -> None:
        """__getitem__ returns None for out-of-bounds (datarax convention)."""
        cfg = WODSourceConfig(wod_path="/mock", split="train", max_agents=32)
        source = WODSource(config=cfg, raw_scenarios=[raw_wod_dict])
        assert source[5] is None

    def test_iter_yields_elements(self, raw_wod_dict: dict[str, Any]) -> None:
        """__iter__/__next__ yields Element objects."""
        cfg = WODSourceConfig(wod_path="/mock", split="train", max_agents=32)
        source = WODSource(config=cfg, raw_scenarios=[raw_wod_dict, raw_wod_dict])
        elements = list(source)
        assert len(elements) == 2
        assert all(isinstance(e, Element) for e in elements)
        assert "state/all/x" in elements[0].data

    def test_iter_resets(self, raw_wod_dict: dict[str, Any]) -> None:
        """Calling __iter__ again resets the iteration."""
        cfg = WODSourceConfig(wod_path="/mock", split="train", max_agents=32)
        source = WODSource(config=cfg, raw_scenarios=[raw_wod_dict])
        first_pass = list(source)
        second_pass = list(source)
        assert len(first_pass) == len(second_pass) == 1

    def test_config_accessible(self, raw_wod_dict: dict[str, Any]) -> None:
        """Source exposes its config."""
        cfg = WODSourceConfig(wod_path="/mock", split="val", max_agents=16)
        source = WODSource(config=cfg, raw_scenarios=[raw_wod_dict])
        assert source.config.split == "val"
        assert source.config.max_agents == 16

    def test_empty_source(self) -> None:
        """WODSource can be constructed with no scenarios."""
        cfg = WODSourceConfig(wod_path="/mock", split="train", max_agents=32)
        source = WODSource(config=cfg, raw_scenarios=[])
        assert len(source) == 0
        assert list(source) == []

    def test_reset(self, raw_wod_dict: dict[str, Any]) -> None:
        """reset() allows re-iteration."""
        cfg = WODSourceConfig(wod_path="/mock", split="train", max_agents=32)
        source = WODSource(config=cfg, raw_scenarios=[raw_wod_dict])
        _ = list(source)
        source.reset()
        assert len(list(source)) == 1

    def test_get_batch(self, raw_wod_dict: dict[str, Any]) -> None:
        """get_batch implements datarax IndexedHostRead returning a host Batch."""
        cfg = WODSourceConfig(wod_path="/mock", split="train", max_agents=32)
        source = WODSource(config=cfg, raw_scenarios=[raw_wod_dict, raw_wod_dict, raw_wod_dict])
        assert has_indexed_host_read(source)
        words = to_words(np.array([0, 2], dtype=np.int64))
        batch = source.get_batch(words, epochs=1)
        assert isinstance(batch, Batch)
        assert batch.batch_size == 2
        assert isinstance(batch.data["state/all/x"], np.ndarray)
        contiguous = source.get_batch(
            to_words(np.array([0, 1], dtype=np.int64)), epochs=0, contiguous=True
        )
        assert contiguous.batch_size == 2

    def test_get_by_scenario_id(self, raw_wod_dict: dict[str, Any]) -> None:
        """get_by_scenario_id returns the matching Element."""
        cfg = WODSourceConfig(wod_path="/mock", split="train", max_agents=32)
        source = WODSource(config=cfg, raw_scenarios=[raw_wod_dict])
        elem = source.get_by_scenario_id("test_scenario_001")
        assert isinstance(elem, Element)
        assert elem.index is not None
        assert int(low_words(jnp.asarray(elem.index)[None, :], len(source))[0]) == 0
        assert source.scenario_id_for(0) == "test_scenario_001"

    def test_get_by_scenario_id_not_found(self, raw_wod_dict: dict[str, Any]) -> None:
        """get_by_scenario_id returns None when not found."""
        cfg = WODSourceConfig(wod_path="/mock", split="train", max_agents=32)
        source = WODSource(config=cfg, raw_scenarios=[raw_wod_dict])
        assert source.get_by_scenario_id("nonexistent") is None

    def test_scenario_ids_property(self, raw_wod_dict: dict[str, Any]) -> None:
        """scenario_ids property lists all loaded IDs."""
        cfg = WODSourceConfig(wod_path="/mock", split="train", max_agents=32)
        source = WODSource(config=cfg, raw_scenarios=[raw_wod_dict])
        assert len(source.scenario_ids) == 1

    def test_repr(self, raw_wod_dict: dict[str, Any]) -> None:
        """__repr__ includes mode, split, and scenario count."""
        cfg = WODSourceConfig(wod_path="/mock", split="val", max_agents=32)
        source = WODSource(config=cfg, raw_scenarios=[raw_wod_dict])
        r = repr(source)
        assert "val" in r
        assert "eager" in r

    def test_epoch_increments_on_iter(self, raw_wod_dict: dict[str, Any]) -> None:
        """Epoch counter increments on each __iter__ call."""
        cfg = WODSourceConfig(wod_path="/mock", split="train", max_agents=32)
        source = WODSource(config=cfg, raw_scenarios=[raw_wod_dict])
        assert source.epoch.get_value() == 0
        list(source)
        assert source.epoch.get_value() == 1
        list(source)
        assert source.epoch.get_value() == 2


# ---------------------------------------------------------------------------
# Indexed batch access + element spec (datarax v0.1.4 Pipeline contract)
# ---------------------------------------------------------------------------


def _scenario_variant(raw_wod_dict: dict[str, Any], index: int) -> dict[str, Any]:
    """Return a copy of the mock scenario with distinct x values and ID."""
    variant = dict(raw_wod_dict)
    variant["state/all/x"] = raw_wod_dict["state/all/x"] + float(index) * 100.0
    variant["scenario/id"] = np.array([f"scenario_{index:03d}".encode()])
    return variant


class TestWODSourceIndexedAccess:
    """Tests for the stateless get_batch_at / element_spec contract."""

    @pytest.fixture()
    def source(self, raw_wod_dict: dict[str, Any]) -> WODSource:
        """Eager source with three distinguishable scenarios."""
        cfg = WODSourceConfig(wod_path="/mock", split="train", max_agents=32)
        scenarios = [_scenario_variant(raw_wod_dict, i) for i in range(3)]
        return WODSource(config=cfg, raw_scenarios=scenarios)

    @pytest.fixture()
    def streaming_source(self, monkeypatch: pytest.MonkeyPatch) -> WODSource:
        """Streaming-mode source with the TF dataset build stubbed out."""
        monkeypatch.setattr(WODSource, "_build_streaming_dataset", lambda self: None)
        cfg = WODSourceConfig(
            wod_path="/mock",
            split="train",
            max_agents=32,
            mode=DatasetMode.STREAMING,
        )
        return WODSource(config=cfg)

    def test_supports_indexed_access_eager(self, source: WODSource) -> None:
        """Eager sources support random access."""
        assert source.supports_indexed_access() is True

    def test_supports_indexed_access_streaming(self, streaming_source: WODSource) -> None:
        """Streaming sources are forward-only."""
        assert streaming_source.supports_indexed_access() is False

    def test_get_batch_at_leading_dim(self, source: WODSource) -> None:
        """Every array in the batch has leading dimension == size."""
        batch = source.get_batch_at(0, 2)
        assert isinstance(batch, dict)
        assert batch
        for key, value in batch.items():
            assert value.shape[0] == 2, key

    def test_get_batch_at_excludes_string_keys(self, source: WODSource) -> None:
        """Non-numeric keys (scenario/id) are excluded from the traced batch."""
        batch = source.get_batch_at(0, 2)
        assert "scenario/id" not in batch

    def test_get_batch_at_values_match_scenarios(
        self, source: WODSource, raw_wod_dict: dict[str, Any]
    ) -> None:
        """Rows come from the scenarios at the requested logical positions."""
        batch = source.get_batch_at(1, 2)
        expected_row0 = raw_wod_dict["state/all/x"] + 100.0
        expected_row1 = raw_wod_dict["state/all/x"] + 200.0
        # Pure indexed slice extraction without arithmetic (0 ULP).
        np.testing.assert_array_equal(np.asarray(batch["state/all/x"][0]), expected_row0)
        np.testing.assert_array_equal(np.asarray(batch["state/all/x"][1]), expected_row1)

    def test_get_batch_at_wraps_around(
        self,
        source: WODSource,
        raw_wod_dict: dict[str, Any],
    ) -> None:
        """Indices wrap modulo the dataset length."""
        batch = source.get_batch_at(2, 2)
        expected_row0 = raw_wod_dict["state/all/x"] + 200.0
        expected_row1 = raw_wod_dict["state/all/x"]
        # Pure modulo-indexed slice extraction without arithmetic (0 ULP).
        np.testing.assert_array_equal(np.asarray(batch["state/all/x"][0]), expected_row0)
        np.testing.assert_array_equal(np.asarray(batch["state/all/x"][1]), expected_row1)

    def test_get_batch_at_stateless(self, source: WODSource) -> None:
        """Repeated calls return identical data and do not advance iteration state."""
        index_before = source.index.get_value()
        first = source.get_batch_at(0, 2)
        second = source.get_batch_at(0, 2)
        assert source.index.get_value() == index_before
        for key in first:
            np.testing.assert_array_equal(np.asarray(first[key]), np.asarray(second[key]))

    def test_get_batch_at_traceable(self, source: WODSource) -> None:
        """get_batch_at accepts a traced start index under jax.jit without HLO constant bloat."""
        import jax

        jitted = jax.jit(lambda start: source.get_batch_at(start, 2))
        traced = jitted(jnp.asarray(1))
        eager = source.get_batch_at(1, 2)
        for key in eager:
            # Pure integer-indexed gather with zero floating-point arithmetic (0 ULP).
            np.testing.assert_array_equal(np.asarray(traced[key]), np.asarray(eager[key]))

        # Canonical datarax device_columns() path gathers directly from device columns under jit.
        cols = source.device_columns()
        jitted_cols = jax.jit(lambda start, c: source.get_batch_at(start, 2, columns=c))
        traced_cols = jitted_cols(jnp.asarray(1), cols)
        for key in eager:
            # Pure integer-indexed gather from device columns without arithmetic (0 ULP).
            np.testing.assert_array_equal(np.asarray(traced_cols[key]), np.asarray(eager[key]))

        # Bare traced path must use io_callback rather than embedding full dataset constants.
        lowered_hlo = jitted.lower(jnp.asarray(1)).as_text()
        assert "custom_call" in lowered_hlo
        assert "tensor<3x4x91xf32>" not in lowered_hlo

    def test_get_batch_at_eager_slices_on_host_before_device_transfer(
        self,
        source: WODSource,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Eager get_batch_at slices NumPy rows on host before transferring to JAX."""
        import diffav.data.wod_source as wod_module

        transferred_leading_dims: list[int] = []
        real_asarray = wod_module.jnp.asarray

        def recording_asarray(value: Any, *args: Any, **kwargs: Any) -> jax.Array:
            arr = np.asarray(value)
            if arr.ndim >= 2:
                transferred_leading_dims.append(int(arr.shape[0]))
            return real_asarray(value, *args, **kwargs)

        monkeypatch.setattr(wod_module.jnp, "asarray", recording_asarray)
        batch = source.get_batch_at(1, 2)
        assert batch
        assert transferred_leading_dims
        assert max(transferred_leading_dims) <= 2

    def test_get_batch_at_streaming_raises(self, streaming_source: WODSource) -> None:
        """Streaming mode has no random access."""
        with pytest.raises(NotImplementedError, match="streaming"):
            streaming_source.get_batch_at(0, 2)

    def test_element_spec_matches_batch(self, source: WODSource) -> None:
        """Spec keys, shapes, and dtypes agree with what get_batch_at emits."""
        import jax

        spec = source.element_spec()
        batch = source.get_batch_at(0, 1)
        assert set(spec) == set(batch)
        for key, item_spec in spec.items():
            assert isinstance(item_spec, jax.ShapeDtypeStruct)
            assert batch[key].shape == (1, *item_spec.shape), key
            assert batch[key].dtype == item_spec.dtype, key

    def test_element_spec_empty_raises(self) -> None:
        """An empty eager source cannot derive a spec."""
        cfg = WODSourceConfig(wod_path="/mock", split="train", max_agents=32)
        source = WODSource(config=cfg, raw_scenarios=[])
        with pytest.raises(ValueError, match="empty"):
            source.element_spec()

    def test_element_spec_streaming_raises(self, streaming_source: WODSource) -> None:
        """Streaming mode cannot derive a spec without materializing a record."""
        with pytest.raises(NotImplementedError, match="streaming"):
            streaming_source.element_spec()


# ---------------------------------------------------------------------------
# TFRecord feature schema caching
# ---------------------------------------------------------------------------


class TestFeaturesDescriptionCache:
    """The ~49-feature TF schema must be built once per source, not per record."""

    def test_features_description_built_once(
        self,
        raw_wod_dict: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Repeated schema requests reuse one built description."""
        calls = {"count": 0}
        sentinel = {"schema": "sentinel"}

        def fake_builder(
            max_num_objects: int = 0,
            max_num_rg_points: int = 0,
        ) -> dict[str, Any]:
            del max_num_objects, max_num_rg_points
            calls["count"] += 1
            return sentinel

        monkeypatch.setattr(WODSource, "_get_features_description", staticmethod(fake_builder))
        cfg = WODSourceConfig(wod_path="/mock", split="train", max_agents=32)
        source = WODSource(config=cfg, raw_scenarios=[raw_wod_dict])

        first = source._features_description()  # pyright: ignore[reportPrivateUsage]
        second = source._features_description()  # pyright: ignore[reportPrivateUsage]

        assert first is sentinel
        assert second is sentinel
        assert calls["count"] == 1


def _masked_crc32c(data: bytes) -> int:
    crc = int(google_crc32c.value(data))
    return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def _tfrecord_frame(payload: bytes) -> bytes:
    length_bytes = struct.pack("<Q", len(payload))
    return (
        length_bytes
        + struct.pack("<I", _masked_crc32c(length_bytes))
        + payload
        + struct.pack("<I", _masked_crc32c(payload))
    )


def _encode_varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _encode_len_field(field_num: int, payload: bytes) -> bytes:
    return _encode_varint((field_num << 3) | 2) + _encode_varint(len(payload)) + payload


def _minimal_example_bytes(scenario_id: str) -> bytes:
    bytes_list = _encode_len_field(1, scenario_id.encode("utf-8"))
    feature = _encode_len_field(1, bytes_list)
    entry = _encode_len_field(1, b"scenario/id") + _encode_len_field(2, feature)
    features = _encode_len_field(1, entry)
    return _encode_len_field(1, features)


class TestWODSourceIntegrityAndCompression:
    """Verify GZIP auto-decompression, CRC32C verification, and protobuf bounds checks."""

    def test_gzip_compressed_tfrecord_shard_reads_cleanly(self, tmp_path: Path) -> None:
        from tests.adapters.test_wod_decoupling import (
            _write_synthetic_wod_tfrecord,  # pyright: ignore[reportPrivateUsage]
        )

        raw_shard = tmp_path / "raw.tfrecord"
        _write_synthetic_wod_tfrecord(raw_shard)
        shard = tmp_path / "validation" / "part-00000.tfrecord.gz"
        shard.parent.mkdir(parents=True, exist_ok=True)
        shard.write_bytes(gzip.compress(raw_shard.read_bytes()))

        source = WODSource(
            WODSourceConfig(
                wod_path=str(tmp_path),
                split="val",
                mode=DatasetMode.EAGER,
                max_agents=4,
                max_num_rg_points=16,
            )
        )
        assert len(source) == 2
        assert source.scenario_id_for(0) == "tf_free_scene_0"
        assert source.scenario_id_for(1) == "tf_free_scene_1"

    def test_corrupted_crc32c_payload_raises_value_error(self, tmp_path: Path) -> None:
        shard = tmp_path / "validation" / "part-00000.tfrecord"
        shard.parent.mkdir(parents=True, exist_ok=True)
        frame = bytearray(_tfrecord_frame(_minimal_example_bytes("bad_crc_scene")))
        # Flip one bit inside the payload after the 12-byte header.
        frame[14] ^= 0xFF
        shard.write_bytes(bytes(frame))

        with pytest.raises(ValueError, match="CRC"):
            WODSource(
                WODSourceConfig(
                    wod_path=str(tmp_path),
                    split="val",
                    mode=DatasetMode.EAGER,
                    max_agents=2,
                    max_num_rg_points=4,
                )
            )

    def test_truncated_packed_float_list_raises_value_error(self) -> None:
        # Declare 8 bytes of packed floats in FloatList, but supply only 5 bytes.
        bad_float_list = _encode_varint((1 << 3) | 2) + _encode_varint(8) + b"\x00\x00\x80\x3f\x00"
        feature = _encode_len_field(2, bad_float_list)
        entry = _encode_len_field(1, b"state/current/x") + _encode_len_field(2, feature)
        features = _encode_len_field(1, entry)
        example = _encode_len_field(1, features)
        with pytest.raises(ValueError, match="Truncated"):
            decode_example_wire_bytes(example)


class TestWODSourceDataraxMaterialization:
    """Tests for IndexedHostRead, SourceIdentified, Pipeline, and materialize()."""

    def test_eager_source_protocols_get_records_and_pipeline_shuffle(
        self, raw_wod_dict: dict[str, Any]
    ) -> None:
        """Eager WODSource satisfies IndexedHostRead, Provenance, and Pipeline shuffle."""
        scenarios = []
        for idx in range(4):
            item = {k: np.array(v, copy=True) for k, v in raw_wod_dict.items()}
            item["state/all/x"] = item["state/all/x"] + float(idx * 10)
            item["scenario/id"] = np.array([f"scene_{idx}".encode()])
            scenarios.append(item)

        source = WODSource(
            WODSourceConfig(wod_path="/mock", split="train", max_agents=32),
            raw_scenarios=scenarios,
        )
        assert has_indexed_host_read(source)
        assert isinstance(source, IndexedHostReadWithProvenance)
        assert isinstance(source, SourceIdentified)
        assert source.host_read is HostRead.GIL_FREE

        # Read with provenance in random order.
        words = to_words(np.array([3, 1], dtype=np.int64))
        batch, prov = source.read_with_provenance(words, epochs=2)
        assert batch.batch_size == 2
        assert [p["scenario_id"] for p in prov] == ["scene_3", "scene_1"]
        assert all(p["split"] == "train" for p in prov)
        np.testing.assert_allclose(batch.data["state/all/x"][0], scenarios[3]["state/all/x"])

        # Traced get_records works under jax.jit.
        jitted_gather = jax.jit(source.get_records)
        gathered = jitted_gather(jnp.asarray(words))
        np.testing.assert_allclose(
            np.asarray(gathered["state/all/x"][1]), scenarios[1]["state/all/x"]
        )

        # Runs through datarax Pipeline with shuffle=True.
        pipe = Pipeline(source=source, stages=[], batch_size=2, rngs=nnx.Rngs(0), shuffle=True)
        batches = list(pipe)
        assert len(batches) == 2
        assert sum(b.batch_size for b in batches) == 4

    def test_streaming_uncompressed_tfrecord_indexes_and_materializes_to_disk(
        self, tmp_path: Path
    ) -> None:
        """Streaming uncompressed TFRecords support O(1) indexed reads and materialize()."""
        from tests.adapters.test_wod_decoupling import (
            _write_synthetic_wod_tfrecord,  # pyright: ignore[reportPrivateUsage]
        )

        val_dir = tmp_path / "validation"
        val_dir.mkdir(parents=True, exist_ok=True)
        _write_synthetic_wod_tfrecord(val_dir / "part-00000.tfrecord")
        _write_synthetic_wod_tfrecord(val_dir / "part-00001.tfrecord")

        source = WODSource(
            WODSourceConfig(
                wod_path=str(tmp_path),
                split="val",
                mode=DatasetMode.STREAMING,
                max_agents=4,
                max_num_rg_points=16,
            )
        )
        assert source.record_identity is RecordIdentity.INDEXED
        assert source.host_read is HostRead.GIL_BOUND
        assert has_indexed_host_read(source)
        assert isinstance(source, SourceIdentified)
        assert len(source) == 4
        assert source.supports_indexed_access() is True

        # Source identity never leaks absolute filesystem paths.
        identity = source.source_identity()
        assert identity["source"]["kind"] == "wod_tfrecord"
        assert identity["source"]["records"] == 4
        assert str(tmp_path) not in str(identity)

        # Random-order host batch read with provenance across both shards.
        words = to_words(np.array([3, 0, 2], dtype=np.int64))
        batch, prov = source.read_with_provenance(words)
        assert batch.batch_size == 3
        assert [p["scenario_id"] for p in prov] == [
            "tf_free_scene_1",
            "tf_free_scene_0",
            "tf_free_scene_0",
        ]

        # Materialize to decoded copy on disk -> StreamingDiskSource, then reuse on second call.
        copy_dir = tmp_path / "decoded_copy"
        disk_source = materialize(source, directory=copy_dir, unit_records=2)
        assert isinstance(disk_source, StreamingDiskSource)
        assert len(disk_source) == 4
        reused = materialize(source, directory=copy_dir, unit_records=2)
        assert isinstance(reused, StreamingDiskSource)
        assert len(reused) == 4

        # Verify record-for-record equality and shuffled Pipeline consumption.
        # datarax decoded_copy splits '/' field paths into nested dicts on StreamingDiskSource.
        all_words = to_words(np.arange(4, dtype=np.int64))
        orig_batch = source.get_batch(all_words)
        disk_batch = disk_source.get_batch(all_words)
        np.testing.assert_allclose(
            disk_batch.data["state"]["all"]["x"], orig_batch.data["state/all/x"]
        )

        pipe = Pipeline(source=disk_source, stages=[], batch_size=2, rngs=nnx.Rngs(7), shuffle=True)
        assert sum(b.batch_size for b in pipe) == 4

    def test_streaming_gzip_tfrecord_falls_back_to_stream_ids(self, tmp_path: Path) -> None:
        """Streaming GZIP TFRecords satisfy StreamHostRead and run through Pipeline."""
        from tests.adapters.test_wod_decoupling import (
            _write_synthetic_wod_tfrecord,  # pyright: ignore[reportPrivateUsage]
        )

        raw_shard = tmp_path / "raw.tfrecord"
        _write_synthetic_wod_tfrecord(raw_shard)
        val_dir = tmp_path / "validation"
        val_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(2):
            shard = val_dir / f"part-{idx:05d}.tfrecord.gz"
            shard.write_bytes(gzip.compress(raw_shard.read_bytes()))

        source = WODSource(
            WODSourceConfig(
                wod_path=str(tmp_path),
                split="val",
                mode=DatasetMode.STREAMING,
                max_agents=4,
                max_num_rg_points=16,
            )
        )
        assert source.record_identity is RecordIdentity.STREAM_IDS
        assert source.supports_indexed_access() is False
        assert isinstance(source, StreamHostRead)

        spec = source.element_spec()
        assert "state/all/x" in spec
        assert source.element_spec() is spec

        # Resumable StreamBatches iterator roundtrips state cleanly.
        it = source.iter_batches(batch_size=2, num_passes=1, with_provenance=True)
        first_batch, first_prov = next(it)
        assert first_batch.batch_size == 2
        assert len(first_prov) == 2
        saved_state = it.get_state()
        it_resumed = source.iter_batches(batch_size=2, num_passes=1, with_provenance=True)
        it_resumed.set_state(saved_state)
        second_batch, _ = next(it_resumed)
        assert second_batch.batch_size == 2
        it.close()
        it_resumed.close()

        # Runs end-to-end through datarax Pipeline with shuffle enabled.
        pipe = Pipeline(source=source, stages=[], batch_size=2, rngs=nnx.Rngs(3), shuffle=True)
        batches = list(pipe)
        assert len(batches) == 2
        assert sum(b.batch_size for b in batches) == 4

        elems = list(source)
        assert len(elems) == 4
        assert source.scenario_id_for(0) == "tf_free_scene_0"

    def test_indexed_streaming_protocols_spec_cache_working_bytes_traced_reads_and_workers(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Indexed streaming TFRecords cache element_spec, budget RAM, trace reads, and pickle."""
        from tests.adapters.test_wod_decoupling import (
            _write_synthetic_wod_tfrecord,  # pyright: ignore[reportPrivateUsage]
        )

        val_dir = tmp_path / "validation"
        val_dir.mkdir(parents=True, exist_ok=True)
        _write_synthetic_wod_tfrecord(val_dir / "part-00000.tfrecord")
        _write_synthetic_wod_tfrecord(val_dir / "part-00001.tfrecord")

        source = WODSource(
            WODSourceConfig(
                wod_path=str(tmp_path),
                split="val",
                mode=DatasetMode.STREAMING,
                max_agents=4,
                max_num_rg_points=16,
            )
        )
        store = source._stream.tfrecord_store  # pyright: ignore[reportPrivateUsage]
        assert store is not None

        # element_spec() probes shard 0 once and caches the result.
        read_calls = 0
        orig_read_payloads = type(store).read_payloads

        def spy_read_payloads(self_store: Any, rows: np.ndarray) -> list[bytes]:
            nonlocal read_calls
            read_calls += 1
            return orig_read_payloads(self_store, rows)

        monkeypatch.setattr(type(store), "read_payloads", spy_read_payloads)
        spec_1 = source.element_spec()
        spec_2 = source.element_spec()
        spec_3 = source.element_spec()
        assert spec_1 is spec_2 is spec_3
        assert read_calls == 1
        monkeypatch.undo()

        # order_working_bytes matches datarax buffer_bytes exactly.
        order = BlockOrder(block_size=2, blocks_per_buffer=2)
        expected_rec_bytes = sum(
            int(np.prod(leaf.shape)) * np.dtype(leaf.dtype).itemsize for leaf in spec_1.values()
        )
        assert source.order_working_bytes(order) == buffer_bytes(
            order, len(source), expected_rec_bytes
        )
        assert source.order_working_bytes(order) > 0

        # Traced get_records and get_batch_at work under jax.jit with stop_gradient.
        words = to_words(np.array([3, 1], dtype=np.int64))
        jitted_records = jax.jit(source.get_records)(jnp.asarray(words))
        eager_batch = source.get_batch(words)
        np.testing.assert_allclose(
            np.asarray(jitted_records["state/all/x"]),
            eager_batch.data["state/all/x"],
        )
        jitted_window = jax.jit(lambda start: source.get_batch_at(start, 2))(jnp.int32(1))
        assert jitted_window["state/all/x"].shape[0] == 2

        # jax.grad through get_records succeeds because io_callback is stop_gradient-wrapped.
        def weighted_sum(scale: jax.Array, idx_words: jax.Array) -> jax.Array:
            recs = source.get_records(idx_words)
            return jnp.sum(scale * recs["state/all/x"])

        grad_scale = jax.grad(weighted_sum)(jnp.float32(2.0), jnp.asarray(words))
        expected_grad = jnp.sum(jnp.asarray(eager_batch.data["state/all/x"]))
        assert bool(jnp.isfinite(grad_scale))
        np.testing.assert_allclose(float(grad_scale), float(expected_grad), rtol=1e-5)

        # Verify pickling directly (for worker processes) and end-to-end
        # materialize(..., host_resources=...) using datarax's virtual budget idiom.
        unpickled = pickle.loads(pickle.dumps(source))  # noqa: S301  # nosec B301
        assert len(unpickled) == len(source)
        copy_dir = tmp_path / "worker_copy"
        resources = HostResources(
            ram_budget_bytes=1 << 40,
            max_workers=min(2, available_cpus()),
            worker_bytes=256 * 1024**2,
        )
        disk_source = materialize(
            source,
            directory=copy_dir,
            host_resources=resources,
            unit_records=2,
        )
        assert isinstance(disk_source, StreamingDiskSource)
        assert len(disk_source) == 4

    def test_priority_agent_selection_preserves_late_sdc_and_tracks(self) -> None:
        """Priority truncation preserves SDC, tracks_to_predict, OOI, and nearest valid neighbor."""
        source = WODSource(
            WODSourceConfig(wod_path="/mock", split="val", max_agents=4),
            raw_scenarios=[],
        )
        n = 128
        is_sdc = np.zeros((n,), dtype=np.int64)
        is_sdc[100] = 1
        ttp = np.zeros((n,), dtype=np.int64)
        ttp[115] = 1
        ooi = np.zeros((n,), dtype=np.int64)
        ooi[90] = 1
        valid = np.ones((n, 91), dtype=np.int64)
        x = np.arange(n, dtype=np.float32)[:, None] * np.ones((1, 91), dtype=np.float32)
        y = np.zeros((n, 91), dtype=np.float32)
        aggregated = {
            "state/is_sdc": is_sdc,
            "state/tracks_to_predict": ttp,
            "state/objects_of_interest": ooi,
            "state/all/valid": valid,
            "state/all/x": x,
            "state/all/y": y,
        }
        selected = source._select_priority_agent_indices(  # pyright: ignore[reportPrivateUsage]
            aggregated, 4
        )
        assert selected.shape == (4,)
        assert {90, 100, 115}.issubset(set(selected.tolist()))
        # 4th slot should be one of SDC's immediate neighbors (99 or 101, distance 1.0 m).
        fourth = set(selected.tolist()) - {90, 100, 115}
        assert fourth.issubset({99, 101})
