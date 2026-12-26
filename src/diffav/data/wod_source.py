"""Waymo Open Dataset data source extending datarax DataSourceModule.

Provides :class:`WODSourceConfig` and :class:`WODSource` for loading WOD Motion
TFRecord scenarios with zero runtime TensorFlow dependency:

- **Eager mode** (default): Reads CRC32C-verified TFRecord frames sequentially
  via :func:`datarax.sources.iter_tfrecord_records` (supporting both raw and
  GZIP-compressed shards), decodes the binary ``Example`` protobuf wire format
  directly into NumPy arrays with strict bounds checking, and aggregates
  temporal slices (``state/past/*``, ``state/current/*``, ``state/future/*``)
  into ``state/all/*`` arrays in memory.
- **Streaming mode**: Lazily iterates CRC32C-verified TFRecord shard files on
  demand without materializing the full split in memory.
"""

from __future__ import annotations

import gc
import importlib.metadata
import logging
import os
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import datarax
import jax
import jax.numpy as jnp
import numpy as np
from datarax.core.block_order import BlockOrder, buffer_bytes
from datarax.core.config import StructuralConfig
from datarax.core.data_source import (
    DataSourceModule,
    HostRead,
    Provenance,
    record_words,
    RecordIdentity,
)
from datarax.core.element_batch import Batch, Element
from datarax.core.index_words import from_words, to_words
from datarax.core.prng import pass_seed
from datarax.core.spec import array_to_spec, device_spec
from datarax.sources import (
    host_rows,
    iter_tfrecord_records,
    low_words,
    named_batch,
    payload as read_tfrecord_payload,
    read_host_batch,
    record_index,
    resolve_wrapped_indices,
    run_words,
    ShardIndex,
    StreamChunk,
)
from datarax.sources.stream_iterator import StreamBatches
from flax import nnx
from jax.core import Tracer
from jax.experimental import io_callback
from jax.typing import ArrayLike

from diffav.core.config import VALID_SPLITS, validate_positive
from diffav.core.constants import (
    ROADGRAPH_DIR,
    ROADGRAPH_ID,
    ROADGRAPH_TYPE,
    ROADGRAPH_VALID,
    ROADGRAPH_XYZ,
    SCENARIO_ID,
    STATE_BBOX_YAW,
    STATE_ID,
    STATE_IS_SDC,
    STATE_OBJECTS_OF_INTEREST,
    STATE_TRACKS_TO_PREDICT,
    STATE_TYPE,
    STATE_VALID,
    STATE_X,
    STATE_Y,
    WOD_CURRENT_TIME_INDEX,
    WOD_FUTURE_STEPS,
    WOD_HISTORY_STEPS,
)
from diffav.core.types import DatasetMode


logger = logging.getLogger(__name__)

_PAST_STEPS = WOD_CURRENT_TIME_INDEX
_CURRENT_STEPS = 1
_FUTURE_STEPS = WOD_FUTURE_STEPS

_MAX_NUM_OBJECTS = 128
_MAX_NUM_RG_POINTS = 30000

_SPLIT_DIR_MAP = {
    "train": "training",
    "val": "validation",
    "test": "testing",
}

_TEMPORAL_FLOAT_FIELDS: tuple[str, ...] = (
    "bbox_yaw",
    "height",
    "length",
    "speed",
    "vel_yaw",
    "velocity_x",
    "velocity_y",
    "width",
    "x",
    "y",
    "z",
)
_TEMPORAL_INT_FIELDS: tuple[str, ...] = ("timestamp_micros", "valid")
_TL_SLOTS = 16
_TL_INT_FIELDS: tuple[str, ...] = ("id", "state", "valid")
_TL_FLOAT_FIELDS: tuple[str, ...] = ("x", "y")

FeatureSpec = tuple[tuple[int, ...], np.dtype[Any]]


def _read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    """Decode an unsigned base-128 protobuf varint starting at ``pos``."""
    result = 0
    shift = 0
    end = len(buf)
    while True:
        if pos >= end:
            msg = "Truncated protobuf varint"
            raise ValueError(msg)
        byte_val = buf[pos]
        pos += 1
        result |= (byte_val & 0x7F) << shift
        if not (byte_val & 0x80):
            return result, pos
        shift += 7
        if shift >= 70:
            msg = "Malformed protobuf varint exceeding 64 bits"
            raise ValueError(msg)


def _read_length_delimited(buf: memoryview, pos: int) -> tuple[memoryview, int]:
    """Read a length-delimited protobuf slice and verify bounds."""
    length, next_pos = _read_varint(buf, pos)
    slice_end = next_pos + length
    if slice_end > len(buf):
        msg = (
            f"Truncated protobuf length-delimited field: declared {length} bytes "
            f"at offset {next_pos} exceeds buffer length {len(buf)}"
        )
        raise ValueError(msg)
    return buf[next_pos:slice_end], slice_end


def _skip_wire_value(buf: memoryview, pos: int, wire_type: int) -> int:
    """Advance ``pos`` past an unknown protobuf field of ``wire_type``."""
    end = len(buf)
    if wire_type == 0:
        _, next_pos = _read_varint(buf, pos)
        return next_pos
    if wire_type == 1:
        if pos + 8 > end:
            msg = "Truncated protobuf 64-bit wire value"
            raise ValueError(msg)
        return pos + 8
    if wire_type == 2:
        _, next_pos = _read_length_delimited(buf, pos)
        return next_pos
    if wire_type == 5:
        if pos + 4 > end:
            msg = "Truncated protobuf 32-bit wire value"
            raise ValueError(msg)
        return pos + 4
    msg = f"Unsupported protobuf wire type: {wire_type}"
    raise ValueError(msg)


def _decode_bytes_list(body: memoryview) -> list[bytes]:
    """Decode a ``BytesList`` protobuf submessage into a list of byte strings."""
    items: list[bytes] = []
    pos = 0
    end = len(body)
    while pos < end:
        tag, pos = _read_varint(body, pos)
        if tag == 0x0A:
            chunk, pos = _read_length_delimited(body, pos)
            items.append(bytes(chunk))
        else:
            pos = _skip_wire_value(body, pos, tag & 0x07)
    return items


def _decode_float_list(body: memoryview) -> np.ndarray:
    """Decode a packed or unpacked ``FloatList`` submessage into ``float32``."""
    if len(body) == 0:
        return np.empty((0,), dtype=np.float32)
    chunks: list[np.ndarray] = []
    pos = 0
    end = len(body)
    while pos < end:
        tag, pos = _read_varint(body, pos)
        if tag == 0x0A:
            chunk, pos = _read_length_delimited(body, pos)
            if len(chunk) % 4 != 0:
                msg = f"Truncated packed FloatList: byte length {len(chunk)} is not a multiple of 4"
                raise ValueError(msg)
            chunks.append(np.frombuffer(chunk, dtype="<f4").astype(np.float32, copy=True))
        elif tag == 0x0D:
            if pos + 4 > end:
                msg = "Truncated unpacked FloatList element"
                raise ValueError(msg)
            chunks.append(
                np.frombuffer(body[pos : pos + 4], dtype="<f4").astype(np.float32, copy=True)
            )
            pos += 4
        else:
            pos = _skip_wire_value(body, pos, tag & 0x07)
    if len(chunks) == 1:
        return chunks[0]
    return np.concatenate(chunks) if chunks else np.empty((0,), dtype=np.float32)


def _to_signed_int64(unsigned: int) -> int:
    """Convert an unsigned 64-bit two's-complement integer to signed Python int."""
    return unsigned - (1 << 64) if unsigned >= (1 << 63) else unsigned


def _decode_int64_list(body: memoryview) -> np.ndarray:
    """Decode a packed or unpacked ``Int64List`` submessage into ``int64``."""
    values: list[int] = []
    pos = 0
    end = len(body)
    while pos < end:
        tag, pos = _read_varint(body, pos)
        if tag == 0x0A:
            packed, pos = _read_length_delimited(body, pos)
            sub_pos = 0
            sub_end = len(packed)
            while sub_pos < sub_end:
                raw_val, sub_pos = _read_varint(packed, sub_pos)
                values.append(_to_signed_int64(raw_val))
        elif tag == 0x08:
            raw_val, pos = _read_varint(body, pos)
            values.append(_to_signed_int64(raw_val))
        else:
            pos = _skip_wire_value(body, pos, tag & 0x07)
    return np.asarray(values, dtype=np.int64)


def _decode_feature_value(val_slice: memoryview) -> np.ndarray | list[bytes] | None:
    """Decode one ``Feature`` ``oneof kind`` submessage."""
    if len(val_slice) == 0:
        return None
    kind_tag, pos = _read_varint(val_slice, 0)
    body, _ = _read_length_delimited(val_slice, pos)
    if kind_tag == 0x0A:
        return _decode_bytes_list(body)
    if kind_tag == 0x12:
        return _decode_float_list(body)
    if kind_tag == 0x1A:
        return _decode_int64_list(body)
    return None


def _decode_feature_entry(entry_slice: memoryview) -> tuple[str, np.ndarray | list[bytes] | None]:
    """Decode one ``Features.FeatureEntry`` map entry ``(key, value)``."""
    key = ""
    val_slice: memoryview | None = None
    pos = 0
    end = len(entry_slice)
    while pos < end:
        tag, pos = _read_varint(entry_slice, pos)
        if tag == 0x0A:
            key_bytes, pos = _read_length_delimited(entry_slice, pos)
            key = bytes(key_bytes).decode("utf-8")
        elif tag == 0x12:
            val_slice, pos = _read_length_delimited(entry_slice, pos)
        else:
            pos = _skip_wire_value(entry_slice, pos, tag & 0x07)
    decoded = None if val_slice is None else _decode_feature_value(val_slice)
    return key, decoded


def decode_example_wire_bytes(raw_record: bytes) -> dict[str, np.ndarray | list[bytes]]:
    """Decode a serialized ``Example`` protobuf message without TensorFlow.

    Args:
        raw_record: Raw serialized ``Example`` protobuf payload bytes.

    Returns:
        Mapping from feature key to ``float32``/``int64`` NumPy arrays or
        ``list[bytes]`` for ``BytesList`` features.
    """
    view = memoryview(raw_record)
    pos = 0
    end = len(view)
    features: dict[str, np.ndarray | list[bytes]] = {}
    while pos < end:
        tag, pos = _read_varint(view, pos)
        if tag == 0x0A:
            feature_map, pos = _read_length_delimited(view, pos)
            fpos = 0
            fend = len(feature_map)
            while fpos < fend:
                ftag, fpos = _read_varint(feature_map, fpos)
                if ftag == 0x0A:
                    entry_slice, fpos = _read_length_delimited(feature_map, fpos)
                    key, val = _decode_feature_entry(entry_slice)
                    if key and val is not None:
                        features[key] = val
                else:
                    fpos = _skip_wire_value(feature_map, fpos, ftag & 0x07)
        else:
            pos = _skip_wire_value(view, pos, tag & 0x07)
    return features


def _iter_tfrecord_shards(tfrecord_files: Sequence[Path]) -> Iterator[bytes]:
    """Yield CRC32C-verified record payloads across raw or GZIP TFRecord shard files."""
    for shard_path in tfrecord_files:
        yield from iter_tfrecord_records(shard_path, compression="auto")


@dataclass(frozen=True, slots=True, kw_only=True)
class _IndexedTFRecordStore:
    """Byte-offset index across uncompressed TFRecord shards via ``datarax.sources``."""

    paths: tuple[Path, ...]
    indexes: tuple[ShardIndex, ...]
    shard_ends: np.ndarray

    @classmethod
    def try_build(cls, tfrecord_files: Sequence[Path]) -> _IndexedTFRecordStore | None:
        """Build a random-access index if every shard is an uncompressed TFRecord file."""
        paths = tuple(tfrecord_files)
        if not paths:
            return None
        indexes: list[ShardIndex] = []
        ends: list[int] = []
        running = 0
        for shard_path in paths:
            try:
                shard_idx = record_index(str(shard_path))
            except ValueError:
                return None
            indexes.append(shard_idx)
            running += len(shard_idx.lengths)
            ends.append(running)
        return cls(
            paths=paths,
            indexes=tuple(indexes),
            shard_ends=np.asarray(ends, dtype=np.int64),
        )

    @property
    def total_records(self) -> int:
        """Total number of indexed TFRecord records across all shards."""
        return int(self.shard_ends[-1]) if len(self.shard_ends) else 0

    def read_payloads(self, rows: np.ndarray) -> list[bytes]:
        """Read CRC32C-verified payloads for ``rows``, opening each touched shard once."""
        if len(rows) == 0:
            return []
        shard_ids = np.searchsorted(self.shard_ends, rows, side="right")
        shard_starts = np.concatenate([np.zeros(1, dtype=np.int64), self.shard_ends[:-1]])
        local_offsets = rows - shard_starts[shard_ids]

        grouped: dict[int, list[tuple[int, int]]] = {}
        for out_pos, (s_id, local_off) in enumerate(
            zip(shard_ids.tolist(), local_offsets.tolist(), strict=True)
        ):
            grouped.setdefault(int(s_id), []).append((out_pos, int(local_off)))

        payloads: list[bytes] = [b""] * len(rows)
        for s_id, entries in grouped.items():
            path = self.paths[s_id]
            shard_idx = self.indexes[s_id]
            with path.open("rb", buffering=0) as handle:
                for out_pos, local_off in entries:
                    payloads[out_pos] = read_tfrecord_payload(
                        handle, str(path), shard_idx, local_off
                    )
        return payloads


class _WODStreamRuntime:
    """Host-only TFRecord file handles, iterator, cached spec, and shard index."""

    __slots__ = (
        "cached_element_spec",
        "source_files",
        "tf_dataset",
        "tf_iterator",
        "tfrecord_store",
    )

    def __init__(self) -> None:
        """Initialize empty host runtime state."""
        self.tf_dataset: Sequence[Path] | None = None
        self.tf_iterator: Iterator[bytes] | None = None
        self.tfrecord_store: _IndexedTFRecordStore | None = None
        self.source_files: tuple[Path, ...] = ()
        self.cached_element_spec: dict[str, jax.ShapeDtypeStruct] | None = None

    def __getstate__(self) -> dict[str, Any]:
        """Exclude active generator state so worker processes can pickle the source."""
        return {
            "tf_dataset": self.tf_dataset,
            "tf_iterator": None,
            "tfrecord_store": self.tfrecord_store,
            "source_files": self.source_files,
            "cached_element_spec": self.cached_element_spec,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore picklable host runtime fields."""
        self.tf_dataset = state["tf_dataset"]
        self.tf_iterator = state["tf_iterator"]
        self.tfrecord_store = state["tfrecord_store"]
        self.source_files = state["source_files"]
        self.cached_element_spec = state["cached_element_spec"]


def _package_version(package_name: str) -> str:
    """Return installed distribution version string or ``'unknown'``."""
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def resolve_wod_tfrecord_path(env_var: str = "WOD_MOTION_TFRECORD_PATH") -> str:
    """Read the WOD Motion TFRecord directory from the environment.

    Args:
        env_var: Environment variable holding the TFRecord directory.

    Returns:
        The configured path.

    Raises:
        RuntimeError: With a setup hint when the variable is unset or empty.
    """
    path = os.environ.get(env_var, "")
    if not path:
        msg = (
            f"{env_var} is not set. Point it at your WOD Motion TFRecord "
            f"directory, e.g. export {env_var}=/data/waymo/motion_v1.2.1/"
            "tf_example, or add it to .env.data (see the installation guide)."
        )
        raise RuntimeError(msg)
    return path


@dataclass(frozen=True, slots=True, kw_only=True)
class WODSourceConfig(StructuralConfig):
    """Configuration for Waymo Open Dataset loading.

    Attributes:
        wod_path: Path to WOD TFRecord data directory.
        split: Dataset split ("train", "val", or "test").
        mode: Loading mode ("eager" or "streaming").
        max_agents: Maximum agents per scenario.
        history_steps: Past context timesteps (default 11 = 1.1s at 10Hz).
        future_steps: Future prediction timesteps (default 80 = 8.0s at 10Hz).
        max_num_rg_points: Max roadgraph sample points (default 30000 for v1.2+).
        prefetch_buffer: Fixed prefetch buffer size metadata for streaming mode.
    """

    wod_path: str = ""
    split: str = "train"
    mode: DatasetMode = DatasetMode.EAGER
    max_agents: int = 32
    history_steps: int = WOD_HISTORY_STEPS
    future_steps: int = WOD_FUTURE_STEPS
    max_num_rg_points: int = _MAX_NUM_RG_POINTS
    prefetch_buffer: int = 2

    def __post_init__(self) -> None:
        """Validate field constraints."""
        super(WODSourceConfig, self).__post_init__()
        if not self.wod_path:
            msg = "wod_path is required"
            raise ValueError(msg)
        if self.split not in VALID_SPLITS:
            msg = f"split must be one of {sorted(VALID_SPLITS)}, got {self.split!r}"
            raise ValueError(msg)
        DatasetMode(self.mode)
        validate_positive("max_agents", self.max_agents)
        validate_positive("history_steps", self.history_steps)
        validate_positive("future_steps", self.future_steps)

    @property
    def total_steps(self) -> int:
        """Total timesteps (history + future)."""
        return self.history_steps + self.future_steps


class WODSource(DataSourceModule):
    """Zero-TensorFlow data source for Waymo Open Dataset Motion TFRecords.

    Extends datarax's :class:`DataSourceModule` with eager in-memory and lazy
    streaming modes backed by :func:`datarax.sources.iter_tfrecord_records`
    (Castagnoli CRC32C frame verification + automatic GZIP decompression) and
    pure-NumPy ``Example`` wire decoding. Consumed via ``__iter__``,
    ``__getitem__``, ``__len__``, ``get_batch``, and ``get_batch_at``.

    Attributes:
        config: Source configuration.
    """

    _scenarios: list[dict[str, Any]] = nnx.data()
    _scenario_ids: list[Any] = nnx.data()
    _indexed_cache: dict[str, Any] | None = nnx.data()

    config: WODSourceConfig

    def __init__(
        self,
        config: WODSourceConfig,
        *,
        raw_scenarios: list[dict[str, Any]] | None = None,
        rngs: nnx.Rngs | None = None,
        name: str | None = None,
    ) -> None:
        """Initialize WOD source.

        Args:
            config: WOD source configuration.
            raw_scenarios: Pre-loaded scenario dicts (for testing).
                If None, loads TFRecords from ``config.wod_path`` via
                :func:`datarax.sources.iter_tfrecord_records`.
            rngs: Optional Flax NNX RNGs.
            name: Optional module name.
        """
        if name is None:
            name = f"WODSource({config.split}:{config.mode})"
        super().__init__(config, rngs=rngs, name=name)

        self._stream = _WODStreamRuntime()
        self._features_desc: dict[str, Any] | None = None

        if raw_scenarios is not None:
            self._scenarios = list(raw_scenarios)
            self._scenario_ids = [s.get(SCENARIO_ID, [b"unknown"])[0] for s in self._scenarios]
        elif config.mode == DatasetMode.EAGER:
            self._scenarios = self._load_eager()
            self._scenario_ids = [s.get(SCENARIO_ID, [b"unknown"])[0] for s in self._scenarios]
            self._cleanup_tf()
        else:
            self._scenarios = []
            self._scenario_ids = []
            tf_dataset = self._build_streaming_dataset()
            self._stream.tf_dataset = tf_dataset
            if tf_dataset:
                self._stream.source_files = tuple(tf_dataset)
                self._stream.tfrecord_store = _IndexedTFRecordStore.try_build(tf_dataset)

        self._indexed_cache = None
        if self._scenarios:
            self._ensure_indexed_cache()

        self._current_idx = 0
        self.index = nnx.Variable(0)
        self.epoch = nnx.Variable(0)

    @staticmethod
    def _get_features_description(
        max_num_objects: int = _MAX_NUM_OBJECTS,
        max_num_rg_points: int = _MAX_NUM_RG_POINTS,
    ) -> dict[str, FeatureSpec]:
        """Build the NumPy shape/dtype schema for WOD Motion TFRecords.

        Args:
            max_num_objects: Max number of agent objects per scenario.
            max_num_rg_points: Max number of sampled roadgraph points.

        Returns:
            Dict mapping feature names to ``(shape, np.dtype)`` specifications.
        """
        f32 = np.dtype(np.float32)
        i64 = np.dtype(np.int64)
        features: dict[str, FeatureSpec] = {
            ROADGRAPH_DIR: ((max_num_rg_points, 3), f32),
            ROADGRAPH_ID: ((max_num_rg_points, 1), i64),
            ROADGRAPH_TYPE: ((max_num_rg_points, 1), i64),
            ROADGRAPH_VALID: ((max_num_rg_points, 1), i64),
            ROADGRAPH_XYZ: ((max_num_rg_points, 3), f32),
            STATE_ID: ((max_num_objects,), f32),
            STATE_TYPE: ((max_num_objects,), f32),
            STATE_IS_SDC: ((max_num_objects,), i64),
            STATE_TRACKS_TO_PREDICT: ((max_num_objects,), i64),
            STATE_OBJECTS_OF_INTEREST: ((max_num_objects,), i64),
        }
        num_timesteps = {
            "past": _PAST_STEPS,
            "current": _CURRENT_STEPS,
            "future": _FUTURE_STEPS,
        }
        for time_key, steps in num_timesteps.items():
            for field_name in _TEMPORAL_FLOAT_FIELDS:
                features[f"state/{time_key}/{field_name}"] = ((max_num_objects, steps), f32)
            for field_name in _TEMPORAL_INT_FIELDS:
                features[f"state/{time_key}/{field_name}"] = ((max_num_objects, steps), i64)
        return features

    def _features_description(self) -> dict[str, Any]:
        """Return the feature schema description, building it once per source."""
        if self._features_desc is None:
            self._features_desc = self._get_features_description(
                max_num_rg_points=self.config.max_num_rg_points,
            )
        return self._features_desc

    @staticmethod
    def _aggregate_time_tensors(decoded: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Concatenate ``past``/``current``/``future`` arrays into ``state/all/*``."""
        state_time_features = {
            key[len("state/current/") :] for key in decoded if key.startswith("state/current/")
        }
        removed_keys: set[str] = set()
        result: dict[str, np.ndarray] = {}

        for feature in state_time_features:
            past_key = f"state/past/{feature}"
            curr_key = f"state/current/{feature}"
            fut_key = f"state/future/{feature}"
            result[f"state/all/{feature}"] = np.concatenate(
                [decoded[past_key], decoded[curr_key], decoded[fut_key]],
                axis=-1,
            )
            removed_keys.update((past_key, curr_key, fut_key))

        if STATE_BBOX_YAW in result:
            yaw = result[STATE_BBOX_YAW]
            pi_val = yaw.dtype.type(np.pi)
            two_pi = yaw.dtype.type(2.0 * np.pi)
            result[STATE_BBOX_YAW] = (yaw + pi_val) % two_pi - pi_val

        for key, val in decoded.items():
            if key not in removed_keys:
                result[key] = val

        return result

    @staticmethod
    def _find_tfrecord_files(wod_path: str, split: str) -> list[Path]:
        """Find TFRecord shard files for the requested split.

        Args:
            wod_path: Base path to WOD TFRecord data.
            split: Dataset split ("train", "val", or "test").

        Returns:
            Sorted list of TFRecord file paths.

        Raises:
            FileNotFoundError: If no TFRecord files are found.
        """
        base = Path(wod_path)
        split_dir_name = _SPLIT_DIR_MAP.get(split, split)
        candidates = [
            base / split_dir_name,
            base / f"tf_example/{split_dir_name}",
            base,
        ]
        for search_dir in candidates:
            if not search_dir.is_dir():
                continue
            files = sorted(search_dir.glob("*.tfrecord*"))
            if files:
                logger.info("Found %d TFRecord file(s) in %s", len(files), search_dir)
                return files

        msg = (
            f"No TFRecord files found for split={split!r} under {wod_path!r}. "
            f"Searched: {[str(c) for c in candidates]}"
        )
        raise FileNotFoundError(msg)

    @staticmethod
    def _extract_optional_traffic_lights(
        wire_features: Mapping[str, np.ndarray | list[bytes]],
    ) -> dict[str, np.ndarray]:
        """Aggregate optional ``traffic_light_state`` slices into ``traffic_light_state/all/*``."""
        tl_fields = [
            *((f, np.int64) for f in _TL_INT_FIELDS),
            *((f, np.float32) for f in _TL_FLOAT_FIELDS),
        ]
        result: dict[str, np.ndarray] = {}
        for field, dtype in tl_fields:
            past = wire_features.get(f"traffic_light_state/past/{field}")
            curr = wire_features.get(f"traffic_light_state/current/{field}")
            fut = wire_features.get(f"traffic_light_state/future/{field}")
            if not (
                isinstance(past, np.ndarray)
                and isinstance(curr, np.ndarray)
                and isinstance(fut, np.ndarray)
            ):
                return {}
            result[f"traffic_light_state/all/{field}"] = np.concatenate(
                [
                    past.astype(dtype, copy=False).reshape(_PAST_STEPS, _TL_SLOTS),
                    curr.astype(dtype, copy=False).reshape(_CURRENT_STEPS, _TL_SLOTS),
                    fut.astype(dtype, copy=False).reshape(_FUTURE_STEPS, _TL_SLOTS),
                ],
                axis=0,
            )
        return result

    def _parse_single_record(
        self,
        raw_record: bytes,
        features_desc: Mapping[str, FeatureSpec],
    ) -> dict[str, Any]:
        """Decode one serialized ``Example`` record into an aggregated scenario dict."""
        wire_features = decode_example_wire_bytes(raw_record)
        sid_raw = wire_features.get(SCENARIO_ID)
        scenario_id = sid_raw[0] if isinstance(sid_raw, list) and sid_raw else b""

        parsed: dict[str, np.ndarray] = {}
        for feat_name, (shape, dtype) in features_desc.items():
            raw_val = wire_features.get(feat_name)
            if not isinstance(raw_val, np.ndarray):
                msg = f"Missing numeric WOD feature {feat_name!r} in TFRecord example"
                raise ValueError(msg)
            parsed[feat_name] = raw_val.astype(dtype, copy=False).reshape(shape)

        aggregated = self._aggregate_time_tensors(parsed)
        max_agents = self.config.max_agents
        scenario_dict: dict[str, np.ndarray] = {}
        selected_indices: np.ndarray | None = None
        if max_agents < _MAX_NUM_OBJECTS:
            selected_indices = self._select_priority_agent_indices(aggregated, max_agents)
        for key, arr in aggregated.items():
            if key.startswith("state/") and selected_indices is not None:
                scenario_dict[key] = arr[selected_indices]
            else:
                scenario_dict[key] = arr
        scenario_dict.update(self._extract_optional_traffic_lights(wire_features))
        scenario_dict[SCENARIO_ID] = np.array([scenario_id])
        return scenario_dict

    def _select_priority_agent_indices(
        self,
        aggregated: Mapping[str, np.ndarray],
        max_agents: int,
    ) -> np.ndarray:
        """Select ``max_agents`` rows preserving SDC, target tracks, and nearest valid agents.

        Prevents blind ``[:max_agents]`` slicing from dropping an SDC or
        ``tracks_to_predict`` agent located at raw slot indices ``>= max_agents``.
        """
        current_step = min(self.config.history_steps - 1, _PAST_STEPS)
        is_sdc = np.asarray(aggregated[STATE_IS_SDC]).reshape(-1) > 0
        ttp = np.asarray(aggregated[STATE_TRACKS_TO_PREDICT]).reshape(-1) > 0
        ooi = np.asarray(aggregated[STATE_OBJECTS_OF_INTEREST]).reshape(-1) > 0
        valid_now = np.asarray(aggregated[STATE_VALID])[:, current_step] > 0

        tier = (
            is_sdc.astype(np.int32) * 8
            + ttp.astype(np.int32) * 4
            + ooi.astype(np.int32) * 2
            + valid_now.astype(np.int32)
        )
        # Preserve original relative index order within each priority tier when
        # all high-priority slots already fit; break lower-tier ties by distance
        # to the SDC so nearby interacting agents are retained over distant ones.
        if bool(np.any(is_sdc)):
            sdc_idx = int(np.argmax(is_sdc))
            dx = np.asarray(aggregated[STATE_X])[:, current_step] - float(
                aggregated[STATE_X][sdc_idx, current_step]
            )
            dy = np.asarray(aggregated[STATE_Y])[:, current_step] - float(
                aggregated[STATE_Y][sdc_idx, current_step]
            )
            dist = np.where(valid_now, np.hypot(dx, dy), np.inf)
        else:
            dist = np.arange(tier.shape[0], dtype=np.float64)
        # Lexicographic sort: descending priority tier, ascending distance, stable index.
        order = np.lexsort((np.arange(tier.shape[0]), dist, -tier))
        return np.sort(order[:max_agents])

    def _load_eager(self) -> list[dict[str, Any]]:
        """Load all scenarios from TFRecords into memory without TensorFlow."""
        tfrecord_files = self._find_tfrecord_files(self.config.wod_path, self.config.split)
        self._stream.source_files = tuple(tfrecord_files)
        features_desc = self._features_description()
        scenarios = [
            self._parse_single_record(raw_record, features_desc)
            for raw_record in _iter_tfrecord_shards(tfrecord_files)
        ]
        logger.info(
            "Eager-loaded %d scenarios (split=%s, max_agents=%d)",
            len(scenarios),
            self.config.split,
            self.config.max_agents,
        )
        return scenarios

    def _build_streaming_dataset(self) -> Sequence[Path]:
        """Discover TFRecord shard paths for lazy streaming iteration."""
        tfrecord_files = self._find_tfrecord_files(self.config.wod_path, self.config.split)
        logger.info(
            "Built streaming dataset from %d file(s) (split=%s)",
            len(tfrecord_files),
            self.config.split,
        )
        return tuple(tfrecord_files)

    def _streaming_next(self) -> dict[str, Any]:
        """Advance the streaming TFRecord iterator by one scenario."""
        if self._stream.tf_iterator is None:
            if self._stream.tf_dataset is None:
                raise StopIteration
            self._stream.tf_iterator = _iter_tfrecord_shards(self._stream.tf_dataset)
        raw_record = next(self._stream.tf_iterator)
        return self._parse_single_record(raw_record, self._features_description())

    @staticmethod
    def _cleanup_tf() -> None:
        """Release temporary decode buffers after eager loading."""
        gc.collect()

    @property
    def record_identity(self) -> RecordIdentity:
        """Declare indexed identity for eager or byte-offset indexed TFRecords."""
        if self._scenarios or self._stream.tfrecord_store is not None:
            return RecordIdentity.INDEXED
        if self.config.mode == DatasetMode.STREAMING:
            return RecordIdentity.STREAM_IDS
        return RecordIdentity.INDEXED

    @property
    def host_read(self) -> HostRead:
        """Declare ``GIL_FREE`` for eager NumPy gathers and ``GIL_BOUND`` for TFRecord decodes."""
        if self._scenarios:
            return HostRead.GIL_FREE
        return HostRead.GIL_BOUND

    def source_identity(self) -> dict[str, Any]:
        """Declare JSON-serializable source identity without leaking filesystem paths."""
        if self._stream.source_files:
            files_info = [
                {"name": path.name, "size": path.stat().st_size}
                for path in self._stream.source_files
            ]
            store = self._stream.tfrecord_store
            records = (
                len(self._scenarios)
                if self._scenarios
                else (store.total_records if store is not None else None)
            )
            source_desc: dict[str, Any] = {
                "kind": "wod_tfrecord",
                "split": self.config.split,
                "files": files_info,
                "records": records,
                "max_agents": self.config.max_agents,
                "max_num_rg_points": self.config.max_num_rg_points,
            }
        else:
            source_desc = {
                "kind": "wod_memory",
                "split": self.config.split,
                "records": len(self),
                "scenario_ids": [self.scenario_id_for(i) for i in range(len(self._scenarios))],
                "max_agents": self.config.max_agents,
                "max_num_rg_points": self.config.max_num_rg_points,
            }
        return {
            "source": source_desc,
            "decoder": {
                "diffav": _package_version("diffav"),
                "datarax": getattr(datarax, "__version__", _package_version("datarax")),
                "numpy": np.__version__,
            },
        }

    def _scenario_to_element(self, idx: int, scenario: dict[str, Any]) -> Element:
        """Convert a raw WOD scenario dict to a datarax :class:`Element`.

        String provenance (``scenario_id``, ``split``) stays on the host source
        (see :attr:`scenario_ids` and :meth:`scenario_id_for`) so every ``Element``
        field remains pure array PyTree data.
        """
        index_words = to_words(np.asarray([idx], dtype=np.int64))[0]
        return Element(data=scenario, state={}, index=index_words)

    def scenario_id_for(self, idx: int) -> str:
        """Return the decoded host ``scenario_id`` string for scenario ``idx``."""
        raw_id = self._scenario_ids[idx]
        return raw_id.decode("utf-8") if isinstance(raw_id, bytes) else str(raw_id)

    def __len__(self) -> int:
        """Return the number of indexed scenarios; raise for unindexed streaming shards."""
        if self._scenarios:
            return len(self._scenarios)
        if self._stream.tfrecord_store is not None:
            return self._stream.tfrecord_store.total_records
        if self.config.mode == DatasetMode.STREAMING and self._stream.tf_dataset:
            msg = "Length unknown for unindexed streaming TFRecords"
            raise TypeError(msg)
        return 0

    def __getitem__(self, idx: int) -> Element | None:
        """Get scenario Element at ``idx``, or ``None`` if out of bounds."""
        if not self.supports_indexed_access():
            return None
        total = len(self)
        if idx < 0 or idx >= total:
            return None
        if self._scenarios:
            return self._scenario_to_element(idx, self._scenarios[idx])
        store = self._stream.tfrecord_store
        if store is None:
            return None
        raw_record = store.read_payloads(np.asarray([idx], dtype=np.int64))[0]
        scenario = self._parse_single_record(raw_record, self._features_description())
        return self._scenario_to_element(idx, scenario)

    def __iter__(self) -> Iterator[Element]:
        """Iterate over scenarios in eager or streaming mode."""
        self._current_idx = 0
        self.index.set_value(0)
        self.epoch.set_value(self.epoch.get_value() + 1)

        if self.config.mode == DatasetMode.STREAMING and self._stream.tf_dataset is not None:
            return self._stream_iter()
        return self._eager_iter()

    def _eager_iter(self) -> Iterator[Element]:
        """Iterate over eager-loaded scenarios."""
        for i, scenario in enumerate(self._scenarios):
            yield self._scenario_to_element(i, scenario)

    def _record_streamed_scenario_id(self, idx: int, scenario: dict[str, Any]) -> None:
        """Record a streamed scenario's host ID so ``scenario_id_for`` works in streaming mode."""
        raw_id = scenario.get(SCENARIO_ID, [b"unknown"])[0]
        if idx < len(self._scenario_ids):
            self._scenario_ids[idx] = raw_id
        else:
            while len(self._scenario_ids) < idx:
                self._scenario_ids.append(f"scenario_{len(self._scenario_ids)}")
            self._scenario_ids.append(raw_id)

    def _stream_iter(self) -> Iterator[Element]:
        """Iterate lazily over streaming TFRecord shard files."""
        if self._stream.tf_dataset is None:
            return
        self._stream.tf_iterator = _iter_tfrecord_shards(self._stream.tf_dataset)
        features_desc = self._features_description()
        for idx, raw_record in enumerate(self._stream.tf_iterator):
            scenario = self._parse_single_record(raw_record, features_desc)
            self._record_streamed_scenario_id(idx, scenario)
            yield self._scenario_to_element(idx, scenario)

    def __next__(self) -> Element:
        """Return the next scenario Element in iteration."""
        if self.config.mode == DatasetMode.STREAMING and self._stream.tf_dataset is not None:
            scenario = self._streaming_next()
            self._record_streamed_scenario_id(self._current_idx, scenario)
            elem = self._scenario_to_element(self._current_idx, scenario)
            self._current_idx += 1
            return elem

        if self._current_idx >= len(self._scenarios):
            raise StopIteration
        elem = self._scenario_to_element(self._current_idx, self._scenarios[self._current_idx])
        self._current_idx += 1
        return elem

    def reset(self, seed: int | None = None) -> None:
        """Reset iteration state."""
        del seed
        self._current_idx = 0
        self.index.set_value(0)
        self._stream.tf_iterator = None

    @staticmethod
    def _decode_scenario_id(scenario: Mapping[str, Any]) -> str:
        """Extract UTF-8 ``scenario_id`` string from a decoded scenario dict."""
        raw_id = scenario.get(SCENARIO_ID, [b"unknown"])[0]
        return raw_id.decode("utf-8") if isinstance(raw_id, bytes) else str(raw_id)

    @staticmethod
    def _numeric_keys_for(sample: Mapping[str, Any]) -> list[str]:
        """Return keys of ``sample`` holding JAX-traceable numeric arrays."""
        return [key for key, value in sample.items() if np.asarray(value).dtype.kind not in "OSU"]

    def _read_indexed_streaming_rows(
        self,
        rows: np.ndarray,
    ) -> tuple[dict[str, np.ndarray], Provenance]:
        """Decode indexed TFRecord rows on demand into stacked host columns and provenance."""
        store = self._stream.tfrecord_store
        if store is None:
            raise NotImplementedError(
                f"{type(self).__name__} in unindexed streaming mode does not support indexed reads."
            )
        features_desc = self._features_description()
        scenarios = [
            self._parse_single_record(raw_payload, features_desc)
            for raw_payload in store.read_payloads(rows)
        ]
        if not scenarios:
            return {}, ()
        numeric_keys = self._numeric_keys_for(scenarios[0])
        columns = {
            key: np.stack([np.asarray(s[key]) for s in scenarios], axis=0) for key in numeric_keys
        }
        prov = tuple(
            {"scenario_id": self._decode_scenario_id(s), "split": self.config.split}
            for s in scenarios
        )
        return columns, prov

    def read_with_provenance(
        self,
        indices: ArrayLike,
        *,
        epochs: ArrayLike = 0,
        contiguous: bool = False,
    ) -> tuple[Batch, Provenance]:
        """Read host ``Batch`` and per-record provenance once."""
        words = record_words(indices)
        rows = host_rows(words, len(self))
        if contiguous and len(rows):
            words = run_words(rows)
        if self._scenarios:
            batch = read_host_batch(
                self._ensure_indexed_cache(),
                len(self._scenarios),
                words,
                epochs=epochs,
                contiguous=contiguous,
            )
            prov: Provenance = tuple(
                {"scenario_id": self.scenario_id_for(int(row)), "split": self.config.split}
                for row in rows
            )
            return batch, prov
        if self._stream.tfrecord_store is not None:
            columns, prov = self._read_indexed_streaming_rows(rows)
            return named_batch(columns, words, epochs), prov
        raise NotImplementedError(
            f"{type(self).__name__} in unindexed streaming mode does not support indexed reads."
        )

    def get_batch(
        self,
        indices: ArrayLike,
        *,
        epochs: ArrayLike = 0,
        contiguous: bool = False,
    ) -> Batch:
        """Stateless indexed host batch read implementing ``datarax`` ``IndexedHostRead``."""
        return self.read_with_provenance(indices, epochs=epochs, contiguous=contiguous)[0]

    def provenance(self, indices: ArrayLike) -> Provenance:
        """Return per-record host metadata mappings for ``indices``."""
        if self._scenarios:
            words = record_words(indices)
            rows = host_rows(words, len(self._scenarios))
            return tuple(
                {"scenario_id": self.scenario_id_for(int(row)), "split": self.config.split}
                for row in rows
            )
        return self.read_with_provenance(indices)[1]

    def supports_indexed_access(self) -> bool:
        """Whether random-access indexed reads are available."""
        return (
            len(self._scenarios) > 0
            or self._stream.tfrecord_store is not None
            or self.config.mode == DatasetMode.EAGER
        )

    def _numeric_scenario_keys(self) -> list[str]:
        """Return scenario dict keys holding numeric arrays (JAX-traceable)."""
        return self._numeric_keys_for(self._scenarios[0])

    def _ensure_indexed_cache(self) -> dict[str, np.ndarray]:
        """Build once and return the key -> stacked-array cache."""
        if self._indexed_cache is None:
            self._indexed_cache = {
                key: np.stack([np.asarray(s[key]) for s in self._scenarios])
                for key in self._numeric_scenario_keys()
            }
        return self._indexed_cache

    def _build_stream_chunk(
        self,
        scenarios: list[dict[str, Any]],
        ids: list[int],
    ) -> StreamChunk:
        """Stack buffered streaming scenarios into one ``datarax`` ``StreamChunk``."""
        numeric_keys = self._numeric_keys_for(scenarios[0])
        columns = {
            key: np.stack([np.asarray(s[key]) for s in scenarios], axis=0) for key in numeric_keys
        }
        prov: Provenance = tuple(
            MappingProxyType(
                {"scenario_id": self._decode_scenario_id(s), "split": self.config.split}
            )
            for s in scenarios
        )
        return StreamChunk(columns, prov, np.asarray(ids, dtype=np.uint64))

    def _open_pass(
        self,
        pass_index: int,
        key: np.ndarray | None,
        read_size: int,
    ) -> Iterator[StreamChunk]:
        """Stream one pass over TFRecord shards as ``StreamChunk`` batches."""
        shards = self._stream.tf_dataset
        if not shards:
            raise NotImplementedError(
                f"{type(self).__name__} has no TFRecord shards backing streaming passes."
            )
        shard_order = (
            list(range(len(shards)))
            if key is None
            else np.random.default_rng(pass_seed(key, pass_index)).permutation(len(shards)).tolist()
        )
        features_desc = self._features_description()
        chunk_cap = max(1, read_size)
        buf_scenarios: list[dict[str, Any]] = []
        buf_ids: list[int] = []
        for shard_idx in shard_order:
            for offset, raw_record in enumerate(
                iter_tfrecord_records(shards[shard_idx], compression="auto")
            ):
                buf_scenarios.append(self._parse_single_record(raw_record, features_desc))
                buf_ids.append((int(shard_idx) << 32) | int(offset))
                if len(buf_scenarios) >= chunk_cap:
                    yield self._build_stream_chunk(buf_scenarios, buf_ids)
                    buf_scenarios = []
                    buf_ids = []
        if buf_scenarios:
            yield self._build_stream_chunk(buf_scenarios, buf_ids)

    def iter_batches(  # noqa: PLR0913 - StreamHostRead protocol signature
        self,
        batch_size: int,
        *,
        num_passes: int | None = 1,
        key: ArrayLike | None = None,
        with_provenance: bool = False,
        read_size: int | None = None,
        drop_last: bool = False,
    ) -> StreamBatches[Any]:
        """Read streaming TFRecord passes as resumable host ``Batch``es (``StreamHostRead``)."""
        return StreamBatches(
            self,
            batch_size,
            num_passes=num_passes,
            key=key,
            with_provenance=with_provenance,
            read_size=read_size,
            drop_last=drop_last,
        )

    def order_working_bytes(self, order: BlockOrder) -> int:
        """Estimate page-cache working bytes for ``datarax`` ``Pipeline`` RAM planning.

        Returns ``0`` for eager in-memory sources (matching ``EagerSource``,
        already resident in process memory) and unindexed streams; returns
        ``buffer_bytes`` over the decoded record size for indexed disk TFRecords.
        """
        store = self._stream.tfrecord_store
        if self._scenarios or store is None or store.total_records == 0:
            return 0
        spec = self.element_spec()
        record_bytes = sum(
            int(np.prod(leaf.shape)) * np.dtype(leaf.dtype).itemsize for leaf in spec.values()
        )
        return buffer_bytes(order, store.total_records, record_bytes)

    def _get_indexed_streaming_records(self, indices: jax.Array) -> dict[str, jax.Array]:
        """Gather indexed TFRecord rows inside ``jax.jit`` via ``io_callback``."""
        spec = self.element_spec()
        keys = tuple(spec.keys())
        dtypes = tuple(jax.dtypes.canonicalize_dtype(np.dtype(spec[k].dtype)) for k in keys)
        result_spec = tuple(
            jax.ShapeDtypeStruct((indices.shape[0], *spec[k].shape), dt)
            for k, dt in zip(keys, dtypes, strict=True)
        )

        def _host_read(idx_array: np.ndarray) -> tuple[np.ndarray, ...]:
            rows = from_words(idx_array)
            columns, _ = self._read_indexed_streaming_rows(rows)
            return tuple(
                np.asarray(columns[k], dtype=dt) for k, dt in zip(keys, dtypes, strict=True)
            )

        raw = io_callback(_host_read, result_spec, indices)
        return {k: jax.lax.stop_gradient(rows) for k, rows in zip(keys, raw, strict=True)}

    def device_columns(self) -> dict[str, jax.Array]:
        """Return a device copy of the stacked in-memory scenario columns for traced gathers.

        Matches :meth:`datarax.sources.MemorySource.device_columns` so callers can pass
        ``columns = source.device_columns()`` into compiled transforms without embedding
        the full dataset as compile-time XLA HLO constants.

        Returns:
            Mapping of numeric scenario column names to device-resident JAX arrays.

        Raises:
            NotImplementedError: If called on a streaming source without in-memory scenarios.
        """
        if not self._scenarios:
            msg = (
                f"{type(self).__name__}.device_columns() requires eager in-memory scenarios; "
                "streaming sources read rows from disk on demand."
            )
            raise NotImplementedError(msg)
        return {
            key_name: jax.device_put(value)
            for key_name, value in self._ensure_indexed_cache().items()
        }

    def _get_indexed_cache_via_callback(self, rows: jax.Array) -> dict[str, jax.Array]:
        """Gather in-memory scenario rows inside ``jax.jit`` without embedding HLO constants."""
        stacked = self._ensure_indexed_cache()
        keys = tuple(stacked.keys())
        dtypes = tuple(jax.dtypes.canonicalize_dtype(np.dtype(stacked[k].dtype)) for k in keys)
        result_spec = tuple(
            jax.ShapeDtypeStruct((rows.shape[0], *stacked[k].shape[1:]), dt)
            for k, dt in zip(keys, dtypes, strict=True)
        )

        def _host_read(row_idx: np.ndarray) -> tuple[np.ndarray, ...]:
            host_idx = np.asarray(row_idx, dtype=np.intp)
            return tuple(
                np.asarray(stacked[k][host_idx], dtype=dt)
                for k, dt in zip(keys, dtypes, strict=True)
            )

        raw = io_callback(_host_read, result_spec, rows)
        return {k: jax.lax.stop_gradient(vals) for k, vals in zip(keys, raw, strict=True)}

    def get_records(
        self,
        indices: jax.Array,
        *,
        columns: Mapping[str, jax.Array] | None = None,
    ) -> dict[str, jax.Array]:
        """Stateless JAX-traceable gather of numeric scenario columns at ``indices``."""
        if self._scenarios:
            rows = low_words(indices, len(self._scenarios))
            if columns is not None:
                return {
                    key_name: jnp.take(value, rows, axis=0) for key_name, value in columns.items()
                }
            if isinstance(rows, Tracer):
                return self._get_indexed_cache_via_callback(rows)
            stacked = self._ensure_indexed_cache()
            host_idx = np.asarray(rows)
            return {key_name: jnp.asarray(value[host_idx]) for key_name, value in stacked.items()}
        if self._stream.tfrecord_store is not None:
            return self._get_indexed_streaming_records(indices)
        raise NotImplementedError(
            f"{type(self).__name__} in unindexed streaming mode does not support traced "
            "get_records(); use Pipeline host iteration via iter_batches()."
        )

    def get_batch_at(
        self,
        start: int | jax.Array,
        size: int,
        key: jax.Array | None = None,
        *,
        columns: Mapping[str, jax.Array] | None = None,
    ) -> dict[str, jax.Array]:
        """Stateless indexed batch access for Pipeline-driven iteration."""
        del key
        if not self.supports_indexed_access():
            raise NotImplementedError(
                f"{type(self).__name__} in streaming mode does not support indexed "
                "batch access; use eager mode or the iterator path."
            )
        total = len(self)
        if total == 0:
            raise ValueError("WODSource is empty; get_batch_at has nothing to serve.")
        indices = resolve_wrapped_indices(start, size, total, key=None)
        return self.get_records(indices, columns=columns)

    def _sample_record_for_spec(self) -> dict[str, Any]:
        """Decode one representative scenario for ``element_spec`` derivation."""
        if self._scenarios:
            return self._scenarios[0]
        store = self._stream.tfrecord_store
        if store is not None:
            if store.total_records == 0:
                raise ValueError("WODSource is empty; element_spec cannot be inferred.")
            raw0 = store.read_payloads(np.asarray([0], dtype=np.int64))[0]
            return self._parse_single_record(raw0, self._features_description())
        if self._stream.tf_dataset:
            first_raw = next(_iter_tfrecord_shards(self._stream.tf_dataset), None)
            if first_raw is None:
                raise ValueError("WODSource is empty; element_spec cannot be inferred.")
            return self._parse_single_record(first_raw, self._features_description())
        if self.config.mode == DatasetMode.STREAMING:
            raise NotImplementedError(
                f"{type(self).__name__} in streaming mode cannot derive element_spec "
                "without TFRecord shards; use eager mode or backed shards."
            )
        raise ValueError("WODSource is empty; element_spec cannot be inferred.")

    def element_spec(self) -> dict[str, jax.ShapeDtypeStruct]:
        """Return cached per-element shape/dtype contract for downstream consumers."""
        if self._stream.cached_element_spec is not None:
            return self._stream.cached_element_spec
        sample = self._sample_record_for_spec()
        spec: dict[str, jax.ShapeDtypeStruct] = device_spec(
            {key: array_to_spec(sample[key]) for key in self._numeric_keys_for(sample)}
        )
        self._stream.cached_element_spec = spec
        return spec

    def get_by_scenario_id(self, scenario_id: str | bytes) -> Element | None:
        """Get scenario by its WOD scenario ID in eager mode."""
        if isinstance(scenario_id, str):
            scenario_id = scenario_id.encode("utf-8")
        for idx, sid in enumerate(self._scenario_ids):
            if sid == scenario_id:
                return self._scenario_to_element(idx, self._scenarios[idx])
        return None

    @property
    def scenario_ids(self) -> list[Any]:
        """Get list of all scenario IDs (eager mode only)."""
        return list(self._scenario_ids)

    def __repr__(self) -> str:
        """String representation."""
        try:
            count: int | str = len(self)
        except TypeError:
            count = "streaming"
        return (
            f"WODSource("
            f"split={self.config.split}, "
            f"mode={self.config.mode}, "
            f"scenarios={count}, "
            f"epoch={self.epoch.get_value()})"
        )
