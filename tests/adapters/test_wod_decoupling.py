"""Tests for zero-TensorFlow core decoupling, optional diffav[wod] converter, and layer contract."""

from __future__ import annotations

import struct
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from substrax.testing import run_python

from diffav.adapters.wod import wod_dict_to_driving_scene_batch
from diffav.core.constants import (
    ROADGRAPH_DIR,
    ROADGRAPH_ID,
    ROADGRAPH_TYPE,
    ROADGRAPH_VALID,
    ROADGRAPH_XYZ,
    SCENARIO_ID,
    STATE_BBOX_YAW,
    STATE_IS_SDC,
    STATE_VALID,
    STATE_X,
)
from diffav.core.scene import CoordinateFrame, DrivingSceneBatch
from diffav.core.types import DatasetMode
from diffav.data.wod_source import WODSource, WODSourceConfig


REPO_ROOT = Path(__file__).resolve().parents[2]
_TIME_SPLITS: dict[str, int] = {"past": 10, "current": 1, "future": 80}
_FLOAT_FIELDS: tuple[str, ...] = (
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
_INT_FIELDS: tuple[str, ...] = ("timestamp_micros", "valid")


def _masked_crc32c(data: bytes) -> int:
    """Compute TFRecord masked Castagnoli CRC32C in pure Python."""
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 if (crc & 1) else 0)
    crc ^= 0xFFFFFFFF
    return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def _varint(value: int) -> bytes:
    """Encode an int64 value as a base-128 protobuf varint."""
    if value < 0:
        value += 1 << 64
    out = bytearray()
    while True:
        to_write = value & 0x7F
        value >>= 7
        if value:
            out.append(to_write | 0x80)
        else:
            out.append(to_write)
            return bytes(out)


def _len_field(field_no: int, payload: bytes) -> bytes:
    """Encode a length-delimited protobuf field."""
    return _varint((field_no << 3) | 2) + _varint(len(payload)) + payload


def _feature_entry(key: str, feat_bytes: bytes) -> bytes:
    """Encode a ``Features.FeatureEntry`` map entry."""
    return _len_field(1, _len_field(1, key.encode("utf-8")) + _len_field(2, feat_bytes))


def _bytes_feature(val: bytes) -> bytes:
    """Encode a single-item ``BytesList`` ``Feature``."""
    return _len_field(1, _len_field(1, val))


def _float_feature(arr: np.ndarray) -> bytes:
    """Encode a packed ``FloatList`` ``Feature``."""
    packed = np.asarray(arr, dtype="<f4").tobytes()
    return _len_field(2, _len_field(1, packed))


def _int64_feature(arr: np.ndarray) -> bytes:
    """Encode a packed ``Int64List`` ``Feature``."""
    flat = np.asarray(arr, dtype=np.int64).reshape(-1)
    packed = b"".join(_varint(int(v)) for v in flat)
    return _len_field(3, _len_field(1, packed))


def _build_temporal_entries(rec_idx: int, max_obj: int) -> list[bytes]:
    """Encode past/current/future state arrays for synthetic record ``rec_idx``."""
    entries: list[bytes] = []
    for split_name, steps in _TIME_SPLITS.items():
        for ff in _FLOAT_FIELDS:
            base = np.zeros((max_obj, steps), dtype=np.float32)
            if ff == "x":
                base[0] = 10.0 * float(rec_idx + 1)
            elif ff == "bbox_yaw":
                base[0] = 3.5
            entries.append(_feature_entry(f"state/{split_name}/{ff}", _float_feature(base)))
        for inf in _INT_FIELDS:
            fill = -1 if inf == "timestamp_micros" else 0
            ibase = np.full((max_obj, steps), fill, dtype=np.int64)
            ibase[0] = 1 if inf == "valid" else np.arange(steps, dtype=np.int64) * 100_000
            entries.append(_feature_entry(f"state/{split_name}/{inf}", _int64_feature(ibase)))
    return entries


def _encode_wod_record(rec_idx: int, *, max_obj: int = 128, max_rg: int = 16) -> bytes:
    """Build one serialized ``Example`` protobuf payload for synthetic record ``rec_idx``."""
    is_sdc = np.zeros((max_obj,), dtype=np.int64)
    is_sdc[0] = 1
    rg_xyz = np.ones((max_rg, 3), dtype=np.float32) * float(rec_idx + 1)
    entries = [
        _feature_entry(SCENARIO_ID, _bytes_feature(f"tf_free_scene_{rec_idx}".encode())),
        _feature_entry(ROADGRAPH_DIR, _float_feature(np.zeros((max_rg, 3), dtype=np.float32))),
        _feature_entry(ROADGRAPH_XYZ, _float_feature(rg_xyz)),
        _feature_entry(ROADGRAPH_ID, _int64_feature(np.zeros((max_rg, 1), dtype=np.int64))),
        _feature_entry(ROADGRAPH_TYPE, _int64_feature(np.ones((max_rg, 1), dtype=np.int64))),
        _feature_entry(ROADGRAPH_VALID, _int64_feature(np.ones((max_rg, 1), dtype=np.int64))),
        _feature_entry("state/id", _float_feature(np.arange(max_obj, dtype=np.float32))),
        _feature_entry("state/type", _float_feature(np.ones((max_obj,), dtype=np.float32))),
        _feature_entry(STATE_IS_SDC, _int64_feature(is_sdc)),
        _feature_entry("state/tracks_to_predict", _int64_feature(is_sdc)),
        _feature_entry(
            "state/objects_of_interest",
            _int64_feature(np.zeros((max_obj,), dtype=np.int64)),
        ),
        *_build_temporal_entries(rec_idx, max_obj),
    ]
    return _len_field(1, b"".join(entries))


def _write_synthetic_wod_tfrecord(tfrecord_path: Path) -> None:
    """Write a two-record CRC32C-framed synthetic WOD Motion TFRecord file."""
    tfrecord_path.parent.mkdir(parents=True, exist_ok=True)
    with tfrecord_path.open("wb") as fh:
        for rec_idx in range(2):
            example_bytes = _encode_wod_record(rec_idx)
            len_bytes = struct.pack("<Q", len(example_bytes))
            fh.write(len_bytes)
            fh.write(struct.pack("<I", _masked_crc32c(len_bytes)))
            fh.write(example_bytes)
            fh.write(struct.pack("<I", _masked_crc32c(example_bytes)))


class TestZeroTensorFlowCoreAndWODAdapter:
    """Core diffav imports and WODSource TFRecord reading require zero TensorFlow."""

    def test_all_core_subpackages_and_tfrecord_reading_succeed_without_tensorflow(
        self, tmp_path: Path
    ) -> None:
        shard_path = tmp_path / "validation" / "part-00000.tfrecord"
        _write_synthetic_wod_tfrecord(shard_path)

        program = f"""
import importlib
import sys

sys.modules["tensorflow"] = None

modules = [
    "diffav",
    "diffav.core",
    "diffav.core.scene",
    "diffav.data",
    "diffav.data.wod_source",
    "diffav.physics",
    "diffav.models",
    "diffav.planners",
    "diffav.occupancy",
    "diffav.sensor",
    "diffav.alignment",
    "diffav.evaluation",
    "diffav.adapters",
    "diffav.adapters.wod",
    "diffav.api",
]
for name in modules:
    importlib.import_module(name)

assert sys.modules.get("tensorflow") is None

from diffav.core.types import DatasetMode
from diffav.data.wod_source import WODSource, WODSourceConfig

eager_cfg = WODSourceConfig(
    wod_path={str(tmp_path)!r},
    split="val",
    mode=DatasetMode.EAGER,
    max_agents=4,
    max_num_rg_points=16,
)
eager_src = WODSource(eager_cfg)
assert len(eager_src) == 2
elem0 = eager_src[0]
assert elem0 is not None
assert eager_src.scenario_id_for(0) == "tf_free_scene_0"
assert elem0.data["state/all/x"].shape == (4, 91)
assert float(elem0.data["state/all/x"][0, 0]) == 10.0

stream_cfg = WODSourceConfig(
    wod_path={str(tmp_path)!r},
    split="val",
    mode=DatasetMode.STREAMING,
    max_agents=4,
    max_num_rg_points=16,
)
stream_src = WODSource(stream_cfg)
streamed = list(stream_src)
assert len(streamed) == 2
assert stream_src.scenario_id_for(1) == "tf_free_scene_1"

try:
    importlib.import_module("diffav.adapters.wod.tf_converter")
except ModuleNotFoundError:
    pass
else:
    raise AssertionError("tf_converter must fail cleanly when tensorflow is absent")
"""
        result = run_python(program, timeout=60.0, cwd=REPO_ROOT)
        assert result.returncode == 0, (
            f"Zero-TF subprocess failed:\n{result.stdout}\n{result.stderr}"
        )

    def test_optional_tf_converter_matches_tf_free_wod_source_exactly(self, tmp_path: Path) -> None:
        pytest.importorskip("tensorflow")
        from diffav.adapters.wod.tf_converter import load_wod_tfrecords_with_tf

        shard_path = tmp_path / "validation" / "part-00000.tfrecord"
        _write_synthetic_wod_tfrecord(shard_path)

        cfg = WODSourceConfig(
            wod_path=str(tmp_path),
            split="val",
            mode=DatasetMode.EAGER,
            max_agents=4,
            max_num_rg_points=16,
        )
        tf_free = WODSource(cfg)
        tf_loaded = load_wod_tfrecords_with_tf(
            [shard_path],
            max_agents=4,
            max_num_rg_points=16,
        )
        assert len(tf_free) == len(tf_loaded) == 2
        for idx in range(2):
            elem = tf_free[idx]
            assert elem is not None
            assert set(elem.data) == set(tf_loaded[idx])
            for key in elem.data:
                if key == SCENARIO_ID:
                    assert list(elem.data[key]) == list(tf_loaded[idx][key])
                elif key == STATE_BBOX_YAW:
                    np.testing.assert_allclose(
                        elem.data[key],
                        tf_loaded[idx][key],
                        rtol=1e-6,
                        atol=1e-6,
                    )
                else:
                    np.testing.assert_array_equal(elem.data[key], tf_loaded[idx][key])

    def test_wod_dict_to_driving_scene_batch_populates_flu_ir(self, tmp_path: Path) -> None:
        shard_path = tmp_path / "validation" / "part-00000.tfrecord"
        _write_synthetic_wod_tfrecord(shard_path)
        src = WODSource(
            WODSourceConfig(
                wod_path=str(tmp_path),
                split="val",
                mode=DatasetMode.EAGER,
                max_agents=4,
                max_num_rg_points=16,
            )
        )
        elem = src[0]
        assert elem is not None
        raw_wod_dict: dict[str, Any] = elem.data
        batch = wod_dict_to_driving_scene_batch(
            raw_wod_dict,
            max_polylines=8,
            max_points_per_polyline=16,
        )
        assert isinstance(batch, DrivingSceneBatch)
        assert batch.frame == CoordinateFrame.FLU
        assert batch.source_dataset == "waymo_open_dataset"
        assert src.scenario_id_for(0) == "tf_free_scene_0"
        assert batch.clock.history_steps == 11
        assert batch.clock.future_steps == 80
        num_agents = raw_wod_dict[STATE_X].shape[0]
        assert batch.agents.kinematics.shape == (num_agents, 91, 11)
        assert batch.agents.dimensions.shape == (num_agents, 3)
        assert batch.agents.masks.step_valid.shape == (num_agents, 91)
        assert bool(batch.agents.is_ego[0])
        expected_valid = np.asarray(raw_wod_dict[STATE_VALID], dtype=bool)
        np.testing.assert_array_equal(
            np.asarray(batch.agents.masks.step_valid),
            expected_valid,
        )

    def test_pyproject_declares_optional_wod_and_layer_plus_forbidden_contracts(self) -> None:
        pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        core_deps = pyproject["project"]["dependencies"]
        assert all(not dep.startswith("tensorflow") for dep in core_deps)

        opt_deps = pyproject["project"]["optional-dependencies"]
        assert "wod" in opt_deps
        assert any(dep.startswith("tensorflow") for dep in opt_deps["wod"])
        assert any(dep.startswith("tf-keras") for dep in opt_deps["wod"])

        contracts = pyproject["tool"]["importlinter"]["contracts"]
        layer_contracts = [c for c in contracts if c["type"] == "layers"]
        forbidden_contracts = [c for c in contracts if c["type"] == "forbidden"]
        assert len(layer_contracts) == 1
        assert len(forbidden_contracts) == 4

        listed_subpackages = {
            token.strip() for layer in layer_contracts[0]["layers"] for token in layer.split("|")
        }
        actual_subpackages = {
            p.parent.name for p in (REPO_ROOT / "src/diffav").glob("*/__init__.py")
        }
        assert listed_subpackages == actual_subpackages

        forbidden_edges = {
            (src_mod, dst_mod)
            for c in forbidden_contracts
            for src_mod in c["source_modules"]
            for dst_mod in c["forbidden_modules"]
        }
        expected_edges = {
            ("diffav.models", "diffav.data"),
            ("diffav.planners", "diffav.data"),
            ("diffav.planners", "diffav.models"),
            ("diffav.planners", "diffav.occupancy"),
            ("diffav.planners", "diffav.sensor"),
            ("diffav.alignment", "diffav.data"),
            ("diffav.evaluation", "diffav.data"),
            ("diffav.evaluation", "diffav.models"),
            ("diffav.evaluation", "diffav.occupancy"),
            ("diffav.evaluation", "diffav.sensor"),
        }
        assert expected_edges <= forbidden_edges

    def test_tensorflow_coexists_with_diffav_imports_in_subprocess(self) -> None:
        pytest.importorskip("tensorflow")
        completed = run_python(
            (
                "import tensorflow; "
                "import diffav.occupancy; "
                "import diffav.sensor; "
                "import diffav.adapters.wod.tf_converter"
            ),
            timeout=60.0,
            cwd=REPO_ROOT,
        )
        assert completed.returncode == 0, completed.stderr
