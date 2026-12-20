"""PredictionSet and TruthSet Parquet seam and alignment."""

from __future__ import annotations

import io
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import BinaryIO

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from honua_fire.contract import canonical_json, sha256_hex

__all__ = [
    "MAX_ROWS",
    "PREDICTIONS_SCHEMA",
    "TRUTH_SCHEMA",
    "FormatError",
    "PredictionSet",
    "TruthSet",
    "Aligned",
    "make_predictions",
    "make_truth",
    "write_predictions",
    "read_predictions",
    "write_truth",
    "read_truth",
    "align",
]

MAX_ROWS = 5_000_000
PREDICTIONS_SCHEMA = "honua.fire.predictions.v1"
TRUTH_SCHEMA = "honua.fire.truth.v1"

_ID_RE = re.compile(r"[a-z][a-z0-9_]*:\S+")
_PRED_BASE_COLS = ("unit_id", "cluster_id", "arm", "valid_at", "prediction")
_TRUTH_COLS = ("unit_id", "cluster_id", "truth")
_UTC_TS = pa.timestamp("us", tz="UTC")
_PRED_TYPES = {
    "unit_id": "str",
    "cluster_id": "str",
    "arm": "str",
    "valid_at": "ts",
    "prediction": "f64",
}
_TRUTH_TYPES = {"unit_id": "str", "cluster_id": "str", "truth": "f64"}


class FormatError(ValueError):
    """Raised when predictions, truth, or alignment inputs violate the seam format."""


def _fmt_utc(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _req_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise FormatError(f"{label} must be a non-empty string")
    return value


def _req_bool(value: object, label: str) -> bool:
    if not isinstance(value, bool):
        raise FormatError(f"{label} must be a boolean")
    return value


def _check_ids(values: Sequence[object], col: str) -> list[str]:
    out: list[str] = []
    for item in values:
        if not isinstance(item, str) or _ID_RE.fullmatch(item) is None:
            raise FormatError(f"invalid identifier in {col}: {item!r}")
        out.append(item)
    return out


def _check_floats(values: Sequence[object], col: str) -> list[float]:
    out: list[float] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, int | float | np.integer | np.floating):
            raise FormatError(f"non-numeric value in {col}: {item!r}")
        val = float(item)
        if not math.isfinite(val):
            raise FormatError(f"non-finite value in {col}: {item!r}")
        out.append(val)
    return out


def _check_times(values: Sequence[object], col: str) -> list[datetime]:
    out: list[datetime] = []
    for item in values:
        if not isinstance(item, datetime) or item.tzinfo is None or item.utcoffset() is None:
            raise FormatError(f"timestamp in {col} must be a timezone-aware datetime")
        out.append(item.astimezone(UTC))
    return out


def _check_lengths(columns: Mapping[str, Sequence[object]], names: Sequence[str]) -> int:
    if any(isinstance(columns[name], str | bytes) for name in names):
        raise FormatError("column values must be sequences, not strings or bytes")
    lengths = {name: len(columns[name]) for name in names}
    if len(set(lengths.values())) != 1:
        raise FormatError(f"columns have mismatched lengths: {lengths}")
    count = next(iter(lengths.values()))
    if count == 0:
        raise FormatError("table must contain at least one row")
    return count


def _check_pred_consistency(unit_ids: list[str], cluster_ids: list[str], arms: list[str]) -> None:
    seen_pairs: set[tuple[str, str]] = set()
    unit_cluster: dict[str, str] = {}
    arm_units: dict[str, set[str]] = {}
    for uid, cid, arm in zip(unit_ids, cluster_ids, arms, strict=True):
        if (arm, uid) in seen_pairs:
            raise FormatError(f"duplicate (arm, unit_id) pair: {(arm, uid)!r}")
        seen_pairs.add((arm, uid))
        if unit_cluster.setdefault(uid, cid) != cid:
            raise FormatError(f"unit {uid!r} has conflicting cluster ids")
        arm_units.setdefault(arm, set()).add(uid)
    it = iter(arm_units.values())
    ref = next(it)
    if any(units != ref for units in it):
        raise FormatError("all arms in a PredictionSet must cover the exact same unit set")


def _encode_meta(schema: str, units: str, synth: bool, key: str, val: str) -> dict[bytes, bytes]:
    return {
        b"honua.fire.schema": schema.encode("utf-8"),
        b"honua.fire.units": units.encode("utf-8"),
        b"honua.fire.synthetic": b"true" if synth else b"false",
        key.encode("utf-8"): val.encode("utf-8"),
    }


def _decode_meta(
    meta: Mapping[bytes, bytes] | None, expected_schema: str, extra_key: str
) -> tuple[str, bool, str]:
    if not meta:
        raise FormatError("missing required Parquet metadata")
    decoded: dict[str, str] = {}
    for key in ("honua.fire.schema", "honua.fire.units", "honua.fire.synthetic", extra_key):
        raw = meta.get(key.encode("utf-8"))
        if raw is None:
            raise FormatError(f"missing required metadata key: {key}")
        try:
            decoded[key] = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise FormatError(f"metadata key {key} is not valid UTF-8") from exc
    if decoded["honua.fire.schema"] != expected_schema:
        raise FormatError(f"unexpected schema metadata: {decoded['honua.fire.schema']!r}")
    synth_str = decoded["honua.fire.synthetic"]
    if synth_str not in ("true", "false"):
        raise FormatError(f"honua.fire.synthetic must be 'true' or 'false', got {synth_str!r}")
    return decoded["honua.fire.units"], synth_str == "true", decoded[extra_key]


def _check_arrow_schema(table: pa.Table, expected: Mapping[str, str]) -> None:
    if set(table.column_names) != set(expected):
        raise FormatError(f"unexpected columns: {table.column_names}")
    for name, kind in expected.items():
        ftype = table.schema.field(name).type
        if table.column(name).null_count > 0:
            raise FormatError(f"column {name!r} contains null values")
        if kind == "str" and not pa.types.is_string(ftype):
            raise FormatError(f"column {name!r} must have Arrow string type")
        if kind == "f64" and not pa.types.is_float64(ftype):
            raise FormatError(f"column {name!r} must have Arrow float64 type")
        if kind == "ts":
            if not pa.types.is_timestamp(ftype) or ftype.tz is None:
                raise FormatError(f"column {name!r} must be a timezone-aware timestamp")
            if ftype.unit != "us" or ftype.tz not in ("UTC", "+00:00"):
                raise FormatError(f"column {name!r} must be timestamp[us, UTC]")


def _io_target(path: Path | BinaryIO, mode: str) -> Path | BinaryIO:
    if isinstance(path, Path):
        return path
    check = "readable" if mode == "read" else "writable"
    if isinstance(path, io.TextIOBase) or not callable(getattr(path, mode, None)):
        raise FormatError(f"expected a Path or binary file object, got {type(path).__name__}")
    if callable(getattr(path, check, None)) and not getattr(path, check)():
        raise FormatError(f"binary file object is not {check}")
    return path


def _read_parquet(
    path: Path | BinaryIO, schema: str, extra_key: str, expected: Mapping[str, str]
) -> tuple[dict[str, list[object]], str, bool, str]:
    target = _io_target(path, "read")
    try:
        pf = pq.ParquetFile(target)
        if pf.metadata.num_rows > MAX_ROWS:
            raise FormatError(f"row count {pf.metadata.num_rows} exceeds MAX_ROWS ({MAX_ROWS})")
        table = pf.read()
    except (pa.ArrowInvalid, OSError) as exc:
        if isinstance(exc, OSError) and isinstance(target, Path):
            if not target.exists() or target.is_dir():
                raise
        raise FormatError(f"invalid Parquet file: {exc}") from exc
    units, synth, extra = _decode_meta(table.schema.metadata, schema, extra_key)
    types = dict(expected)
    if schema == PREDICTIONS_SCHEMA and "issued_at" in table.column_names:
        types["issued_at"] = "ts"
    _check_arrow_schema(table, types)
    return {name: table.column(name).to_pylist() for name in types}, units, synth, extra


def _build_table(
    names: Sequence[str], arrays: Sequence[pa.Array], meta: dict[bytes, bytes]
) -> pa.Table:
    fields = [pa.field(n, a.type, nullable=False) for n, a in zip(names, arrays, strict=True)]
    return pa.Table.from_arrays(list(arrays), schema=pa.schema(fields, metadata=meta))


@dataclass(frozen=True)
class PredictionSet:
    table: pa.Table
    units: str
    synthetic: bool
    run_id: str

    @property
    def arms(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.table.column("arm").to_pylist())))

    def digest(self) -> str:
        data = self.table.to_pydict()
        has_issued = "issued_at" in data
        cols = list(_PRED_BASE_COLS) + (["issued_at"] if has_issued else [])
        uids, cids, arms = data["unit_id"], data["cluster_id"], data["arm"]
        valids, preds = data["valid_at"], data["prediction"]
        issued = data["issued_at"] if has_issued else None
        order = sorted(range(len(uids)), key=lambda i: (arms[i], uids[i]))
        rows = [
            [uids[i], cids[i], arms[i], _fmt_utc(valids[i]), preds[i]]
            + ([_fmt_utc(issued[i])] if issued is not None else [])
            for i in order
        ]
        doc = {
            "schema": PREDICTIONS_SCHEMA,
            "units": self.units,
            "synthetic": self.synthetic,
            "run_id": self.run_id,
            "columns": cols,
            "rows": rows,
        }
        return sha256_hex(canonical_json(doc))


@dataclass(frozen=True)
class TruthSet:
    table: pa.Table
    units: str
    synthetic: bool
    label_version: str

    def digest(self) -> str:
        data = self.table.to_pydict()
        uids, cids, truths = data["unit_id"], data["cluster_id"], data["truth"]
        order = sorted(range(len(uids)), key=lambda i: uids[i])
        doc = {
            "schema": TRUTH_SCHEMA,
            "units": self.units,
            "synthetic": self.synthetic,
            "label_version": self.label_version,
            "columns": list(_TRUTH_COLS),
            "rows": [[uids[i], cids[i], truths[i]] for i in order],
        }
        return sha256_hex(canonical_json(doc))


@dataclass(frozen=True)
class Aligned:
    unit_id: tuple[str, ...]
    cluster_id: tuple[str, ...]
    truth: NDArray[np.float64]
    predictions: Mapping[str, NDArray[np.float64]]
    units: str
    synthetic: bool


def make_predictions(
    columns: Mapping[str, Sequence[object]], *, units: str, synthetic: bool, run_id: str
) -> PredictionSet:
    units_ok = _req_text(units, "units")
    synth_ok = _req_bool(synthetic, "synthetic")
    run_ok = _req_text(run_id, "run_id")
    has_issued = "issued_at" in columns
    col_order = list(_PRED_BASE_COLS) + (["issued_at"] if has_issued else [])
    if set(columns.keys()) != set(col_order):
        raise FormatError(f"invalid prediction columns: {sorted(columns.keys())}")
    count = _check_lengths(columns, col_order)
    uids = _check_ids(columns["unit_id"], "unit_id")
    cids = _check_ids(columns["cluster_id"], "cluster_id")
    arms = [_req_text(item, "arm") for item in columns["arm"]]
    valids = _check_times(columns["valid_at"], "valid_at")
    preds = _check_floats(columns["prediction"], "prediction")
    issued = _check_times(columns["issued_at"], "issued_at") if has_issued else None
    if issued is not None and any(iss > val for iss, val in zip(issued, valids, strict=True)):
        raise FormatError("issued_at must not be later than valid_at")
    _check_pred_consistency(uids, cids, arms)
    order = sorted(range(count), key=lambda i: (arms[i], uids[i]))
    arrays: list[pa.Array] = [
        pa.array([uids[i] for i in order], type=pa.string()),
        pa.array([cids[i] for i in order], type=pa.string()),
        pa.array([arms[i] for i in order], type=pa.string()),
        pa.array([valids[i] for i in order], type=_UTC_TS),
        pa.array([preds[i] for i in order], type=pa.float64()),
    ]
    if issued is not None:
        arrays.append(pa.array([issued[i] for i in order], type=_UTC_TS))
    meta = _encode_meta(PREDICTIONS_SCHEMA, units_ok, synth_ok, "honua.fire.run_id", run_ok)
    return PredictionSet(_build_table(col_order, arrays, meta), units_ok, synth_ok, run_ok)


def make_truth(
    columns: Mapping[str, Sequence[object]], *, units: str, synthetic: bool, label_version: str
) -> TruthSet:
    units_ok = _req_text(units, "units")
    synth_ok = _req_bool(synthetic, "synthetic")
    ver_ok = _req_text(label_version, "label_version")
    if set(columns.keys()) != set(_TRUTH_COLS):
        raise FormatError(f"invalid truth columns: {sorted(columns.keys())}")
    count = _check_lengths(columns, _TRUTH_COLS)
    uids = _check_ids(columns["unit_id"], "unit_id")
    cids = _check_ids(columns["cluster_id"], "cluster_id")
    truths = _check_floats(columns["truth"], "truth")
    if len(set(uids)) != count:
        raise FormatError("duplicate unit_id in truth")
    order = sorted(range(count), key=lambda i: uids[i])
    arrays: list[pa.Array] = [
        pa.array([uids[i] for i in order], type=pa.string()),
        pa.array([cids[i] for i in order], type=pa.string()),
        pa.array([truths[i] for i in order], type=pa.float64()),
    ]
    meta = _encode_meta(TRUTH_SCHEMA, units_ok, synth_ok, "honua.fire.label_version", ver_ok)
    return TruthSet(_build_table(_TRUTH_COLS, arrays, meta), units_ok, synth_ok, ver_ok)


def write_predictions(predictions: PredictionSet, path: Path | BinaryIO) -> None:
    p = predictions
    meta = _encode_meta(PREDICTIONS_SCHEMA, p.units, p.synthetic, "honua.fire.run_id", p.run_id)
    pq.write_table(p.table.replace_schema_metadata(meta), _io_target(path, "write"))


def read_predictions(path: Path | BinaryIO) -> PredictionSet:
    cols, u, s, r = _read_parquet(path, PREDICTIONS_SCHEMA, "honua.fire.run_id", _PRED_TYPES)
    return make_predictions(cols, units=u, synthetic=s, run_id=r)


def write_truth(truth: TruthSet, path: Path | BinaryIO) -> None:
    k = "honua.fire.label_version"
    meta = _encode_meta(TRUTH_SCHEMA, truth.units, truth.synthetic, k, truth.label_version)
    pq.write_table(truth.table.replace_schema_metadata(meta), _io_target(path, "write"))


def read_truth(path: Path | BinaryIO) -> TruthSet:
    cols, u, s, v = _read_parquet(path, TRUTH_SCHEMA, "honua.fire.label_version", _TRUTH_TYPES)
    return make_truth(cols, units=u, synthetic=s, label_version=v)


def align(predictions: PredictionSet, truth: TruthSet, arms: Sequence[str]) -> Aligned:
    arm_list = list(arms)
    if not arm_list or len(set(arm_list)) != len(arm_list):
        raise FormatError("arms must be non-empty and unique")
    if predictions.units != truth.units:
        raise FormatError(f"units mismatch: {predictions.units!r} vs {truth.units!r}")
    if missing := [arm for arm in arm_list if arm not in set(predictions.arms)]:
        raise FormatError(f"requested arms missing from predictions: {missing}")
    t_data = truth.table.to_pydict()
    t_uids, t_cids = tuple(t_data["unit_id"]), tuple(t_data["cluster_id"])
    t_map = dict(zip(t_uids, t_cids, strict=True))
    by_arm: dict[str, dict[str, float]] = {arm: {} for arm in arm_list}
    p_data = predictions.table.to_pydict()
    for uid, cid, arm, val in zip(
        p_data["unit_id"], p_data["cluster_id"], p_data["arm"], p_data["prediction"], strict=True
    ):
        if arm not in by_arm:
            continue
        if uid not in t_map:
            raise FormatError(f"prediction unit {uid!r} not present in truth")
        if t_map[uid] != cid:
            raise FormatError(f"cluster mismatch for unit {uid!r}")
        by_arm[arm][uid] = val
    pred_arrays: dict[str, NDArray[np.float64]] = {}
    for arm in arm_list:
        if len(by_arm[arm]) != len(t_uids):
            raise FormatError(f"arm {arm!r} does not cover the exact truth unit set")
        arr = np.array([by_arm[arm][uid] for uid in t_uids], dtype=np.float64)
        arr.flags.writeable = False
        pred_arrays[arm] = arr
    truth_arr = np.array(t_data["truth"], dtype=np.float64)
    truth_arr.flags.writeable = False
    synth = predictions.synthetic or truth.synthetic
    return Aligned(t_uids, t_cids, truth_arr, MappingProxyType(pred_arrays), truth.units, synth)
