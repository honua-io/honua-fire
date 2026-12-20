"""Study enrolment tables and population/timing checks (rules R1, R3, R5)."""

from __future__ import annotations

import io
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO

import pyarrow as pa
import pyarrow.parquet as pq

from honua_fire import predictions as _predictions
from honua_fire.claims import CheckResult, CheckStatus
from honua_fire.contract import Contract, TimingMode, canonical_json, cluster_digest, sha256_hex
from honua_fire.predictions import FormatError, PredictionSet, TruthSet

__all__ = [
    "ENROLMENT_SCHEMA",
    "Enrolment",
    "make_enrolment",
    "write_enrolment",
    "read_enrolment",
    "check_population",
    "check_unit_times",
]

ENROLMENT_SCHEMA = "honua.fire.enrolment.v1"
_ID_RE = re.compile(r"[a-z][a-z0-9_]*:\S+")
_COLS = ("unit_id", "cluster_id", "valid_at", "decide_by")
_UTC_TS = pa.timestamp("us", tz="UTC")
_SCHEMA_BYTES = ENROLMENT_SCHEMA.encode("utf-8")
_META = {b"honua.fire.schema": _SCHEMA_BYTES}


def _fmt_utc(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _check_ids(values: Sequence[object], col: str) -> list[str]:
    if not all(isinstance(v, str) and _ID_RE.fullmatch(v) is not None for v in values):
        raise FormatError(f"invalid identifier in {col}")
    return [str(v) for v in values]


def _check_times(vals: Sequence[object], col: str) -> list[datetime]:
    if any(not isinstance(v, datetime) or v.tzinfo is None or v.utcoffset() is None for v in vals):
        raise FormatError(f"timestamp in {col} must be timezone-aware")
    return [v.astimezone(UTC) for v in vals if isinstance(v, datetime)]


def _io_target(path: Path | BinaryIO, mode: str) -> Path | BinaryIO:
    if isinstance(path, Path):
        return path
    check = "readable" if mode == "read" else "writable"
    if isinstance(path, io.TextIOBase) or not callable(getattr(path, mode, None)):
        raise FormatError(f"expected a Path or binary file object, got {type(path).__name__}")
    if callable(getattr(path, check, None)) and not getattr(path, check)():
        raise FormatError(f"binary file object is not {check}")
    return path


def _check_arrow_schema(table: pa.Table) -> None:
    if len(table.column_names) != len(_COLS) or set(table.column_names) != set(_COLS):
        raise FormatError(f"unexpected or duplicate columns: {table.column_names}")
    for name in _COLS:
        ft = table.schema.field(name).type
        if table.column(name).null_count > 0:
            raise FormatError(f"column {name!r} contains null values")
        if name in ("unit_id", "cluster_id"):
            if not pa.types.is_string(ft):
                raise FormatError(f"column {name!r} must have Arrow string type")
        elif not pa.types.is_timestamp(ft) or ft.tz not in ("UTC", "+00:00") or ft.unit != "us":
            raise FormatError(f"column {name!r} must be timestamp[us, UTC]")


@dataclass(frozen=True)
class Enrolment:
    """Frozen study enrolment table (rows sorted by unit_id)."""

    table: pa.Table

    def digest(self) -> str:
        d = self.table.to_pydict()
        u, c, v, dec = d["unit_id"], d["cluster_id"], d["valid_at"], d["decide_by"]
        order = sorted(range(len(u)), key=lambda i: u[i])
        rows = [[u[i], c[i], _fmt_utc(v[i]), _fmt_utc(dec[i])] for i in order]
        doc = {"schema": ENROLMENT_SCHEMA, "columns": list(_COLS), "rows": rows}
        return sha256_hex(canonical_json(doc))


def make_enrolment(columns: Mapping[str, Sequence[object]]) -> Enrolment:
    if not isinstance(columns, Mapping) or set(columns.keys()) != set(_COLS):
        raise FormatError("columns must be a mapping with exact enrolment columns")
    for name in _COLS:
        if isinstance(columns[name], str | bytes) or not isinstance(columns[name], Sequence):
            raise FormatError(f"column {name!r} must be a sequence")
    lengths = {n: len(columns[n]) for n in _COLS}
    if len(set(lengths.values())) != 1 or (count := next(iter(lengths.values()))) == 0:
        raise FormatError(f"columns must have equal non-zero lengths: {lengths}")
    uids = _check_ids(columns["unit_id"], "unit_id")
    cids = _check_ids(columns["cluster_id"], "cluster_id")
    valids = _check_times(columns["valid_at"], "valid_at")
    decides = _check_times(columns["decide_by"], "decide_by")
    if len(set(uids)) != count:
        raise FormatError("duplicate unit_id in enrolment")
    if any(dec > val for dec, val in zip(decides, valids, strict=True)):
        raise FormatError("decide_by must not be later than valid_at")
    order = sorted(range(count), key=lambda i: uids[i])
    specs = ((uids, pa.string()), (cids, pa.string()), (valids, _UTC_TS), (decides, _UTC_TS))
    arrays = [pa.array([vals[i] for i in order], type=atype) for vals, atype in specs]
    fields = [pa.field(n, a.type, nullable=False) for n, a in zip(_COLS, arrays, strict=True)]
    return Enrolment(pa.Table.from_arrays(arrays, schema=pa.schema(fields, metadata=_META)))


def write_enrolment(enrolment: Enrolment, path: Path | BinaryIO) -> None:
    if not isinstance(enrolment, Enrolment):
        raise FormatError(f"expected Enrolment, got {type(enrolment).__name__}")
    pq.write_table(enrolment.table.replace_schema_metadata(_META), _io_target(path, "write"))


def read_enrolment(path: Path | BinaryIO) -> Enrolment:
    target = _io_target(path, "read")
    fh = target.open("rb") if isinstance(target, Path) else None
    try:
        pf = pq.ParquetFile(fh if fh is not None else target)
        if pf.metadata.num_rows > _predictions.MAX_ROWS:
            raise FormatError(
                f"row count {pf.metadata.num_rows} exceeds MAX_ROWS ({_predictions.MAX_ROWS})"
            )
        table = pf.read()
    except (pa.ArrowInvalid, OSError) as exc:
        raise FormatError(f"invalid Parquet file: {exc}") from exc
    finally:
        if fh is not None:
            fh.close()
    if not (meta := table.schema.metadata) or meta.get(b"honua.fire.schema") != _SCHEMA_BYTES:
        raise FormatError("missing or unexpected honua.fire.schema metadata")
    _check_arrow_schema(table)
    return make_enrolment({name: table.column(name).to_pylist() for name in _COLS})


def _req_args(c: object, e: object, p: object, t: object = None) -> None:
    if not (isinstance(c, Contract) and isinstance(e, Enrolment) and isinstance(p, PredictionSet)):
        raise ValueError("invalid argument type")
    if t is not None and not isinstance(t, TruthSet):
        raise ValueError("truth must be a TruthSet or None")


def _unit_map(table: pa.Table) -> dict[str, str]:
    d = table.to_pydict()
    return dict(zip(d["unit_id"], d["cluster_id"], strict=True))


def _result(check: str, fails: list[str]) -> CheckResult:
    st = CheckStatus.FAIL if fails else CheckStatus.PASS
    return CheckResult(check=check, status=st, reason=" ".join(fails))


def _check_unit_set(
    label: str, enr_map: Mapping[str, str], actual: Mapping[str, str], fails: list[str]
) -> None:
    miss, extra = sorted(enr_map.keys() - actual.keys()), sorted(actual.keys() - enr_map.keys())
    if miss or extra:
        ms = f" ({', '.join(miss[:5])})" if miss else ""
        es = f" ({', '.join(extra[:5])})" if extra else ""
        fails.append(f"{label} units: {len(miss)} missing{ms}, {len(extra)} not enrolled{es}.")
    if bad := sorted(u for u, c in actual.items() if u in enr_map and enr_map[u] != c):
        fails.append(f"{label} cluster mismatch for {len(bad)} units ({', '.join(bad[:5])}).")


def check_population(
    contract: Contract, enrolment: Enrolment, predictions: PredictionSet, truth: TruthSet | None
) -> CheckResult:
    _req_args(contract, enrolment, predictions, truth)
    fails: list[str] = []
    if (ed := enrolment.digest()) != contract.split.enrolment_digest:
        fails.append(f"Enrolment digest {ed} != contract {contract.split.enrolment_digest}.")
    enr_map = _unit_map(enrolment.table)
    u_ns, c_ns, c_vals = contract.unit.namespace, contract.cluster.namespace, enr_map.values()
    if bad_u := sorted({u.partition(":")[0] for u in enr_map if u.partition(":")[0] != u_ns}):
        fails.append(f"Unit namespace != {u_ns}: {', '.join(bad_u[:5])}.")
    if bad_c := sorted({c.partition(":")[0] for c in c_vals if c.partition(":")[0] != c_ns}):
        fails.append(f"Cluster namespace != {c_ns}: {', '.join(bad_c[:5])}.")
    if (cd := cluster_digest(c_vals)) != contract.split.scored_clusters_digest:
        fails.append(f"Cluster digest {cd} != contract {contract.split.scored_clusters_digest}.")
    _check_unit_set("Predictions", enr_map, _unit_map(predictions.table), fails)
    if truth is not None:
        _check_unit_set("Truth", enr_map, _unit_map(truth.table), fails)
    return _result("population.complete", fails)


def check_unit_times(
    contract: Contract, enrolment: Enrolment, predictions: PredictionSet
) -> CheckResult:
    _req_args(contract, enrolment, predictions)
    enr = enrolment.table.to_pydict()
    times = {
        u: (v, d) for u, v, d in zip(enr["unit_id"], enr["valid_at"], enr["decide_by"], strict=True)
    }
    pd = predictions.table.to_pydict()
    issued: list[datetime] | None = pd.get("issued_at")
    is_fc = contract.timing.mode == TimingMode.FORECAST
    un, bv, lt = list[str](), list[str](), list[str]()
    for idx, (uid, val) in enumerate(zip(pd["unit_id"], pd["valid_at"], strict=True)):
        if (t := times.get(uid)) is None:
            un.append(uid)
            continue
        if val != t[0]:
            bv.append(uid)
        if is_fc and issued is not None and issued[idx] > t[1]:
            lt.append(uid)
    fails: list[str] = []
    for rows, msg in (
        (un, "for unenrolled units"),
        (bv, "with mismatched valid_at"),
        (lt, "with issued_at after decide_by"),
    ):
        if rows:
            fails.append(f"{len(rows)} rows {msg} ({', '.join(sorted(set(rows))[:5])}).")
    if is_fc and issued is None:
        fails.append("Predictions are missing the issued_at column required in forecast mode.")
    return _result("time.per_unit", fails)
