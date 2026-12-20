"""Tests for study enrolment tables, population completeness, and per-unit timing (R1, R3)."""

from __future__ import annotations

import hashlib
import io
import json
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from prior_helper import example_prior_work

from honua_fire.claims import CheckStatus
from honua_fire.contract import (
    SCHEMA_VERSION,
    Arms,
    Contract,
    Decision,
    Entity,
    Inference,
    Metric,
    MetricSpec,
    Rule,
    Shape,
    Split,
    SplitKind,
    Status,
    Timing,
    TimingMode,
    cluster_digest,
)
from honua_fire.enrolment import (
    ENROLMENT_SCHEMA,
    Enrolment,
    check_population,
    check_unit_times,
    make_enrolment,
    read_enrolment,
    write_enrolment,
)
from honua_fire.predictions import FormatError, make_predictions, make_truth

_VALID = datetime(2026, 7, 1, 18, 0, 0, tzinfo=UTC)
_DECIDE = datetime(2026, 7, 1, 12, 0, 0, tzinfo=UTC)


def _hand_enrolment_digest(rows: list[list[str]]) -> str:
    doc = {
        "schema": "honua.fire.enrolment.v1",
        "columns": ["unit_id", "cluster_id", "valid_at", "decide_by"],
        "rows": sorted(rows, key=lambda r: r[0]),
    }
    raw = json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _base_enrolment(n_units: int = 6) -> Enrolment:
    return make_enrolment(
        {
            "unit_id": [f"raws:u{i:02d}" for i in range(n_units)],
            "cluster_id": [f"fire:c{i:02d}" for i in range(n_units)],
            "valid_at": [_VALID + timedelta(hours=i) for i in range(n_units)],
            "decide_by": [_DECIDE + timedelta(hours=i) for i in range(n_units)],
        }
    )


def _make_contract(
    enrolment: Enrolment,
    *,
    mode: TimingMode = TimingMode.FORECAST,
    unit_ns: str = "raws",
    cluster_ns: str = "fire",
    enrolment_digest: str | None = None,
    scored_clusters_digest: str | None = None,
) -> Contract:
    cids = enrolment.table.column("cluster_id").to_pylist()
    return Contract(
        schema_version=SCHEMA_VERSION,
        prior_work=example_prior_work(),
        contract_id="ctr-enr",
        study_id="study-enr",
        question="Does cand reduce error on enrolled units?",
        unit=Entity(namespace=unit_ns, description="station-hour"),
        cluster=Entity(namespace=cluster_ns, description="wildfire episode"),
        arms=Arms(candidate="cand", baseline="base"),
        metric=MetricSpec(name=Metric.MAE, units="pct"),
        decision=Decision(rule=Rule.DIRECTIONAL, minimum_meaningful_effect=0.1),
        inference=Inference(alpha=0.05, family_size=1, min_clusters=6, null_shape=Shape.NORMAL),
        timing=Timing(mode=mode),
        split=Split(
            kind=SplitKind.HOLDOUT,
            scored_clusters_digest=(
                scored_clusters_digest
                if scored_clusters_digest is not None
                else cluster_digest(cids)
            ),
            enrolment_digest=(
                enrolment_digest if enrolment_digest is not None else enrolment.digest()
            ),
        ),
        status=Status.CONFIRMATORY,
    )


def _preds_for(
    enrolment: Enrolment,
    *,
    arms: tuple[str, ...] = ("cand", "base"),
    with_issued: bool = True,
    issued_shift: timedelta = timedelta(0),
    valid_shift: timedelta = timedelta(0),
) -> Any:
    d = enrolment.table.to_pydict()
    uids: list[str] = d["unit_id"]
    cids: list[str] = d["cluster_id"]
    valids: list[datetime] = d["valid_at"]
    decides: list[datetime] = d["decide_by"]
    cols: dict[str, Any] = {
        "unit_id": uids * len(arms),
        "cluster_id": cids * len(arms),
        "arm": [arm for arm in arms for _ in uids],
        "valid_at": [v + valid_shift for _ in arms for v in valids],
        "prediction": [float(i + a_idx) for a_idx in range(len(arms)) for i in range(len(uids))],
    }
    if with_issued:
        cols["issued_at"] = [dec + issued_shift for _ in arms for dec in decides]
    return make_predictions(cols, units="pct", synthetic=False, run_id="run-enr")


def _truth_for(enrolment: Enrolment) -> Any:
    d = enrolment.table.to_pydict()
    return make_truth(
        {
            "unit_id": d["unit_id"],
            "cluster_id": d["cluster_id"],
            "truth": [float(i) for i in range(len(d["unit_id"]))],
        },
        units="pct",
        synthetic=False,
        label_version="lbl-v1",
    )


def test_enrolment_roundtrip_path_bytesio_hand_digest_and_order_invariance(tmp_path: Path) -> None:
    """R1: Enrolment roundtrips via Path and BytesIO and matches hand-computed order-free digest."""
    assert ENROLMENT_SCHEMA == "honua.fire.enrolment.v1"
    tz_plus2 = timezone(timedelta(hours=2))
    v0 = datetime(2026, 7, 1, 20, 0, 0, 123456, tzinfo=tz_plus2)  # 18:00:00.123456Z
    d0 = datetime(2026, 7, 1, 14, 0, 0, 654321, tzinfo=tz_plus2)  # 12:00:00.654321Z
    v1 = datetime(2026, 7, 2, 18, 0, 0, 0, tzinfo=UTC)
    d1 = v1  # decide_by == valid_at is allowed

    enr_a = make_enrolment(
        {
            "unit_id": ["raws:u2", "raws:u1"],
            "cluster_id": ["fire:c2", "fire:c1"],
            "valid_at": [v1, v0],
            "decide_by": [d1, d0],
        }
    )
    enr_b = make_enrolment(
        {
            "unit_id": ["raws:u1", "raws:u2"],
            "cluster_id": ["fire:c1", "fire:c2"],
            "valid_at": [v0.astimezone(UTC), v1],
            "decide_by": [d0.astimezone(UTC), d1],
        }
    )
    assert enr_a.table.column("unit_id").to_pylist() == ["raws:u1", "raws:u2"]
    assert enr_a.digest() == enr_b.digest()

    expected_digest = _hand_enrolment_digest(
        [
            ["raws:u1", "fire:c1", "2026-07-01T18:00:00.123456Z", "2026-07-01T12:00:00.654321Z"],
            ["raws:u2", "fire:c2", "2026-07-02T18:00:00.000000Z", "2026-07-02T18:00:00.000000Z"],
        ]
    )
    assert enr_a.digest() == expected_digest

    # Roundtrip via Path
    out_path = tmp_path / "enrolment.parquet"
    write_enrolment(enr_a, out_path)
    loaded_path = read_enrolment(out_path)
    assert loaded_path.digest() == expected_digest
    assert loaded_path.table.to_pydict() == enr_a.table.to_pydict()

    # Roundtrip via io.BytesIO
    buf = io.BytesIO()
    write_enrolment(enr_a, buf)
    buf.seek(0)
    loaded_buf = read_enrolment(buf)
    assert loaded_buf.digest() == expected_digest
    assert loaded_buf.table.to_pydict() == enr_a.table.to_pydict()

    # Parquet file spelling timezone as +00:00 is accepted on read
    ts_plus0 = pa.timestamp("us", tz="+00:00")
    t_plus0 = pa.Table.from_arrays(
        [
            pa.array(["raws:u1"], type=pa.string()),
            pa.array(["fire:c1"], type=pa.string()),
            pa.array([v0.astimezone(UTC)], type=ts_plus0),
            pa.array([d0.astimezone(UTC)], type=ts_plus0),
        ],
        schema=pa.schema(
            [
                pa.field("unit_id", pa.string(), nullable=False),
                pa.field("cluster_id", pa.string(), nullable=False),
                pa.field("valid_at", ts_plus0, nullable=False),
                pa.field("decide_by", ts_plus0, nullable=False),
            ],
            metadata={b"honua.fire.schema": b"honua.fire.enrolment.v1"},
        ),
    )
    p_plus0 = tmp_path / "plus0.parquet"
    pq.write_table(t_plus0, p_plus0)
    assert read_enrolment(p_plus0).table.column("unit_id").to_pylist() == ["raws:u1"]


def test_enrolment_format_refusals_make_write_and_read(tmp_path: Path) -> None:
    """R1: Enrolment make, write, and read raise FormatError on every invalid format condition."""
    good = {
        "unit_id": ["raws:u1"],
        "cluster_id": ["fire:c1"],
        "valid_at": [_VALID],
        "decide_by": [_DECIDE],
    }

    # make_enrolment refusals
    bad_column_cases: list[Any] = [
        "not-a-mapping",
        {"unit_id": ["raws:u1"], "cluster_id": ["fire:c1"], "valid_at": [_VALID]},  # missing col
        {**good, "extra": [1]},  # unknown col
        {**good, "unit_id": "raws:u1"},  # str instead of sequence
        {**good, "unit_id": b"raws:u1"},  # bytes instead of sequence
        {**good, "unit_id": 123},  # non-sequence
        {**good, "cluster_id": ["fire:c1", "fire:c2"]},  # mismatched lengths
        {"unit_id": [], "cluster_id": [], "valid_at": [], "decide_by": []},  # 0 rows
        {**good, "unit_id": ["BadNs:u1"]},  # invalid namespace
        {**good, "unit_id": ["raws:"]},  # empty local id
        {**good, "unit_id": ["raws:has space"]},  # whitespace in id
        {**good, "unit_id": [123]},  # non-str id
        {**good, "cluster_id": ["no_colon"]},  # missing colon
        {**good, "valid_at": [datetime(2026, 7, 1, 18, 0)]},  # naive valid_at
        {**good, "decide_by": [datetime(2026, 7, 1, 12, 0)]},  # naive decide_by
        {**good, "valid_at": ["2026-07-01T18:00:00Z"]},  # str instead of datetime
        {
            "unit_id": ["raws:u1", "raws:u1"],
            "cluster_id": ["fire:c1", "fire:c1"],
            "valid_at": [_VALID, _VALID],
            "decide_by": [_DECIDE, _DECIDE],
        },  # duplicate unit_id
        {**good, "decide_by": [_VALID + timedelta(microseconds=1)]},  # decide_by > valid_at
    ]
    for bad in bad_column_cases:
        with pytest.raises(FormatError):
            make_enrolment(bad)

    # write_enrolment & read_enrolment target refusals
    enr = make_enrolment(good)
    with pytest.raises(FormatError):
        write_enrolment("not-an-enrolment", tmp_path / "x.parquet")  # type: ignore[arg-type]
    with pytest.raises(FormatError):
        write_enrolment(enr, str(tmp_path / "x.parquet"))  # type: ignore[arg-type]
    with pytest.raises(FormatError):
        write_enrolment(enr, io.StringIO())  # type: ignore[arg-type]
    with pytest.raises(FormatError):
        read_enrolment(str(tmp_path / "x.parquet"))  # type: ignore[arg-type]
    with pytest.raises(FormatError):
        read_enrolment(io.StringIO())  # type: ignore[arg-type]

    # Missing file and directory raise OSError
    with pytest.raises(OSError):
        read_enrolment(tmp_path / "missing.parquet")
    with pytest.raises(OSError):
        read_enrolment(tmp_path)

    # Non-writable / non-readable binary file objects raise FormatError
    ro_path = tmp_path / "ro.parquet"
    write_enrolment(enr, ro_path)
    with ro_path.open("rb") as ro_fh, pytest.raises(FormatError):
        write_enrolment(enr, ro_fh)
    wo_path = tmp_path / "wo.parquet"
    with wo_path.open("wb") as wo_fh, pytest.raises(FormatError):
        read_enrolment(wo_fh)

    # Corrupt / non-Parquet file
    corrupt = tmp_path / "corrupt.parquet"
    corrupt.write_bytes(b"not a parquet file")
    with pytest.raises(FormatError):
        read_enrolment(corrupt)
    with pytest.raises(FormatError):
        read_enrolment(io.BytesIO(b"not a parquet file"))

    # Missing metadata, wrong schema metadata, non-UTF-8 metadata
    base_tbl = enr.table
    for name, meta in (
        ("no_meta.parquet", None),
        ("wrong_schema.parquet", {b"honua.fire.schema": b"honua.fire.enrolment.v2"}),
        ("bad_utf8.parquet", {b"honua.fire.schema": b"\xff\xfe"}),
    ):
        p = tmp_path / name
        pq.write_table(base_tbl.replace_schema_metadata(meta), p)
        with pytest.raises(FormatError):
            read_enrolment(p)

    # Duplicate columns, null values, wrong Arrow types, wrong tz, wrong unit
    ts_utc = pa.timestamp("us", tz="UTC")
    meta_ok = {b"honua.fire.schema": b"honua.fire.enrolment.v1"}
    bad_tables: list[tuple[str, pa.Table]] = [
        (
            "dup_col.parquet",
            pa.Table.from_arrays(
                [
                    pa.array(["raws:u1"], type=pa.string()),
                    pa.array(["raws:u1"], type=pa.string()),
                    pa.array(["fire:c1"], type=pa.string()),
                    pa.array([_VALID], type=ts_utc),
                    pa.array([_DECIDE], type=ts_utc),
                ],
                schema=pa.schema(
                    [
                        pa.field("unit_id", pa.string()),
                        pa.field("unit_id", pa.string()),
                        pa.field("cluster_id", pa.string()),
                        pa.field("valid_at", ts_utc),
                        pa.field("decide_by", ts_utc),
                    ],
                    metadata=meta_ok,
                ),
            ),
        ),
        (
            "null_val.parquet",
            pa.Table.from_arrays(
                [
                    pa.array([None], type=pa.string()),
                    pa.array(["fire:c1"], type=pa.string()),
                    pa.array([_VALID], type=ts_utc),
                    pa.array([_DECIDE], type=ts_utc),
                ],
                schema=pa.schema(
                    [
                        pa.field("unit_id", pa.string()),
                        pa.field("cluster_id", pa.string()),
                        pa.field("valid_at", ts_utc),
                        pa.field("decide_by", ts_utc),
                    ],
                    metadata=meta_ok,
                ),
            ),
        ),
        (
            "int_col.parquet",
            pa.Table.from_arrays(
                [
                    pa.array([1], type=pa.int64()),
                    pa.array(["fire:c1"], type=pa.string()),
                    pa.array([_VALID], type=ts_utc),
                    pa.array([_DECIDE], type=ts_utc),
                ],
                schema=pa.schema(
                    [
                        pa.field("unit_id", pa.int64()),
                        pa.field("cluster_id", pa.string()),
                        pa.field("valid_at", ts_utc),
                        pa.field("decide_by", ts_utc),
                    ],
                    metadata=meta_ok,
                ),
            ),
        ),
        (
            "wrong_tz.parquet",
            pa.Table.from_arrays(
                [
                    pa.array(["raws:u1"], type=pa.string()),
                    pa.array(["fire:c1"], type=pa.string()),
                    pa.array([_VALID], type=pa.timestamp("us", tz="America/Los_Angeles")),
                    pa.array([_DECIDE], type=ts_utc),
                ],
                schema=pa.schema(
                    [
                        pa.field("unit_id", pa.string()),
                        pa.field("cluster_id", pa.string()),
                        pa.field("valid_at", pa.timestamp("us", tz="America/Los_Angeles")),
                        pa.field("decide_by", ts_utc),
                    ],
                    metadata=meta_ok,
                ),
            ),
        ),
        (
            "ms_unit.parquet",
            pa.Table.from_arrays(
                [
                    pa.array(["raws:u1"], type=pa.string()),
                    pa.array(["fire:c1"], type=pa.string()),
                    pa.array([_VALID], type=pa.timestamp("ms", tz="UTC")),
                    pa.array([_DECIDE], type=ts_utc),
                ],
                schema=pa.schema(
                    [
                        pa.field("unit_id", pa.string()),
                        pa.field("cluster_id", pa.string()),
                        pa.field("valid_at", pa.timestamp("ms", tz="UTC")),
                        pa.field("decide_by", ts_utc),
                    ],
                    metadata=meta_ok,
                ),
            ),
        ),
        (
            "naive_ts.parquet",
            pa.Table.from_arrays(
                [
                    pa.array(["raws:u1"], type=pa.string()),
                    pa.array(["fire:c1"], type=pa.string()),
                    pa.array([datetime(2026, 7, 1, 18, 0)], type=pa.timestamp("us")),
                    pa.array([_DECIDE], type=ts_utc),
                ],
                schema=pa.schema(
                    [
                        pa.field("unit_id", pa.string()),
                        pa.field("cluster_id", pa.string()),
                        pa.field("valid_at", pa.timestamp("us")),
                        pa.field("decide_by", ts_utc),
                    ],
                    metadata=meta_ok,
                ),
            ),
        ),
    ]
    for name, tbl in bad_tables:
        p = tmp_path / name
        pq.write_table(tbl, p)
        with pytest.raises(FormatError):
            read_enrolment(p)


def test_check_population_pass_and_each_of_six_findings_alone() -> None:
    """R1: check_population passes cleanly with or without truth and isolates all six findings."""
    enr = _base_enrolment(6)
    ctr = _make_contract(enr)
    preds = _preds_for(enr)
    truth = _truth_for(enr)

    # PASS with truth and without truth, empty reason and no stamp
    ok_with = check_population(ctr, enr, preds, truth)
    assert ok_with.check == "population.complete"
    assert ok_with.status == CheckStatus.PASS
    assert ok_with.reason == "" and ok_with.stamp is None
    ok_without = check_population(ctr, enr, preds, None)
    assert ok_without.status == CheckStatus.PASS and ok_without.reason == ""

    # Finding 1 alone: enrolment digest differs from contract.split.enrolment_digest
    ctr_f1 = _make_contract(enr, enrolment_digest="f" * 64)
    r1 = check_population(ctr_f1, enr, preds, truth)
    assert r1.status == CheckStatus.FAIL and enr.digest() in r1.reason and ("f" * 64) in r1.reason

    # Finding 2 alone: unit namespace mismatch, then cluster namespace mismatch
    ctr_f2u = _make_contract(enr, unit_ns="other")
    r2u = check_population(ctr_f2u, enr, preds, truth)
    assert r2u.status == CheckStatus.FAIL and "other" in r2u.reason and "raws" in r2u.reason
    ctr_f2c = _make_contract(enr, cluster_ns="other")
    r2c = check_population(ctr_f2c, enr, preds, truth)
    assert r2c.status == CheckStatus.FAIL and "other" in r2c.reason and "fire" in r2c.reason

    # Finding 3 alone: enrolment cluster_digest differs from contract scored_clusters_digest
    ctr_f3 = _make_contract(enr, scored_clusters_digest="e" * 64)
    r3 = check_population(ctr_f3, enr, preds, truth)
    assert r3.status == CheckStatus.FAIL and ("e" * 64) in r3.reason

    # Finding 4 alone: predictions units differ (missing and/or extra), truth still matches
    enr_sub = make_enrolment(
        {
            "unit_id": [f"raws:u{i:02d}" for i in range(1, 6)] + ["raws:u99"],
            "cluster_id": [f"fire:c{i:02d}" for i in range(1, 6)] + ["fire:c00"],
            "valid_at": [_VALID] * 6,
            "decide_by": [_DECIDE] * 6,
        }
    )
    preds_f4 = _preds_for(enr_sub)
    r4 = check_population(ctr, enr, preds_f4, truth)
    assert r4.status == CheckStatus.FAIL
    assert "1 missing" in r4.reason and "raws:u00" in r4.reason
    assert "1 not enrolled" in r4.reason and "raws:u99" in r4.reason

    # Finding 5 alone: a unit's cluster in predictions differs from its enrolled cluster
    d_enr = enr.table.to_pydict()
    swapped_cids = ["fire:c01"] + d_enr["cluster_id"][1:]
    preds_f5 = make_predictions(
        {
            "unit_id": d_enr["unit_id"] * 2,
            "cluster_id": swapped_cids * 2,
            "arm": ["cand"] * 6 + ["base"] * 6,
            "valid_at": d_enr["valid_at"] * 2,
            "issued_at": d_enr["decide_by"] * 2,
            "prediction": [1.0] * 12,
        },
        units="pct",
        synthetic=False,
        run_id="run-enr",
    )
    r5 = check_population(ctr, enr, preds_f5, truth)
    assert r5.status == CheckStatus.FAIL and "raws:u00" in r5.reason and "cluster" in r5.reason

    # Finding 6 alone: truth units differ, then truth cluster mismatch
    truth_f6_units = make_truth(
        {
            "unit_id": d_enr["unit_id"][1:] + ["raws:u88"],
            "cluster_id": d_enr["cluster_id"][1:] + ["fire:c00"],
            "truth": [1.0] * 6,
        },
        units="pct",
        synthetic=False,
        label_version="lbl-v1",
    )
    r6u = check_population(ctr, enr, preds, truth_f6_units)
    assert r6u.status == CheckStatus.FAIL
    assert "Truth" in r6u.reason and "raws:u00" in r6u.reason and "raws:u88" in r6u.reason

    truth_f6_cluster = make_truth(
        {"unit_id": d_enr["unit_id"], "cluster_id": swapped_cids, "truth": [1.0] * 6},
        units="pct",
        synthetic=False,
        label_version="lbl-v1",
    )
    r6c = check_population(ctr, enr, preds, truth_f6_cluster)
    assert r6c.status == CheckStatus.FAIL and "Truth" in r6c.reason and "raws:u00" in r6c.reason

    # Wrong argument types raise ValueError
    with pytest.raises(ValueError):
        check_population("ctr", enr, preds, truth)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        check_population(ctr, "enr", preds, truth)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        check_population(ctr, enr, "preds", truth)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        check_population(ctr, enr, preds, "truth")  # type: ignore[arg-type]


def test_check_population_counts_and_up_to_five_sorted_ids() -> None:
    """R1: check_population reports exact counts and up to five sorted ids for findings 4 and 6."""
    enr = _base_enrolment(8)
    ctr = _make_contract(enr)
    # Predictions has 1 enrolled unit (raws:u00) + 7 unenrolled units (raws:x07..raws:x01) ->
    # 7 missing (raws:u01..raws:u07) and 7 not enrolled (raws:x01..raws:x07).
    extra_ids = [f"raws:x{i:02d}" for i in range(7, 0, -1)]
    p_uids = ["raws:u00"] + extra_ids
    p_cids = ["fire:c00"] * len(p_uids)
    preds = make_predictions(
        {
            "unit_id": p_uids * 2,
            "cluster_id": p_cids * 2,
            "arm": ["cand"] * len(p_uids) + ["base"] * len(p_uids),
            "valid_at": [_VALID] * (2 * len(p_uids)),
            "issued_at": [_DECIDE] * (2 * len(p_uids)),
            "prediction": [1.0] * (2 * len(p_uids)),
        },
        units="pct",
        synthetic=False,
        run_id="run-enr",
    )
    truth = make_truth(
        {"unit_id": p_uids, "cluster_id": p_cids, "truth": [1.0] * len(p_uids)},
        units="pct",
        synthetic=False,
        label_version="lbl-v1",
    )
    res_p = check_population(ctr, enr, preds, None)
    assert res_p.status == CheckStatus.FAIL
    assert "7 missing (raws:u01, raws:u02, raws:u03, raws:u04, raws:u05)" in res_p.reason
    assert "raws:u06" not in res_p.reason and "raws:u07" not in res_p.reason
    assert "7 not enrolled (raws:x01, raws:x02, raws:x03, raws:x04, raws:x05)" in res_p.reason
    assert "raws:x06" not in res_p.reason and "raws:x07" not in res_p.reason

    res_t = check_population(ctr, enr, _preds_for(enr), truth)
    assert res_t.status == CheckStatus.FAIL
    assert "Truth" in res_t.reason
    assert "7 missing (raws:u01, raws:u02, raws:u03, raws:u04, raws:u05)" in res_t.reason
    assert "raws:u06" not in res_t.reason
    assert "7 not enrolled (raws:x01, raws:x02, raws:x03, raws:x04, raws:x05)" in res_t.reason
    assert "raws:x06" not in res_t.reason


def test_check_unit_times_all_four_findings_extra_arm_hindcast_and_microsecond_edge() -> None:
    """R3: check_unit_times enforces all four rules, extra arms, hindcast mode, and exact cutoff."""
    enr = _base_enrolment(7)
    ctr_fc = _make_contract(enr, mode=TimingMode.FORECAST)
    ctr_hc = _make_contract(enr, mode=TimingMode.HINDCAST)

    # Exact boundary: issued_at == decide_by -> PASS with empty reason and no stamp
    ok = check_unit_times(ctr_fc, enr, _preds_for(enr))
    assert ok.check == "time.per_unit" and ok.status == CheckStatus.PASS
    assert ok.reason == "" and ok.stamp is None

    # One microsecond later than decide_by -> FAIL (Finding 4 alone)
    late_1us = check_unit_times(
        ctr_fc, enr, _preds_for(enr, issued_shift=timedelta(microseconds=1))
    )
    assert late_1us.status == CheckStatus.FAIL
    assert "14" in late_1us.reason  # 7 units * 2 arms = 14 rows
    assert "raws:u00, raws:u01, raws:u02, raws:u03, raws:u04" in late_1us.reason
    assert "raws:u05" not in late_1us.reason and "raws:u06" not in late_1us.reason

    # Finding 1 alone: prediction rows for unenrolled units (enrolled units have exact times)
    d = enr.table.to_pydict()
    extra_u = [f"raws:z{i:02d}" for i in range(6)]
    preds_f1 = make_predictions(
        {
            "unit_id": (d["unit_id"] + extra_u) * 2,
            "cluster_id": (d["cluster_id"] + ["fire:c00"] * 6) * 2,
            "arm": ["cand"] * 13 + ["base"] * 13,
            "valid_at": (d["valid_at"] + [_VALID] * 6) * 2,
            "issued_at": (d["decide_by"] + [_DECIDE] * 6) * 2,
            "prediction": [1.0] * 26,
        },
        units="pct",
        synthetic=False,
        run_id="run-enr",
    )
    r1 = check_unit_times(ctr_fc, enr, preds_f1)
    assert r1.status == CheckStatus.FAIL and "12" in r1.reason
    assert "raws:z00, raws:z01, raws:z02, raws:z03, raws:z04" in r1.reason
    assert "raws:z05" not in r1.reason

    # Finding 2 alone: valid_at differs from enrolled valid_at
    r2 = check_unit_times(ctr_fc, enr, _preds_for(enr, valid_shift=timedelta(days=1)))
    assert r2.status == CheckStatus.FAIL and "14" in r2.reason and "valid_at" in r2.reason
    assert "raws:u05" not in r2.reason

    # Finding 3 alone: forecast mode missing issued_at column
    r3 = check_unit_times(ctr_fc, enr, _preds_for(enr, with_issued=False))
    assert r3.status == CheckStatus.FAIL and "issued_at" in r3.reason

    # An arm outside the contract ("third_arm") is checked too (both valid_at and issued_at)
    preds_third_late = make_predictions(
        {
            "unit_id": d["unit_id"] * 3,
            "cluster_id": d["cluster_id"] * 3,
            "arm": ["cand"] * 7 + ["base"] * 7 + ["third_arm"] * 7,
            "valid_at": d["valid_at"] * 3,
            "issued_at": d["decide_by"] * 2
            + [dec + timedelta(microseconds=1) for dec in d["decide_by"]],
            "prediction": [1.0] * 21,
        },
        units="pct",
        synthetic=False,
        run_id="run-enr",
    )
    r_third = check_unit_times(ctr_fc, enr, preds_third_late)
    assert r_third.status == CheckStatus.FAIL and "7" in r_third.reason

    # Hindcast mode uses rules 1 and 2 only: missing issued_at passes, issued_at > decide_by passes
    assert (
        check_unit_times(ctr_hc, enr, _preds_for(enr, with_issued=False)).status == CheckStatus.PASS
    )
    assert (
        check_unit_times(ctr_hc, enr, _preds_for(enr, issued_shift=timedelta(hours=3))).status
        == CheckStatus.PASS
    )
    # Hindcast still fails on rule 1 (unenrolled) and rule 2 (wrong valid_at)
    assert check_unit_times(ctr_hc, enr, preds_f1).status == CheckStatus.FAIL
    assert (
        check_unit_times(ctr_hc, enr, _preds_for(enr, valid_shift=timedelta(hours=1))).status
        == CheckStatus.FAIL
    )

    # Wrong argument types raise ValueError
    preds_ok = _preds_for(enr)
    with pytest.raises(ValueError):
        check_unit_times("ctr", enr, preds_ok)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        check_unit_times(ctr_fc, "enr", preds_ok)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        check_unit_times(ctr_fc, enr, "preds")  # type: ignore[arg-type]


def test_read_enrolment_refuses_non_string_unit_id_arrow_types(tmp_path: Path) -> None:
    """R1: read_enrolment refuses Parquet files whose unit_id is large_string or integer."""
    meta = {b"honua.fire.schema": ENROLMENT_SCHEMA.encode("utf-8")}
    cases = (
        ("large_string", pa.array(["raws:u0"], type=pa.large_string())),
        ("int64", pa.array([1001], type=pa.int64())),
    )
    for name, unit_col in cases:
        table = pa.table(
            {
                "unit_id": unit_col,
                "cluster_id": pa.array(["fire:c0"], type=pa.string()),
                "valid_at": pa.array([_VALID], type=pa.timestamp("us", tz="UTC")),
                "decide_by": pa.array([_DECIDE], type=pa.timestamp("us", tz="UTC")),
            }
        ).replace_schema_metadata(meta)
        path = tmp_path / f"bad_unit_id_{name}.parquet"
        pq.write_table(table, path)
        with pytest.raises(FormatError):
            read_enrolment(path)
        buf = io.BytesIO()
        pq.write_table(table, buf)
        buf.seek(0)
        with pytest.raises(FormatError):
            read_enrolment(buf)


def test_read_enrolment_checks_max_rows_before_reading_columns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R1: read_enrolment rejects Parquet files over predictions.MAX_ROWS before reading."""
    from honua_fire import predictions as pred_mod

    enr = _base_enrolment(4)
    path = tmp_path / "enr_cap.parquet"
    write_enrolment(enr, path)
    monkeypatch.setattr(pred_mod, "MAX_ROWS", 2)

    def _forbid_read(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("columns must not be read when footer row count exceeds MAX_ROWS")

    monkeypatch.setattr(pq.ParquetFile, "read", _forbid_read)
    with pytest.raises(FormatError, match="MAX_ROWS"):
        read_enrolment(path)
