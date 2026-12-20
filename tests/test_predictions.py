"""Tests for PredictionSet, TruthSet, Parquet I/O, and alignment (SEAM)."""

from __future__ import annotations

import hashlib
import io
import json
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from honua_fire import predictions as pred_mod
from honua_fire.predictions import (
    MAX_ROWS,
    PREDICTIONS_SCHEMA,
    TRUTH_SCHEMA,
    FormatError,
    align,
    make_predictions,
    make_truth,
    read_predictions,
    read_truth,
    write_predictions,
    write_truth,
)

T1 = datetime(2024, 7, 1, 12, 0, 0, tzinfo=UTC)
T2 = datetime(2024, 7, 1, 18, 30, 0, 250000, tzinfo=UTC)
ISS1 = datetime(2024, 7, 1, 6, 0, 0, tzinfo=UTC)
ISS2 = datetime(2024, 7, 1, 12, 0, 0, tzinfo=UTC)


def _pred_cols(with_issued: bool = False) -> dict[str, list[Any]]:
    cols: dict[str, list[Any]] = {
        "unit_id": ["raws:u2", "raws:u1", "raws:u2", "raws:u1"],
        "cluster_id": ["fire:c2", "fire:c1", "fire:c2", "fire:c1"],
        "arm": ["base", "base", "cand", "cand"],
        "valid_at": [T2, T1, T2, T1],
        "prediction": [2.5, 1.5, 2.0, 1.0],
    }
    if with_issued:
        cols["issued_at"] = [ISS2, ISS1, ISS2, ISS1]
    return cols


def _truth_cols() -> dict[str, list[Any]]:
    return {
        "unit_id": ["raws:u2", "raws:u1"],
        "cluster_id": ["fire:c2", "fire:c1"],
        "truth": [2.25, 1.25],
    }


def test_round_trip_predictions_and_truth(tmp_path: Path) -> None:
    """SEAM: write and read round trip preserves rows, arms, metadata, and digest."""
    for with_issued in (False, True):
        preds = make_predictions(
            _pred_cols(with_issued=with_issued),
            units="pct_moisture",
            synthetic=False,
            run_id="run-001",
        )
        assert preds.arms == ("base", "cand")
        p_path = tmp_path / f"preds_{with_issued}.parquet"
        write_predictions(preds, p_path)
        loaded = read_predictions(p_path)
        assert loaded.digest() == preds.digest()
        assert loaded.units == "pct_moisture"
        assert loaded.synthetic is False
        assert loaded.run_id == "run-001"
        assert loaded.arms == ("base", "cand")

    truth = make_truth(_truth_cols(), units="pct_moisture", synthetic=True, label_version="v1")
    t_path = tmp_path / "truth.parquet"
    write_truth(truth, t_path)
    loaded_truth = read_truth(t_path)
    assert loaded_truth.digest() == truth.digest()
    assert loaded_truth.units == "pct_moisture"
    assert loaded_truth.synthetic is True
    assert loaded_truth.label_version == "v1"


def test_digest_invariant_to_row_order_timezone_and_parquet_encoding(tmp_path: Path) -> None:
    """SEAM: digest does not change with row order, timezone offset, compression, or row groups."""
    cols_a = _pred_cols(with_issued=True)
    p_a = make_predictions(cols_a, units="k", synthetic=False, run_id="r1")

    # Reverse rows and express the same instants in UTC-7
    pdt = timezone(timedelta(hours=-7))
    cols_b = {k: list(reversed(v)) for k, v in cols_a.items()}
    cols_b["valid_at"] = [dt.astimezone(pdt) for dt in cols_b["valid_at"]]
    cols_b["issued_at"] = [dt.astimezone(pdt) for dt in cols_b["issued_at"]]
    p_b = make_predictions(cols_b, units="k", synthetic=False, run_id="r1")
    assert p_a.digest() == p_b.digest()

    # Write with different compressions, row group sizes, and shuffled rows in Parquet
    shuffled = p_a.table.take([3, 0, 2, 1])
    for compression, rg_size in (("none", 1), ("gzip", 2), ("zstd", 1)):
        path = tmp_path / f"p_{compression}_{rg_size}.parquet"
        pq.write_table(shuffled, path, compression=compression, row_group_size=rg_size)
        assert read_predictions(path).digest() == p_a.digest()

    truth = make_truth(_truth_cols(), units="k", synthetic=False, label_version="lv1")
    t_path = tmp_path / "truth_gzip.parquet"
    pq.write_table(truth.table.take([1, 0]), t_path, compression="gzip", row_group_size=1)
    assert read_truth(t_path).digest() == truth.digest()


def test_known_document_digests() -> None:
    """SEAM: PredictionSet and TruthSet digests match independently built canonical JSON hashes."""
    preds = make_predictions(
        _pred_cols(with_issued=True), units="pct", synthetic=False, run_id="r9"
    )
    expected_pred_doc = {
        "schema": PREDICTIONS_SCHEMA,
        "units": "pct",
        "synthetic": False,
        "run_id": "r9",
        "columns": ["unit_id", "cluster_id", "arm", "valid_at", "prediction", "issued_at"],
        "rows": [
            [
                "raws:u1",
                "fire:c1",
                "base",
                "2024-07-01T12:00:00.000000Z",
                1.5,
                "2024-07-01T06:00:00.000000Z",
            ],
            [
                "raws:u2",
                "fire:c2",
                "base",
                "2024-07-01T18:30:00.250000Z",
                2.5,
                "2024-07-01T12:00:00.000000Z",
            ],
            [
                "raws:u1",
                "fire:c1",
                "cand",
                "2024-07-01T12:00:00.000000Z",
                1.0,
                "2024-07-01T06:00:00.000000Z",
            ],
            [
                "raws:u2",
                "fire:c2",
                "cand",
                "2024-07-01T18:30:00.250000Z",
                2.0,
                "2024-07-01T12:00:00.000000Z",
            ],
        ],
    }
    expected_pred_hash = hashlib.sha256(
        json.dumps(
            expected_pred_doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode()
    ).hexdigest()
    assert preds.digest() == expected_pred_hash

    truth = make_truth(_truth_cols(), units="pct", synthetic=True, label_version="v2")
    expected_truth_doc = {
        "schema": TRUTH_SCHEMA,
        "units": "pct",
        "synthetic": True,
        "label_version": "v2",
        "columns": ["unit_id", "cluster_id", "truth"],
        "rows": [
            ["raws:u1", "fire:c1", 1.25],
            ["raws:u2", "fire:c2", 2.25],
        ],
    }
    expected_truth_hash = hashlib.sha256(
        json.dumps(
            expected_truth_doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode()
    ).hexdigest()
    assert truth.digest() == expected_truth_hash


def test_format_error_rules_1_to_3() -> None:
    """SEAM: FormatError is raised for bad columns, bad ids/metadata, and non-finite values."""
    # Rule 1: missing column, unknown column, wrong type, mismatched length, empty rows
    missing = _pred_cols()
    del missing["prediction"]
    with pytest.raises(FormatError):
        make_predictions(missing, units="u", synthetic=False, run_id="r")

    unknown = _pred_cols()
    unknown["extra"] = [1, 2, 3, 4]
    with pytest.raises(FormatError):
        make_predictions(unknown, units="u", synthetic=False, run_id="r")

    wrong_type = _pred_cols()
    wrong_type["prediction"] = ["1.0", 2.0, 3.0, 4.0]
    with pytest.raises(FormatError):
        make_predictions(wrong_type, units="u", synthetic=False, run_id="r")

    mismatched = _pred_cols()
    mismatched["prediction"] = [1.0, 2.0]
    with pytest.raises(FormatError):
        make_predictions(mismatched, units="u", synthetic=False, run_id="r")

    empty = {k: [] for k in _pred_cols()}
    with pytest.raises(FormatError):
        make_predictions(empty, units="u", synthetic=False, run_id="r")

    # Rule 2: invalid id format, empty units / run_id / label_version
    for bad_id in ("u1", "RAWS:u1", "1raws:u1", "raws:", "raws:a b"):
        bad_cols = _truth_cols()
        bad_cols["unit_id"][0] = bad_id
        with pytest.raises(FormatError):
            make_truth(bad_cols, units="u", synthetic=False, label_version="v1")
    with pytest.raises(FormatError):
        make_predictions(_pred_cols(), units="  ", synthetic=False, run_id="r")
    with pytest.raises(FormatError):
        make_predictions(_pred_cols(), units="u", synthetic=False, run_id="")
    with pytest.raises(FormatError):
        make_truth(_truth_cols(), units="u", synthetic=False, label_version=" ")

    # Rule 3: non-finite values
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_p = _pred_cols()
        bad_p["prediction"][0] = bad_val
        with pytest.raises(FormatError):
            make_predictions(bad_p, units="u", synthetic=False, run_id="r")
        bad_t = _truth_cols()
        bad_t["truth"][0] = bad_val
        with pytest.raises(FormatError):
            make_truth(bad_t, units="u", synthetic=False, label_version="v1")


def test_format_error_rules_4_to_6() -> None:
    """SEAM: FormatError covers bad times, duplicates, cluster conflicts, and arm mismatch."""
    # Rule 4: naive timestamp and issued_at > valid_at (issued_at == valid_at is allowed)
    naive = _pred_cols()
    naive["valid_at"][0] = datetime(2024, 7, 1, 12, 0, 0)
    with pytest.raises(FormatError):
        make_predictions(naive, units="u", synthetic=False, run_id="r")

    late_issue = _pred_cols(with_issued=True)
    late_issue["issued_at"][0] = T2 + timedelta(seconds=1)
    with pytest.raises(FormatError):
        make_predictions(late_issue, units="u", synthetic=False, run_id="r")

    equal_issue = _pred_cols(with_issued=True)
    equal_issue["issued_at"] = list(equal_issue["valid_at"])
    assert make_predictions(equal_issue, units="u", synthetic=False, run_id="r").arms == (
        "base",
        "cand",
    )

    # Rule 5: duplicate (arm, unit), duplicate truth unit, one unit with two cluster ids
    dup_pair = _pred_cols()
    dup_pair["unit_id"][0] = "raws:u1"
    with pytest.raises(FormatError):
        make_predictions(dup_pair, units="u", synthetic=False, run_id="r")

    dup_truth = _truth_cols()
    dup_truth["unit_id"][1] = "raws:u2"
    with pytest.raises(FormatError):
        make_truth(dup_truth, units="u", synthetic=False, label_version="v1")

    two_clusters = _pred_cols()
    two_clusters["cluster_id"][2] = "fire:other"
    with pytest.raises(FormatError):
        make_predictions(two_clusters, units="u", synthetic=False, run_id="r")

    # Rule 6: arms cover different unit sets
    mismatch_arms = _pred_cols()
    mismatch_arms["unit_id"][2] = "raws:u3"
    with pytest.raises(FormatError):
        make_predictions(mismatch_arms, units="u", synthetic=False, run_id="r")


def test_align_happy_path_and_rule_7_refusals() -> None:
    """SEAM: align returns read-only sorted arrays and refuses every rule 7 mismatch."""
    preds = make_predictions(_pred_cols(), units="pct", synthetic=False, run_id="r1")
    truth = make_truth(_truth_cols(), units="pct", synthetic=True, label_version="v1")
    aligned = align(preds, truth, ("cand", "base"))
    assert aligned.unit_id == ("raws:u1", "raws:u2")
    assert aligned.cluster_id == ("fire:c1", "fire:c2")
    assert np.array_equal(aligned.truth, np.array([1.25, 2.25]))
    assert np.array_equal(aligned.predictions["cand"], np.array([1.0, 2.0]))
    assert np.array_equal(aligned.predictions["base"], np.array([1.5, 2.5]))
    assert aligned.units == "pct"
    assert aligned.synthetic is True
    assert not aligned.truth.flags.writeable
    assert not aligned.predictions["cand"].flags.writeable

    # Missing arm
    with pytest.raises(FormatError):
        align(preds, truth, ("cand", "missing"))

    # Different unit sets (truth has extra unit)
    truth_extra = make_truth(
        {
            "unit_id": ["raws:u1", "raws:u2", "raws:u3"],
            "cluster_id": ["fire:c1", "fire:c2", "fire:c2"],
            "truth": [1.0, 2.0, 3.0],
        },
        units="pct",
        synthetic=False,
        label_version="v1",
    )
    with pytest.raises(FormatError):
        align(preds, truth_extra, ("cand", "base"))

    # Cluster differs between predictions and truth
    truth_bad_cluster = make_truth(
        {
            "unit_id": ["raws:u1", "raws:u2"],
            "cluster_id": ["fire:c1", "fire:c9"],
            "truth": [1.0, 2.0],
        },
        units="pct",
        synthetic=False,
        label_version="v1",
    )
    with pytest.raises(FormatError):
        align(preds, truth_bad_cluster, ("cand", "base"))

    # Units text differs
    truth_bad_units = make_truth(_truth_cols(), units="kelvin", synthetic=False, label_version="v1")
    with pytest.raises(FormatError):
        align(preds, truth_bad_units, ("cand", "base"))


def test_read_parquet_rule_8_refusals_and_missing_file(tmp_path: Path) -> None:
    """SEAM: reading Parquet refuses bad metadata/schema/types and raises OSError if missing."""
    with pytest.raises(OSError):
        read_predictions(tmp_path / "does_not_exist.parquet")
    with pytest.raises(OSError):
        read_truth(tmp_path / "does_not_exist.parquet")

    truth = make_truth(_truth_cols(), units="pct", synthetic=False, label_version="v1")
    base_meta = dict(truth.table.schema.metadata)

    # Wrong schema name
    bad_schema = dict(base_meta)
    bad_schema[b"honua.fire.schema"] = b"honua.fire.truth.v999"
    p1 = tmp_path / "bad_schema.parquet"
    pq.write_table(truth.table.replace_schema_metadata(bad_schema), p1)
    with pytest.raises(FormatError):
        read_truth(p1)

    # Missing metadata key
    missing_key = dict(base_meta)
    del missing_key[b"honua.fire.label_version"]
    p2 = tmp_path / "missing_key.parquet"
    pq.write_table(truth.table.replace_schema_metadata(missing_key), p2)
    with pytest.raises(FormatError):
        read_truth(p2)

    # Bad synthetic metadata value
    bad_synth = dict(base_meta)
    bad_synth[b"honua.fire.synthetic"] = b"yes"
    p3 = tmp_path / "bad_synth.parquet"
    pq.write_table(truth.table.replace_schema_metadata(bad_synth), p3)
    with pytest.raises(FormatError):
        read_truth(p3)

    # Wrong Arrow column type (int64 instead of float64)
    bad_type_table = pa.table(
        {
            "unit_id": pa.array(["raws:u1"], type=pa.string()),
            "cluster_id": pa.array(["fire:c1"], type=pa.string()),
            "truth": pa.array([1], type=pa.int64()),
        }
    ).replace_schema_metadata(base_meta)
    p4 = tmp_path / "bad_type.parquet"
    pq.write_table(bad_type_table, p4)
    with pytest.raises(FormatError):
        read_truth(p4)

    # Naive timestamp in Parquet
    preds = make_predictions(_pred_cols(), units="pct", synthetic=False, run_id="r1")
    naive_table = pa.table(
        {
            "unit_id": pa.array(["raws:u1"], type=pa.string()),
            "cluster_id": pa.array(["fire:c1"], type=pa.string()),
            "arm": pa.array(["cand"], type=pa.string()),
            "valid_at": pa.array([datetime(2024, 7, 1, 12, 0)], type=pa.timestamp("us")),
            "prediction": pa.array([1.0], type=pa.float64()),
        }
    ).replace_schema_metadata(preds.table.schema.metadata)
    p5 = tmp_path / "naive_ts.parquet"
    pq.write_table(naive_table, p5)
    with pytest.raises(FormatError):
        read_predictions(p5)


def test_synthetic_type_and_string_column_refusals() -> None:
    """SEAM: non-bool synthetic flags and bare string columns are refused by builders."""
    for bad_synth in ("false", "true", 0, 1):
        with pytest.raises(FormatError):
            make_predictions(_pred_cols(), units="u", synthetic=bad_synth, run_id="r")  # type: ignore[arg-type]
        with pytest.raises(FormatError):
            make_truth(_truth_cols(), units="u", synthetic=bad_synth, label_version="v1")  # type: ignore[arg-type]

    str_pred = _pred_cols()
    str_pred["arm"] = "abcd"  # type: ignore[assignment]
    with pytest.raises(FormatError):
        make_predictions(str_pred, units="u", synthetic=False, run_id="r")

    str_truth = _truth_cols()
    str_truth["unit_id"] = "ab"  # type: ignore[assignment]
    with pytest.raises(FormatError):
        make_truth(str_truth, units="u", synthetic=False, label_version="v1")


def test_exact_duplicate_prediction_row_and_truth_column_checks() -> None:
    """SEAM: exact duplicate (arm, unit, cluster) rows and bad truth columns raise FormatError."""
    # Exact duplicate row with same arm, unit_id, and cluster_id (same unit set across arms)
    exact_dup = {
        "unit_id": ["raws:u1", "raws:u1", "raws:u2", "raws:u1", "raws:u2"],
        "cluster_id": ["fire:c1", "fire:c1", "fire:c2", "fire:c1", "fire:c2"],
        "arm": ["base", "base", "base", "cand", "cand"],
        "valid_at": [T1, T1, T2, T1, T2],
        "prediction": [1.5, 1.5, 2.5, 1.0, 2.0],
    }
    with pytest.raises(FormatError):
        make_predictions(exact_dup, units="u", synthetic=False, run_id="r")

    missing_truth = _truth_cols()
    del missing_truth["truth"]
    with pytest.raises(FormatError):
        make_truth(missing_truth, units="u", synthetic=False, label_version="v1")

    extra_truth = _truth_cols()
    extra_truth["extra"] = [1.0, 2.0]
    with pytest.raises(FormatError):
        make_truth(extra_truth, units="u", synthetic=False, label_version="v1")


def test_read_parquet_metadata_schema_null_and_timestamp_refusals(tmp_path: Path) -> None:
    """SEAM: reading Parquet refuses missing/bad metadata, extra cols, nulls, bad types/zones."""
    truth = make_truth(_truth_cols(), units="pct", synthetic=False, label_version="v1")
    t_meta = dict(truth.table.schema.metadata)
    preds = make_predictions(_pred_cols(), units="pct", synthetic=False, run_id="r1")
    p_meta = dict(preds.table.schema.metadata)

    # No metadata at all
    no_meta = tmp_path / "no_meta.parquet"
    pq.write_table(truth.table.replace_schema_metadata(None), no_meta)
    with pytest.raises(FormatError):
        read_truth(no_meta)

    # Non-UTF-8 metadata value
    bad_utf8_meta = dict(t_meta)
    bad_utf8_meta[b"honua.fire.units"] = b"\xff\xfe"
    bad_utf8 = tmp_path / "bad_utf8.parquet"
    pq.write_table(truth.table.replace_schema_metadata(bad_utf8_meta), bad_utf8)
    with pytest.raises(FormatError):
        read_truth(bad_utf8)

    # Extra column
    extra_col = truth.table.append_column("extra", pa.array([1.0, 2.0], type=pa.float64()))
    p_extra = tmp_path / "extra_col.parquet"
    pq.write_table(extra_col.replace_schema_metadata(t_meta), p_extra)
    with pytest.raises(FormatError):
        read_truth(p_extra)

    # Null in column
    null_tbl = pa.table(
        {
            "unit_id": pa.array(["raws:u1", "raws:u2"], type=pa.string()),
            "cluster_id": pa.array(["fire:c1", "fire:c2"], type=pa.string()),
            "truth": pa.array([1.0, None], type=pa.float64()),
        }
    ).replace_schema_metadata(t_meta)
    p_null = tmp_path / "null_col.parquet"
    pq.write_table(null_tbl, p_null)
    with pytest.raises(FormatError):
        read_truth(p_null)

    # Non-string id columns: large_string and int64
    for idx, arr in enumerate(
        (pa.array(["raws:u1"], type=pa.large_string()), pa.array([1], type=pa.int64()))
    ):
        tbl = pa.table(
            {
                "unit_id": arr,
                "cluster_id": pa.array(["fire:c1"], type=pa.string()),
                "truth": pa.array([1.0], type=pa.float64()),
            }
        ).replace_schema_metadata(t_meta)
        p_id = tmp_path / f"bad_id_type_{idx}.parquet"
        pq.write_table(tbl, p_id)
        with pytest.raises(FormatError):
            read_truth(p_id)

    # valid_at as text, timestamp[ns, UTC], and timestamp[us, non-UTC]
    bad_ts_arrays = (
        pa.array(["2024-07-01T12:00:00Z"], type=pa.string()),
        pa.array([T1], type=pa.timestamp("ns", tz="UTC")),
        pa.array([T1], type=pa.timestamp("us", tz="America/Los_Angeles")),
    )
    for idx, ts_arr in enumerate(bad_ts_arrays):
        tbl = pa.table(
            {
                "unit_id": pa.array(["raws:u1"], type=pa.string()),
                "cluster_id": pa.array(["fire:c1"], type=pa.string()),
                "arm": pa.array(["cand"], type=pa.string()),
                "valid_at": ts_arr,
                "prediction": pa.array([1.0], type=pa.float64()),
            }
        ).replace_schema_metadata(p_meta)
        p_ts = tmp_path / f"bad_ts_{idx}.parquet"
        pq.write_table(tbl, p_ts)
        with pytest.raises(FormatError):
            read_predictions(p_ts)

    # Not a Parquet file
    not_parquet = tmp_path / "not_parquet.parquet"
    not_parquet.write_bytes(b"definitely not parquet bytes")
    with pytest.raises(FormatError):
        read_predictions(not_parquet)
    with pytest.raises(FormatError):
        read_truth(not_parquet)


def test_align_refuses_empty_duplicate_arms_and_extra_prediction_unit() -> None:
    """SEAM: align refuses empty arms, repeated arms, and prediction units absent from truth."""
    preds = make_predictions(_pred_cols(), units="pct", synthetic=False, run_id="r1")
    truth = make_truth(_truth_cols(), units="pct", synthetic=False, label_version="v1")

    with pytest.raises(FormatError):
        align(preds, truth, ())
    with pytest.raises(FormatError):
        align(preds, truth, ("cand", "cand"))

    truth_fewer = make_truth(
        {"unit_id": ["raws:u1"], "cluster_id": ["fire:c1"], "truth": [1.25]},
        units="pct",
        synthetic=False,
        label_version="v1",
    )
    with pytest.raises(FormatError):
        align(preds, truth_fewer, ("cand", "base"))


def test_make_predictions_refuses_equal_char_string_arm_and_null_id_in_parquet(
    tmp_path: Path,
) -> None:
    """SEAM: arm given as one string of equal characters and null id column in Parquet fail."""
    t3 = datetime(2024, 7, 2, 0, 0, 0, tzinfo=UTC)
    base_cols: dict[str, Any] = {
        "unit_id": ["raws:u1", "raws:u2", "raws:u3"],
        "cluster_id": ["fire:c1", "fire:c1", "fire:c2"],
        "arm": ["a", "a", "a"],
        "valid_at": [T1, T2, t3],
        "prediction": [1.0, 2.0, 3.0],
    }
    accepted = make_predictions(base_cols, units="u", synthetic=False, run_id="r1")
    assert accepted.arms == ("a",)

    bad_str_arm = dict(base_cols)
    bad_str_arm["arm"] = "aaa"
    with pytest.raises(FormatError):
        make_predictions(bad_str_arm, units="u", synthetic=False, run_id="r1")

    # Null inside an id column in Parquet
    truth = make_truth(_truth_cols(), units="pct", synthetic=False, label_version="v1")
    null_id_tbl = pa.table(
        {
            "unit_id": pa.array(["raws:u1", None], type=pa.string()),
            "cluster_id": pa.array(["fire:c1", "fire:c2"], type=pa.string()),
            "truth": pa.array([1.0, 2.0], type=pa.float64()),
        }
    ).replace_schema_metadata(truth.table.schema.metadata)
    p_null_id = tmp_path / "null_id.parquet"
    pq.write_table(null_id_tbl, p_null_id)
    with pytest.raises(FormatError):
        read_truth(p_null_id)


def test_binary_io_round_trip_matches_file_digest_and_refuses_bad_streams(tmp_path: Path) -> None:
    """SEAM: predictions and truth written to and read from BytesIO match file digests."""
    for with_issued in (False, True):
        preds = make_predictions(
            _pred_cols(with_issued=with_issued),
            units="pct_moisture",
            synthetic=False,
            run_id="run-bio",
        )
        p_file = tmp_path / f"preds_{with_issued}.parquet"
        write_predictions(preds, p_file)
        buf = io.BytesIO()
        write_predictions(preds, buf)
        buf.seek(0)
        from_buf = read_predictions(buf)
        from_file = read_predictions(p_file)
        assert from_buf.digest() == from_file.digest() == preds.digest()
        assert from_buf.units == preds.units
        assert from_buf.synthetic == preds.synthetic
        assert from_buf.run_id == preds.run_id

    truth = make_truth(_truth_cols(), units="pct_moisture", synthetic=True, label_version="v3")
    t_file = tmp_path / "truth.parquet"
    write_truth(truth, t_file)
    t_buf = io.BytesIO()
    write_truth(truth, t_buf)
    t_buf.seek(0)
    t_from_buf = read_truth(t_buf)
    t_from_file = read_truth(t_file)
    assert t_from_buf.digest() == t_from_file.digest() == truth.digest()
    assert t_from_buf.label_version == truth.label_version

    # Corrupt bytes in BytesIO raise FormatError just as on files
    for bad_bytes in (b"", b"not parquet", b"PAR1" + b"\x00" * 20 + b"PAR1"):
        with pytest.raises(FormatError):
            read_predictions(io.BytesIO(bad_bytes))
        with pytest.raises(FormatError):
            read_truth(io.BytesIO(bad_bytes))

    # Text streams, strings, and wrong-mode binary files are refused
    sample_p = make_predictions(_pred_cols(), units="pct", synthetic=False, run_id="r1")
    for bad_target in (str(t_file), 123, None, io.StringIO("x")):
        with pytest.raises(FormatError):
            write_predictions(sample_p, bad_target)  # type: ignore[arg-type]
        with pytest.raises(FormatError):
            read_predictions(bad_target)  # type: ignore[arg-type]
        with pytest.raises(FormatError):
            write_truth(truth, bad_target)  # type: ignore[arg-type]
        with pytest.raises(FormatError):
            read_truth(bad_target)  # type: ignore[arg-type]

    with t_file.open("rb") as ro_fh:
        with pytest.raises(FormatError):
            write_truth(truth, ro_fh)
    wo_file = tmp_path / "wo.parquet"
    with wo_file.open("wb") as wo_fh:
        with pytest.raises(FormatError):
            read_truth(wo_fh)


def test_read_checks_max_rows_from_footer_before_reading_columns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SEAM: read_predictions and read_truth reject Parquet files over MAX_ROWS before reading."""
    assert MAX_ROWS == 5_000_000
    preds = make_predictions(_pred_cols(), units="pct", synthetic=False, run_id="r-cap")
    truth = make_truth(_truth_cols(), units="pct", synthetic=False, label_version="v-cap")
    p_file = tmp_path / "preds.parquet"
    t_file = tmp_path / "truth.parquet"
    write_predictions(preds, p_file)
    write_truth(truth, t_file)

    monkeypatch.setattr(pred_mod, "MAX_ROWS", 1)

    def _forbid_read(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("columns must not be read when footer row count exceeds MAX_ROWS")

    monkeypatch.setattr(pq.ParquetFile, "read", _forbid_read)
    with pytest.raises(FormatError, match="MAX_ROWS"):
        read_predictions(p_file)
    with pytest.raises(FormatError, match="MAX_ROWS"):
        read_truth(t_file)
