"""Reference study tests for DFMC hourly weather from the read-only research archive."""

from __future__ import annotations

import csv
import gzip
import importlib.util
import math
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType

import pytest

from honua_fire import steps
from honua_fire.bundle import Level
from honua_fire.claims import CheckStatus, Stamp
from honua_fire.contract import cluster_digest, load_contract
from honua_fire.enrolment import read_enrolment
from honua_fire.policy import default_policy, file_sha256
from honua_fire.predictions import read_predictions, read_truth
from honua_fire.run import load_run_plan, load_run_record
from honua_fire.workspace import Workspace, open_workspace

pytestmark = pytest.mark.archive

REPO = Path(__file__).resolve().parents[2]
STUDY_DIR = REPO / "studies" / "dfmc_hourly"
CONTRACTS = (
    "contract_hourly_vs_daily.json",
    "contract_goes_vs_base.json",
    "contract_goes_vs_shuffled.json",
)
EXPECTED_FILES = (
    "plan.json",
    "record.json",
    "predictions.parquet",
    "truth.parquet",
    "enrolment.parquet",
)
_AT = datetime(2026, 12, 15, 18, 0, tzinfo=UTC)


def _load_build_module() -> ModuleType:
    path = STUDY_DIR / "build.py"
    spec = importlib.util.spec_from_file_location("dfmc_hourly_build", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _study_archive() -> Path:
    raw = os.environ.get("FIRE_ARCHIVE")
    if not raw:
        pytest.fail("FIRE_ARCHIVE must be set to the read-only research archive root")
    folder = Path(raw) / "w5_decisive_tests" / "dfmc_hourly_weather"
    if not folder.is_dir():
        pytest.fail(f"FIRE_ARCHIVE study directory not found: {folder}")
    return folder


def _study_register() -> Path:
    raw = os.environ.get("HONUA_FIRE_REGISTER")
    if not raw:
        pytest.fail("HONUA_FIRE_REGISTER must be set to the prior-work register folder")
    folder = Path(raw)
    if not folder.is_dir():
        pytest.fail(f"HONUA_FIRE_REGISTER directory not found: {folder}")
    return folder


def _build_fn() -> Callable[[Path, Workspace], tuple[str, ...]]:
    return _load_build_module().build


def _make_small_archive(source_archive: Path, dst: Path) -> Path:
    data_dir = dst / "data"
    data_dir.mkdir(parents=True)
    src_csv = source_archive / "data" / "loeo_predictions_hourly_hrrr.csv.gz"
    kept: list[dict[str, str]] = []
    seen_eps: set[str] = set()
    with gzip.open(src_csv, "rt", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames is not None
        fieldnames = list(reader.fieldnames)
        for row in reader:
            ep = row["episode_id"]
            if len(seen_eps) < 2 or ep in seen_eps:
                seen_eps.add(ep)
                if sum(1 for r in kept if r["episode_id"] == ep) < 3:
                    kept.append(row)
            if len(seen_eps) == 2 and len(kept) == 6:
                break
    with gzip.open(
        data_dir / "loeo_predictions_hourly_hrrr.csv.gz", "wt", encoding="utf-8", newline=""
    ) as out:
        writer = csv.DictWriter(out, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(kept)
    (data_dir / "hrrr_f01_hourly.csv.gz").write_bytes(b"small-hrrr-placeholder")
    (dst / "run_dfmc_hourly_weather.py").write_text(
        "# small script placeholder\n", encoding="utf-8"
    )
    return dst


def _write_gz_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with gzip.open(path, "wt", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _read_gz_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames is not None
        return list(reader.fieldnames), list(reader)


def _stdlib_mean_episode_rmse_diff(
    csv_gz: Path, candidate_col: str, baseline_col: str
) -> tuple[int, float]:
    by_ep: dict[str, list[tuple[float, float, float]]] = {}
    with gzip.open(csv_gz, "rt", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            y = float(row["dfmc_10h_pct"])
            c = float(row[candidate_col])
            b = float(row[baseline_col])
            by_ep.setdefault(row["episode_id"], []).append((y, c, b))
    diffs: list[float] = []
    for ep in sorted(by_ep):
        triples = by_ep[ep]
        n = len(triples)
        c_rmse = math.sqrt(sum((c - y) ** 2 for y, c, _ in triples) / n)
        b_rmse = math.sqrt(sum((b - y) ** 2 for y, _, b in triples) / n)
        diffs.append(b_rmse - c_rmse)
    return len(diffs), sum(diffs) / len(diffs)


def test_build_writes_deterministic_files_matching_contract_digests(tmp_path: Path) -> None:
    """R8: build writes five deterministic study files whose digests match all contracts."""
    archive = _study_archive()
    build = _build_fn()

    ws1_dir, ws2_dir, ws3_dir = tmp_path / "w1", tmp_path / "w2", tmp_path / "w3"
    for d in (ws1_dir, ws2_dir, ws3_dir):
        d.mkdir()

    written1 = build(archive, open_workspace(ws1_dir))
    written2 = build(archive, open_workspace(ws2_dir))
    assert written1 == EXPECTED_FILES
    assert written2 == EXPECTED_FILES

    # Two builds produce identical file digests and identical semantic digests
    for name in EXPECTED_FILES:
        assert file_sha256(ws1_dir / name) == file_sha256(ws2_dir / name)

    enr = read_enrolment(ws1_dir / "enrolment.parquet")
    preds = read_predictions(ws1_dir / "predictions.parquet")
    truth = read_truth(ws1_dir / "truth.parquet")
    plan = load_run_plan(ws1_dir / "plan.json")
    rec = load_run_record(ws1_dir / "record.json")

    assert enr.digest() == read_enrolment(ws2_dir / "enrolment.parquet").digest()
    assert preds.digest() == read_predictions(ws2_dir / "predictions.parquet").digest()
    assert truth.digest() == read_truth(ws2_dir / "truth.parquet").digest()
    assert rec.digest() == load_run_record(ws2_dir / "record.json").digest()
    assert rec.started_at == datetime(2026, 12, 13, 21, 39, 0, tzinfo=UTC)
    assert rec.finished_at == datetime(2026, 12, 13, 22, 0, 6, tzinfo=UTC)
    assert plan.input_sources == ("gridmet", "hrrr")

    c_digest = cluster_digest(enr.table.column("cluster_id").to_pylist())
    for contract_name in CONTRACTS:
        contract = load_contract(STUDY_DIR / contract_name)
        assert enr.digest() == contract.split.enrolment_digest
        assert c_digest == contract.split.scored_clusters_digest

    # Command-line entry point produces equal file digests
    proc = subprocess.run(
        [sys.executable, str(STUDY_DIR / "build.py"), str(archive), str(ws3_dir)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    for name in EXPECTED_FILES:
        assert file_sha256(ws3_dir / name) == file_sha256(ws1_dir / name)


def test_build_refuses_bad_paths_missing_files_and_existing_targets(tmp_path: Path) -> None:
    """R8: invalid archive, workspace, missing files, and existing targets refuse cleanly."""
    archive = _study_archive()
    build: object = _build_fn()
    assert callable(build)

    small_ok = _make_small_archive(archive, tmp_path / "small_ok")
    ws_ok = tmp_path / "ws_ok"
    ws_ok.mkdir()
    assert build(small_ok, open_workspace(ws_ok)) == EXPECTED_FILES

    ws_empty = tmp_path / "ws_bad_archive"
    ws_empty.mkdir()
    not_a_dir = tmp_path / "plain_file"
    not_a_dir.write_text("x", encoding="utf-8")
    for bad_archive in (tmp_path / "missing_dir", not_a_dir, str(small_ok)):
        with pytest.raises(ValueError):
            build(bad_archive, open_workspace(ws_empty))
        assert list(ws_empty.iterdir()) == []

    with pytest.raises(ValueError):
        build(small_ok, ws_empty)
    assert list(ws_empty.iterdir()) == []

    for rel in (
        "data/loeo_predictions_hourly_hrrr.csv.gz",
        "data/hrrr_f01_hourly.csv.gz",
        "run_dfmc_hourly_weather.py",
    ):
        case_dir = _make_small_archive(archive, tmp_path / f"missing_{Path(rel).name}")
        (case_dir / rel).unlink()
        ws_dir = tmp_path / f"ws_missing_{Path(rel).name}"
        ws_dir.mkdir()
        with pytest.raises(ValueError):
            build(case_dir, open_workspace(ws_dir))
        assert list(ws_dir.iterdir()) == []

    ws_exists = tmp_path / "ws_exists"
    ws_exists.mkdir()
    (ws_exists / "plan.json").write_text("existing", encoding="utf-8")
    with pytest.raises(ValueError):
        build(small_ok, open_workspace(ws_exists))
    assert [p.name for p in ws_exists.iterdir()] == ["plan.json"]

    ws_link = tmp_path / "ws_symlink"
    ws_link.mkdir()
    (ws_link / "truth.parquet").symlink_to(tmp_path / "nowhere")
    with pytest.raises(ValueError):
        build(small_ok, open_workspace(ws_link))
    assert [p.name for p in ws_link.iterdir()] == ["truth.parquet"]


def test_build_refuses_missing_columns_non_finite_values_and_duplicate_units(
    tmp_path: Path,
) -> None:
    """R8: missing columns, non-finite values, and duplicate unit ids raise and write nothing."""
    archive = _study_archive()
    build = _build_fn()

    for missing_col in ("episode_id", "station_id", "time_utc", "dfmc_10h_pct", "daily_ridge_base"):
        case_dir = _make_small_archive(archive, tmp_path / f"dropcol_{missing_col}")
        csv_path = case_dir / "data" / "loeo_predictions_hourly_hrrr.csv.gz"
        fields, rows = _read_gz_csv(csv_path)
        new_fields = [f for f in fields if f != missing_col]
        new_rows = [{k: v for k, v in r.items() if k != missing_col} for r in rows]
        _write_gz_csv(csv_path, new_fields, new_rows)
        ws_dir = tmp_path / f"ws_dropcol_{missing_col}"
        ws_dir.mkdir()
        with pytest.raises(ValueError):
            build(case_dir, open_workspace(ws_dir))
        assert list(ws_dir.iterdir()) == []

    for idx, (col, bad_val) in enumerate(
        (
            ("dfmc_10h_pct", "NaN"),
            ("dfmc_10h_pct", ""),
            ("daily_ridge_base", "inf"),
            ("hrrr_f01_ridge_goes", "-inf"),
            ("hrrr_f01_ridge_shuf_wd101", "not_a_number"),
        )
    ):
        case_dir = _make_small_archive(archive, tmp_path / f"badval_{idx}")
        csv_path = case_dir / "data" / "loeo_predictions_hourly_hrrr.csv.gz"
        fields, rows = _read_gz_csv(csv_path)
        rows[0][col] = bad_val
        _write_gz_csv(csv_path, fields, rows)
        ws_dir = tmp_path / f"ws_badval_{idx}"
        ws_dir.mkdir()
        with pytest.raises(ValueError):
            build(case_dir, open_workspace(ws_dir))
        assert list(ws_dir.iterdir()) == []

    case_dup = _make_small_archive(archive, tmp_path / "dup_unit")
    csv_dup = case_dup / "data" / "loeo_predictions_hourly_hrrr.csv.gz"
    fields, rows = _read_gz_csv(csv_dup)
    dup_row = dict(rows[0])
    dup_row["station_id"] = dup_row["station_id"].lower()
    rows.append(dup_row)
    _write_gz_csv(csv_dup, fields, rows)
    ws_dup = tmp_path / "ws_dup_unit"
    ws_dup.mkdir()
    with pytest.raises(ValueError):
        build(case_dup, open_workspace(ws_dup))
    assert list(ws_dup.iterdir()) == []


def test_build_refuses_empty_ids_naive_time_and_non_gzip_predictions(tmp_path: Path) -> None:
    """R8: empty episode/station/time, timezone-naive time, and non-gzip CSV raise ValueError."""
    archive = _study_archive()
    build = _build_fn()

    for idx, (col, bad_val) in enumerate(
        (
            ("episode_id", ""),
            ("episode_id", "   "),
            ("station_id", ""),
            ("station_id", "   "),
            ("time_utc", ""),
            ("time_utc", "   "),
            ("time_utc", "2024-07-01T12:00:00"),
        )
    ):
        case_dir = _make_small_archive(archive, tmp_path / f"bad_id_time_{idx}")
        csv_path = case_dir / "data" / "loeo_predictions_hourly_hrrr.csv.gz"
        fields, rows = _read_gz_csv(csv_path)
        rows[0][col] = bad_val
        _write_gz_csv(csv_path, fields, rows)
        ws_dir = tmp_path / f"ws_bad_id_time_{idx}"
        ws_dir.mkdir()
        with pytest.raises(ValueError):
            build(case_dir, open_workspace(ws_dir))
        assert list(ws_dir.iterdir()) == []

    case_plain = _make_small_archive(archive, tmp_path / "plain_not_gzip")
    plain_path = case_plain / "data" / "loeo_predictions_hourly_hrrr.csv.gz"
    plain_path.write_bytes(b"episode_id,station_id,time_utc\n1,A,2024-07-01T00:00:00Z\n")
    ws_plain = tmp_path / "ws_plain_not_gzip"
    ws_plain.mkdir()
    with pytest.raises(ValueError):
        build(case_plain, open_workspace(ws_plain))
    assert list(ws_plain.iterdir()) == []


def test_evaluate_all_three_contracts_matches_independent_episode_rmse(tmp_path: Path) -> None:
    """R5: evaluating all three contracts matches stdlib episode-RMSE differences with no FAIL."""
    archive = _study_archive()
    register = _study_register()
    policy = default_policy().model_copy(update={"register_dir": str(register.resolve())})
    build = _build_fn()
    csv_gz = archive / "data" / "loeo_predictions_hourly_hrrr.csv.gz"

    for contract_name in CONTRACTS:
        ws_dir = tmp_path / contract_name.removesuffix(".json")
        ws_dir.mkdir()
        ws = open_workspace(ws_dir)
        build(archive, ws)
        shutil.copyfile(STUDY_DIR / contract_name, ws_dir / contract_name)
        session = steps.Session(workspace=ws, policy=policy)

        dec = steps.declare(session, contract_name, at=_AT)
        fit = steps.check_fit(session, contract_name, "plan.json")
        chk = steps.check_run(
            session,
            contract_name,
            "record.json",
            "predictions.parquet",
            enrolment="enrolment.parquet",
        )
        ev = steps.evaluate(
            session,
            contract_name,
            "record.json",
            "predictions.parquet",
            enrolment="enrolment.parquet",
            truth="truth.parquet",
            reruns=(),
            at=_AT,
        )

        assert dec.contract_digest is not None
        assert all(c.status != CheckStatus.FAIL for c in fit.checks)
        assert all(c.status != CheckStatus.FAIL for c in chk.checks)
        assert all(c.status != CheckStatus.FAIL for c in ev.checks)
        assert ev.claim is not None
        assert {Stamp.EXPLORATORY, Stamp.HINDCAST, Stamp.NO_LEAK_TEST} <= set(ev.claim.stamps)

        contract = load_contract(STUDY_DIR / contract_name)
        n_eps, expected_effect = _stdlib_mean_episode_rmse_diff(
            csv_gz, contract.arms.candidate, contract.arms.baseline
        )
        assert n_eps == 15
        assert ev.claim.effect is not None
        assert math.isclose(ev.claim.effect, expected_effect, rel_tol=0.0, abs_tol=1e-9)


def test_bundle_replay_and_report_on_reference_study(tmp_path: Path) -> None:
    """R8: bundle, replay, report, and check_report succeed cleanly on a reference contract."""
    archive = _study_archive()
    register = _study_register()
    policy = default_policy().model_copy(update={"register_dir": str(register.resolve())})
    build = _build_fn()
    contract_name = CONTRACTS[0]

    ws_dir = tmp_path / "bundle_ws"
    ws_dir.mkdir()
    ws = open_workspace(ws_dir)
    build(archive, ws)
    shutil.copyfile(STUDY_DIR / contract_name, ws_dir / contract_name)
    session = steps.Session(workspace=ws, policy=policy)

    steps.declare(session, contract_name, at=_AT)
    steps.evaluate(
        session,
        contract_name,
        "record.json",
        "predictions.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        reruns=(),
        at=_AT,
    )
    bun = steps.bundle(
        session,
        contract_name,
        "record.json",
        "predictions.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        reruns=(),
        out="study.firebundle",
    )
    assert bun.written == ("study.firebundle",)

    rep = steps.replay(session, "study.firebundle")
    assert rep.receipt is not None
    assert rep.receipt.problems == ()
    assert rep.receipt.level == Level.L2_RECOMPUTED
    assert rep.in_ledger is True

    rpt = steps.report(session, "study.firebundle", "report.md")
    assert rpt.written == ("report.md",)
    assert rpt.receipt is not None and rpt.receipt.problems == ()
    assert rpt.claim is not None
    assert rpt.claim.leave_one_out_low is not None
    assert rpt.claim.leave_one_out_high is not None
    assert rpt.claim.sign_flip_p is not None
    assert rpt.claim.sign_flip_exact is True
    report_text = (ws_dir / "report.md").read_text(encoding="utf-8")
    assert "Imported historical result." in report_text
    assert "left out" in report_text
    assert "sign-flip" in report_text

    chk = steps.check_report(session, "report.md", ["study.firebundle"])
    assert chk.findings == ()
