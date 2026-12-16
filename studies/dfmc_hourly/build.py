"""Build DFMC hourly-weather study files from the read-only research archive."""

from __future__ import annotations

import csv
import gzip
import hashlib
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

from honua_fire import contract as ct
from honua_fire import enrolment as en
from honua_fire import predictions as pr
from honua_fire import run as rn
from honua_fire import workspace as ws

OUTPUTS = ("plan.json", "record.json", "predictions.parquet", "truth.parquet", "enrolment.parquet")
_ARMS = "daily_ridge_base hrrr_f01_ridge_base hrrr_f01_ridge_goes hrrr_f01_ridge_shuf_wd101"
ARMS = tuple(_ARMS.split())
REQ_COLS = frozenset(("episode_id", "station_id", "time_utc", "dfmc_10h_pct", *ARMS))
RUN_ID, LABEL_VER = "dfmc-archive-2026-12-13", "raws-dfmc10h-archive-2026-12-13"
_Row = tuple[str, str, datetime, float, tuple[float, ...]]


def _sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _num(raw: str | None, col: str) -> float:
    if raw is None or not raw.strip() or not math.isfinite(val := float(raw)):
        raise ValueError(f"invalid numeric value in column {col!r}: {raw!r}")
    return val


def _read_rows(csv_gz: Path) -> list[_Row]:
    try:
        with gzip.open(csv_gz, "rt", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None or not (REQ_COLS <= set(reader.fieldnames)):
                raise ValueError("CSV missing required columns")
            rows, seen = list[_Row](), set[str]()
            for raw in reader:
                ep, st, ts = (raw.get(k) or "" for k in ("episode_id", "station_id", "time_utc"))
                if not (ep.strip() and st.strip() and ts.strip()):
                    raise ValueError("missing episode_id, station_id, or time_utc")
                dt = datetime.fromisoformat(ts)
                if dt.tzinfo is None or dt.utcoffset() is None:
                    raise ValueError(f"time_utc must be timezone-aware: {ts!r}")
                dt_utc = dt.astimezone(UTC)
                uid = f"raws:{st.lower()}@{dt_utc.strftime('%Y%m%dT%H%MZ')}"
                if uid in seen:
                    raise ValueError(f"duplicate unit_id: {uid!r}")
                seen.add(uid)
                y = _num(raw.get("dfmc_10h_pct"), "dfmc_10h_pct")
                arms = tuple(_num(raw.get(a), a) for a in ARMS)
                rows.append((uid, f"episode:{ep}", dt_utc, y, arms))
    except (gzip.BadGzipFile, EOFError, UnicodeDecodeError) as exc:
        raise ValueError(f"invalid gzip CSV {csv_gz}: {exc}") from exc
    if not rows:
        raise ValueError("predictions CSV contains no rows")
    rows.sort(key=lambda r: r[0])
    return rows


def _make_meta(
    cids: list[str], t0: datetime, t1: datetime, files: tuple[Path, Path, Path]
) -> tuple[rn.RunPlan, rn.RunRecord]:
    p_kw = {"model_card": None, "area": None, "model_inputs": (), "variables": (), "lead_hours": ()}
    plan = rn.RunPlan(input_sources=("gridmet", "hrrr"), valid_from=t0, valid_to=t1, **p_kw)
    clusters = sorted(set(cids))
    folds = tuple(
        rn.Fold(scored=(c,), fitted_on=tuple(o for o in clusters if o != c), labels_until=None)
        for c in clusters
    )
    inputs = tuple(
        rn.InputUse(source=s, data_from=t0, data_to=t1, latest_offset_hours=None, digest=_sha256(p))
        for s, p in (("gridmet", files[0]), ("hrrr", files[1]))
    )
    r_fix = {"schema_version": rn.RUN_SCHEMA, "run_id": RUN_ID, "fitted": True, "synthetic": False}
    r_str = {"code_version": "research_v2/w5_decisive_tests/dfmc_hourly_weather", "device": "cpu"}
    r_none = dict.fromkeys(("weights_sha256", "weights_licence", "seed", "cost"))
    rec = rn.RunRecord(
        plan=plan,
        started_at=datetime(2026, 12, 13, 21, 39, tzinfo=UTC),
        finished_at=datetime(2026, 12, 13, 22, 0, 6, tzinfo=UTC),
        code_digest=_sha256(files[2]),
        label_version=LABEL_VER,
        folds=folds,
        inputs=inputs,
        **r_fix,
        **r_str,
        **r_none,
    )
    return plan, rec


def build(archive: Path, workspace: ws.Workspace) -> tuple[str, ...]:
    """Turn the archive's DFMC hourly-weather study into the five package files."""
    if not isinstance(archive, Path) or not archive.is_dir():
        raise ValueError("archive must be an existing directory Path")
    if not isinstance(workspace, ws.Workspace):
        raise ValueError("workspace must be a Workspace")
    pred_csv = archive / "data/loeo_predictions_hourly_hrrr.csv.gz"
    hrrr_csv = archive / "data/hrrr_f01_hourly.csv.gz"
    script_py = archive / "run_dfmc_hourly_weather.py"
    if not all(p.is_file() for p in (pred_csv, hrrr_csv, script_py)):
        raise ValueError("archive missing one or more required files")
    if any((workspace.root / n).exists() or (workspace.root / n).is_symlink() for n in OUTPUTS):
        raise ValueError("one or more target files already exist in workspace")
    targets = {n: workspace.resolve(n) for n in OUTPUTS}
    rows = _read_rows(pred_csv)
    u, c, v = [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows]
    enr = en.make_enrolment({"unit_id": u, "cluster_id": c, "valid_at": v, "decide_by": v})
    tcols = {"unit_id": u, "cluster_id": c, "truth": [r[3] for r in rows]}
    truth = pr.make_truth(tcols, units="percent", synthetic=False, label_version=LABEL_VER)
    arm, p = [a for a in ARMS for _ in rows], [r[4][i] for i in range(4) for r in rows]
    pcols = {"unit_id": u * 4, "cluster_id": c * 4, "arm": arm, "valid_at": v * 4, "prediction": p}
    preds = pr.make_predictions(pcols, units="percent", synthetic=False, run_id=RUN_ID)
    plan, rec = _make_meta(c, min(v), max(v), (pred_csv, hrrr_csv, script_py))
    try:
        for name, model in (("plan.json", plan), ("record.json", rec)):
            with targets[name].open("x", encoding="utf-8") as fh:
                fh.write(f"{ct.canonical_json(model.model_dump(mode='json'))}\n")
        with targets["predictions.parquet"].open("xb") as fh:
            pr.write_predictions(preds, fh)
        with targets["truth.parquet"].open("xb") as fh:
            pr.write_truth(truth, fh)
        with targets["enrolment.parquet"].open("xb") as fh:
            en.write_enrolment(enr, fh)
    except FileExistsError as exc:
        raise ValueError(f"target file already exists: {exc.filename!r}") from exc
    return OUTPUTS


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("usage: python studies/dfmc_hourly/build.py ARCHIVE WORKSPACE", file=sys.stderr)
        raise SystemExit(2)
    try:
        print("\n".join(build(Path(sys.argv[1]), ws.open_workspace(Path(sys.argv[2])))))
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
