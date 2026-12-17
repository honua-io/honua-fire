"""Offline synthetic tests for the DFMC forecast study producer."""

from __future__ import annotations

import importlib.util
import inspect
import math
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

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
from honua_fire.enrolment import Enrolment, make_enrolment, write_enrolment
from honua_fire.fit import check_fit
from honua_fire.leakage import canary_tasks, check_clusters_disjoint, check_label_canary
from honua_fire.modelcards import load_model_cards
from honua_fire.physics.humidity import relative_humidity_pct
from honua_fire.physics.moisture import emc_drying_pct, emc_wetting_pct, moisture_after_pct
from honua_fire.policy import default_policy, file_sha256
from honua_fire.predictions import PredictionSet, TruthSet, make_predictions, make_truth
from honua_fire.run import RUN_SCHEMA, Fold, RunRecord
from honua_fire.sources import check_inputs_present, load_source_cards

REPO = Path(__file__).resolve().parents[2]
PRODUCE_PATH = REPO / "studies" / "dfmc_forecast" / "produce.py"
WEIGHTS_HEX = "a" * 64
_TS_UTC = pa.timestamp("us", tz="UTC")


def _load_produce() -> ModuleType:
    spec = importlib.util.spec_from_file_location("dfmc_forecast_produce", PRODUCE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_clock(start: datetime | None = None):
    base = start or datetime(2024, 9, 1, 12, 0, tzinfo=UTC)
    calls: list[datetime] = []

    def _tick() -> datetime:
        ts = base + timedelta(seconds=len(calls) * 5)
        calls.append(ts)
        return ts

    return _tick, calls


def _write_starts(path: Path, rows: Sequence[dict[str, object]]) -> None:
    schema = pa.schema(
        [
            pa.field("station", pa.string()),
            pa.field("init_at", _TS_UTC),
            pa.field("lat", pa.float64()),
            pa.field("lon", pa.float64()),
            pa.field("stick_pct", pa.float64()),
            pa.field("t_c", pa.float64()),
            pa.field("rh_pct", pa.float64()),
        ]
    )
    cols = {f.name: [r[f.name] for r in rows] for f in schema}
    pq.write_table(pa.table(cols, schema=schema), path)


def _write_weather(path: Path, rows: Sequence[dict[str, object]]) -> None:
    schema = pa.schema(
        [
            pa.field("station", pa.string()),
            pa.field("init_at", _TS_UTC),
            pa.field("lead_hours", pa.int64()),
            pa.field("t2m_k", pa.float64()),
            pa.field("d2m_k", pa.float64()),
        ]
    )
    cols = {f.name: [r[f.name] for r in rows] for f in schema}
    pq.write_table(pa.table(cols, schema=schema), path)


def _build_fixture(
    folder: Path, *, include_extra_rows: bool = True
) -> tuple[Enrolment, TruthSet, list[dict[str, object]], dict[str, list[dict[str, object]]]]:
    """Build a small 5-week synthetic forecast fixture in folder (post-2022)."""
    folder.mkdir(parents=True, exist_ok=True)
    mondays = [datetime(2024, 7, 1, 0, 0, tzinfo=UTC) + timedelta(days=7 * i) for i in range(5)]
    stations = [("st_alpha", 38.5, -120.5), ("st_beta", 39.5, -121.5)]
    u_ids: list[str] = []
    c_ids: list[str] = []
    v_ats: list[datetime] = []
    d_bys: list[datetime] = []
    t_vals: list[float] = []
    start_rows: list[dict[str, object]] = []
    weather_rows: dict[str, list[dict[str, object]]] = {"aifs": [], "gfs": []}
    seen_starts: set[tuple[str, datetime]] = set()

    for w_idx, mon in enumerate(mondays):
        cid = f"week:{mon.date().isoformat()}"
        # Week 0 has 3 units and other weeks have 2 to verify equal weekly weighting
        specs = [(stations[0], 48), (stations[0], 72)] if w_idx == 0 else [(stations[0], 48)]
        specs.append((stations[1], 48))
        for s_idx, ((st, lat, lon), lead) in enumerate(specs):
            init_at = mon + timedelta(days=1)
            valid_at = init_at + timedelta(hours=lead)
            uid = f"raws:{st}@{valid_at.strftime('%Y%m%dT%H%MZ')}/f{lead:03d}"
            u_ids.append(uid)
            c_ids.append(cid)
            v_ats.append(valid_at)
            d_bys.append(init_at)
            t_vals.append(8.0 + 0.7 * w_idx + 0.4 * s_idx + 0.01 * lead)
            if (st, init_at) not in seen_starts:
                seen_starts.add((st, init_at))
                start_rows.append(
                    {
                        "station": st,
                        "init_at": init_at,
                        "lat": lat,
                        "lon": lon,
                        "stick_pct": 11.0 + 0.3 * w_idx + 0.5 * s_idx,
                        "t_c": 22.0 + 0.5 * w_idx,
                        "rh_pct": 35.0 + 2.0 * w_idx,
                    }
                )
                for h in range(6, 73, 6):
                    t_a = 294.15 + 0.2 * w_idx + 0.05 * h
                    # Make one supersaturated point (d2m_k > t2m_k) at w_idx=0, h=6
                    d_a = t_a + 1.5 if (w_idx == 0 and h == 6) else t_a - 8.0
                    weather_rows["aifs"].append(
                        {
                            "station": st,
                            "init_at": init_at,
                            "lead_hours": h,
                            "t2m_k": t_a,
                            "d2m_k": d_a,
                        }
                    )
                    t_g = 296.15 + 0.1 * w_idx + 0.04 * h
                    weather_rows["gfs"].append(
                        {
                            "station": st,
                            "init_at": init_at,
                            "lead_hours": h,
                            "t2m_k": t_g,
                            "d2m_k": t_g - 10.0,
                        }
                    )

    if include_extra_rows:
        unused_init = datetime(2024, 6, 1, 0, 0, tzinfo=UTC)
        start_rows.append(
            {
                "station": "unused_st",
                "init_at": unused_init,
                "lat": 45.0,
                "lon": -110.0,
                "stick_pct": 15.0,
                "t_c": 18.0,
                "rh_pct": 50.0,
            }
        )
        for arm in ("aifs", "gfs"):
            weather_rows[arm].append(
                {
                    "station": "unused_st",
                    "init_at": unused_init,
                    "lead_hours": 120,
                    "t2m_k": 290.15,
                    "d2m_k": 285.15,
                }
            )

    enr = make_enrolment(
        {"unit_id": u_ids, "cluster_id": c_ids, "valid_at": v_ats, "decide_by": d_bys}
    )
    write_enrolment(enr, folder / "enrolment.parquet")
    _write_starts(folder / "starts.parquet", start_rows)
    _write_weather(folder / "weather_aifs.parquet", weather_rows["aifs"])
    _write_weather(folder / "weather_gfs.parquet", weather_rows["gfs"])
    truth = make_truth(
        {"unit_id": u_ids, "cluster_id": c_ids, "truth": t_vals},
        units="percent",
        synthetic=True,
        label_version="synthetic-dfmc-v1",
    )
    return enr, truth, start_rows, weather_rows


def _manual_drive(
    start_pct: float,
    marks: dict[int, tuple[float, float]],
    lead: int,
    offset_pct: float,
    floor_pct: float,
    timelag_hours: float,
) -> float:
    m = start_pct
    for h0 in range(0, lead, 6):
        t0, r0 = marks[h0]
        t1, r1 = marks[h0 + 6]
        for s in range(1, 7):
            t, r = (t1, r1) if s == 6 else (t0 + (t1 - t0) * s / 6.0, r0 + (r1 - r0) * s / 6.0)
            d = max(emc_drying_pct(t, r) - offset_pct, floor_pct)
            w = max(emc_wetting_pct(t, r) - offset_pct, floor_pct)
            tgt = d if m > d else (w if m < w else m)
            m = moisture_after_pct(m, tgt, 1.0, timelag_hours)
    return m


def _make_contract(enr: Enrolment) -> Contract:
    cids = enr.table.column("cluster_id").to_pylist()
    return Contract(
        schema_version=SCHEMA_VERSION,
        contract_id="forecast-aifs-vs-gfs",
        study_id="dfmc-forecast-synthetic",
        question="Does AIFS beat GFS for ten-hour fuel moisture on synthetic weeks?",
        unit=Entity(namespace="raws", description="RAWS station valid time and lead"),
        cluster=Entity(namespace="week", description="UTC Monday week"),
        arms=Arms(candidate="aifs", baseline="gfs"),
        metric=MetricSpec(name=Metric.RMSE, units="percent"),
        decision=Decision(rule=Rule.DIRECTIONAL, minimum_meaningful_effect=0.0),
        inference=Inference(alpha=0.05, family_size=1, min_clusters=6, null_shape=Shape.NORMAL),
        timing=Timing(mode=TimingMode.HINDCAST),
        split=Split(
            kind=SplitKind.LEAVE_ONE_CLUSTER_OUT,
            scored_clusters_digest=cluster_digest(cids),
            enrolment_digest=enr.digest(),
        ),
        status=Status.EXPLORATORY,
        synthetic=True,
    )


def test_public_api_constants_and_no_truth_in_raw_forecasts() -> None:
    """SEAM: produce.py exports exact standard names, constants, and truth-free raw_forecasts."""
    mod = _load_produce()
    expected_all = [
        "FORECAST_ARMS",
        "PERSISTENCE",
        "STEP_HOURS",
        "LEADS",
        "TIMELAG_HOURS",
        "FLOOR_PCT",
        "Raw",
        "hourly",
        "drive",
        "training_weeks",
        "raw_forecasts",
        "produce",
    ]
    assert mod.__all__ == expected_all
    assert mod.FORECAST_ARMS == ("aifs", "gfs")
    assert mod.PERSISTENCE == "persistence"
    assert mod.STEP_HOURS == 6
    assert mod.LEADS == tuple(range(48, 121, 6))
    assert mod.TIMELAG_HOURS == 10.0
    assert mod.FLOOR_PCT == 0.5
    assert "truth" not in inspect.signature(mod.raw_forecasts).parameters


def test_hourly_matches_hand_interpolation_and_refuses_bad_inputs() -> None:
    """R10: hourly interpolates linearly between marks, ignores keys above last, and refuses bad."""
    mod = _load_produce()
    marks = {0: (10.0, 40.0), 6: (16.0, 52.0), 12: (22.0, 40.0), 18: (99.0, 99.0)}
    got = mod.hourly(marks, 12)
    assert list(got.keys()) == list(range(1, 13))
    assert got[6] == (16.0, 52.0)
    assert got[12] == (22.0, 40.0)
    for step in range(1, 6):
        assert math.isclose(got[step][0], 10.0 + step, rel_tol=0.0, abs_tol=1e-12)
        assert math.isclose(got[step][1], 40.0 + 2.0 * step, rel_tol=0.0, abs_tol=1e-12)
    for step in range(1, 6):
        assert math.isclose(got[6 + step][0], 16.0 + step, rel_tol=0.0, abs_tol=1e-12)
        assert math.isclose(got[6 + step][1], 52.0 - 2.0 * step, rel_tol=0.0, abs_tol=1e-12)

    for bad_last in (0, -6, 5, 7, 6.0, True, "6"):
        with pytest.raises(ValueError):
            mod.hourly(marks, bad_last)
    with pytest.raises(ValueError, match="6"):
        mod.hourly({0: (10.0, 40.0), 12: (22.0, 40.0)}, 12)
    with pytest.raises(ValueError, match="0"):
        mod.hourly({False: (10.0, 40.0), 6: (16.0, 52.0)}, 6)
    with pytest.raises(ValueError):
        mod.hourly("not_a_mapping", 6)
    with pytest.raises(ValueError):
        mod.hourly({0: (float("nan"), 40.0), 6: (16.0, 52.0)}, 6)


def test_drive_matches_stepwise_physics_all_branches_and_refusals() -> None:
    """R10: drive follows drying, wetting, deadband, and floor branches and refuses bad inputs."""
    mod = _load_produce()
    # Hour 1: dry air (m > d -> drying); Hour 2: wet air (m < w -> wetting);
    # Hour 3: compute deadband where w <= m <= d -> moisture unchanged.
    w1 = (35.0, 10.0)
    w2 = (10.0, 95.0)
    d1 = max(emc_drying_pct(*w1) - 1.0, 0.5)
    m1 = moisture_after_pct(20.0, d1, 1.0, 10.0)
    w_emc2 = max(emc_wetting_pct(*w2) - 1.0, 0.5)
    m2 = moisture_after_pct(m1, w_emc2, 1.0, 10.0)
    # Pick weather at hour 3 whose drying > m2 > wetting (deadband)
    w3 = (20.0, 80.0)
    d3 = emc_drying_pct(*w3) - 1.0
    w_emc3 = emc_wetting_pct(*w3) - 1.0
    # Adjust start so m2 sits strictly inside the deadband (w_emc3 < m2 < d3)
    m_mid = 0.5 * (w_emc3 + d3)
    assert w_emc3 < m_mid < d3
    got = mod.drive(20.0, {1: w1, 2: w2}, 1.0)
    assert math.isclose(got[1], m1, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(got[2], m2, rel_tol=0.0, abs_tol=1e-12)
    dead = mod.drive(m_mid, {1: w3}, 1.0)
    assert math.isclose(dead[1], m_mid, rel_tol=0.0, abs_tol=1e-12)

    # Large offset triggers FLOOR_PCT clamp
    floored = mod.drive(5.0, {1: (30.0, 20.0)}, 50.0)
    assert math.isclose(
        floored[1], moisture_after_pct(5.0, 0.5, 1.0, 10.0), rel_tol=0.0, abs_tol=1e-12
    )

    # Refusals
    for bad_weather in ({}, {1: w1, 3: w2}, {0: w1, 1: w2}, {True: w1}, "bad"):
        with pytest.raises(ValueError):
            mod.drive(10.0, bad_weather, 0.0)
    for bad_num in (float("nan"), float("inf"), True, "1.0"):
        with pytest.raises(ValueError):
            mod.drive(bad_num, {1: w1}, 0.0)
        with pytest.raises(ValueError):
            mod.drive(10.0, {1: w1}, bad_num)
    with pytest.raises(ValueError):
        mod.drive(-1.0, {1: w1}, 0.0)


def test_training_weeks_excludes_self_and_neighbours_and_refuses_invalid() -> None:
    """R4: training_weeks keeps Mondays over 7 days away and refuses fewer than two or bad dates."""
    mod = _load_produce()
    weeks = [
        "week:2024-07-29",
        "week:2024-07-01",
        "week:2024-07-15",
        "week:2024-07-08",
        "week:2024-07-22",
        "week:2024-07-29",
    ]
    assert mod.training_weeks("week:2024-07-01", weeks) == (
        "week:2024-07-15",
        "week:2024-07-22",
        "week:2024-07-29",
    )
    assert mod.training_weeks("week:2024-07-15", weeks) == ("week:2024-07-01", "week:2024-07-29")
    with pytest.raises(ValueError):
        mod.training_weeks("week:2024-07-08", weeks[:4])
    with pytest.raises(ValueError):
        mod.training_weeks("week:2024-07-02", weeks)  # Tuesday
    with pytest.raises(ValueError):
        mod.training_weeks("week:2024-07-01", ["week:2024-07-15", "week:2024-07-16"])
    with pytest.raises(ValueError):
        mod.training_weeks("week:2024-07-01", "week:2024-07-15")


def test_raw_forecasts_matches_independent_model_drives_once_and_records_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R9, R10: raw_forecasts matches independent physics, drives each start once, sets area."""
    mod = _load_produce()
    folder = tmp_path / "study"
    enr, _truth, start_rows, weather_rows = _build_fixture(folder, include_extra_rows=True)
    offset = 1.25

    drive_calls = 0
    real_drive = mod.drive

    def _counting_drive(start_pct, weather, offset_pct):
        nonlocal drive_calls
        drive_calls += 1
        return real_drive(start_pct, weather, offset_pct)

    monkeypatch.setattr(mod, "drive", _counting_drive)
    raw = mod.raw_forecasts(folder, ("aifs", "gfs"), offset)
    # 5 weeks * 2 stations = 10 unique starts; week 0 st_alpha has two leads (48, 72) driven once.
    # Across 2 forecast arms -> 10 * 2 = 20 drive calls (NOT 11 * 2 = 22).
    assert drive_calls == 20

    assert set(raw.values.keys()) == {"aifs", "gfs", "persistence"}
    assert raw.area.west == -121.5
    assert raw.area.east == -120.5
    assert raw.area.south == 38.5
    assert raw.area.north == 39.5

    assert tuple(i.source for i in raw.inputs) == ("era5", "gfs", "iem_hads")
    min_start = datetime(2024, 7, 2, 0, 0, tzinfo=UTC)
    max_start = datetime(2024, 7, 30, 0, 0, tzinfo=UTC)
    by_src = {i.source: i for i in raw.inputs}
    assert by_src["iem_hads"].data_from == min_start
    assert by_src["iem_hads"].data_to == max_start
    assert by_src["iem_hads"].digest == file_sha256(folder / "starts.parquet")
    assert by_src["era5"].data_from == min_start - timedelta(hours=6)
    assert by_src["era5"].data_to == max_start
    assert by_src["era5"].digest == file_sha256(folder / "weather_aifs.parquet")
    assert by_src["gfs"].data_from == min_start
    assert by_src["gfs"].data_to == max_start
    assert by_src["gfs"].digest == file_sha256(folder / "weather_gfs.parquet")
    assert all(i.latest_offset_hours is None for i in raw.inputs)

    # Independent check of every single unit across all arms (including supersaturated dewpoint)
    starts_by_key = {(r["station"], r["init_at"]): r for r in start_rows}
    w_by_arm: dict[str, dict[tuple[str, datetime], dict[int, tuple[float, float]]]] = {}
    for arm in ("aifs", "gfs"):
        w_by_arm[arm] = {}
        for r in weather_rows[arm]:
            key = (str(r["station"]), r["init_at"])
            assert isinstance(key[1], datetime)
            w_by_arm[arm].setdefault(key, {})[int(r["lead_hours"])] = (
                float(r["t2m_k"]),
                float(r["d2m_k"]),
            )
    ed = enr.table.to_pydict()
    for uid, valid_at in zip(ed["unit_id"], ed["valid_at"], strict=True):
        st = uid.split(":", 1)[1].split("@", 1)[0]
        lead = int(uid.rsplit("/f", 1)[1])
        init_at = valid_at - timedelta(hours=lead)
        sr = starts_by_key[(st, init_at)]
        assert raw.values["persistence"][uid] == float(sr["stick_pct"])
        for arm in ("aifs", "gfs"):
            marks: dict[int, tuple[float, float]] = {0: (float(sr["t_c"]), float(sr["rh_pct"]))}
            for h in range(6, lead + 1, 6):
                t2m_k, d2m_k = w_by_arm[arm][(st, init_at)][h]
                tc = t2m_k - 273.15
                tdc = min(d2m_k - 273.15, tc)
                marks[h] = (tc, relative_humidity_pct(tc, tdc))
            exp = _manual_drive(float(sr["stick_pct"]), marks, lead, offset, 0.5, 10.0)
            assert math.isclose(raw.values[arm][uid], exp, rel_tol=0.0, abs_tol=1e-12)

    # Single-arm call ignores absent other weather file
    gfs_dir = tmp_path / "gfs_only"
    _build_fixture(gfs_dir)
    (gfs_dir / "weather_aifs.parquet").unlink()
    raw_gfs = mod.raw_forecasts(gfs_dir, ("gfs",), offset)
    assert set(raw_gfs.values.keys()) == {"gfs", "persistence"}
    assert tuple(i.source for i in raw_gfs.inputs) == ("gfs", "iem_hads")


def test_raw_forecasts_refuses_missing_and_corrupt_files_and_bad_args(tmp_path: Path) -> None:
    """R9: raw_forecasts refuses bad args, missing files, corrupt files, and missing start/mark."""
    mod = _load_produce()
    ok_dir = tmp_path / "ok"
    _build_fixture(ok_dir)

    for bad_folder in (tmp_path / "missing", str(ok_dir), ok_dir / "starts.parquet"):
        with pytest.raises(ValueError):
            mod.raw_forecasts(bad_folder, ("aifs",), 0.0)
    for bad_arms in ((), "aifs", ("hrrr",), ("aifs", "aifs")):
        with pytest.raises(ValueError):
            mod.raw_forecasts(ok_dir, bad_arms, 0.0)
    with pytest.raises(ValueError):
        mod.raw_forecasts(ok_dir, ("aifs",), float("nan"))

    for fname in ("enrolment.parquet", "starts.parquet", "weather_aifs.parquet"):
        case = tmp_path / f"miss_{fname}"
        _build_fixture(case)
        (case / fname).unlink()
        with pytest.raises(ValueError, match=fname):
            mod.raw_forecasts(case, ("aifs",), 0.0)

        corrupt = tmp_path / f"corrupt_{fname}"
        _build_fixture(corrupt)
        (corrupt / fname).write_bytes(b"not a parquet file")
        with pytest.raises(ValueError):
            mod.raw_forecasts(corrupt, ("aifs",), 0.0)

    # Missing start refuses naming the unit
    miss_start = tmp_path / "miss_start"
    enr, _, start_rows, _ = _build_fixture(miss_start, include_extra_rows=False)
    _write_starts(miss_start / "starts.parquet", start_rows[1:])
    first_uid = enr.table.column("unit_id").to_pylist()[0]
    with pytest.raises(ValueError, match=first_uid):
        mod.raw_forecasts(miss_start, ("aifs",), 0.0)

    # Missing weather mark between 6h and lead refuses naming the unit
    miss_mark = tmp_path / "miss_mark"
    enr, _, _, w_rows = _build_fixture(miss_mark, include_extra_rows=False)
    kept_w = [
        r for r in w_rows["aifs"] if not (r["station"] == "st_alpha" and r["lead_hours"] == 18)
    ]
    _write_weather(miss_mark / "weather_aifs.parquet", kept_w)
    with pytest.raises(ValueError, match="raws:st_alpha@"):
        mod.raw_forecasts(miss_mark, ("aifs",), 0.0)


def test_raw_forecasts_refuses_bad_table_schemas_values_and_units(tmp_path: Path) -> None:
    """R9: raw_forecasts refuses bad columns, types, nulls, non-finite, dupes, and bad units."""
    mod = _load_produce()

    # Unknown column, wrong type, null value in starts.parquet
    for tag, tbl in (
        ("extra_col", pa.table({"a": [1]})),
        (
            "bad_ts",
            pa.table(
                {
                    "station": pa.array(["st_a"], type=pa.string()),
                    "init_at": pa.array([datetime(2024, 7, 2, 0, 0)], type=pa.timestamp("us")),
                    "lat": pa.array([38.0], type=pa.float64()),
                    "lon": pa.array([-120.0], type=pa.float64()),
                    "stick_pct": pa.array([10.0], type=pa.float64()),
                    "t_c": pa.array([20.0], type=pa.float64()),
                    "rh_pct": pa.array([40.0], type=pa.float64()),
                }
            ),
        ),
        (
            "null_val",
            pa.table(
                {
                    "station": pa.array(["st_a"], type=pa.string()),
                    "init_at": pa.array([datetime(2024, 7, 2, 0, 0, tzinfo=UTC)], type=_TS_UTC),
                    "lat": pa.array([38.0], type=pa.float64()),
                    "lon": pa.array([-120.0], type=pa.float64()),
                    "stick_pct": pa.array([None], type=pa.float64()),
                    "t_c": pa.array([20.0], type=pa.float64()),
                    "rh_pct": pa.array([40.0], type=pa.float64()),
                }
            ),
        ),
    ):
        case = tmp_path / f"starts_schema_{tag}"
        _build_fixture(case)
        pq.write_table(tbl, case / "starts.parquet")
        with pytest.raises(ValueError):
            mod.raw_forecasts(case, ("aifs",), 0.0)

    # Bad row values in starts.parquet
    for idx, mut in enumerate(
        (
            lambda rows: rows[0].update({"stick_pct": 0.0}),
            lambda rows: rows[0].update({"stick_pct": -1.0}),
            lambda rows: rows[0].update({"rh_pct": -0.1}),
            lambda rows: rows[0].update({"rh_pct": 100.1}),
            lambda rows: rows[0].update({"t_c": float("nan")}),
            lambda rows: rows[0].update({"station": "Bad-Name"}),
            lambda rows: rows.append(dict(rows[0])),
            lambda rows: rows.append(
                {**rows[0], "init_at": rows[0]["init_at"] + timedelta(hours=6), "lat": 41.0}
            ),
        )
    ):
        case = tmp_path / f"starts_val_{idx}"
        _, _, s_rows, _ = _build_fixture(case, include_extra_rows=False)
        mut(s_rows)
        _write_starts(case / "starts.parquet", s_rows)
        with pytest.raises(ValueError):
            mod.raw_forecasts(case, ("aifs",), 0.0)

    # Bad row values and types in weather_aifs.parquet
    for idx, mut in enumerate(
        (
            lambda rows: rows[0].update({"lead_hours": 3}),
            lambda rows: rows[0].update({"lead_hours": 126}),
            lambda rows: rows[0].update({"t2m_k": float("inf")}),
            lambda rows: rows[0].update({"station": "BAD"}),
            lambda rows: rows.append(dict(rows[0])),
        )
    ):
        case = tmp_path / f"weather_val_{idx}"
        _, _, _, w_rows = _build_fixture(case, include_extra_rows=False)
        mut(w_rows["aifs"])
        _write_weather(case / "weather_aifs.parquet", w_rows["aifs"])
        with pytest.raises(ValueError):
            mod.raw_forecasts(case, ("aifs",), 0.0)

    # Bad enrolment unit/cluster forms
    t0 = datetime(2024, 7, 4, 0, 0, tzinfo=UTC)
    for idx, (uid, cid, vat) in enumerate(
        (
            ("raws:st_alpha@20240704T0000Z/f48", "week:2024-07-01", t0),
            ("raws:st_alpha@20240704T0000Z/f042", "week:2024-07-01", t0),
            ("raws:st_alpha@20240704T0000Z/f126", "week:2024-07-01", t0),
            ("raws:st_alpha@20240704T0000Z/f048", "week:2024-07-01", t0 + timedelta(hours=1)),
            ("raws:st_alpha@20240704T0000Z/f048", "week:2024-07-02", t0),
            ("raws:st_alpha@20240704T0000Z/f048", "week:2024-06-24", t0),
            ("station:st_alpha@20240704T0000Z/f048", "week:2024-07-01", t0),
        )
    ):
        case = tmp_path / f"bad_enr_{idx}"
        _build_fixture(case)
        bad_enr = make_enrolment(
            {"unit_id": [uid], "cluster_id": [cid], "valid_at": [vat], "decide_by": [vat]}
        )
        write_enrolment(bad_enr, case / "enrolment.parquet")
        with pytest.raises(ValueError):
            mod.raw_forecasts(case, ("aifs",), 0.0)


def test_produce_correction_unclipped_subset_and_plans(tmp_path: Path) -> None:
    """R4, R9: produce applies equal-week bias correction without clipping and builds plans."""
    mod = _load_produce()
    folder = tmp_path / "prod"
    enr, truth, _, _ = _build_fixture(folder)
    raw = mod.raw_forecasts(folder, ("aifs", "gfs"), 0.5)
    clock, calls = _make_clock()
    rec, preds = mod.produce(raw, truth, run_id="run-001", weights_sha256=WEIGHTS_HEX, clock=clock)
    assert len(calls) == 2
    assert rec.started_at == calls[0]
    assert rec.finished_at == calls[1]
    assert rec.fitted is True
    assert rec.label_version == truth.label_version
    assert rec.seed is None and rec.cost is None and rec.device == "cpu"
    assert rec.code_version == "studies/dfmc_forecast"
    assert rec.code_digest == file_sha256(PRODUCE_PATH)
    assert rec.synthetic is True and rec.inputs == raw.inputs
    assert rec.weights_sha256 == WEIGHTS_HEX and rec.weights_licence == "cc-by-4.0"
    assert rec.plan.model_card == "aifs_single_1_1"
    assert rec.plan.model_inputs == ("era5",)
    assert rec.plan.variables == ("d2m", "t2m")
    assert rec.plan.lead_hours == tuple(range(6, 121, 6))
    assert rec.plan.area == raw.area
    assert preds.units == "percent" and preds.synthetic is True
    assert "issued_at" not in preds.table.column_names
    assert set(preds.arms) == {"aifs", "gfs", "persistence"}

    # Independent verification of equal-week bias correction (week 0 has 3 units, others have 2)
    td = truth.table.to_pydict()
    truth_by_u = dict(zip(td["unit_id"], td["truth"], strict=True))
    ed = enr.table.to_pydict()
    by_wk: dict[str, list[str]] = {}
    for u, c in zip(ed["unit_id"], ed["cluster_id"], strict=True):
        by_wk.setdefault(c, []).append(u)
    all_wks = sorted(by_wk)
    pd_tbl = preds.table.to_pydict()
    pred_map = {
        (a, u): p
        for a, u, p in zip(pd_tbl["arm"], pd_tbl["unit_id"], pd_tbl["prediction"], strict=True)
    }
    for w in all_wks:
        tws = mod.training_weeks(w, all_wks)
        for u in by_wk[w]:
            assert pred_map[("persistence", u)] == raw.values["persistence"][u]
        for arm in ("aifs", "gfs"):
            wk_errs = [
                sum(raw.values[arm][u] - truth_by_u[u] for u in by_wk[tw]) / len(by_wk[tw])
                for tw in tws
            ]
            corr = sum(wk_errs) / len(wk_errs)
            for u in by_wk[w]:
                assert math.isclose(
                    pred_map[(arm, u)], raw.values[arm][u] - corr, rel_tol=0.0, abs_tol=1e-12
                )

    # Subset clusters gives identical predictions for those weeks and identical plan
    sub_rec, sub_preds = mod.produce(
        raw,
        truth,
        run_id="run-sub",
        weights_sha256=WEIGHTS_HEX,
        clock=_make_clock()[0],
        clusters=("week:2024-07-15",),
    )
    assert sub_rec.plan == rec.plan
    assert tuple(f.scored for f in sub_rec.folds) == (("week:2024-07-15",),)
    sub_pd = sub_preds.table.to_pydict()
    for a, u, p in zip(sub_pd["arm"], sub_pd["unit_id"], sub_pd["prediction"], strict=True):
        assert p == pred_map[(a, u)]

    # Negative corrected prediction is NOT clipped (shift truth down so raw - truth is huge)
    low_truth = make_truth(
        {
            "unit_id": td["unit_id"],
            "cluster_id": td["cluster_id"],
            "truth": [-50.0] * len(td["unit_id"]),
        },
        units="percent",
        synthetic=True,
        label_version="low-v1",
    )
    _, neg_preds = mod.produce(
        raw, low_truth, run_id="run-neg", weights_sha256=WEIGHTS_HEX, clock=_make_clock()[0]
    )
    neg_aifs = [
        p
        for a, p in zip(
            neg_preds.table.column("arm").to_pylist(),
            neg_preds.table.column("prediction").to_pylist(),
            strict=True,
        )
        if a == "aifs"
    ]
    assert any(p < 0.0 for p in neg_aifs)

    # Without AIFS: model_card and its five fields are empty
    raw_gfs = mod.raw_forecasts(folder, ("gfs",), 0.5)
    g_rec, _ = mod.produce(
        raw_gfs, truth, run_id="run-gfs", weights_sha256=None, clock=_make_clock()[0]
    )
    assert g_rec.plan.model_card is None
    assert g_rec.plan.model_inputs == ()
    assert g_rec.plan.variables == ()
    assert g_rec.plan.lead_hours == ()
    assert g_rec.plan.area is None
    assert g_rec.weights_sha256 is None
    assert g_rec.weights_licence is None


def test_produce_refusals(tmp_path: Path) -> None:
    """R9: produce refuses mismatched truth, bad weights_sha256, bad clusters, and bad types."""
    mod = _load_produce()
    folder = tmp_path / "prod_refuse"
    _, truth, _, _ = _build_fixture(folder)
    raw = mod.raw_forecasts(folder, ("aifs", "gfs"), 0.5)
    raw_gfs = mod.raw_forecasts(folder, ("gfs",), 0.5)
    td = truth.table.to_pydict()

    with pytest.raises(ValueError):
        mod.produce(
            raw_gfs, truth, run_id="run-gfs-bad", weights_sha256=WEIGHTS_HEX, clock=_make_clock()[0]
        )
    with pytest.raises(ValueError):
        mod.produce(raw, truth, run_id="run-no-w", weights_sha256=None, clock=_make_clock()[0])
    with pytest.raises(ValueError):
        mod.produce(
            "not_raw", truth, run_id="r", weights_sha256=WEIGHTS_HEX, clock=_make_clock()[0]
        )
    with pytest.raises(ValueError):
        mod.produce(raw, truth, run_id="r", weights_sha256=WEIGHTS_HEX, clock="not_callable")

    bad_units_truth = make_truth(
        {"unit_id": td["unit_id"], "cluster_id": td["cluster_id"], "truth": td["truth"]},
        units="fraction",
        synthetic=True,
        label_version="bad-u",
    )
    with pytest.raises(ValueError):
        mod.produce(
            raw, bad_units_truth, run_id="r", weights_sha256=WEIGHTS_HEX, clock=_make_clock()[0]
        )
    short_truth = make_truth(
        {
            "unit_id": td["unit_id"][1:],
            "cluster_id": td["cluster_id"][1:],
            "truth": td["truth"][1:],
        },
        units="percent",
        synthetic=True,
        label_version="short",
    )
    with pytest.raises(ValueError):
        mod.produce(
            raw, short_truth, run_id="r", weights_sha256=WEIGHTS_HEX, clock=_make_clock()[0]
        )
    swapped_cids = [td["cluster_id"][-1], *td["cluster_id"][1:]]
    bad_cid_truth = make_truth(
        {"unit_id": td["unit_id"], "cluster_id": swapped_cids, "truth": td["truth"]},
        units="percent",
        synthetic=True,
        label_version="bad-cid",
    )
    with pytest.raises(ValueError):
        mod.produce(
            raw, bad_cid_truth, run_id="r", weights_sha256=WEIGHTS_HEX, clock=_make_clock()[0]
        )
    for bad_clusters in (
        (),
        "week:2024-07-01",
        ("week:2024-09-02",),
        ("week:2024-07-01",) * 2,
        [["week:2024-07-01"]],
    ):
        with pytest.raises(ValueError):
            mod.produce(
                raw,
                truth,
                run_id="r",
                weights_sha256=WEIGHTS_HEX,
                clock=_make_clock()[0],
                clusters=bad_clusters,
            )


def test_label_perturbation_isolation_and_far_week_sensitivity(tmp_path: Path) -> None:
    """R4: changing a scored week's label leaves its predictions intact; 3 weeks away changes it."""
    mod = _load_produce()
    folder = tmp_path / "iso"
    _, truth, _, _ = _build_fixture(folder)
    raw = mod.raw_forecasts(folder, ("aifs", "gfs"), 0.0)
    _, base = mod.produce(
        raw, truth, run_id="base", weights_sha256=WEIGHTS_HEX, clock=_make_clock()[0]
    )

    def _preds_for_week(ps: PredictionSet, week: str) -> dict[tuple[str, str], float]:
        d = ps.table.to_pydict()
        return {
            (a, u): p
            for a, u, c, p in zip(
                d["arm"], d["unit_id"], d["cluster_id"], d["prediction"], strict=True
            )
            if c == week
        }

    def _bump_week(wk: str, delta: float) -> TruthSet:
        td = truth.table.to_pydict()
        bumped = [
            v + delta if c == wk else v for c, v in zip(td["cluster_id"], td["truth"], strict=True)
        ]
        return make_truth(
            {"unit_id": td["unit_id"], "cluster_id": td["cluster_id"], "truth": bumped},
            units="percent",
            synthetic=True,
            label_version=f"{truth.label_version}+bump",
        )

    target_wk = "week:2024-07-01"
    base_wk = _preds_for_week(base, target_wk)

    # Perturbing the scored week itself changes no prediction of that week
    _, same_wk = mod.produce(
        raw,
        _bump_week(target_wk, 25.0),
        run_id="same",
        weights_sha256=WEIGHTS_HEX,
        clock=_make_clock()[0],
    )
    assert _preds_for_week(same_wk, target_wk) == base_wk

    # Perturbing a week three weeks away (2024-07-22) changes forecast arms, not persistence
    _, far_wk = mod.produce(
        raw,
        _bump_week("week:2024-07-22", 25.0),
        run_id="far",
        weights_sha256=WEIGHTS_HEX,
        clock=_make_clock()[0],
    )
    far_map = _preds_for_week(far_wk, target_wk)
    for (arm, uid), val in base_wk.items():
        if arm == "persistence":
            assert far_map[(arm, uid)] == val
        else:
            assert far_map[(arm, uid)] != val


def test_label_canary_passes_for_producer_and_fails_for_leaky_correction(tmp_path: Path) -> None:
    """R4: check_label_canary passes on produce and fails on an all-weeks leaky producer."""
    mod = _load_produce()
    folder = tmp_path / "canary"
    _, truth, _, _ = _build_fixture(folder)
    raw = mod.raw_forecasts(folder, ("aifs", "gfs"), 0.0)
    rec, preds = mod.produce(
        raw, truth, run_id="base", weights_sha256=WEIGHTS_HEX, clock=_make_clock()[0]
    )

    tasks = canary_tasks(rec, truth)
    reruns: list[tuple[RunRecord, PredictionSet]] = [
        mod.produce(raw, truth, run_id="ctrl", weights_sha256=WEIGHTS_HEX, clock=_make_clock()[0])
    ]
    for idx, task in enumerate(tasks):
        reruns.append(
            mod.produce(
                raw,
                task.truth,
                run_id=f"ans-{idx}",
                weights_sha256=WEIGHTS_HEX,
                clock=_make_clock()[0],
                clusters=task.clusters,
            )
        )
    res = check_label_canary(rec, preds, truth, reruns)
    assert res.status == CheckStatus.PASS

    # Leaky producer: uses ALL weeks (including the scored week) for the correction
    def _leaky_produce(t_set: TruthSet, run_id: str, scored: Sequence[str] | None = None):
        clean_rec, _ = mod.produce(
            raw,
            t_set,
            run_id=run_id,
            weights_sha256=WEIGHTS_HEX,
            clock=_make_clock()[0],
            clusters=scored,
        )
        ed, td = raw.enrolment.table.to_pydict(), t_set.table.to_pydict()
        t_u = dict(zip(td["unit_id"], td["truth"], strict=True))
        v_u = dict(zip(ed["unit_id"], ed["valid_at"], strict=True))
        by_wk: dict[str, list[str]] = {}
        for u, c in zip(ed["unit_id"], ed["cluster_id"], strict=True):
            by_wk.setdefault(c, []).append(u)
        all_wks = sorted(by_wk)
        sc = tuple(sorted(by_wk if scored is None else scored))
        rows = []
        for arm, m in raw.values.items():
            wk_err = {w: sum(m[u] - t_u[u] for u in by_wk[w]) / len(by_wk[w]) for w in all_wks}
            corr = sum(wk_err.values()) / len(wk_err)
            for w in sc:
                for u in by_wk[w]:
                    rows.append((u, w, arm, v_u[u], m[u] if arm == "persistence" else m[u] - corr))
        cols = dict(
            zip(
                ("unit_id", "cluster_id", "arm", "valid_at", "prediction"),
                zip(*rows, strict=True),
                strict=True,
            )
        )
        l_preds = make_predictions(cols, units="percent", synthetic=True, run_id=run_id)
        l_rec = RunRecord(
            schema_version=RUN_SCHEMA,
            run_id=run_id,
            plan=clean_rec.plan,
            started_at=clean_rec.started_at,
            finished_at=clean_rec.finished_at,
            code_version=clean_rec.code_version,
            code_digest=clean_rec.code_digest,
            weights_sha256=clean_rec.weights_sha256,
            weights_licence=clean_rec.weights_licence,
            fitted=True,
            label_version=t_set.label_version,
            folds=tuple(
                Fold(scored=f.scored, fitted_on=f.fitted_on, labels_until=None)
                for f in clean_rec.folds
            ),
            inputs=clean_rec.inputs,
            seed=None,
            device="cpu",
            synthetic=True,
            cost=None,
        )
        return l_rec, l_preds

    l_rec, l_preds = _leaky_produce(truth, "leaky-base")
    l_tasks = canary_tasks(l_rec, truth)
    l_reruns = [_leaky_produce(truth, "leaky-ctrl")] + [
        _leaky_produce(t.truth, f"leaky-ans-{i}", t.clusters) for i, t in enumerate(l_tasks)
    ]
    l_res = check_label_canary(l_rec, l_preds, truth, l_reruns)
    assert l_res.status == CheckStatus.FAIL


def test_aifs_plan_passes_check_fit_against_shipped_cards(tmp_path: Path) -> None:
    """R2: AIFS plan for a post-2022 period passes check_fit against shipped cards."""
    mod = _load_produce()
    folder = tmp_path / "fit"
    enr, truth, _, _ = _build_fixture(folder)
    raw = mod.raw_forecasts(folder, ("aifs", "gfs"), 0.0)
    rec, preds = mod.produce(
        raw, truth, run_id="fit-run", weights_sha256=WEIGHTS_HEX, clock=_make_clock()[0]
    )
    contract = _make_contract(enr)
    fit_model, fit_licence = check_fit(
        contract,
        rec.plan,
        load_model_cards(),
        load_source_cards(),
        default_policy().licences_allowed,
    )
    assert fit_model.status == CheckStatus.PASS
    assert fit_licence.status == CheckStatus.PASS
    assert check_inputs_present(rec, preds).status == CheckStatus.PASS
    assert check_clusters_disjoint(contract, rec, preds).status == CheckStatus.PASS
