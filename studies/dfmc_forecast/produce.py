"""Producer for the ten-hour dead fuel moisture forecast study."""

import math
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from honua_fire import enrolment, predictions, run
from honua_fire.physics import humidity, moisture

__all__ = "FORECAST_ARMS PERSISTENCE STEP_HOURS LEADS TIMELAG_HOURS FLOOR_PCT".split()
__all__ += "Raw hourly drive training_weeks raw_forecasts produce".split()

FORECAST_ARMS, PERSISTENCE, STEP_HOURS = ("aifs", "gfs"), "persistence", 6
LEADS, _ALL_LEADS = tuple(range(48, 121, 6)), tuple(range(STEP_HOURS, 121, STEP_HOURS))
TIMELAG_HOURS, FLOOR_PCT, _Pair = 10.0, 0.5, tuple[float, float]
_ST_RE, _WEEK_RE = re.compile(r"[a-z0-9_]+"), re.compile(r"week:(\d{4}-\d{2}-\d{2})")
_UNIT_RE = re.compile(r"raws:([a-z0-9_]+)@(\d{8}T\d{4}Z)/f(\d{3})")
_S_SPEC = "station:s init_at:t lat:f lon:f stick_pct:f t_c:f rh_pct:f"
_W_SPEC = "station:s init_at:t lead_hours:i t2m_k:f d2m_k:f"


@dataclass(frozen=True)
class Raw:
    enrolment: enrolment.Enrolment
    values: Mapping[str, Mapping[str, float]]
    inputs: tuple[run.InputUse, ...]
    area: run.Area


def _num(v: object, name: str) -> float:
    if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v!r}")
    return float(v)


def _pair(v: object, name: str) -> _Pair:
    if isinstance(v, str | bytes) or not isinstance(v, Sequence) or len(v) != 2:
        raise ValueError(f"{name} must be a (temp_c, rh_pct) pair")
    return _num(v[0], f"{name}[0]"), _num(v[1], f"{name}[1]")


def _parse_week(week: object) -> date:
    if not isinstance(week, str) or (m := _WEEK_RE.fullmatch(week)) is None:
        raise ValueError(f"invalid week cluster: {week!r}")
    if (mon := date.fromisoformat(m.group(1))).weekday() != 0:
        raise ValueError(f"week cluster is not a Monday: {week!r}")
    return mon


def _read_table(path: Path, spec_s: str) -> list[tuple[object, ...]]:
    spec = dict(p.split(":") for p in spec_s.split())
    if not path.is_file():
        raise ValueError(f"missing required file: {path.name}")
    try:
        tbl = pq.read_table(path)
    except (pa.ArrowInvalid, OSError) as exc:
        raise ValueError(f"missing or invalid Parquet file {path.name}: {exc}") from exc
    if len(tbl.column_names) != len(spec) or set(tbl.column_names) != set(spec):
        raise ValueError(f"{path.name}: unexpected columns {tbl.column_names}")
    cols, chk = [], {"s": pa.types.is_string, "f": pa.types.is_float64, "i": pa.types.is_int64}
    for n, k in spec.items():
        ft, col = tbl.schema.field(n).type, tbl.column(n)
        ts = pa.types.is_timestamp(ft) and ft.unit == "us" and ft.tz in ("UTC", "+00:00")
        if col.null_count or not (ts if k == "t" else chk[k](ft)):
            raise ValueError(f"{path.name}: column {n!r} has nulls or wrong type")
        vs = col.to_pylist()
        bad_f = k == "f" and any(not math.isfinite(v) for v in vs)
        if bad_f or (n == "station" and any(_ST_RE.fullmatch(v) is None for v in vs)):
            raise ValueError(f"{path.name}: invalid value in {n!r}")
        cols.append([v.astimezone(UTC) for v in vs] if k == "t" else vs)
    return list(zip(*cols, strict=True))


def hourly(marks: Mapping[int, _Pair], last: int) -> dict[int, _Pair]:
    bad_l = isinstance(last, bool) or not isinstance(last, int) or last <= 0 or last % STEP_HOURS
    if not isinstance(marks, Mapping) or bad_l:
        raise ValueError(f"invalid marks or last={last!r}")
    clean = {k: v for k, v in marks.items() if isinstance(k, int) and not isinstance(k, bool)}
    n, req, out = STEP_HOURS, range(0, last + 1, STEP_HOURS), {}
    if miss := [h for h in req if h not in clean]:
        raise ValueError(f"missing mark at hour {miss[0]}")
    pts = {h: _pair(clean[h], f"marks[{h}]") for h in req}
    for h0 in range(0, last, n):
        (t0, r0), (t1, r1) = pts[h0], pts[h0 + n]
        out |= {h0 + s: (t0 + (t1 - t0) * s / n, r0 + (r1 - r0) * s / n) for s in range(1, n)}
        out[h0 + n] = (t1, r1)
    return out


def drive(start_pct: float, weather: Mapping[int, _Pair], offset_pct: float) -> dict[int, float]:
    m, off, out = _num(start_pct, "start_pct"), _num(offset_pct, "offset_pct"), {}
    bad_w = not isinstance(weather, Mapping) or not weather
    if bad_w or any(isinstance(k, bool) or not isinstance(k, int) for k in weather):
        raise ValueError("weather must be a non-empty mapping with integer hour keys")
    if set(weather) != (exp := set(range(1, len(weather) + 1))):
        raise ValueError(f"weather hours missing {sorted(exp - set(weather))}")
    for h in range(1, len(weather) + 1):
        t, rh = _pair(weather[h], f"weather[{h}]")
        d = max(moisture.emc_drying_pct(t, rh) - off, FLOOR_PCT)
        w = max(moisture.emc_wetting_pct(t, rh) - off, FLOOR_PCT)
        tgt = d if m > d else (w if m < w else m)
        out[h] = m = moisture.moisture_after_pct(m, tgt, 1.0, TIMELAG_HOURS)
    return out


def training_weeks(week: str, weeks: Collection[str]) -> tuple[str, ...]:
    t = _parse_week(week)
    if isinstance(weeks, str | bytes) or not isinstance(weeks, Collection):
        raise ValueError("weeks must be a collection of week cluster ids")
    if len(kept := tuple(sorted({w for w in weeks if abs((_parse_week(w) - t).days) > 7}))) < 2:
        raise ValueError(f"fewer than two training weeks for {week}")
    return kept


def _parse_enrolment(enr: enrolment.Enrolment, starts: Mapping[tuple[str, datetime], tuple]):
    ed, groups, pers = enr.table.to_pydict(), {}, {}
    for uid, cid, val in zip(ed["unit_id"], ed["cluster_id"], ed["valid_at"], strict=True):
        if (m := _UNIT_RE.fullmatch(uid)) is None or (lead := int(m.group(3))) not in LEADS:
            raise ValueError(f"invalid unit_id or lead: {uid!r}")
        v = val.astimezone(UTC)
        p = datetime.strptime(m.group(2), "%Y%m%dT%H%MZ").replace(tzinfo=UTC)
        if p != v or v.date() - timedelta(days=v.date().weekday()) != _parse_week(cid):
            raise ValueError(f"unit {uid} valid time or cluster {cid} mismatch")
        if (key := (m.group(1), v - timedelta(hours=lead))) not in starts:
            raise ValueError(f"unit {uid} missing start for {key[0]} at {key[1].isoformat()}")
        groups.setdefault(key, []).append((uid, lead))
        pers[uid] = starts[key][0]
    return groups, pers


def _drive_arm(arm: str, path: Path, groups, starts, off: float) -> dict[str, float]:
    weather, out, rh_fn = {}, {}, humidity.relative_humidity_pct
    for st, init, lead, t2m, d2m in _read_table(path, _W_SPEC):
        if lead not in _ALL_LEADS or lead in (slot := weather.setdefault((st, init), {})):
            raise ValueError(f"invalid or duplicate lead {lead!r} for {st} in {path.name}")
        slot[lead] = (t2m, d2m)
    for key, items in groups.items():
        slot = weather.get(key, {})
        for uid, lead in items:
            if miss := [h for h in range(STEP_HOURS, lead + 1, STEP_HOURS) if h not in slot]:
                raise ValueError(f"unit {uid} missing {arm} mark at lead {miss[0]}h")
        max_l, (stick, t0, rh0) = max(lead for _, lead in items), starts[key]
        marks = {0: (t0, rh0)}
        for h in range(STEP_HOURS, max_l + 1, STEP_HOURS):
            marks[h] = (tc := slot[h][0] - 273.15, rh_fn(tc, min(slot[h][1] - 273.15, tc)))
        traj = drive(stick, hourly(marks, max_l), off)
        out |= {uid: traj[lead] for uid, lead in items}
    return out


def raw_forecasts(folder: Path, arms: Sequence[str], offset_pct: float) -> Raw:
    bad_a = isinstance(arms, str | bytes) or not isinstance(arms, Sequence) or not arms
    if not isinstance(folder, Path) or not folder.is_dir() or bad_a:
        raise ValueError("folder must be an existing dir Path and arms a non-empty sequence")
    if any(a not in FORECAST_ARMS for a in arms) or len(set(arms)) != len(arms):
        raise ValueError(f"invalid or repeated arms: {arms!r}")
    off, ep = _num(offset_pct, "offset_pct"), folder / "enrolment.parquet"
    if not ep.is_file():
        raise ValueError(f"missing required file: {ep.name}")
    enr, starts, pos, sp = enrolment.read_enrolment(ep), {}, {}, folder / "starts.parquet"
    for st, init, la, lo, sk, tc, rv in _read_table(sp, _S_SPEC):
        ok = -90 <= la <= 90 and -180 <= lo <= 180 and sk > 0 and 0 <= rv <= 100
        if not ok or pos.setdefault(st, (la, lo)) != (la, lo) or (st, init) in starts:
            raise ValueError(f"invalid or duplicate start for {st} in {sp.name}")
        starts[(st, init)] = (sk, tc, rv)
    groups, pers = _parse_enrolment(enr, starts)
    t0, t1, iu, inps = min(k[1] for k in groups), max(k[1] for k in groups), run.InputUse, []
    lats, lons = [pos[k[0]][0] for k in groups], [pos[k[0]][1] for k in groups]
    area = run.Area(west=min(lons), south=min(lats), east=max(lons), north=max(lats))
    vals, files, dt = {PERSISTENCE: pers}, [("iem_hads", t0, sp)], timedelta(hours=STEP_HOURS)
    for arm in arms:
        wp = folder / f"weather_{arm}.parquet"
        vals[arm] = _drive_arm(arm, wp, groups, starts, off)
        files.append(("era5", t0 - dt, wp) if arm == "aifs" else ("gfs", t0, wp))
    for s, df, p in sorted(files):
        d = sha256(p.read_bytes()).hexdigest()
        inps.append(iu(source=s, data_from=df, data_to=t1, latest_offset_hours=None, digest=d))
    return Raw(enr, vals, tuple(inps), area)


def _prep(raw: Raw, truth: predictions.TruthSet, clusters: Sequence[str] | None):
    ed, td = raw.enrolment.table.to_pydict(), truth.table.to_pydict()
    eu, tu, ok_a = ed["unit_id"], td["unit_id"], (PERSISTENCE, *FORECAST_ARMS)
    emap = dict(zip(eu, ed["cluster_id"], strict=True))
    tmap = dict(zip(tu, td["cluster_id"], strict=True))
    if truth.units != "percent" or emap != tmap:
        bad = sorted(u for u in emap if emap[u] != tmap.get(u))
        ext = sorted(tmap.keys() - emap.keys())
        raise ValueError(f"truth mismatch: {truth.units!r} bad={bad[:5]} extra={ext[:5]}")
    if not isinstance(raw.values, Mapping) or not raw.values:
        raise ValueError("raw.values must be a non-empty mapping")
    for a, m in raw.values.items():
        bad_m = a not in ok_a or not isinstance(m, Mapping) or set(m) != set(emap)
        if bad_m or any(_num(v, a) is None for v in m.values()):
            raise ValueError(f"invalid raw values for arm {a!r}")
    by_wk = {c: [u for u, cc in emap.items() if cc == c] for c in sorted(set(emap.values()))}
    if (cs := clusters) is not None:
        ok_c = isinstance(cs, Sequence) and not isinstance(cs, str | bytes) and bool(cs)
        bad_c = not ok_c or any(not isinstance(c, str) or c not in by_wk for c in cs)
        if bad_c or len(set(cs)) != len(cs):
            raise ValueError(f"invalid or unknown clusters: {cs!r}")
    v_u, t_u = dict(zip(eu, ed["valid_at"], strict=True)), dict(zip(tu, td["truth"], strict=True))
    return by_wk, v_u, t_u, tuple(sorted(by_wk if clusters is None else clusters))


def produce(raw, truth, *, run_id, weights_sha256, clock, clusters=None):
    if not (isinstance(raw, Raw) and isinstance(truth, predictions.TruthSet) and callable(clock)):
        raise ValueError("produce requires (Raw, TruthSet) and a callable clock")
    started, (by_wk, v_u, t_u, scored) = clock(), _prep(raw, truth, clusters)
    if (has_aifs := "aifs" in raw.values) != (weights_sha256 is not None):
        raise ValueError("weights_sha256 is required iff arm 'aifs' is present")
    t_map = {w: training_weeks(w, tuple(sorted(by_wk))) for w in scored}
    folds = tuple(run.Fold(scored=(w,), fitted_on=t_map[w], labels_until=None) for w in scored)
    rows, need = [], {tw for tws in t_map.values() for tw in tws}
    for a, m in raw.values.items():
        we = {w: sum(m[u] - t_u[u] for u in by_wk[w]) / len(by_wk[w]) for w in need}
        for w in scored:
            c = None if a == PERSISTENCE else sum(we[t] for t in t_map[w]) / len(t_map[w])
            rows.extend((u, w, a, v_u[u], m[u] if c is None else m[u] - c) for u in by_wk[w])
    cn, mk = "unit_id cluster_id arm valid_at prediction".split(), predictions.make_predictions
    cols = dict(zip(cn, zip(*rows, strict=True), strict=True))
    preds = mk(cols, units="percent", synthetic=truth.synthetic, run_id=run_id)
    vs, pa = v_u.values(), ("aifs_single_1_1", ("era5",), ("d2m", "t2m"), raw.area, _ALL_LEADS)
    pv, srcs = pa if has_aifs else (None, (), (), None, ()), tuple(i.source for i in raw.inputs)
    pk = dict(zip("model_card model_inputs variables area lead_hours".split(), pv, strict=True))
    plan = run.RunPlan(input_sources=srcs, valid_from=min(vs), valid_to=max(vs), **pk)
    r = {"schema_version": run.RUN_SCHEMA, "run_id": run_id, "plan": plan, "fitted": True}
    r |= {"started_at": started, "finished_at": clock(), "device": "cpu", "seed": None}
    r |= {"code_version": "studies/dfmc_forecast", "cost": None, "folds": folds}
    r |= {"code_digest": sha256(Path(__file__).read_bytes()).hexdigest(), "inputs": raw.inputs}
    r |= {"weights_sha256": weights_sha256, "weights_licence": "cc-by-4.0" if has_aifs else None}
    return run.RunRecord(**r, label_version=truth.label_version, synthetic=truth.synthetic), preds
