"""Deterministic synthetic study generator for learning and testing (rules R9, R12)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from honua_fire import contract as ct
from honua_fire import predictions as pr
from honua_fire.enrolment import Enrolment, make_enrolment, write_enrolment
from honua_fire.leakage import canary_tasks
from honua_fire.run import RUN_SCHEMA, Fold, InputUse, RunPlan, RunRecord
from honua_fire.workspace import Workspace

__all__ = ["DEMO_CASES", "DEMO_FILES", "write_demo"]

DEMO_CASES = ("clean", "leak")
DEMO_FILES = (
    "contract.json",
    "plan.json",
    "record.json",
    "predictions.parquet",
    "truth.parquet",
    "enrolment.parquet",
    "rerun_control.json",
    "rerun_control.parquet",
    "rerun_mirror.json",
    "rerun_mirror.parquet",
    "rerun_draw.json",
    "rerun_draw.parquet",
)

_UNITS, _LV = "pct", "demo-labels-v1"
_T0 = datetime(2024, 7, 1, 12, 0, tzinfo=UTC)
_Row = tuple[int, str, str, datetime, datetime, float]


def _make_record(run_id: str, plan: RunPlan, fold: Fold, inp: InputUse, lv: str) -> RunRecord:
    return RunRecord(
        schema_version=RUN_SCHEMA,
        run_id=run_id,
        plan=plan,
        started_at=datetime(2024, 8, 1, 0, 0, tzinfo=UTC),
        finished_at=datetime(2024, 8, 1, 0, 5, tzinfo=UTC),
        code_version="demo",
        code_digest=ct.sha256_hex("demo-code"),
        weights_sha256=None,
        weights_licence=None,
        fitted=True,
        label_version=lv,
        folds=(fold,),
        inputs=(inp,),
        seed=0,
        device="cpu",
        synthetic=True,
        cost=None,
    )


def _make_preds(
    run_id: str, rows: list[_Row], truth: pr.TruthSet, *, leak: bool
) -> pr.PredictionSet:
    tmap = dict(
        zip(truth.table["unit_id"].to_pylist(), truth.table["truth"].to_pylist(), strict=True)
    )
    triples = [
        (uid, cid, arm, valid_at, val)
        for c, uid, cid, valid_at, _dec, base in rows
        for arm, val in (
            ("baseline", base + 2.0 + 0.25 * c),
            ("candidate", (float(tmap[uid]) if leak else base) + 0.4 + 0.05 * c),
        )
    ]
    cols = {
        k: [row[i] for row in triples]
        for i, k in enumerate(("unit_id", "cluster_id", "arm", "valid_at", "prediction"))
    }
    return pr.make_predictions(cols, units=_UNITS, synthetic=True, run_id=run_id)


def _make_contract(scored: tuple[str, ...], enrolment_digest: str) -> ct.Contract:
    return ct.Contract(
        schema_version=ct.SCHEMA_VERSION,
        contract_id="demo-contract",
        study_id="demo-study",
        question="Does the synthetic candidate lower MAE on held-out clusters?",
        unit=ct.Entity(namespace="station", description="Synthetic station unit"),
        cluster=ct.Entity(namespace="fire", description="Synthetic fire cluster"),
        arms=ct.Arms(candidate="candidate", baseline="baseline"),
        metric=ct.MetricSpec(name=ct.Metric.MAE, units=_UNITS),
        decision=ct.Decision(rule=ct.Rule.DIRECTIONAL, minimum_meaningful_effect=0.0),
        inference=ct.Inference(
            alpha=ct.DEFAULT_ALPHA, family_size=1, min_clusters=6, null_shape=ct.Shape.NORMAL
        ),
        timing=ct.Timing(mode=ct.TimingMode.HINDCAST),
        split=ct.Split(
            kind=ct.SplitKind.HOLDOUT,
            scored_clusters_digest=ct.cluster_digest(scored),
            enrolment_digest=enrolment_digest,
        ),
        status=ct.Status.CONFIRMATORY,
        synthetic=True,
    )


def _write_file(path: Path, obj: str | pr.PredictionSet | pr.TruthSet | Enrolment) -> None:
    try:
        if isinstance(obj, str):
            with path.open("x", encoding="utf-8") as fh:
                fh.write(f"{obj}\n")
            return
        with path.open("xb") as fh:
            if isinstance(obj, pr.PredictionSet):
                pr.write_predictions(obj, fh)
            elif isinstance(obj, pr.TruthSet):
                pr.write_truth(obj, fh)
            else:
                write_enrolment(obj, fh)
    except FileExistsError as exc:
        raise ValueError(f"demo file already exists: {path.name!r}") from exc


def write_demo(workspace: Workspace, case: str) -> tuple[str, ...]:
    """Write the twelve synthetic study files for a demo case into workspace root."""
    if not isinstance(workspace, Workspace):
        raise ValueError("workspace must be a Workspace")
    if not isinstance(case, str) or case not in DEMO_CASES:
        raise ValueError(f"case must be one of {DEMO_CASES}, got {case!r}")
    if any((workspace.root / n).exists() or (workspace.root / n).is_symlink() for n in DEMO_FILES):
        raise ValueError("one or more demo files already exist in workspace")
    targets = {name: workspace.resolve(name) for name in DEMO_FILES}
    scored = tuple(f"fire:s{c + 1:02d}" for c in range(8))
    fitted = tuple(f"fire:f{i + 1:02d}" for i in range(4))
    rows: list[_Row] = [
        (
            c,
            f"station:s{c + 1:02d}_u{u + 1}",
            cid,
            _T0 + timedelta(hours=6 * c + u),
            _T0 + timedelta(hours=6 * c + u - 1),
            float(10 + 2 * c + u),
        )
        for c, cid in enumerate(scored)
        for u in range(3)
    ]
    uids, cids = [r[1] for r in rows], [r[2] for r in rows]
    valids, decides, ys = [r[3] for r in rows], [r[4] for r in rows], [r[5] for r in rows]
    enrolment = make_enrolment(
        {"unit_id": uids, "cluster_id": cids, "valid_at": valids, "decide_by": decides}
    )
    contract = _make_contract(scored, enrolment.digest())
    plan = RunPlan(
        model_card=None,
        model_inputs=(),
        input_sources=("hrrr",),
        variables=(),
        area=None,
        lead_hours=(),
        valid_from=valids[0],
        valid_to=valids[-1],
    )
    fold = Fold(scored=scored, fitted_on=fitted, labels_until=datetime(2024, 6, 30, 0, tzinfo=UTC))
    inp = InputUse(
        source="hrrr",
        data_from=plan.valid_from,
        data_to=plan.valid_to,
        latest_offset_hours=-6.0,
        digest=ct.sha256_hex("demo"),
    )
    truth = pr.make_truth(
        {"unit_id": uids, "cluster_id": cids, "truth": ys},
        units=_UNITS,
        synthetic=True,
        label_version=_LV,
    )
    base_rec = _make_record("demo-run", plan, fold, inp, _LV)
    tasks = {t.kind: t.truth for t in canary_tasks(base_rec, truth)}
    leak = case == "leak"
    _write_file(targets["contract.json"], contract.canonical_json())
    _write_file(targets["plan.json"], ct.canonical_json(plan.model_dump(mode="json")))
    _write_file(targets["truth.parquet"], truth)
    _write_file(targets["enrolment.parquet"], enrolment)
    runs = (
        ("record.json", "predictions.parquet", "demo-run", truth),
        ("rerun_control.json", "rerun_control.parquet", "demo-run-control", truth),
        ("rerun_mirror.json", "rerun_mirror.parquet", "demo-run-mirror", tasks["mirror"]),
        ("rerun_draw.json", "rerun_draw.parquet", "demo-run-draw", tasks["draw"]),
    )
    for rec_name, pred_name, run_id, run_truth in runs:
        rec = _make_record(run_id, plan, fold, inp, run_truth.label_version)
        _write_file(targets[rec_name], ct.canonical_json(rec.model_dump(mode="json")))
        _write_file(targets[pred_name], _make_preds(run_id, rows, run_truth, leak=leak))
    return DEMO_FILES
