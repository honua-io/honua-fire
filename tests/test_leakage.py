"""Tests for split disjointness, canary tasks, and label-canary leakage checks (rule R4)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import fields
from datetime import UTC, datetime, timedelta
from typing import Any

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
from honua_fire.leakage import (
    CANARY_KINDS,
    CanaryTask,
    canary_tasks,
    check_clusters_disjoint,
    check_label_canary,
)
from honua_fire.predictions import PredictionSet, TruthSet, make_predictions, make_truth
from honua_fire.run import RUN_SCHEMA, Area, Cost, Fold, InputUse, RunPlan, RunRecord

HEX_A = "a" * 64
HEX_B = "b" * 64
HEX_C = "c" * 64
T0 = datetime(2024, 7, 1, 0, 0, tzinfo=UTC)
T1 = datetime(2024, 7, 2, 0, 0, tzinfo=UTC)


def _contract(split_kind: SplitKind, clusters: list[str]) -> Contract:
    return Contract(
        schema_version=SCHEMA_VERSION,
        prior_work=example_prior_work(),
        contract_id="ctr-leak",
        study_id="study-leak",
        question="Does candidate improve error without label leakage?",
        unit=Entity(namespace="raws", description="station-hour"),
        cluster=Entity(namespace="fire", description="fire"),
        arms=Arms(candidate="cand", baseline="base"),
        metric=MetricSpec(name=Metric.RMSE, units="k"),
        decision=Decision(rule=Rule.DIRECTIONAL, minimum_meaningful_effect=0.1),
        inference=Inference(alpha=0.05, family_size=1, min_clusters=6, null_shape=Shape.NORMAL),
        timing=Timing(mode=TimingMode.HINDCAST),
        split=Split(
            kind=split_kind,
            scored_clusters_digest=cluster_digest(clusters),
            enrolment_digest=HEX_B,
        ),
        status=Status.EXPLORATORY,
    )


def _plan(
    *,
    model_card: str | None = None,
    input_sources: tuple[str, ...] = ("hrrr",),
    valid_to: datetime = T1,
) -> RunPlan:
    if model_card is None:
        return RunPlan(
            model_card=None,
            model_inputs=(),
            input_sources=input_sources,
            variables=(),
            area=None,
            lead_hours=(),
            valid_from=T0,
            valid_to=valid_to,
        )
    return RunPlan(
        model_card=model_card,
        model_inputs=("hrrr",),
        input_sources=input_sources,
        variables=("t2m",),
        area=Area(west=-125.0, south=32.0, east=-114.0, north=42.0),
        lead_hours=(6,),
        valid_from=T0,
        valid_to=valid_to,
    )


def _input_use(source: str = "hrrr", digest: str = HEX_C) -> InputUse:
    return InputUse(
        source=source,
        data_from=T0,
        data_to=T1,
        latest_offset_hours=-6.0,
        digest=digest,
    )


def _record(
    run_id: str,
    folds: tuple[Fold, ...],
    *,
    fitted: bool = True,
    label_version: str | None = "labels-1",
    plan: RunPlan | None = None,
    code_version: str = "0.3.0",
    code_digest: str = HEX_A,
    weights_sha256: str | None = None,
    weights_licence: str | None = None,
    inputs: tuple[InputUse, ...] = (),
    seed: int | None = 7,
    device: str = "cpu",
    synthetic: bool = False,
    cost: Cost | None = None,
    started_at: datetime = T0,
    finished_at: datetime = T1,
) -> RunRecord:
    use_plan = plan or _plan()
    has_card = use_plan.model_card is not None
    return RunRecord(
        schema_version=RUN_SCHEMA,
        run_id=run_id,
        plan=use_plan,
        started_at=started_at,
        finished_at=finished_at,
        code_version=code_version,
        code_digest=code_digest,
        weights_sha256=(weights_sha256 or HEX_B) if has_card else None,
        weights_licence=(weights_licence or "apache-2.0") if has_card else None,
        fitted=fitted,
        label_version=label_version if fitted else None,
        folds=folds,
        inputs=inputs,
        seed=seed,
        device=device,
        synthetic=synthetic,
        cost=cost,
    )


def _preds(
    run_id: str,
    rows: list[tuple[str, str, str, datetime, float]],
    *,
    issued_times: list[datetime] | None = None,
    units: str = "k",
    synthetic: bool = False,
) -> PredictionSet:
    cols: dict[str, Any] = {
        "unit_id": [r[0] for r in rows],
        "cluster_id": [r[1] for r in rows],
        "arm": [r[2] for r in rows],
        "valid_at": [r[3] for r in rows],
        "prediction": [r[4] for r in rows],
    }
    if issued_times is not None:
        cols["issued_at"] = issued_times
    return make_predictions(cols, units=units, synthetic=synthetic, run_id=run_id)


def _truth(
    rows: list[tuple[str, str, float]],
    *,
    units: str = "k",
    synthetic: bool = False,
    label_version: str = "labels-1",
) -> TruthSet:
    return make_truth(
        {
            "unit_id": [r[0] for r in rows],
            "cluster_id": [r[1] for r in rows],
            "truth": [r[2] for r in rows],
        },
        units=units,
        synthetic=synthetic,
        label_version=label_version,
    )


def _independent_tag(truth_digest: str, scored_clusters: tuple[str, ...]) -> str:
    cd = hashlib.sha256(
        json.dumps(sorted(set(scored_clusters)), separators=(",", ":"), ensure_ascii=True).encode(
            "utf-8"
        )
    ).hexdigest()
    return hashlib.sha256(f"{truth_digest}:{cd}".encode()).hexdigest()[:16]


def test_canary_tasks_mirror_hand_worked_and_omitted_fold() -> None:
    """R4: mirror tasks swap binary and multi-valued labels by hand and skip unchanged folds."""
    assert CANARY_KINDS == ("mirror", "draw")
    assert tuple(f.name for f in fields(CanaryTask)) == ("fold", "kind", "clusters", "truth")

    # 1. Two distinct values (0.0, 1.0) across two folds
    truth_bin = _truth(
        [
            ("raws:u1", "fire:a", 0.0),
            ("raws:u2", "fire:a", 1.0),
            ("raws:u3", "fire:b", 1.0),
            ("raws:u4", "fire:b", 0.0),
        ],
        units="prob",
        synthetic=False,
        label_version="v1",
    )
    folds_bin = (
        Fold(scored=("fire:b",), fitted_on=("fire:a",), labels_until=None),
        Fold(scored=("fire:a",), fitted_on=("fire:b",), labels_until=None),
    )
    rec_bin = _record("base", folds_bin, label_version="v1")
    tasks_bin = canary_tasks(rec_bin, truth_bin)

    # Ordering: fold 0 (mirror, draw), then fold 1 (mirror, draw)
    assert [(t.fold, t.kind, t.clusters) for t in tasks_bin] == [
        (0, "mirror", ("fire:b",)),
        (0, "draw", ("fire:b",)),
        (1, "mirror", ("fire:a",)),
        (1, "draw", ("fire:a",)),
    ]

    # Hand-worked labels for fold 0 (fire:b swapped; fire:a untouched)
    t0_mirror = tasks_bin[0]
    assert t0_mirror.truth.synthetic is True
    assert t0_mirror.truth.units == "prob"
    assert t0_mirror.truth.table.column("unit_id").to_pylist() == [
        "raws:u1",
        "raws:u2",
        "raws:u3",
        "raws:u4",
    ]
    assert t0_mirror.truth.table.column("cluster_id").to_pylist() == [
        "fire:a",
        "fire:a",
        "fire:b",
        "fire:b",
    ]
    assert t0_mirror.truth.table.column("truth").to_pylist() == [0.0, 1.0, 0.0, 1.0]
    tag_b = _independent_tag(truth_bin.digest(), ("fire:b",))
    assert t0_mirror.truth.label_version == f"v1+canary.mirror.{tag_b}"

    # Hand-worked labels for fold 1 (fire:a swapped; fire:b untouched)
    t1_mirror = tasks_bin[2]
    assert t1_mirror.truth.table.column("truth").to_pylist() == [1.0, 0.0, 1.0, 0.0]
    tag_a = _independent_tag(truth_bin.digest(), ("fire:a",))
    assert t1_mirror.truth.label_version == f"v1+canary.mirror.{tag_a}"

    # 2. More than two distinct values (1.0, 2.0, 5.0): middle value 2.0 mirrors to itself
    truth_multi = _truth(
        [
            ("raws:u1", "fire:a", 1.0),
            ("raws:u2", "fire:a", 2.0),
            ("raws:u3", "fire:b", 2.0),
            ("raws:u4", "fire:b", 2.0),
            ("raws:u5", "fire:c", 5.0),
        ],
        units="k",
        label_version="v3",
    )
    folds_multi = (
        Fold(scored=("fire:a",), fitted_on=("fire:b", "fire:c"), labels_until=None),
        Fold(scored=("fire:b",), fitted_on=("fire:a", "fire:c"), labels_until=None),
        Fold(scored=("fire:c",), fitted_on=("fire:a", "fire:b"), labels_until=None),
    )
    tasks_multi = canary_tasks(_record("base", folds_multi, label_version="v3"), truth_multi)
    # Fold 1 (fire:b) has only label 2.0 -> mirror changes nothing -> no mirror task for fold 1
    assert [(t.fold, t.kind) for t in tasks_multi] == [
        (0, "mirror"),
        (0, "draw"),
        (1, "draw"),
        (2, "mirror"),
        (2, "draw"),
    ]
    # Fold 0 mirror: u1 (1.0 -> 5.0), u2 (2.0 -> 2.0); u3, u4, u5 untouched
    assert tasks_multi[0].truth.table.column("truth").to_pylist() == [5.0, 2.0, 2.0, 2.0, 5.0]
    # Fold 2 mirror: u5 (5.0 -> 1.0); u1..u4 untouched
    assert tasks_multi[3].truth.table.column("truth").to_pylist() == [1.0, 2.0, 2.0, 2.0, 1.0]

    # 3. Four distinct values (1.0, 2.0, 5.0, 9.0) with a multi-cluster fold: 1<->9, 2<->5
    truth_four = _truth(
        [
            ("raws:u1", "fire:a", 1.0),
            ("raws:u2", "fire:b", 2.0),
            ("raws:u3", "fire:c", 5.0),
            ("raws:u4", "fire:c", 9.0),
        ],
        units="k",
        label_version="v4",
    )
    folds_four = (Fold(scored=("fire:a", "fire:b"), fitted_on=("fire:c",), labels_until=None),)
    tasks_four = canary_tasks(_record("base", folds_four, label_version="v4"), truth_four)
    assert tasks_four[0].kind == "mirror"
    assert tasks_four[0].clusters == ("fire:a", "fire:b")
    assert tasks_four[0].truth.table.column("truth").to_pylist() == [9.0, 5.0, 5.0, 9.0]
    tag_ab = _independent_tag(truth_four.digest(), ("fire:a", "fire:b"))
    assert tasks_four[0].truth.label_version == f"v4+canary.mirror.{tag_ab}"


def test_canary_tasks_draw_independent_hashlib_and_retry_attempt() -> None:
    """R4: draw labels match independent hashlib calculation including attempt retry past 0."""
    # Case where attempt 0 leaves both units in fire:a unchanged, so attempt 1 is used for both
    truth = _truth(
        [
            ("raws:u0", "fire:a", 1.0),
            ("raws:u1", "fire:a", 1.0),
            ("raws:u2", "fire:b", 2.0),
            ("raws:u3", "fire:b", 3.0),
        ],
        units="k",
        label_version="lv-2",
    )
    base_digest = truth.digest()
    orig_units = ["raws:u0", "raws:u1", "raws:u2", "raws:u3"]
    orig_labels = [1.0, 1.0, 2.0, 3.0]

    def _hand_draw(scored_idx: list[int]) -> tuple[int, list[float]]:
        attempt = 0
        while True:
            cand = list(orig_labels)
            for idx in scored_idx:
                h = hashlib.sha256(
                    f"{base_digest}:{attempt}:{orig_units[idx]}".encode()
                ).hexdigest()
                cand[idx] = orig_labels[int(h[:16], 16) % len(orig_units)]
            if cand != orig_labels:
                return attempt, cand
            attempt += 1

    attempt_a, expected_a = _hand_draw([0, 1])
    attempt_b, expected_b = _hand_draw([2, 3])
    assert attempt_a >= 1  # confirms attempt 0 changed nothing and a later attempt was used

    folds = (
        Fold(scored=("fire:a",), fitted_on=("fire:b",), labels_until=None),
        Fold(scored=("fire:b",), fitted_on=("fire:a",), labels_until=None),
    )
    tasks = canary_tasks(_record("base", folds, label_version="lv-2"), truth)
    draw_a = [t for t in tasks if t.fold == 0 and t.kind == "draw"][0]
    draw_b = [t for t in tasks if t.fold == 1 and t.kind == "draw"][0]

    assert draw_a.truth.table.column("truth").to_pylist() == expected_a
    assert draw_b.truth.table.column("truth").to_pylist() == expected_b
    assert draw_a.truth.synthetic is True
    assert (
        draw_a.truth.label_version
        == f"lv-2+canary.draw.{_independent_tag(base_digest, ('fire:a',))}"
    )
    assert (
        draw_b.truth.label_version
        == f"lv-2+canary.draw.{_independent_tag(base_digest, ('fire:b',))}"
    )
    # Verify attempt_b's independent draw digest matches exactly
    expected_truth_a = make_truth(
        {
            "unit_id": orig_units,
            "cluster_id": ["fire:a", "fire:a", "fire:b", "fire:b"],
            "truth": expected_a,
        },
        units="k",
        synthetic=True,
        label_version=f"lv-2+canary.draw.{_independent_tag(base_digest, ('fire:a',))}",
    )
    assert draw_a.truth.digest() == expected_truth_a.digest()
    assert attempt_b >= 0


def test_canary_tasks_all_four_refusals_and_wrong_types() -> None:
    """R4: canary_tasks refuses unfitted runs, bad label_version, flat truth, missing cluster."""
    truth = _truth([("raws:u1", "fire:a", 0.0), ("raws:u2", "fire:b", 1.0)], label_version="lv-1")
    folds_fit = (Fold(scored=("fire:a",), fitted_on=("fire:b",), labels_until=None),)
    folds_unfit = (Fold(scored=("fire:a",), fitted_on=(), labels_until=None),)

    # 1. record.fitted is False
    with pytest.raises(ValueError):
        canary_tasks(_record("r", folds_unfit, fitted=False), truth)

    # 2. label_version mismatch
    with pytest.raises(ValueError):
        canary_tasks(_record("r", folds_fit, label_version="lv-other"), truth)

    # 3. all labels in truth are equal
    const_truth = _truth(
        [("raws:u1", "fire:a", 2.5), ("raws:u2", "fire:b", 2.5)], label_version="lv-1"
    )
    with pytest.raises(ValueError):
        canary_tasks(_record("r", folds_fit, label_version="lv-1"), const_truth)

    # 4. scored cluster has no unit in truth
    folds_missing = (Fold(scored=("fire:missing",), fitted_on=("fire:b",), labels_until=None),)
    with pytest.raises(ValueError):
        canary_tasks(_record("r", folds_missing, label_version="lv-1"), truth)

    # Wrong argument types
    with pytest.raises(ValueError):
        canary_tasks("bad", truth)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        canary_tasks(_record("r", folds_fit, label_version="lv-1"), "bad")  # type: ignore[arg-type]


def test_check_clusters_disjoint_all_four_fails_split_shapes_and_reasons() -> None:
    """R4: check_clusters_disjoint isolates all four fail rules and tests every split kind shape."""
    preds_two = _preds(
        "r1",
        [("raws:u1", "fire:a", "cand", T0, 1.0), ("raws:u2", "fire:b", "cand", T0, 2.0)],
    )
    preds_one = _preds("r1", [("raws:u1", "fire:a", "cand", T0, 1.0)])

    # PASS for each of the three split kinds
    rec_holdout = _record(
        "r1", (Fold(scored=("fire:a", "fire:b"), fitted_on=("fire:c",), labels_until=None),)
    )
    res_ho = check_clusters_disjoint(
        _contract(SplitKind.HOLDOUT, ["fire:a", "fire:b"]), rec_holdout, preds_two
    )
    assert res_ho.check == "split.clusters_disjoint" and res_ho.status == CheckStatus.PASS

    rec_cf = _record(
        "r1",
        (
            Fold(scored=("fire:a",), fitted_on=("fire:b",), labels_until=None),
            Fold(scored=("fire:b",), fitted_on=("fire:a",), labels_until=None),
        ),
    )
    assert (
        check_clusters_disjoint(
            _contract(SplitKind.CLUSTER_FOLDS, ["fire:a", "fire:b"]), rec_cf, preds_two
        ).status
        == CheckStatus.PASS
    )
    assert (
        check_clusters_disjoint(
            _contract(SplitKind.LEAVE_ONE_CLUSTER_OUT, ["fire:a", "fire:b"]), rec_cf, preds_two
        ).status
        == CheckStatus.PASS
    )

    # FAIL 1 alone: cluster in both scored and fitted_on -> names cluster
    rec_overlap = _record(
        "r1",
        (
            Fold(scored=("fire:a",), fitted_on=("fire:a", "fire:b"), labels_until=None),
            Fold(scored=("fire:b",), fitted_on=("fire:a",), labels_until=None),
        ),
    )
    r_f1 = check_clusters_disjoint(
        _contract(SplitKind.CLUSTER_FOLDS, ["fire:a", "fire:b"]), rec_overlap, preds_two
    )
    assert r_f1.status == CheckStatus.FAIL and "fire:a" in r_f1.reason

    # FAIL 2 alone (record has cluster absent from predictions) -> names cluster
    rec_extra_scored = _record(
        "r1",
        (Fold(scored=("fire:a", "fire:z"), fitted_on=("fire:c",), labels_until=None),),
    )
    r_f2a = check_clusters_disjoint(
        _contract(SplitKind.HOLDOUT, ["fire:a"]), rec_extra_scored, preds_one
    )
    assert r_f2a.status == CheckStatus.FAIL and "fire:z" in r_f2a.reason

    # FAIL 2 alone (predictions has cluster not scored in record) -> names cluster
    rec_only_a = _record(
        "r1", (Fold(scored=("fire:a",), fitted_on=("fire:c",), labels_until=None),)
    )
    r_f2b = check_clusters_disjoint(
        _contract(SplitKind.HOLDOUT, ["fire:a", "fire:b"]), rec_only_a, preds_two
    )
    assert r_f2b.status == CheckStatus.FAIL and "fire:b" in r_f2b.reason

    # FAIL 3 alone: prediction clusters digest differs from contract scored_clusters_digest
    r_f3 = check_clusters_disjoint(
        _contract(SplitKind.HOLDOUT, ["fire:a", "fire:other"]), rec_holdout, preds_two
    )
    assert r_f3.status == CheckStatus.FAIL

    # FAIL 4 alone for each split kind:
    # holdout with 2 folds fails
    r_f4_ho = check_clusters_disjoint(
        _contract(SplitKind.HOLDOUT, ["fire:a", "fire:b"]), rec_cf, preds_two
    )
    assert r_f4_ho.status == CheckStatus.FAIL
    # cluster_folds with 1 fold fails
    r_f4_cf = check_clusters_disjoint(
        _contract(SplitKind.CLUSTER_FOLDS, ["fire:a", "fire:b"]), rec_holdout, preds_two
    )
    assert r_f4_cf.status == CheckStatus.FAIL
    # leave_one_cluster_out with a fold scoring 2 clusters fails
    r_f4_loco = check_clusters_disjoint(
        _contract(SplitKind.LEAVE_ONE_CLUSTER_OUT, ["fire:a", "fire:b"]), rec_holdout, preds_two
    )
    assert r_f4_loco.status == CheckStatus.FAIL

    # Wrong argument types refused
    ctr = _contract(SplitKind.HOLDOUT, ["fire:a", "fire:b"])
    with pytest.raises(ValueError):
        check_clusters_disjoint("bad", rec_holdout, preds_two)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        check_clusters_disjoint(ctr, "bad", preds_two)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        check_clusters_disjoint(ctr, rec_holdout, "bad")  # type: ignore[arg-type]


def _make_clean_canary_setup(
    *, with_issued: bool = False
) -> tuple[
    RunRecord,
    PredictionSet,
    TruthSet,
    tuple[CanaryTask, ...],
    list[tuple[RunRecord, PredictionSet]],
]:
    truth = _truth(
        [
            ("raws:u1", "fire:a", 0.0),
            ("raws:u2", "fire:a", 1.0),
            ("raws:u3", "fire:b", 1.0),
            ("raws:u4", "fire:b", 0.0),
        ],
        label_version="labels-1",
    )
    folds = (
        Fold(scored=("fire:a",), fitted_on=("fire:b",), labels_until=None),
        Fold(scored=("fire:b",), fitted_on=("fire:a",), labels_until=None),
    )
    rows = [
        ("raws:u1", "fire:a", "cand", T0, 0.2),
        ("raws:u2", "fire:a", "cand", T0, 0.8),
        ("raws:u3", "fire:b", "cand", T1, 0.7),
        ("raws:u4", "fire:b", "cand", T1, 0.3),
    ]
    issued = [T0, T0, T0, T0] if with_issued else None
    base_rec = _record("baseline", folds, label_version="labels-1")
    base_preds = _preds("baseline", rows, issued_times=issued)
    tasks = canary_tasks(base_rec, truth)
    reruns: list[tuple[RunRecord, PredictionSet]] = [
        (
            _record("ctrl-all", folds, label_version="labels-1"),
            _preds("ctrl-all", rows, issued_times=issued),
        )
    ]
    for idx, task in enumerate(tasks):
        rid = f"ans-{idx}"
        fold_rows = [r for r in rows if r[1] in task.clusters]
        fold_issued = [T0 for _ in fold_rows] if with_issued else None
        reruns.append(
            (
                _record(rid, (folds[task.fold],), label_version=task.truth.label_version),
                _preds(rid, fold_rows, issued_times=fold_issued),
            )
        )
    return base_rec, base_preds, truth, tasks, reruns


def test_check_label_canary_not_applicable_and_first_not_run_bullet() -> None:
    """R4: check_label_canary returns NOT_APPLICABLE if unfitted and ignores reruns on gaps."""
    base_rec, base_preds, truth, tasks, clean_reruns = _make_clean_canary_setup()
    # Build a rerun list that would cause FAIL on a valid baseline
    failing_reruns = list(clean_reruns)
    bad_ans_rec = failing_reruns[1][0]
    failing_reruns[1] = (
        bad_ans_rec,
        _preds(
            bad_ans_rec.run_id,
            [("raws:u1", "fire:a", "cand", T0, 9.9), ("raws:u2", "fire:a", "cand", T0, 0.8)],
        ),
    )
    assert (
        check_label_canary(base_rec, base_preds, truth, failing_reruns).status == CheckStatus.FAIL
    )

    # NOT_APPLICABLE when record.fitted is False
    unfit_rec = _record(
        "baseline",
        (Fold(scored=("fire:a", "fire:b"), fitted_on=(), labels_until=None),),
        fitted=False,
    )
    r_na = check_label_canary(unfit_rec, base_preds, truth, failing_reruns)
    assert r_na.check == "split.label_canary" and r_na.status == CheckStatus.NOT_APPLICABLE

    # First NOT_RUN bullet case 1: label_version differs -> names both; reruns ignored
    other_truth = _truth(
        [
            ("raws:u1", "fire:a", 0.0),
            ("raws:u2", "fire:a", 1.0),
            ("raws:u3", "fire:b", 1.0),
            ("raws:u4", "fire:b", 0.0),
        ],
        label_version="labels-99",
    )
    r_lv = check_label_canary(base_rec, base_preds, other_truth, failing_reruns)
    assert r_lv.status == CheckStatus.NOT_RUN
    assert "labels-1" in r_lv.reason and "labels-99" in r_lv.reason

    # First NOT_RUN bullet case 2: all labels in truth are equal -> reruns ignored
    const_truth = _truth(
        [
            ("raws:u1", "fire:a", 1.0),
            ("raws:u2", "fire:a", 1.0),
            ("raws:u3", "fire:b", 1.0),
            ("raws:u4", "fire:b", 1.0),
        ],
        label_version="labels-1",
    )
    r_eq = check_label_canary(base_rec, base_preds, const_truth, failing_reruns)
    assert r_eq.status == CheckStatus.NOT_RUN

    # First NOT_RUN bullet case 3: scored cluster missing from truth -> names cluster
    short_truth = _truth(
        [("raws:u1", "fire:a", 0.0), ("raws:u2", "fire:a", 1.0)],
        label_version="labels-1",
    )
    r_mt = check_label_canary(base_rec, base_preds, short_truth, failing_reruns)
    assert r_mt.status == CheckStatus.NOT_RUN and "fire:b" in r_mt.reason

    # First NOT_RUN bullet case 4: scored cluster missing from predictions -> names cluster
    short_preds = _preds(
        "baseline",
        [("raws:u1", "fire:a", "cand", T0, 0.2), ("raws:u2", "fire:a", "cand", T0, 0.8)],
    )
    r_mp = check_label_canary(base_rec, short_preds, truth, failing_reruns)
    assert r_mp.status == CheckStatus.NOT_RUN and "fire:b" in r_mp.reason


def test_check_label_canary_pass_fail_and_six_unusable_conditions() -> None:
    """R4: check_label_canary passes clean reruns, fails leaks, and rejects 6 unusable cases."""
    base_rec, base_preds, truth, tasks, clean_reruns = _make_clean_canary_setup()

    # 1. Clean PASS with one control scoring every fold
    r_ok = check_label_canary(base_rec, base_preds, truth, clean_reruns)
    assert r_ok.check == "split.label_canary" and r_ok.status == CheckStatus.PASS

    # Allowed differing record fields (times, device, cost, synthetic, code_version, labels_until)
    alt_ctrl_folds = (
        Fold(scored=("fire:a",), fitted_on=("fire:b",), labels_until=T0),
        Fold(scored=("fire:b",), fitted_on=("fire:a",), labels_until=T0),
    )
    alt_ctrl_rec = _record(
        "ctrl-alt",
        alt_ctrl_folds,
        label_version="labels-1",
        started_at=T0 + timedelta(hours=1),
        finished_at=T1 + timedelta(hours=1),
        device="cuda:0",
        cost=Cost(estimate_usd=0.5, cap_usd=2.0),
        synthetic=True,
        code_version="0.3.1-dev",
    )
    alt_ctrl_preds = _preds(
        "ctrl-alt",
        [
            ("raws:u1", "fire:a", "cand", T0, 0.2),
            ("raws:u2", "fire:a", "cand", T0, 0.8),
            ("raws:u3", "fire:b", "cand", T1, 0.7),
            ("raws:u4", "fire:b", "cand", T1, 0.3),
        ],
        synthetic=True,
    )
    assert (
        check_label_canary(
            base_rec, base_preds, truth, [(alt_ctrl_rec, alt_ctrl_preds), *clean_reruns[1:]]
        ).status
        == CheckStatus.PASS
    )

    # 2. Clean PASS with one control per fold
    per_fold_controls = [
        (
            _record("ctrl-f0", (base_rec.folds[0],), label_version="labels-1"),
            _preds(
                "ctrl-f0",
                [("raws:u1", "fire:a", "cand", T0, 0.2), ("raws:u2", "fire:a", "cand", T0, 0.8)],
            ),
        ),
        (
            _record("ctrl-f1", (base_rec.folds[1],), label_version="labels-1"),
            _preds(
                "ctrl-f1",
                [("raws:u3", "fire:b", "cand", T1, 0.7), ("raws:u4", "fire:b", "cand", T1, 0.3)],
            ),
        ),
    ]
    assert (
        check_label_canary(
            base_rec, base_preds, truth, [*per_fold_controls, *clean_reruns[1:]]
        ).status
        == CheckStatus.PASS
    )

    # 3. FAIL for a differing answer -> reason names run_id and task kind (mirror and draw)
    for task_idx, expected_kind in ((0, "mirror"), (1, "draw")):
        mod = list(clean_reruns)
        ans_rec = mod[1 + task_idx][0]
        mod[1 + task_idx] = (
            ans_rec,
            _preds(
                ans_rec.run_id,
                [("raws:u1", "fire:a", "cand", T0, 0.25), ("raws:u2", "fire:a", "cand", T0, 0.8)],
            ),
        )
        r_fail = check_label_canary(base_rec, base_preds, truth, mod)
        assert r_fail.status == CheckStatus.FAIL
        assert ans_rec.run_id in r_fail.reason and expected_kind in r_fail.reason

    # 4. Each of the six unusable conditions alone (with differing predictions -> NOT_RUN, not FAIL)
    diff_rows_f0 = [("raws:u1", "fire:a", "cand", T0, 99.0), ("raws:u2", "fire:a", "cand", T0, 0.8)]
    t0_lv = tasks[0].truth.label_version
    f0 = (base_rec.folds[0],)

    # Cond 1: predictions run_id != record run_id
    u1 = (_record("bad-u1", f0, label_version=t0_lv), _preds("wrong-id", diff_rows_f0))
    r_u1 = check_label_canary(base_rec, base_preds, truth, [*clean_reruns, u1])
    assert r_u1.status == CheckStatus.NOT_RUN and "bad-u1" in r_u1.reason

    # Cond 2a: duplicate rerun run_id (both unusable -> differing one does not give FAIL)
    u2_a = (_record("dup-id", f0, label_version=t0_lv), _preds("dup-id", diff_rows_f0))
    u2_b = (_record("dup-id", f0, label_version=t0_lv), _preds("dup-id", diff_rows_f0))
    r_u2a = check_label_canary(base_rec, base_preds, truth, [*clean_reruns, u2_a, u2_b])
    assert r_u2a.status == CheckStatus.NOT_RUN and "dup-id" in r_u2a.reason

    # Cond 2b: rerun run_id == baseline record.run_id
    u2_base = (_record("baseline", f0, label_version=t0_lv), _preds("baseline", diff_rows_f0))
    r_u2b = check_label_canary(base_rec, base_preds, truth, [*clean_reruns, u2_base])
    assert r_u2b.status == CheckStatus.NOT_RUN and "baseline" in r_u2b.reason

    # Cond 3: rerun fitted is False
    u3 = (
        _record(
            "bad-unfit",
            (Fold(scored=("fire:a",), fitted_on=(), labels_until=None),),
            fitted=False,
        ),
        _preds("bad-unfit", diff_rows_f0),
    )
    r_u3 = check_label_canary(base_rec, base_preds, truth, [*clean_reruns, u3])
    assert r_u3.status == CheckStatus.NOT_RUN and "bad-unfit" in r_u3.reason

    # Cond 4: each of code_digest, seed, plan, inputs, and weights_sha256 differing alone
    for rid, kwargs in (
        ("bad-code", {"code_digest": HEX_B}),
        ("bad-seed", {"seed": 99}),
        ("bad-plan", {"plan": _plan(valid_to=T1 + timedelta(days=1))}),
        ("bad-inputs", {"inputs": (_input_use("hrrr"),)}),
    ):
        u4 = (_record(rid, f0, label_version=t0_lv, **kwargs), _preds(rid, diff_rows_f0))
        r_u4 = check_label_canary(base_rec, base_preds, truth, [*clean_reruns, u4])
        assert r_u4.status == CheckStatus.NOT_RUN and rid in r_u4.reason

    # Cond 4 (weights_sha256 specifically, using a model_card plan)
    card_plan = _plan(model_card="fourcastnet3")
    base_card = _record(
        "base-card",
        base_rec.folds,
        plan=card_plan,
        weights_sha256=HEX_B,
        label_version="labels-1",
    )
    clean_card_reruns = [
        (
            _record(
                r.run_id,
                r.folds,
                plan=card_plan,
                weights_sha256=HEX_B,
                label_version=r.label_version,
            ),
            p,
        )
        for r, p in clean_reruns
    ]
    u4_w = (
        _record("bad-weights", f0, plan=card_plan, weights_sha256=HEX_C, label_version=t0_lv),
        _preds("bad-weights", diff_rows_f0),
    )
    r_u4w = check_label_canary(base_card, base_preds, truth, [*clean_card_reruns, u4_w])
    assert r_u4w.status == CheckStatus.NOT_RUN and "bad-weights" in r_u4w.reason

    # Cond 5: unknown label_version
    u5 = (_record("bad-lv", f0, label_version="unknown-lv"), _preds("bad-lv", diff_rows_f0))
    r_u5 = check_label_canary(base_rec, base_preds, truth, [*clean_reruns, u5])
    assert r_u5.status == CheckStatus.NOT_RUN and "bad-lv" in r_u5.reason

    # Cond 6a: control scores no fold of baseline record
    u6_ctrl = (
        _record(
            "bad-ctrl-fold",
            (Fold(scored=("fire:other",), fitted_on=("fire:b",), labels_until=None),),
            label_version="labels-1",
        ),
        _preds("bad-ctrl-fold", [("raws:u9", "fire:other", "cand", T0, 1.0)]),
    )
    r_u6a = check_label_canary(base_rec, base_preds, truth, [*clean_reruns, u6_ctrl])
    assert r_u6a.status == CheckStatus.NOT_RUN and "bad-ctrl-fold" in r_u6a.reason

    # Cond 6b: answer does not score the fold of its task (scores fold 1 instead of fold 0)
    u6_ans = (
        _record("bad-ans-fold", (base_rec.folds[1],), label_version=t0_lv),
        _preds(
            "bad-ans-fold",
            [("raws:u3", "fire:b", "cand", T1, 99.0), ("raws:u4", "fire:b", "cand", T1, 0.3)],
        ),
    )
    r_u6b = check_label_canary(base_rec, base_preds, truth, [*clean_reruns, u6_ans])
    assert r_u6b.status == CheckStatus.NOT_RUN and "bad-ans-fold" in r_u6b.reason


def test_check_label_canary_control_edge_cases_columns_and_precedence() -> None:
    """R4: check_label_canary tests control edge cases, all columns, other folds, precedence."""
    base_rec, base_preds, truth, tasks, clean_reruns = _make_clean_canary_setup(with_issued=True)
    rows_f0 = [("raws:u1", "fire:a", "cand", T0, 0.2), ("raws:u2", "fire:a", "cand", T0, 0.8)]
    rows_f1 = [("raws:u3", "fire:b", "cand", T1, 0.7), ("raws:u4", "fire:b", "cand", T1, 0.3)]
    diff_f0 = [
        ("raws:u1", "fire:a", "cand", T0, 0.2 + 1e-12),
        ("raws:u2", "fire:a", "cand", T0, 0.8),
    ]
    diff_f1 = [("raws:u3", "fire:b", "cand", T1, 0.75), ("raws:u4", "fire:b", "cand", T1, 0.3)]

    # 1. Fold with no control -> NOT_RUN naming fold's clusters, even if answer on that fold differs
    only_f1_ctrl = (
        _record("ctrl-f1", (base_rec.folds[1],), label_version="labels-1"),
        _preds("ctrl-f1", rows_f1, issued_times=[T0, T0]),
    )
    ans0_diff = (
        clean_reruns[1][0],
        _preds(clean_reruns[1][0].run_id, diff_f0, issued_times=[T0, T0]),
    )
    r_noctrl = check_label_canary(
        base_rec, base_preds, truth, [only_f1_ctrl, ans0_diff, *clean_reruns[2:]]
    )
    assert r_noctrl.status == CheckStatus.NOT_RUN and "fire:a" in r_noctrl.reason

    # 2. Control that differs on fold 0 -> NOT_RUN even when answer on fold 0 differs
    ctrl_f0_bad = (
        _record("ctrl-f0-bad", (base_rec.folds[0],), label_version="labels-1"),
        _preds("ctrl-f0-bad", diff_f0, issued_times=[T0, T0]),
    )
    r_cbad_same = check_label_canary(
        base_rec, base_preds, truth, [ctrl_f0_bad, only_f1_ctrl, ans0_diff, *clean_reruns[2:]]
    )
    assert r_cbad_same.status == CheckStatus.NOT_RUN and "fire:a" in r_cbad_same.reason

    # ...and FAIL when an answer differs on fold 1 whose control repeats!
    ans2_diff = (
        clean_reruns[3][0],
        _preds(clean_reruns[3][0].run_id, diff_f1, issued_times=[T0, T0]),
    )
    r_cbad_other = check_label_canary(
        base_rec,
        base_preds,
        truth,
        [ctrl_f0_bad, only_f1_ctrl, clean_reruns[1], clean_reruns[2], ans2_diff, clean_reruns[4]],
    )
    assert (
        r_cbad_other.status == CheckStatus.FAIL and clean_reruns[3][0].run_id in r_cbad_other.reason
    )

    # 3. Task without an answer -> NOT_RUN naming task's label_version
    missing_task_lv = tasks[1].truth.label_version
    r_noans = check_label_canary(
        base_rec, base_preds, truth, [clean_reruns[0], clean_reruns[1], *clean_reruns[3:]]
    )
    assert r_noans.status == CheckStatus.NOT_RUN and missing_task_lv in r_noans.reason

    # 4. Two controls of one fold, one repeats and one differs -> NOT_RUN (even if ans differs)
    r_two_ctrls = check_label_canary(
        base_rec, base_preds, truth, [clean_reruns[0], ctrl_f0_bad, ans0_diff, *clean_reruns[2:]]
    )
    assert r_two_ctrls.status == CheckStatus.NOT_RUN and "fire:a" in r_two_ctrls.reason

    # 5. Rerun whose fold has other fitted_on clusters does not repeat baseline
    alt_fit_fold = Fold(scored=("fire:a",), fitted_on=("fire:other",), labels_until=None)
    alt_fit_ctrl = (
        _record("ctrl-altfit", (alt_fit_fold, base_rec.folds[1]), label_version="labels-1"),
        _preds("ctrl-altfit", [*rows_f0, *rows_f1], issued_times=[T0, T0, T0, T0]),
    )
    assert (
        check_label_canary(base_rec, base_preds, truth, [alt_fit_ctrl, *clean_reruns[1:]]).status
        == CheckStatus.NOT_RUN
    )
    alt_fit_ans = (
        _record("ans-altfit", (alt_fit_fold,), label_version=tasks[0].truth.label_version),
        _preds("ans-altfit", rows_f0, issued_times=[T0, T0]),
    )
    assert (
        check_label_canary(
            base_rec, base_preds, truth, [clean_reruns[0], alt_fit_ans, *clean_reruns[2:]]
        ).status
        == CheckStatus.FAIL
    )

    # 6. Rows compared in every column: value, valid_at, issued_at, arm, missing unit/column
    ans0_rec = clean_reruns[1][0]
    column_mutations = [
        _preds(ans0_rec.run_id, diff_f0, issued_times=[T0, T0]),  # prediction value (1e-12)
        _preds(
            ans0_rec.run_id,
            [("raws:u1", "fire:a", "cand", T0 + timedelta(seconds=1), 0.2), rows_f0[1]],
            issued_times=[T0, T0],
        ),  # valid_at
        _preds(ans0_rec.run_id, rows_f0, issued_times=[T0 - timedelta(seconds=1), T0]),  # issued_at
        _preds(
            ans0_rec.run_id,
            [
                ("raws:u1", "fire:a", "other_arm", T0, 0.2),
                ("raws:u2", "fire:a", "other_arm", T0, 0.8),
            ],
            issued_times=[T0, T0],
        ),  # arm
        _preds(ans0_rec.run_id, [rows_f0[0]], issued_times=[T0]),  # missing unit
        _preds(ans0_rec.run_id, rows_f0, issued_times=None),  # missing issued_at column
    ]
    for mutated_preds in column_mutations:
        r_col = check_label_canary(
            base_rec,
            base_preds,
            truth,
            [clean_reruns[0], (ans0_rec, mutated_preds), *clean_reruns[2:]],
        )
        assert r_col.status == CheckStatus.FAIL

    # Extra column (baseline lacks issued_at, rerun has issued_at) -> FAIL
    b_no_iss, p_no_iss, t_no_iss, _, rr_no_iss = _make_clean_canary_setup(with_issued=False)
    extra_col_ans = (
        rr_no_iss[1][0],
        _preds(rr_no_iss[1][0].run_id, rows_f0, issued_times=[T0, T0]),
    )
    assert (
        check_label_canary(
            b_no_iss, p_no_iss, t_no_iss, [rr_no_iss[0], extra_col_ans, *rr_no_iss[2:]]
        ).status
        == CheckStatus.FAIL
    )

    # 7. Other folds of an answer are not compared (differs on fold 1 only -> PASS)
    ans0_both_folds = (
        _record("ans0-all", base_rec.folds, label_version=tasks[0].truth.label_version),
        _preds("ans0-all", [*rows_f0, *diff_f1], issued_times=[T0, T0, T0, T0]),
    )
    assert (
        check_label_canary(
            base_rec, base_preds, truth, [clean_reruns[0], ans0_both_folds, *clean_reruns[2:]]
        ).status
        == CheckStatus.PASS
    )

    # 8. FAIL before NOT_RUN: fold 0 fails while fold 1 has no control and task 3 is missing
    ctrl_f0_ok = (
        _record("ctrl-f0-ok", (base_rec.folds[0],), label_version="labels-1"),
        _preds("ctrl-f0-ok", rows_f0, issued_times=[T0, T0]),
    )
    r_prec = check_label_canary(base_rec, base_preds, truth, [ctrl_f0_ok, ans0_diff])
    assert r_prec.status == CheckStatus.FAIL and ans0_diff[0].run_id in r_prec.reason

    # Two answers for the same task: one repeats, second differs -> FAIL naming second
    ans0_second_bad = (
        _record("ans-0-dup-bad", (base_rec.folds[0],), label_version=tasks[0].truth.label_version),
        _preds("ans-0-dup-bad", diff_f0, issued_times=[T0, T0]),
    )
    r_two_ans = check_label_canary(base_rec, base_preds, truth, [*clean_reruns, ans0_second_bad])
    assert r_two_ans.status == CheckStatus.FAIL and "ans-0-dup-bad" in r_two_ans.reason

    # Multi-cluster fold: first cluster matches, second cluster differs -> FAIL
    mc_fold = (Fold(scored=("fire:a", "fire:b"), fitted_on=("fire:c",), labels_until=None),)
    mc_rec = _record("mc-base", mc_fold, label_version="labels-1")
    mc_truth = _truth(
        [("raws:u1", "fire:a", 0.0), ("raws:u2", "fire:b", 1.0), ("raws:u3", "fire:c", 1.0)],
        label_version="labels-1",
    )
    mc_rows = [("raws:u1", "fire:a", "cand", T0, 0.2), ("raws:u2", "fire:b", "cand", T0, 0.8)]
    mc_preds = _preds("mc-base", mc_rows)
    mc_tasks = canary_tasks(mc_rec, mc_truth)
    mc_reruns = [
        (_record("mc-ctrl", mc_fold, label_version="labels-1"), _preds("mc-ctrl", mc_rows)),
        (
            _record("mc-ans0", mc_fold, label_version=mc_tasks[0].truth.label_version),
            _preds("mc-ans0", [mc_rows[0], ("raws:u2", "fire:b", "cand", T0, 0.9)]),
        ),
        (
            _record("mc-ans1", mc_fold, label_version=mc_tasks[1].truth.label_version),
            _preds("mc-ans1", mc_rows),
        ),
    ]
    assert check_label_canary(mc_rec, mc_preds, mc_truth, mc_reruns).status == CheckStatus.FAIL

    # 9. Wrong argument types refused
    for bad_call in (
        lambda: check_label_canary("bad", base_preds, truth, clean_reruns),  # type: ignore[arg-type]
        lambda: check_label_canary(base_rec, "bad", truth, clean_reruns),  # type: ignore[arg-type]
        lambda: check_label_canary(base_rec, base_preds, "bad", clean_reruns),  # type: ignore[arg-type]
        lambda: check_label_canary(base_rec, base_preds, truth, "bad"),  # type: ignore[arg-type]
        lambda: check_label_canary(base_rec, base_preds, truth, b"bad"),  # type: ignore[arg-type]
        lambda: check_label_canary(base_rec, base_preds, truth, [(base_rec,)]),  # type: ignore[list-item]
        lambda: check_label_canary(base_rec, base_preds, truth, [("bad", base_preds)]),  # type: ignore[list-item]
        lambda: check_label_canary(base_rec, base_preds, truth, [(base_rec, "bad")]),  # type: ignore[list-item]
    ):
        with pytest.raises(ValueError):
            bad_call()


def test_canary_tasks_draw_uses_attempt_zero_when_it_changes_label() -> None:
    """R4: canary_tasks uses draw attempt 0 directly when attempt 0 changes a fold label."""
    truth = _truth(
        [
            ("raws:u0", "fire:a", 0.0),
            ("raws:u1", "fire:a", 1.0),
            ("raws:u2", "fire:b", 2.0),
            ("raws:u3", "fire:b", 3.0),
            ("raws:u4", "fire:c", 4.0),
            ("raws:u5", "fire:c", 5.0),
        ],
        units="k",
        label_version="lv-a0",
    )
    base_digest = truth.digest()
    orig_units = [f"raws:u{i}" for i in range(6)]
    orig_labels = [float(i) for i in range(6)]

    # Independently work out attempt 0 and attempt 1 for fold 0 (fire:a -> indices 0, 1)
    def _draw_at(attempt: int) -> list[float]:
        out = list(orig_labels)
        for idx in (0, 1):
            digest = hashlib.sha256(
                f"{base_digest}:{attempt}:{orig_units[idx]}".encode()
            ).hexdigest()
            out[idx] = orig_labels[int(digest[:16], 16) % len(orig_units)]
        return out

    attempt0_labels = _draw_at(0)
    attempt1_labels = _draw_at(1)
    assert attempt0_labels != orig_labels  # attempt 0 already changes at least one label
    assert attempt0_labels != attempt1_labels  # distinguishes attempt 0 from attempt 1

    folds = (
        Fold(scored=("fire:a",), fitted_on=("fire:b", "fire:c"), labels_until=None),
        Fold(scored=("fire:b", "fire:c"), fitted_on=("fire:a",), labels_until=None),
    )
    tasks = canary_tasks(_record("base-a0", folds, label_version="lv-a0"), truth)
    draw_f0 = [t for t in tasks if t.fold == 0 and t.kind == "draw"][0]
    assert draw_f0.truth.table.column("truth").to_pylist() == attempt0_labels


def test_check_label_canary_v4_units_unusable_and_reruns_checked_first() -> None:
    """R4: rerun with other units is unusable without FAIL and bad reruns are refused first."""
    base_rec, base_preds, truth, tasks, clean_reruns = _make_clean_canary_setup()

    # Tuple of valid pairs is accepted just like a list
    assert (
        check_label_canary(base_rec, base_preds, truth, tuple(clean_reruns)).status
        == CheckStatus.PASS
    )

    # Condition 7: rerun whose predictions have other units is unusable, named, and does not FAIL
    diff_rows_f0 = [("raws:u1", "fire:a", "cand", T0, 99.0), ("raws:u2", "fire:a", "cand", T0, 0.8)]
    wrong_units_ans = (
        _record("bad-units-ans", (base_rec.folds[0],), label_version=tasks[0].truth.label_version),
        _preds("bad-units-ans", diff_rows_f0, units="c"),
    )
    res_units = check_label_canary(base_rec, base_preds, truth, [*clean_reruns, wrong_units_ans])
    assert res_units.status == CheckStatus.NOT_RUN
    assert "bad-units-ans" in res_units.reason

    # Also when replacing the only answer for task 0 with a differing wrong-units rerun -> NOT_RUN
    res_units_only = check_label_canary(
        base_rec, base_preds, truth, [clean_reruns[0], wrong_units_ans, *clean_reruns[2:]]
    )
    assert res_units_only.status == CheckStatus.NOT_RUN
    assert "bad-units-ans" in res_units_only.reason

    # PredictionSet holds a pyarrow.Table so valid pairs are unhashable; use sets of other values
    with pytest.raises(TypeError):
        hash(clean_reruns[0])

    bad_containers: tuple[object, ...] = (
        set(),
        {("a", "b")},
        {},
        {"a": "b"},
        "not-a-list",
    )
    # Unfitted record (would otherwise return NOT_APPLICABLE) and wrong label_version (NOT_RUN)
    unfit_rec = _record(
        "unfit", (Fold(scored=("fire:a", "fire:b"), fitted_on=(), labels_until=None),), fitted=False
    )
    other_truth = _truth(
        [
            ("raws:u1", "fire:a", 0.0),
            ("raws:u2", "fire:a", 1.0),
            ("raws:u3", "fire:b", 1.0),
            ("raws:u4", "fire:b", 0.0),
        ],
        label_version="labels-other",
    )
    for bad_reruns in bad_containers:
        with pytest.raises(ValueError, match="reruns"):
            check_label_canary(base_rec, base_preds, truth, bad_reruns)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="reruns"):
            check_label_canary(unfit_rec, base_preds, truth, bad_reruns)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="reruns"):
            check_label_canary(base_rec, base_preds, other_truth, bad_reruns)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="reruns"):
            check_label_canary("wrong", "wrong", "wrong", bad_reruns)  # type: ignore[arg-type]


def test_check_clusters_disjoint_shared_labels_and_exact_sentence() -> None:
    """R4: shared labels across namespaces give PASS with exact sentence; same id still FAILs."""
    # 1. One shared label under another namespace (label after first ':')
    preds_one = _preds(
        "r1", [("raws:u1", "week:2025-06-02", "cand", T0, 1.0)]
    )
    rec_one = _record(
        "r1",
        (Fold(scored=("week:2025-06-02",), fitted_on=("week_fit:2025-06-02",), labels_until=None),),
    )
    res_one = check_clusters_disjoint(
        _contract(SplitKind.HOLDOUT, ["week:2025-06-02"]), rec_one, preds_one
    )
    assert res_one.status == CheckStatus.PASS
    assert res_one.reason == (
        "Fitted and scored clusters share 1 label(s) under different namespaces: 2025-06-02. "
        "The fit and the scored data cover the same periods or groups; "
        "the check does not show they are independent."
    )

    # 2. Seven shared labels (unsorted input) -> count 7, first 5 listed sorted
    labels_7 = ["w07", "w02", "w05", "w01", "w06", "w04", "w03"]
    scored_7 = tuple(f"week:{lb}" for lb in labels_7)
    fitted_7 = tuple(f"week_fit:{lb}" for lb in labels_7)
    preds_7 = _preds(
        "r7", [(f"raws:u{i}", cid, "cand", T0, float(i)) for i, cid in enumerate(scored_7)]
    )
    rec_7 = _record(
        "r7", (Fold(scored=scored_7, fitted_on=fitted_7, labels_until=None),)
    )
    res_7 = check_clusters_disjoint(
        _contract(SplitKind.HOLDOUT, list(scored_7)), rec_7, preds_7
    )
    assert res_7.status == CheckStatus.PASS
    assert res_7.reason == (
        "Fitted and scored clusters share 7 label(s) under different namespaces: "
        "w01, w02, w03, w04, w05. "
        "The fit and the scored data cover the same periods or groups; "
        "the check does not show they are independent."
    )

    # 3. No shared label -> PASS with empty reason
    rec_none = _record(
        "r1",
        (Fold(scored=("week:2025-06-02",), fitted_on=("week_fit:2024-06-02",), labels_until=None),),
    )
    res_none = check_clusters_disjoint(
        _contract(SplitKind.HOLDOUT, ["week:2025-06-02"]), rec_none, preds_one
    )
    assert res_none.status == CheckStatus.PASS
    assert res_none.reason == ""

    # 4. Shared label only across DIFFERENT folds -> PASS with empty reason
    preds_cf = _preds(
        "rcf",
        [
            ("raws:u1", "week:a", "cand", T0, 1.0),
            ("raws:u2", "week:b", "cand", T0, 2.0),
        ],
    )
    rec_cf = _record(
        "rcf",
        (
            Fold(scored=("week:a",), fitted_on=("week_fit:b",), labels_until=None),
            Fold(scored=("week:b",), fitted_on=("week_fit:a",), labels_until=None),
        ),
    )
    res_cf = check_clusters_disjoint(
        _contract(SplitKind.CLUSTER_FOLDS, ["week:a", "week:b"]), rec_cf, preds_cf
    )
    assert res_cf.status == CheckStatus.PASS
    assert res_cf.reason == ""

    # 5. Same full id in scored and fitted_on -> still FAIL
    rec_fail = _record(
        "r1",
        (Fold(scored=("week:2025-06-02",), fitted_on=("week:2025-06-02",), labels_until=None),),
    )
    res_fail = check_clusters_disjoint(
        _contract(SplitKind.HOLDOUT, ["week:2025-06-02"]), rec_fail, preds_one
    )
    assert res_fail.status == CheckStatus.FAIL
    assert "week:2025-06-02" in res_fail.reason
