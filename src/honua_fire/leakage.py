"""Split disjointness and label-canary leakage checks (rule R4)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from honua_fire.claims import CheckResult, CheckStatus
from honua_fire.contract import Contract, SplitKind, cluster_digest, sha256_hex
from honua_fire.predictions import PredictionSet, TruthSet, make_truth
from honua_fire.run import Fold, RunRecord

__all__ = [
    "CANARY_KINDS",
    "CanaryTask",
    "canary_tasks",
    "check_clusters_disjoint",
    "check_label_canary",
]

CANARY_KINDS = ("mirror", "draw")

_RerunEntry = tuple[RunRecord, PredictionSet, Fold]
_ClusterRows = dict[str, list[tuple[object, ...]]]


@dataclass(frozen=True)
class CanaryTask:
    """One changed-label truth task for a single fold and canary kind."""

    fold: int
    kind: str
    clusters: tuple[str, ...]
    truth: TruthSet


def _check_split_shape(contract: Contract, record: RunRecord, fails: list[str]) -> None:
    kind = contract.split.kind
    n_folds = len(record.folds)
    if kind == SplitKind.HOLDOUT and n_folds != 1:
        fails.append(f"Split kind holdout requires 1 fold, got {n_folds}.")
    elif kind == SplitKind.CLUSTER_FOLDS and n_folds < 2:
        fails.append(f"Split kind cluster_folds requires at least 2 folds, got {n_folds}.")
    elif kind == SplitKind.LEAVE_ONE_CLUSTER_OUT:
        bad = [str(i) for i, fold in enumerate(record.folds) if len(fold.scored) != 1]
        if bad:
            fails.append(
                f"leave_one_cluster_out requires 1 cluster per fold; bad: {', '.join(bad)}."
            )


def _shared_label_reason(folds: Sequence[Fold]) -> str:
    shared: set[str] = set()
    for fold in folds:
        scored: dict[str, set[str]] = {}
        for cid in fold.scored:
            ns, label = cid.split(":", 1)
            scored.setdefault(label, set()).add(ns)
        for cid in fold.fitted_on:
            ns, label = cid.split(":", 1)
            if any(s_ns != ns for s_ns in scored.get(label, ())):
                shared.add(label)
    if not shared:
        return ""
    shown = ", ".join(sorted(shared)[:5])
    return (
        f"Fitted and scored clusters share {len(shared)} label(s) under different namespaces: "
        f"{shown}. The fit and the scored data cover the same periods or groups; "
        "the check does not show they are independent."
    )


def check_clusters_disjoint(
    contract: Contract, record: RunRecord, predictions: PredictionSet
) -> CheckResult:
    """Check fold disjointness, prediction coverage, contract digest, and split shape."""
    if not (
        isinstance(contract, Contract)
        and isinstance(record, RunRecord)
        and isinstance(predictions, PredictionSet)
    ):
        raise ValueError("invalid argument type for check_clusters_disjoint")
    fails: list[str] = []
    for idx, fold in enumerate(record.folds):
        overlap = sorted(set(fold.scored) & set(fold.fitted_on))
        if overlap:
            fails.append(f"Fold {idx} scores and fits on same cluster(s): {', '.join(overlap)}.")
    record_scored = {cid for fold in record.folds for cid in fold.scored}
    pred_clusters = set(predictions.table.column("cluster_id").to_pylist())
    only_record = sorted(record_scored - pred_clusters)
    only_preds = sorted(pred_clusters - record_scored)
    if only_record:
        fails.append(f"Record scored clusters absent from predictions: {', '.join(only_record)}.")
    if only_preds:
        fails.append(f"Prediction clusters not scored in record: {', '.join(only_preds)}.")
    pred_digest = cluster_digest(pred_clusters)
    if pred_digest != contract.split.scored_clusters_digest:
        fails.append(
            f"Prediction clusters digest ({pred_digest}) differs from contract "
            f"scored_clusters_digest ({contract.split.scored_clusters_digest})."
        )
    _check_split_shape(contract, record, fails)
    if fails:
        return CheckResult(
            check="split.clusters_disjoint", status=CheckStatus.FAIL, reason=" ".join(fails)
        )
    reason = _shared_label_reason(record.folds)
    return CheckResult(check="split.clusters_disjoint", status=CheckStatus.PASS, reason=reason)


def _mirror_labels(
    labels: list[float], fold_indices: list[int], mirror_map: Mapping[float, float]
) -> list[float] | None:
    out = list(labels)
    changed = False
    for idx in fold_indices:
        new_val = mirror_map[labels[idx]]
        if new_val != labels[idx]:
            changed = True
        out[idx] = new_val
    return out if changed else None


def _draw_labels(
    unit_ids: list[str], labels: list[float], fold_indices: list[int], base: str
) -> list[float]:
    n = len(unit_ids)
    attempt = 0
    while True:
        out = list(labels)
        changed = False
        for idx in fold_indices:
            row_num = int(sha256_hex(f"{base}:{attempt}:{unit_ids[idx]}")[:16], 16) % n
            new_val = labels[row_num]
            if new_val != labels[idx]:
                changed = True
            out[idx] = new_val
        if changed:
            return out
        attempt += 1


def canary_tasks(record: RunRecord, truth: TruthSet) -> tuple[CanaryTask, ...]:
    """Build deterministic mirror and draw changed-label tasks for every fold of a fitted run."""
    if not isinstance(record, RunRecord) or not isinstance(truth, TruthSet):
        raise ValueError("canary_tasks requires (RunRecord, TruthSet)")
    if not record.fitted:
        raise ValueError("canary_tasks requires a fitted RunRecord")
    if record.label_version != truth.label_version:
        raise ValueError(
            f"record label_version ({record.label_version}) differs from "
            f"truth label_version ({truth.label_version})"
        )
    unit_ids: list[str] = truth.table.column("unit_id").to_pylist()
    cluster_ids: list[str] = truth.table.column("cluster_id").to_pylist()
    labels: list[float] = truth.table.column("truth").to_pylist()
    values = sorted(set(labels))
    if len(values) < 2:
        raise ValueError("all labels in truth are equal")
    scored = {cid for fold in record.folds for cid in fold.scored}
    missing = sorted(scored - set(cluster_ids))
    if missing:
        raise ValueError(f"scored cluster(s) missing from truth: {', '.join(missing)}")
    m = len(values)
    mirror_map = {values[i]: values[m - 1 - i] for i in range(m)}
    base = truth.digest()
    tasks: list[CanaryTask] = []
    for fold_idx, fold in enumerate(record.folds):
        fold_set = set(fold.scored)
        fold_indices = [i for i, cid in enumerate(cluster_ids) if cid in fold_set]
        tag = sha256_hex(f"{base}:{cluster_digest(fold.scored)}")[:16]
        for kind in CANARY_KINDS:
            if kind == "mirror":
                changed = _mirror_labels(labels, fold_indices, mirror_map)
                if changed is None:
                    continue
            else:
                changed = _draw_labels(unit_ids, labels, fold_indices, base)
            task_truth = make_truth(
                {"unit_id": unit_ids, "cluster_id": cluster_ids, "truth": changed},
                units=truth.units,
                synthetic=True,
                label_version=f"{truth.label_version}+canary.{kind}.{tag}",
            )
            tasks.append(
                CanaryTask(fold=fold_idx, kind=kind, clusters=fold.scored, truth=task_truth)
            )
    return tuple(tasks)


def _validate_canary_args(
    record: RunRecord,
    predictions: PredictionSet,
    truth: TruthSet,
    reruns: Sequence[tuple[RunRecord, PredictionSet]],
) -> None:
    if not isinstance(reruns, list | tuple):
        raise ValueError("reruns must be a list or tuple of (RunRecord, PredictionSet) pairs")
    for item in reruns:
        if (
            not isinstance(item, tuple)
            or len(item) != 2
            or not isinstance(item[0], RunRecord)
            or not isinstance(item[1], PredictionSet)
        ):
            raise ValueError("each rerun must be a (RunRecord, PredictionSet) pair")
    if not (
        isinstance(record, RunRecord)
        and isinstance(predictions, PredictionSet)
        and isinstance(truth, TruthSet)
    ):
        raise ValueError("invalid argument type for check_label_canary")


def _precheck_baseline(record: RunRecord, predictions: PredictionSet, truth: TruthSet) -> list[str]:
    reasons: list[str] = []
    if record.label_version != truth.label_version:
        reasons.append(
            f"Record label_version ({record.label_version}) differs from "
            f"truth label_version ({truth.label_version})."
        )
    if len(set(truth.table.column("truth").to_pylist())) < 2:
        reasons.append("All labels in truth are equal.")
    scored = {cid for fold in record.folds for cid in fold.scored}
    missing_truth = sorted(scored - set(truth.table.column("cluster_id").to_pylist()))
    if missing_truth:
        reasons.append(f"Scored cluster(s) missing from truth: {', '.join(missing_truth)}.")
    missing_preds = sorted(scored - set(predictions.table.column("cluster_id").to_pylist()))
    if missing_preds:
        reasons.append(f"Scored cluster(s) missing from predictions: {', '.join(missing_preds)}.")
    return reasons


def _rerun_unusable_reason(
    r_rec: RunRecord,
    r_preds: PredictionSet,
    record: RunRecord,
    baseline_units: str,
    truth: TruthSet,
    run_id_counts: Mapping[str, int],
    baseline_folds: Mapping[tuple[str, ...], int],
    task_by_lv: Mapping[str, CanaryTask],
) -> str | None:
    problems: list[str] = []
    if r_preds.run_id != r_rec.run_id:
        problems.append(f"predictions run_id ({r_preds.run_id}) does not match record run_id")
    if run_id_counts[r_rec.run_id] > 1:
        problems.append("duplicate rerun run_id")
    if r_rec.run_id == record.run_id:
        problems.append("run_id matches baseline record")
    if not r_rec.fitted:
        problems.append("fitted is false")
    if (
        r_rec.code_digest != record.code_digest
        or r_rec.seed != record.seed
        or r_rec.plan != record.plan
        or r_rec.weights_sha256 != record.weights_sha256
        or r_rec.inputs != record.inputs
    ):
        problems.append("code_digest, seed, plan, weights_sha256, or inputs differs from baseline")
    if r_preds.units != baseline_units:
        problems.append(
            f"predictions units ({r_preds.units}) differs from baseline ({baseline_units})"
        )
    rerun_scored = {f.scored for f in r_rec.folds}
    lv = r_rec.label_version
    if lv == truth.label_version:
        if not any(scored in baseline_folds for scored in rerun_scored):
            problems.append("control scores no fold of baseline record")
    elif lv is not None and lv in task_by_lv:
        if task_by_lv[lv].clusters not in rerun_scored:
            problems.append("answer does not score the fold of its task")
    else:
        problems.append(f"unknown label_version ({lv})")
    return f"Rerun {r_rec.run_id} is unusable: {'; '.join(problems)}." if problems else None


def _rows_by_cluster(preds: PredictionSet, cols: tuple[str, ...]) -> _ClusterRows:
    col_lists = [preds.table.column(name).to_pylist() for name in cols]
    cluster_idx = cols.index("cluster_id")
    grouped: _ClusterRows = {}
    for row in zip(*col_lists, strict=True):
        grouped.setdefault(str(row[cluster_idx]), []).append(row)
    return grouped


class _FoldMatcher:
    def __init__(self, predictions: PredictionSet) -> None:
        self._cols = tuple(predictions.table.column_names)
        self._base_rows = _rows_by_cluster(predictions, self._cols)
        self._cache: dict[int, _ClusterRows | None] = {}

    def repeats(self, base_fold: Fold, r_fold: Fold, r_preds: PredictionSet) -> bool:
        if r_fold.fitted_on != base_fold.fitted_on:
            return False
        key = id(r_preds)
        if key not in self._cache:
            same_cols = set(r_preds.table.column_names) == set(self._cols)
            self._cache[key] = _rows_by_cluster(r_preds, self._cols) if same_cols else None
        rerun_rows = self._cache[key]
        if rerun_rows is None:
            return False
        return all(rerun_rows.get(cid) == self._base_rows.get(cid) for cid in base_fold.scored)


def _classify_reruns(
    record: RunRecord,
    baseline_units: str,
    truth: TruthSet,
    tasks: tuple[CanaryTask, ...],
    reruns: Sequence[tuple[RunRecord, PredictionSet]],
) -> tuple[dict[int, list[_RerunEntry]], dict[str, list[_RerunEntry]], list[str]]:
    baseline_folds = {fold.scored: idx for idx, fold in enumerate(record.folds)}
    task_by_lv = {task.truth.label_version: task for task in tasks}
    run_id_counts = Counter(r_rec.run_id for r_rec, _ in reruns)
    controls: dict[int, list[_RerunEntry]] = {i: [] for i in range(len(record.folds))}
    answers: dict[str, list[_RerunEntry]] = {t.truth.label_version: [] for t in tasks}
    not_runs: list[str] = []
    for r_rec, r_preds in reruns:
        reason = _rerun_unusable_reason(
            r_rec, r_preds, record, baseline_units, truth, run_id_counts, baseline_folds, task_by_lv
        )
        if reason is not None:
            not_runs.append(reason)
            continue
        rerun_by_scored = {f.scored: f for f in r_rec.folds}
        lv = r_rec.label_version
        if lv == truth.label_version:
            for scored, fold_idx in baseline_folds.items():
                if scored in rerun_by_scored:
                    controls[fold_idx].append((r_rec, r_preds, rerun_by_scored[scored]))
        elif lv is not None:
            answers[lv].append((r_rec, r_preds, rerun_by_scored[task_by_lv[lv].clusters]))
    return controls, answers, not_runs


def _evaluate_fold(
    fold: Fold,
    fold_controls: Sequence[_RerunEntry],
    fold_tasks: Sequence[CanaryTask],
    answers: Mapping[str, list[_RerunEntry]],
    matcher: _FoldMatcher,
    fails: list[str],
    not_runs: list[str],
) -> None:
    clusters = ", ".join(fold.scored)
    if not fold_controls:
        not_runs.append(f"Fold scoring {clusters} has no usable control rerun.")
        control_clean = False
    else:
        bad = [
            c_rec.run_id
            for c_rec, c_preds, c_fold in fold_controls
            if not matcher.repeats(fold, c_fold, c_preds)
        ]
        if bad:
            not_runs.append(
                f"Control rerun(s) {', '.join(bad)} differed on fold scoring {clusters}."
            )
            control_clean = False
        else:
            control_clean = True
    for task in fold_tasks:
        lv = task.truth.label_version
        fold_answers = answers[lv]
        if not fold_answers:
            not_runs.append(f"Task {lv} has no usable answer rerun.")
        elif control_clean:
            for a_rec, a_preds, a_fold in fold_answers:
                if not matcher.repeats(fold, a_fold, a_preds):
                    fails.append(
                        f"Answer rerun {a_rec.run_id} ({task.kind}) differed from baseline "
                        f"on fold scoring {clusters}."
                    )


def _canary_result(status: CheckStatus, reason: str = "") -> CheckResult:
    return CheckResult(check="split.label_canary", status=status, reason=reason)


def check_label_canary(
    record: RunRecord,
    predictions: PredictionSet,
    truth: TruthSet,
    reruns: Sequence[tuple[RunRecord, PredictionSet]],
) -> CheckResult:
    """Check whether predictions change when held-out fold labels are changed."""
    _validate_canary_args(record, predictions, truth, reruns)
    if not record.fitted:
        return _canary_result(
            CheckStatus.NOT_APPLICABLE, "Run did not fit on study labels; canary does not apply."
        )
    pre_reasons = _precheck_baseline(record, predictions, truth)
    if pre_reasons:
        return _canary_result(CheckStatus.NOT_RUN, " ".join(pre_reasons))
    tasks = canary_tasks(record, truth)
    controls, answers, not_runs = _classify_reruns(record, predictions.units, truth, tasks, reruns)
    matcher = _FoldMatcher(predictions)
    tasks_by_fold: dict[int, list[CanaryTask]] = {i: [] for i in range(len(record.folds))}
    for task in tasks:
        tasks_by_fold[task.fold].append(task)
    fails: list[str] = []
    for fold_idx, fold in enumerate(record.folds):
        _evaluate_fold(
            fold, controls[fold_idx], tasks_by_fold[fold_idx], answers, matcher, fails, not_runs
        )
    if fails:
        return _canary_result(CheckStatus.FAIL, " ".join(fails))
    if not_runs:
        return _canary_result(CheckStatus.NOT_RUN, " ".join(not_runs))
    return _canary_result(CheckStatus.PASS)
