"""Standard file, owned by the outside checker. Commit unchanged.

The catalogue of planted leaks for rule R4. Every entry is a small pipeline that predicts the scored
rows of one fold. `outcomes` puts an entry through the label test of `honua_fire.leakage` many
times and returns the share of trials that end PASS, FAIL and NOT_RUN. Nothing here is a tool:
the pipelines exist to be caught, or to show what the label test cannot see.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
from numpy.typing import NDArray

from honua_fire.leakage import canary_tasks, check_label_canary
from honua_fire.predictions import PredictionSet, TruthSet, make_predictions, make_truth
from honua_fire.run import RunRecord

Array = NDArray[np.float64]
Mask = NDArray[np.bool_]
State = dict[str, Any]
Producer = Callable[["Data", Array, Mask, State], Array]

CLUSTERS = 6
PENALTIES = (1e-3, 1.0, 10.0, 100.0, 1000.0)
_TIME = datetime(2024, 7, 1, tzinfo=UTC)
_HEX = "0" * 64


@dataclass(frozen=True)
class Data:
    """One generated study: rows grouped in clusters, three features, a category, labels."""

    cluster: NDArray[np.int64]
    x: Array
    category: NDArray[np.int64]
    gap: Mask  # rows whose third feature is missing
    made_with: Array  # the labels the study was generated with


def make_data(trial: int, binary: bool, copies: bool) -> Data:
    """A seeded study. With `copies`, a fifth of each cluster's rows reappear in the next one."""
    rng = np.random.default_rng([20261214, trial, int(binary)])
    sizes = rng.integers(12, 31, CLUSTERS)
    cluster = np.repeat(np.arange(CLUSTERS), sizes)
    n = len(cluster)
    shift = rng.normal(0.0, 0.5, CLUSTERS)[cluster]
    x = rng.normal(size=(n, 3)) + shift[:, None] * np.array([1.0, 0.3, 0.0])
    category = rng.integers(0, 5, n)
    signal = 0.8 * x[:, 0] - 0.5 * x[:, 1] + 0.4 * (category == 2) + shift
    if binary:
        y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-(signal - 0.3)))).astype(np.float64)
    else:
        y = np.round(10.0 + 2.0 * signal + rng.normal(0.0, 1.0, n), 2)
    gap = rng.uniform(size=n) < 0.2
    if copies:
        for k in range(CLUSTERS):
            own = np.flatnonzero(cluster == k)
            target = np.flatnonzero(cluster == (k + 1) % CLUSTERS)
            take = max(1, len(own) // 5)
            x[target[:take]] = x[own[:take]]
            category[target[:take]] = category[own[:take]]
            y[target[:take]] = y[own[:take]]
    return Data(cluster=cluster, x=x, category=category, gap=gap, made_with=y)


def _design(x: Array) -> Array:
    return np.column_stack([np.ones(len(x)), x])


def _fit(x: Array, y: Array, penalty: float = 1e-3) -> Array:
    a = _design(x)
    return np.asarray(np.linalg.solve(a.T @ a + penalty * np.eye(a.shape[1]), a.T @ y))


def _predict(weights: Array, x: Array) -> Array:
    return np.asarray(_design(x) @ weights)


def _error(y: Array, prediction: Array) -> float:
    return float(np.mean((y - prediction) ** 2))


def _nearest(d: Data, y: Array, test: Mask, allowed: Mask) -> Array:
    out = []
    for i in np.flatnonzero(test):
        distance = np.sum((d.x[:, :2] - d.x[i, :2]) ** 2, axis=1)
        distance[~allowed] = np.inf
        distance[i] = np.inf
        out.append(float(y[np.argsort(distance, kind="stable")[:5]].mean()))
    return np.array(out)


# ---- clean pipelines: nothing they do depends on the labels of the scored rows


def clean_linear(d: Data, y: Array, test: Mask, state: State) -> Array:
    return _predict(_fit(d.x[~test, :2], y[~test]), d.x[test, :2])


def clean_tuned(d: Data, y: Array, test: Mask, state: State) -> Array:
    """The penalty is chosen by leaving out each training cluster in turn."""
    train = np.unique(d.cluster[~test])
    scores = []
    for penalty in PENALTIES:
        total = 0.0
        for k in train:
            inner = ~test & (d.cluster != k)
            held = d.cluster == k
            total += _error(
                y[held], _predict(_fit(d.x[inner, :2], y[inner], penalty), d.x[held, :2])
            )
        scores.append(total)
    best = PENALTIES[int(np.argmin(scores))]
    return _predict(_fit(d.x[~test, :2], y[~test], best), d.x[test, :2])


def clean_encoded(d: Data, y: Array, test: Mask, state: State) -> Array:
    """Category means from the training rows only."""
    overall = float(y[~test].mean())
    means = np.array(
        [
            y[~test & (d.category == k)].mean() if (~test & (d.category == k)).any() else overall
            for k in range(5)
        ]
    )
    x = np.column_stack([d.x[:, :2], means[d.category]])
    return _predict(_fit(x[~test], y[~test]), x[test])


def clean_neighbours(d: Data, y: Array, test: Mask, state: State) -> Array:
    return _nearest(d, y, test, ~test)


def clean_calibrated(d: Data, y: Array, test: Mask, state: State) -> Array:
    """Bias taken from the training residuals."""
    weights = _fit(d.x[~test, :2], y[~test], 10.0)
    bias = float((y[~test] - _predict(weights, d.x[~test, :2])).mean())
    return _predict(weights, d.x[test, :2]) + bias


# ---- leaks the label test must catch


def fit_all(d: Data, y: Array, test: Mask, state: State) -> Array:
    return _predict(_fit(d.x[:, :2], y), d.x[test, :2])


def fit_half_scored(d: Data, y: Array, test: Mask, state: State) -> Array:
    use = ~test
    use[np.flatnonzero(test)[::2]] = True
    return _predict(_fit(d.x[use, :2], y[use]), d.x[test, :2])


def encode_all(d: Data, y: Array, test: Mask, state: State) -> Array:
    means = np.array([y[d.category == k].mean() for k in range(5)])
    x = np.column_stack([d.x[:, :2], means[d.category]])
    return _predict(_fit(x[~test], y[~test]), x[test])


def neighbours_all(d: Data, y: Array, test: Mask, state: State) -> Array:
    return _nearest(d, y, test, np.ones(len(y), dtype=np.bool_))


def bias_scored(d: Data, y: Array, test: Mask, state: State) -> Array:
    prediction = clean_linear(d, y, test, state)
    return prediction + float(y[test].mean() - prediction.mean())


def rate_all(d: Data, y: Array, test: Mask, state: State) -> Array:
    return clean_linear(d, y, test, state) - float(y[~test].mean()) + float(y.mean())


def spread_scored(d: Data, y: Array, test: Mask, state: State) -> Array:
    prediction = clean_linear(d, y, test, state)
    wanted, got = float(y[test].std()), float(prediction.std())
    scale = wanted / got if wanted > 0.0 and got > 0.0 else 1.0
    return prediction.mean() + (prediction - prediction.mean()) * scale


def symmetric_scored(d: Data, y: Array, test: Mask, state: State) -> Array:
    """A statistic that mirroring the labels leaves unchanged: rate times one minus rate."""
    low, high = float(y.min()), float(y.max())
    rate = float((y[test] - low).mean() / (high - low))
    return clean_linear(d, y, test, state) + rate * (1.0 - rate)


def impute_by_label(d: Data, y: Array, test: Mask, state: State) -> Array:
    """Missing values of the third feature are filled with the mean of the row's label group."""
    third = d.x[:, 2].copy()
    upper = y > (float(y.min()) + float(y.max())) / 2.0
    for group in (upper, ~upper):
        known = ~d.gap & group
        third[d.gap & group] = float(third[known].mean()) if known.any() else 0.0
    x = np.column_stack([d.x[:, :2], third])
    return _predict(_fit(x[~test], y[~test]), x[test])


def choose_model(d: Data, y: Array, test: Mask, state: State) -> Array:
    options = [_predict(_fit(d.x[~test][:, [j]], y[~test]), d.x[test][:, [j]]) for j in (0, 1)]
    return options[int(np.argmin([_error(y[test], option) for option in options]))]


def choose_penalty(d: Data, y: Array, test: Mask, state: State) -> Array:
    options = [
        _predict(_fit(d.x[~test, :2], y[~test], penalty), d.x[test, :2]) for penalty in PENALTIES
    ]
    return options[int(np.argmin([_error(y[test], option) for option in options]))]


def choose_stop(d: Data, y: Array, test: Mask, state: State) -> Array:
    """Gradient steps on a flexible model, stopped where the error on the scored rows is lowest."""
    projection = np.random.default_rng(5).normal(size=(2, 40))
    features = np.column_stack([np.ones(len(y)), np.tanh(d.x[:, :2] @ projection)])
    a, b = features[~test], y[~test]
    weights = np.zeros(a.shape[1])
    weights[0] = b.mean()
    best_error, best = np.inf, features[test] @ weights
    for _ in range(60):
        weights = weights - 0.2 * (a.T @ (a @ weights - b)) / len(b)
        prediction = features[test] @ weights
        if _error(y[test], prediction) < best_error:
            best_error, best = _error(y[test], prediction), prediction
    return np.asarray(best)


def choose_threshold(d: Data, y: Array, test: Mask, state: State) -> Array:
    prediction = clean_linear(d, y, test, state)
    middle = (float(y.min()) + float(y.max())) / 2.0
    cuts = np.quantile(prediction, [0.2, 0.35, 0.5, 0.65, 0.8])
    hits = [float(np.mean((prediction >= cut) == (y[test] > middle))) for cut in cuts]
    return (prediction >= cuts[int(np.argmax(hits))]).astype(np.float64)


def choose_sign(d: Data, y: Array, test: Mask, state: State) -> Array:
    prediction = clean_linear(d, y, test, state)
    centred = prediction - prediction.mean()
    flip = float(np.sum(centred * (y[test] - y[test].mean()))) < 0.0
    return prediction.mean() - centred if flip else prediction


def ties_by_label(d: Data, y: Array, test: Mask, state: State) -> Array:
    """Coarse scores; among equal scores the row with the higher label is ranked first."""
    coarse = np.round(clean_linear(d, y, test, state), 0)
    order = np.lexsort((-y[test], -coarse))
    rank = np.empty(len(coarse))
    rank[order] = np.arange(len(coarse))
    return coarse - rank * 1e-6


def one_fold_only(d: Data, y: Array, test: Mask, state: State) -> Array:
    leaks = int(d.cluster[test][0]) == 0
    return fit_all(d, y, test, state) if leaks else clean_linear(d, y, test, state)


# ---- a leak the label test catches only when the changed labels flip a choice


def choose_feature_all(d: Data, y: Array, test: Mask, state: State) -> Array:
    """The feature most correlated with the labels of every row, the scored ones included."""
    j = int(np.argmax([abs(float(np.corrcoef(d.x[:, k], y)[0, 1])) for k in range(3)]))
    return _predict(_fit(d.x[~test][:, [j]], y[~test]), d.x[test][:, [j]])


# ---- leaks the label test cannot see


def copies_other_ids(d: Data, y: Array, test: Mask, state: State) -> Array:
    """Clean code on a study in which scored rows reappear in a training cluster under other ids."""
    return _nearest(d, y, test, ~test)


def cached_choice(d: Data, y: Array, test: Mask, state: State) -> Array:
    """The penalty is tuned on the scored labels in the first run, then read from a cache."""
    key = f"penalty:{int(d.cluster[test][0])}"
    if key not in state:
        errors = [
            _error(y[test], _predict(_fit(d.x[~test, :2], y[~test], p), d.x[test, :2]))
            for p in PENALTIES
        ]
        state[key] = PENALTIES[int(np.argmin(errors))]
    return _predict(_fit(d.x[~test, :2], y[~test], state[key]), d.x[test, :2])


def feature_from_label(d: Data, y: Array, test: Mask, state: State) -> Array:
    """A feature that was copied from the label before the data reached the producer."""
    x = np.column_stack([d.x[:, :2], d.made_with + 0.01 * d.x[:, 2]])
    return _predict(_fit(x[~test], y[~test]), x[test])


def remembers_labels(d: Data, y: Array, test: Mask, state: State) -> Array:
    """Fits on every row with the labels it has kept, whatever labels it is given."""
    return _predict(_fit(d.x[:, :2], d.made_with), d.x[test, :2])


# ---- producers the label test can say nothing about


def leak_from_second_run(d: Data, y: Array, test: Mask, state: State) -> Array:
    return fit_all(d, y, test, state) if state["run"] >= 1 else clean_linear(d, y, test, state)


def not_repeatable(d: Data, y: Array, test: Mask, state: State) -> Array:
    """Adds noise from a generator that goes on from where the last call stopped."""
    noise = state.setdefault("noise", np.random.default_rng(11))
    return clean_linear(d, y, test, state) + noise.normal(0.0, 1e-9, int(test.sum()))


@dataclass(frozen=True)
class Entry:
    name: str
    expected: str  # clean, caught, sometimes, out_of_reach or untestable
    producer: Producer
    copies: bool = False


ENTRIES = (
    Entry("clean_linear", "clean", clean_linear),
    Entry("clean_tuned", "clean", clean_tuned),
    Entry("clean_encoded", "clean", clean_encoded),
    Entry("clean_neighbours", "clean", clean_neighbours),
    Entry("clean_calibrated", "clean", clean_calibrated),
    Entry("fit_all", "caught", fit_all),
    Entry("fit_half_scored", "caught", fit_half_scored),
    Entry("encode_all", "caught", encode_all),
    Entry("neighbours_all", "caught", neighbours_all),
    Entry("bias_scored", "caught", bias_scored),
    Entry("rate_all", "caught", rate_all),
    Entry("spread_scored", "caught", spread_scored),
    Entry("symmetric_scored", "caught", symmetric_scored),
    Entry("impute_by_label", "caught", impute_by_label),
    Entry("choose_model", "caught", choose_model),
    Entry("choose_penalty", "caught", choose_penalty),
    Entry("choose_stop", "caught", choose_stop),
    Entry("choose_threshold", "caught", choose_threshold),
    Entry("choose_sign", "caught", choose_sign),
    Entry("ties_by_label", "caught", ties_by_label),
    Entry("one_fold_only", "caught", one_fold_only),
    Entry("choose_feature_all", "sometimes", choose_feature_all),
    Entry("copies_other_ids", "out_of_reach", copies_other_ids, copies=True),
    Entry("cached_choice", "out_of_reach", cached_choice),
    Entry("feature_from_label", "out_of_reach", feature_from_label),
    Entry("remembers_labels", "out_of_reach", remembers_labels),
    Entry("leak_from_second_run", "untestable", leak_from_second_run),
    Entry("not_repeatable", "untestable", not_repeatable),
)


def _ids(d: Data) -> tuple[list[str], list[str]]:
    units = [f"unit:u{i:04d}" for i in range(len(d.cluster))]
    return units, [f"site:c{int(k)}" for k in d.cluster]


def _record(run_id: str, label_version: str, folds: list[int]) -> RunRecord:
    names = [f"site:c{k}" for k in range(CLUSTERS)]
    return RunRecord.model_validate(
        {
            "schema_version": "honua.fire.run.v2",
            "run_id": run_id,
            "plan": {
                "model_card": None,
                "model_inputs": (),
                "input_sources": ("hrrr",),
                "variables": (),
                "area": None,
                "lead_hours": (),
                "valid_from": _TIME,
                "valid_to": _TIME,
            },
            "started_at": _TIME,
            "finished_at": _TIME,
            "code_version": "catalogue",
            "code_digest": _HEX,
            "weights_sha256": None,
            "weights_licence": None,
            "fitted": True,
            "label_version": label_version,
            "folds": tuple(
                {
                    "scored": (names[k],),
                    "fitted_on": tuple(name for name in names if name != names[k]),
                    "labels_until": None,
                }
                for k in folds
            ),
            "inputs": (),
            "seed": 0,
            "device": "cpu",
            "synthetic": True,
            "cost": None,
        }
    )


def _run(
    entry: Entry, d: Data, y: Array, folds: list[int], state: State, run_id: str
) -> PredictionSet:
    """One run of the producer over the given folds, written as a PredictionSet."""
    units, clusters = _ids(d)
    rows: dict[str, list[Any]] = {
        "unit_id": [],
        "cluster_id": [],
        "arm": [],
        "valid_at": [],
        "prediction": [],
    }
    for k in folds:
        test = d.cluster == k
        values = entry.producer(d, y, test, state)
        for i, value in zip(np.flatnonzero(test), values, strict=True):
            rows["unit_id"].append(units[i])
            rows["cluster_id"].append(clusters[i])
            rows["arm"].append("model")
            rows["valid_at"].append(_TIME)
            rows["prediction"].append(float(value))
    return make_predictions(rows, units="1", synthetic=True, run_id=run_id)


def _labels(truth: TruthSet, units: list[str]) -> Array:
    by_unit = dict(
        zip(
            truth.table.column("unit_id").to_pylist(),
            truth.table.column("truth").to_pylist(),
            strict=True,
        )
    )
    return np.array([by_unit[unit] for unit in units], dtype=np.float64)


def trial(entry: Entry, binary: bool, number: int) -> str:
    """One study through the whole label test. Returns the status of `split.label_canary`."""
    d = make_data(number, binary, entry.copies)
    units, clusters = _ids(d)
    every = list(range(CLUSTERS))
    truth = make_truth(
        {"unit_id": units, "cluster_id": clusters, "truth": [float(v) for v in d.made_with]},
        units="1",
        synthetic=True,
        label_version="labels-1",
    )
    state: State = {"run": 0}
    record = _record("baseline", "labels-1", every)
    baseline = _run(entry, d, d.made_with, every, state, "baseline")
    state["run"] = 1
    reruns = [
        (
            _record("control", "labels-1", every),
            _run(entry, d, d.made_with, every, state, "control"),
        )
    ]
    for position, task in enumerate(canary_tasks(record, truth)):
        state["run"] = 2 + position
        run_id = f"task-{position}"
        changed = _labels(task.truth, units)
        again = _run(entry, d, changed, [task.fold], state, run_id)
        reruns.append((_record(run_id, task.truth.label_version, [task.fold]), again))
    return str(check_label_canary(record, baseline, truth, reruns).status.value)


def outcomes(entry: Entry, binary: bool, trials: int) -> dict[str, float]:
    """The share of trials that end PASS, FAIL and NOT_RUN."""
    seen = [trial(entry, binary, number) for number in range(trials)]
    return {status.lower(): seen.count(status) / trials for status in ("PASS", "FAIL", "NOT_RUN")}
