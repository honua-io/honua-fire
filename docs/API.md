# honua-fire interface, stage 2

Standard file, owned by the outside checker. Commit unchanged. `docs/SPEC.md` says why; this file says what to build.

It lists every public name of the stage 2 modules. Each module sets `__all__` to exactly the names listed for it
(`tests/standard/test_api.py` checks this). Everything else starts with an underscore.

Common rules:

- Every refusal raises `ValueError` or a subclass. Nothing returns a default in place of a refusal.
- Models are pydantic models that are frozen, reject unknown fields and use strict mode, so text is never read as a number or as true or false. Build one from text with `Model.model_validate_json(text)`.
- No function reads the clock, the environment or the network. No function writes a file except the two `write_` functions.
- `__init__.py` exports `__version__` and nothing else.

## contract.py (rule R1)

```python
SCHEMA_VERSION = "honua.fire.contract.v2"
DEFAULT_ALPHA = 0.05
EXEMPTABLE_CHECKS = ("split.label_canary",)

class Metric(StrEnum):      RMSE = "rmse"; MAE = "mae"; AUROC = "auroc"; BRIER = "brier"
class Rule(StrEnum):        DIRECTIONAL = "directional"; EQUIVALENCE = "equivalence"
class TimingMode(StrEnum):  FORECAST = "forecast"; HINDCAST = "hindcast"
class SplitKind(StrEnum):   HOLDOUT = "holdout"; LEAVE_ONE_CLUSTER_OUT = "leave_one_cluster_out"; CLUSTER_FOLDS = "cluster_folds"
class Status(StrEnum):      EXPLORATORY = "exploratory"; CONFIRMATORY = "confirmatory"

class Entity(BaseModel):     namespace: str; description: str
class Arms(BaseModel):       candidate: str; baseline: str
class MetricSpec(BaseModel): name: Metric; units: str
class Decision(BaseModel):   rule: Rule; minimum_meaningful_effect: float | None = None; equivalence_margin: float | None = None
class Inference(BaseModel):  alpha: float = DEFAULT_ALPHA; family_size: int = 1; min_clusters: int; undefined_clusters_allowed: int = 0
class Timing(BaseModel):     mode: TimingMode
class Split(BaseModel):      kind: SplitKind; scored_clusters_digest: str
class Exemption(BaseModel):  check: str; reason: str

class Contract(BaseModel):
    schema_version: Literal["honua.fire.contract.v2"]
    contract_id: str; study_id: str; question: str
    unit: Entity; cluster: Entity; arms: Arms; metric: MetricSpec
    decision: Decision; inference: Inference; timing: Timing; split: Split
    exempt: tuple[Exemption, ...] = ()
    status: Status = Status.EXPLORATORY
    synthetic: bool = False; in_sample_ok: bool = False; supersedes: str | None = None

    @property
    def bar(self) -> float      # minimum_meaningful_effect or equivalence_margin, whichever the rule uses
    @property
    def level(self) -> float    # 1 - alpha / family_size
    def canonical_json(self) -> str     # canonical_json(self.model_dump(mode="json"))
    def digest(self) -> str             # sha256_hex(self.canonical_json())
    def diff(self, other: Contract) -> dict[str, tuple[object, object]]

def canonical_json(value: object) -> str
def sha256_hex(data: bytes | str) -> str
def min_clusters_floor(alpha: float, family_size: int) -> int
def cluster_digest(cluster_ids: Iterable[str]) -> str
def load_contract(path: Path) -> Contract
```

- `canonical_json(value)` equals `json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)`.
- `sha256_hex` hashes text as UTF-8 and returns lower-case hex.
- `min_clusters_floor` is the smallest n with `2 ** (1 - n) <= alpha / family_size`. It refuses an alpha that is not strictly between 0 and 1 and a family size below 1.
- `cluster_digest(ids)` is `sha256_hex(canonical_json(sorted(set(ids))))`.
- `diff` maps a dotted field path such as `"inference.alpha"` to the pair (own value, other value), for every leaf that differs. A list counts as one leaf. Equal contracts give `{}`.
- `load_contract` reads `.json`, `.yaml` or `.yml` and validates through `model_validate_json`. Any other ending is refused. A missing file raises the usual `OSError`, here and in the two `read_` functions.

A contract is refused when:

1. Any text field is empty or only spaces, or a namespace does not match `[a-z][a-z0-9_]*`.
2. The two arm names are equal.
3. `alpha` is not strictly between 0 and 1, `family_size` is below 1, or `undefined_clusters_allowed` is below 0.
4. `min_clusters` is below `min_clusters_floor(alpha, family_size)`.
5. The rule is `directional` and `minimum_meaningful_effect` is missing, negative or not finite, or `equivalence_margin` is given.
6. The rule is `equivalence` and `equivalence_margin` is missing, not above zero or not finite, or `minimum_meaningful_effect` is given.
7. An exemption names a check outside `EXEMPTABLE_CHECKS`, has an empty reason, or repeats a check.
8. `status` is `confirmatory` and there is an exemption.
9. `scored_clusters_digest` or a given `supersedes` is not 64 lower-case hex characters.

## predictions.py (the seam every producer writes to)

```python
PREDICTIONS_SCHEMA = "honua.fire.predictions.v1"
TRUTH_SCHEMA = "honua.fire.truth.v1"

class FormatError(ValueError): ...

@dataclass(frozen=True)
class PredictionSet:
    table: pyarrow.Table        # rows sorted by (arm, unit_id)
    units: str; synthetic: bool; run_id: str
    @property
    def arms(self) -> tuple[str, ...]       # sorted
    def digest(self) -> str

@dataclass(frozen=True)
class TruthSet:
    table: pyarrow.Table        # rows sorted by unit_id
    units: str; synthetic: bool; label_version: str
    def digest(self) -> str

@dataclass(frozen=True)
class Aligned:
    unit_id: tuple[str, ...]                # sorted
    cluster_id: tuple[str, ...]
    truth: NDArray[np.float64]              # read-only
    predictions: Mapping[str, NDArray[np.float64]]      # arm -> values in unit_id order, read-only
    units: str; synthetic: bool             # synthetic when either input is

def make_predictions(columns: Mapping[str, Sequence[object]], *, units: str, synthetic: bool, run_id: str) -> PredictionSet
def make_truth(columns: Mapping[str, Sequence[object]], *, units: str, synthetic: bool, label_version: str) -> TruthSet
def write_predictions(predictions: PredictionSet, path: Path) -> None
def read_predictions(path: Path) -> PredictionSet
def write_truth(truth: TruthSet, path: Path) -> None
def read_truth(path: Path) -> TruthSet
def align(predictions: PredictionSet, truth: TruthSet, arms: Sequence[str]) -> Aligned
```

Columns and Arrow types. Predictions: `unit_id` string, `cluster_id` string, `arm` string, `valid_at` timestamp[us, UTC],
`prediction` float64, and optionally `issued_at` timestamp[us, UTC]. Truth: `unit_id` string, `cluster_id` string, `truth` float64.
Times are given as timezone-aware `datetime` values and stored in UTC.

Parquet file metadata keys: `honua.fire.schema`, `honua.fire.units`, `honua.fire.synthetic` (`true` or `false`),
and `honua.fire.run_id` or `honua.fire.label_version`. Reading validates exactly as making does.

Digest. `PredictionSet.digest()` is `sha256_hex(canonical_json(document))` where `document` is

```python
{"schema": PREDICTIONS_SCHEMA, "units": units, "synthetic": synthetic, "run_id": run_id,
 "columns": ["unit_id", "cluster_id", "arm", "valid_at", "prediction"],     # plus "issued_at" when present
 "rows": [[unit_id, cluster_id, arm, valid_at, prediction], ...]}           # sorted by (arm, unit_id)
```

with times written as `YYYY-MM-DDTHH:MM:SS.ffffffZ`. `TruthSet.digest()` is the same with `TRUTH_SCHEMA`, `label_version` in place of `run_id`,
columns `["unit_id", "cluster_id", "truth"]` and rows sorted by `unit_id`. The digest does not depend on row order, compression or row groups of the file.

`FormatError` is raised when:

1. A column is missing, unknown, of the wrong type or of a different length, or there are no rows.
2. An id does not match `[a-z][a-z0-9_]*:\S+`, or `units`, `run_id` or `label_version` is empty.
3. A prediction or truth value is not finite.
4. A time has no timezone, or `issued_at` is later than `valid_at`.
5. A (arm, unit) pair or a truth unit appears twice, or one unit has two cluster ids.
6. Arms in one PredictionSet cover different sets of units.
7. In `align`: an arm is not in the PredictionSet, the units of the arms and of the truth are not the same set, a unit's cluster differs between predictions and truth, or the two `units` texts differ.
8. In reading: the schema key is missing or wrong, a metadata key is missing, or `honua.fire.synthetic` is neither `true` nor `false`.

## stats.py (rule R5)

```python
SIGN_FLIP_EXACT_MAX = 20
SIGN_FLIP_RESAMPLES = 100_000
SIGN_FLIP_SEED = 20261214
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261214

class Interval(BaseModel):      low: float; high: float; level: float; method: Literal["paired_t", "percentile_bootstrap"]
class ClusterValue(BaseModel):  cluster_id: str; n_units: int; candidate: float | None; baseline: float | None; difference: float | None

class Comparison(BaseModel):
    contract_digest: str                    # digest of the contract it was computed under
    metric: Metric; units: str; candidate: str; baseline: str
    clusters: tuple[ClusterValue, ...]      # sorted by cluster_id, undefined ones included
    undefined_clusters: tuple[str, ...]     # sorted
    n_clusters: int                         # clusters with a defined difference
    effect: float | None                    # mean of the defined differences; None when there are none
    interval: Interval | None               # paired t at contract.level; None when n_clusters < 2
    wins: int; losses: int; ties: int       # differences above, below and equal to zero
    worst_cluster: str | None; worst_difference: float | None
    leave_one_out_low: float | None; leave_one_out_high: float | None      # None when n_clusters < 2
    sign_flip_p: float | None; sign_flip_exact: bool | None                # None when n_clusters == 0
    synthetic: bool

def metric_value(metric: Metric, truth: NDArray[np.float64], prediction: NDArray[np.float64]) -> float | None
def paired_t_interval(differences: Sequence[float], level: float) -> Interval
def percentile_bootstrap_interval(differences: Sequence[float], level: float, *, n_resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED) -> Interval
def sign_flip_p_value(differences: Sequence[float]) -> tuple[float, bool]
def compare(contract: Contract, predictions: PredictionSet, truth: TruthSet) -> Comparison
```

- `metric_value` follows the definitions in SPEC section 7. It returns `None` for an empty group and for `auroc` with one class. It refuses values that are not finite, arrays of different length, `auroc` or `brier` truth outside {0, 1}, and `brier` predictions outside [0, 1].
- Orientation: the difference is baseline minus candidate for `rmse`, `mae` and `brier`, and candidate minus baseline for `auroc`.
- `paired_t_interval(d, level)`: mean ± t(n − 1, 1 − (1 − level) / 2) × s / √n, with s the sample standard deviation (n − 1 in the divisor). Needs at least two finite values and a level strictly between 0 and 1. Equal values give a zero-width interval.
- `percentile_bootstrap_interval`, exactly this algorithm: `rng = numpy.random.default_rng(seed)`; `index = rng.integers(0, n, size=(n_resamples, n))`; `means = d[index].mean(axis=1)`; `low, high = numpy.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])`. Same refusals as the t-interval.
- `sign_flip_p_value(d)`, two-sided. Let `S = sum(d)` and `tol = 1e-12 * max(1.0, abs(S))`. With at most `SIGN_FLIP_EXACT_MAX` values: the share of all 2^n sign choices whose absolute sum is at least `abs(S) - tol`, returned with `True`. With more: `rng = numpy.random.default_rng(SIGN_FLIP_SEED)`; `signs = rng.choice([-1.0, 1.0], size=(SIGN_FLIP_RESAMPLES, n))`; `count` of rows with `abs(signs @ d) >= abs(S) - tol`; the value is `(1 + count) / (1 + SIGN_FLIP_RESAMPLES)`, returned with `False`. Needs at least one finite value.
- `compare` aligns the contract's two arms with the truth, computes the metric per cluster and arm, and fills a `Comparison`. A cluster is undefined when either arm's value is `None`. The worst cluster has the smallest difference; equal differences go to the smaller id. The leave-one-out pair is the lowest and highest mean obtained by removing one defined cluster at a time.
- `compare` refuses when the unit or cluster namespaces differ from the contract's, when the `units` text differs from `contract.metric.units`, and when `cluster_digest` of the clusters in the data differs from `contract.split.scored_clusters_digest`. A contract fixes which clusters are scored; data with one cluster added or dropped is not that test.

## claims.py (rule R6)

```python
CLAIM_SCHEMA = "honua.fire.claim.v1"
REQUIRED_CHECKS = ("fit.model", "fit.licence", "time.asof", "split.clusters_disjoint", "split.label_canary",
                   "inputs.present", "ledger.recorded")

class Verdict(StrEnum):      INVALID_EVALUATION; FORECAST_NO_TRUTH; INSUFFICIENT_EVIDENCE; PRACTICALLY_EQUIVALENT; SUPERIOR; INFERIOR; INCONCLUSIVE
class CheckStatus(StrEnum):  PASS; FAIL; NOT_RUN; NOT_APPLICABLE
class Stamp(StrEnum):        EXPLORATORY; CONFIRMATORY; SYNTHETIC; HINDCAST; IN_SAMPLE; NO_LEAK_TEST
# each member's value is its own name

class CheckResult(BaseModel):  check: str; status: CheckStatus; reason: str = ""; stamp: Stamp | None = None
class Exposure(BaseModel):     declared_before_look: bool; clusters_seen_before: tuple[str, ...] = ()

class Claim(BaseModel):
    schema_version: Literal["honua.fire.claim.v1"]
    contract_digest: str; contract_id: str; study_id: str; question: str; run_id: str
    verdict: Verdict; stamps: tuple[Stamp, ...]; reasons: tuple[str, ...]
    candidate: str; baseline: str; metric: Metric; units: str; rule: Rule; bar: float; level: float
    effect: float | None; interval_low: float | None; interval_high: float | None
    n_clusters: int | None; min_clusters: int; wins: int | None; losses: int | None; ties: int | None
    worst_cluster: str | None; worst_difference: float | None
    undefined_clusters: tuple[str, ...]
    checks: tuple[CheckResult, ...]
    wording: str
    does_not_show: tuple[str, ...]

def decide(contract: Contract, checks: Sequence[CheckResult], comparison: Comparison | None, *, truth_available: bool = True) -> tuple[Verdict, tuple[str, ...]]
def build_claim(contract: Contract, checks: Sequence[CheckResult], comparison: Comparison | None, exposure: Exposure, *, run_id: str, truth_available: bool = True) -> Claim
def format_number(value: float) -> str      # f"{value:+.4g}"
```

`CheckResult` is refused when `check` is not in `REQUIRED_CHECKS` or when the status is not `PASS` and the reason is empty.

`decide` returns the verdict and the reasons for it. Under step 1 the reasons name every failed check; under step 3 they name every required check that is absent or not run, and state every other gap. `Claim.reasons` holds those, followed by the reasons a result is exploratory. `decide` applies SPEC section 5 in this order:

1. Any check with status `FAIL`, exempted or not: `INVALID_EVALUATION`.
2. `truth_available` is false: `FORECAST_NO_TRUTH`.
3. A required check is absent or `NOT_RUN`; `comparison.n_clusters` is below `contract.inference.min_clusters`; there are more undefined clusters than allowed; or `comparison.interval` is `None`: `INSUFFICIENT_EVIDENCE`. Required means `REQUIRED_CHECKS` minus the contract's exemptions.
4. The rule is `equivalence` and `-bar < low` and `high < bar`: `PRACTICALLY_EQUIVALENT`.
5. `low > bar`: `SUPERIOR`. `high < -bar`: `INFERIOR`.
6. Otherwise `INCONCLUSIVE`.

`decide` refuses when the same check is given twice, when `truth_available` is true and there is no comparison, when it is false and there is one, when it is false under `hindcast` timing, and when `comparison.contract_digest` is not the digest of this contract. `build_claim` also refuses an empty `run_id`.

A claim whose verdict comes from steps 1 to 3 has no result to quote: its `effect`, `interval_low`, `interval_high`, `wins`, `losses`, `ties`, `worst_cluster` and `worst_difference` are `None`. `n_clusters` and `undefined_clusters` are kept when there is a comparison, because they explain the verdict.

Stamps, in this order:

1. `CONFIRMATORY` when the contract's status is `confirmatory`, `exposure.declared_before_look` is true, `exposure.clusters_seen_before` is empty and the contract has no exemption. Otherwise `EXPLORATORY`, and each failing condition is added to `reasons`.
2. `SYNTHETIC` when the contract or the comparison is marked synthetic.
3. `HINDCAST` when the timing mode is `hindcast`.
4. `IN_SAMPLE` when a check carries that stamp.
5. `NO_LEAK_TEST` when `split.label_canary` is exempted.

`wording` is built from the other fields and nothing else. Tests check these properties, not exact sentences:

1. It starts with the verdict name and a colon.
2. It names both arms, the metric and the units, and contains every stamp name and every entry of `reasons`.
3. For the four verdicts of steps 4 to 6 it contains `format_number` of the effect and of both interval ends, the level as `f"{100 * level:.4g}%"`, and the text `f"{n_clusters} clusters"`.
4. For `INVALID_EVALUATION`, `FORECAST_NO_TRUTH` and `INSUFFICIENT_EVIDENCE` it contains none of the three interval numbers.
5. For `INCONCLUSIVE` it contains "This does not show that the two are equivalent."
6. With the `SYNTHETIC` stamp it contains "demonstration on synthetic data".
7. It ends with `[contract <first 12 characters of the digest> | run <run_id>]`.
8. The same claim fields always give the same text.

`does_not_show` is never empty and has at least one entry for every stamp other than `CONFIRMATORY`.

## Generated file: docs/generated/calibration.json

Written by the slow test tier when the environment variable `HONUA_FIRE_WRITE_GENERATED` is `1`. Without it the same test recomputes the table and fails if the committed file differs.

```python
{"schema": "honua.fire.calibration.v1", "alpha": 0.05, "trials": 4000, "planted_effect": 0.5, "seed": <int>,
 "cells": [{"shape": "normal", "clusters": 6, "false_better": <rate>, "coverage": <rate>,
            "bootstrap_false_better": <rate>, "sign_flip_false_better": <rate>}, ...]}
```

One cell for each of the shapes `normal`, `heavy_tailed` and `left_skewed` and each of 6, 8, 10, 15, 20, 30 and 50 clusters, in that order.
Shapes: standard normal; Student t with 3 degrees of freedom; and −(X − e^0.5) with X lognormal(0, 1). All have mean zero.
`false_better` is the share of trials with no effect in which the paired t-interval's lower end is above zero. `coverage` is the share of trials, with the planted effect added, in which that interval contains it.
`bootstrap_false_better` is the same as `false_better` for `percentile_bootstrap_interval` with 2,000 resamples. `sign_flip_false_better` is the share with a two-sided sign-flip p-value of at most alpha and a positive mean.
