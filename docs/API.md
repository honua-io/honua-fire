# honua-fire interface, stages 2, 3a, 3b, 3c, 4a, 4b, 4c, 5a, 5c, 5d, 5e, 5b, 5g, 5h, 6, 6b, 6c, 6d, 6e and 6f

Standard file, owned by the outside checker. Commit unchanged. `docs/SPEC.md` says why; this file says what to build. Version 39; the sections "Changes in version N" at the end are part of it and win over earlier text.
Through version 24, text marked **(v24)** is new since version 23, **(v23)** since version 22, **(v22)** since version 21, **(v21)** since version 20, **(v20)** since version 19, **(v19)** since version 18, **(v18)** or **(v17)** since version 16; **(v16)** to **(v2)** mark what those versions brought. The last sections list every change.

It lists every public name of the modules built so far. Each module sets `__all__` to exactly the names listed for it.
`tests/standard/test_api.py` checks this, and the values of the public constants. Everything else starts with an underscore.

Common rules:

- Every refusal raises `ValueError` or a subclass. Nothing returns a default in place of a refusal.
- **(v2)** A value of the wrong kind is refused like any other bad value: text or a boolean where a number is expected, a number or text where a boolean is expected, one string where a sequence is expected.
- Models are pydantic models that are frozen, reject unknown fields and use strict mode, so text is never read as a number or as true or false. Build one from text with `Model.model_validate_json(text)`.
- **(v12)** `main` of cli.py reads the clock, `sys.argv` when no arguments are given, and writes to the two standard streams; **(v13)** so does mcp.py, whose server speaks over the standard streams. Nothing else does.
- No function reads the clock, the environment or the network, **(v7)** except `fetch` of netguard.py, which is the one place the network is used. No function writes a file except the two `write_` functions, **(v5)** the four functions of ledger.py that add a line, **(v6)** `write_bundle` and **(v8)** the functions of steps.py, which write only at places `Workspace.resolve` returned.
- `__init__.py` exports `__version__` and nothing else.

## contract.py (rule R1)

```python
SCHEMA_VERSION = "honua.fire.contract.v5"      # (v25)
DEFAULT_ALPHA = 0.05
EXEMPTABLE_CHECKS = ("split.label_canary",)

class Metric(StrEnum):      RMSE = "rmse"; MAE = "mae"; AUROC = "auroc"; BRIER = "brier"
class Rule(StrEnum):        DIRECTIONAL = "directional"; EQUIVALENCE = "equivalence"
class TimingMode(StrEnum):  FORECAST = "forecast"; HINDCAST = "hindcast"
class SplitKind(StrEnum):   HOLDOUT = "holdout"; LEAVE_ONE_CLUSTER_OUT = "leave_one_cluster_out"; CLUSTER_FOLDS = "cluster_folds"
class Status(StrEnum):      EXPLORATORY = "exploratory"; CONFIRMATORY = "confirmatory"
class Shape(StrEnum):       NORMAL = "normal"; HEAVY_TAILED = "heavy_tailed"; LEFT_SKEWED = "left_skewed"      # (v11)

class Entity(BaseModel):     namespace: str; description: str
class Arms(BaseModel):       candidate: str; baseline: str
class MetricSpec(BaseModel): name: Metric; units: str
class Decision(BaseModel):   rule: Rule; minimum_meaningful_effect: float | None = None; equivalence_margin: float | None = None
class Inference(BaseModel):  alpha: float = DEFAULT_ALPHA; family_size: int = 1; min_clusters: int; undefined_clusters_allowed: int = 0; null_shape: Shape      # (v11) null_shape
class Timing(BaseModel):     mode: TimingMode
class Split(BaseModel):      kind: SplitKind; scored_clusters_digest: str; enrolment_digest: str      # (v10)
class Exemption(BaseModel):  check: str; reason: str

class Contract(BaseModel):
    schema_version: Literal["honua.fire.contract.v5"]
    prior_work: PriorWork | None = None     # (v25) see "Changes in version 25"; refused when None unless synthetic is true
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
def read_document(path: Path) -> str        # (v2)
def load_contract(path: Path) -> Contract
```

- `canonical_json(value)` equals `json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)`.
- `sha256_hex` hashes text as UTF-8 and returns lower-case hex.
- `min_clusters_floor` is the smallest n with `2 ** (1 - n) <= alpha / family_size`. It refuses an alpha that is not strictly between 0 and 1 and a family size below 1.
- `cluster_digest(ids)` is `sha256_hex(canonical_json(sorted(set(ids))))`.
- `diff` maps a dotted field path such as `"inference.alpha"` to the pair (own value, other value), for every leaf that differs. A list counts as one leaf. Equal contracts give `{}`. **(v2)** The values are those of `model_dump(mode="json")`. An argument that is not a `Contract` is refused.
- **(v2)** `read_document` reads a `.json`, `.yaml` or `.yml` file as UTF-8 and returns its content as canonical JSON text. The ending is compared without regard to case; any other ending is refused. It refuses a file in which a mapping gives the same key twice, at any depth; a YAML file holding more than one document; a key that is not text; and a value JSON cannot express, such as a date or NaN. Every file this package reads as JSON or YAML goes through this function. In a YAML file a date or a time is therefore written as quoted text. **(v3)** A YAML file that holds no document reads as `null`. A merge key (`<<`) is a key that is not text and is refused. An alias that contains itself is refused; an alias used in two places is accepted.
- **(v2)** `load_contract(path)` is `Contract.model_validate_json(read_document(path))`. A missing file raises the usual `OSError`, here and in every other function that reads a file.

A contract is refused when:

1. Any text field is empty or only spaces, or a namespace does not match `[a-z][a-z0-9_]*`.
2. The two arm names are equal.
3. `alpha` is not strictly between 0 and 1, `family_size` is below 1, or `undefined_clusters_allowed` is below 0.
4. `min_clusters` is below `min_clusters_floor(alpha, family_size)`.
5. The rule is `directional` and `minimum_meaningful_effect` is missing, negative or not finite, or `equivalence_margin` is given.
6. The rule is `equivalence` and `equivalence_margin` is missing, not above zero or not finite, or `minimum_meaningful_effect` is given.
7. An exemption names a check outside `EXEMPTABLE_CHECKS`, has an empty reason, or repeats a check.
8. `status` is `confirmatory` and there is an exemption.
9. `scored_clusters_digest`, **(v10)** `enrolment_digest` or a given `supersedes` is not 64 lower-case hex characters.

**(v10)** `enrolment_digest` is the digest of the study's enrolment (enrolment.py): the list of units that will be scored, each with the time its prediction is for and the time by which its forecast must be issued. It is part of the contract, so it is frozen with the question. A contract of an earlier schema is refused; nothing reads or upgrades one.

**(v11)** `inference.null_shape` is the shape the owner of the study assumes for the cluster differences when nothing is better. It has no default: a contract without it is refused. The three shapes are those of the calibration table (see design.py). It is an assumption, frozen with the question and printed with every claim; nothing in this package can confirm it from the data of one study.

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
def write_predictions(predictions: PredictionSet, path: Path | BinaryIO) -> None     # (v6) BinaryIO
def read_predictions(path: Path | BinaryIO) -> PredictionSet
def write_truth(truth: TruthSet, path: Path | BinaryIO) -> None
def read_truth(path: Path | BinaryIO) -> TruthSet
def align(predictions: PredictionSet, truth: TruthSet, arms: Sequence[str]) -> Aligned
```

Columns and Arrow types. Predictions: `unit_id` string, `cluster_id` string, `arm` string, `valid_at` timestamp[us, UTC],
`prediction` float64, and optionally `issued_at` timestamp[us, UTC]. Truth: `unit_id` string, `cluster_id` string, `truth` float64.
Times are given as timezone-aware `datetime` values and stored in UTC.
**(v2)** A file may spell the zone `UTC` or `+00:00`. Another zone, another unit, or a time without a zone is refused.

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

**(v6)** The two writers and the two readers take a `Path` or a binary file object such as `io.BytesIO`, so that a bundle can hold the same Parquet bytes without a file on disk. What is written and what is refused does not depend on which of the two is given.

`FormatError` is raised when:

1. A column is missing, unknown, of the wrong type or of a different length, or there are no rows.
2. An id does not match `[a-z][a-z0-9_]*:\S+`, or `units`, `run_id` or `label_version` is empty.
3. A prediction or truth value is not finite.
4. A time has no timezone, or `issued_at` is later than `valid_at`.
5. A (arm, unit) pair or a truth unit appears twice, or one unit has two cluster ids.
6. Arms in one PredictionSet cover different sets of units.
7. In `align`: an arm is not in the PredictionSet, the units of the arms and of the truth are not the same set, a unit's cluster differs between predictions and truth, or the two `units` texts differ. **(v2)** Also when `arms` is empty or names an arm twice.
8. In reading: the schema key is missing or wrong, a metadata key is missing, or `honua.fire.synthetic` is neither `true` nor `false`. **(v2)** Also when the file is not a Parquet file, has no metadata, holds a null, or holds the same column twice.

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
- `paired_t_interval(d, level)`: mean ± t(n − 1, 1 − (1 − level) / 2) × s / √n, with s the sample standard deviation (n − 1 in the divisor). Needs at least two finite values and a level strictly between 0 and 1. Equal values give a zero-width interval. **(v11)** stats.py does not change in this version; what a zero-width interval means for the verdict is decided in claims.py.
- `percentile_bootstrap_interval`, exactly this algorithm: `rng = numpy.random.default_rng(seed)`; `index = rng.integers(0, n, size=(n_resamples, n))`; `means = d[index].mean(axis=1)`; `low, high = numpy.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])`. Same refusals as the t-interval.
- `sign_flip_p_value(d)`, two-sided. Let `S = sum(d)` and `tol = 1e-12 * abs(S)` **(v16: relative only, so that the value does not change when every difference is multiplied by one positive number)**. With at most `SIGN_FLIP_EXACT_MAX` values: the share of all 2^n sign choices whose absolute sum is at least `abs(S) - tol`, returned with `True`. With more: `rng = numpy.random.default_rng(SIGN_FLIP_SEED)`; `signs = rng.choice([-1.0, 1.0], size=(SIGN_FLIP_RESAMPLES, n))`; `count` of rows with `abs(signs @ d) >= abs(S) - tol`; the value is `(1 + count) / (1 + SIGN_FLIP_RESAMPLES)`, returned with `False`. Needs at least one finite value.
- `compare` aligns the contract's two arms with the truth, computes the metric per cluster and arm, and fills a `Comparison`. A cluster is undefined when either arm's value is `None`. The worst cluster has the smallest difference; equal differences go to the smaller id. The leave-one-out pair is the lowest and highest mean obtained by removing one defined cluster at a time.
- `compare` refuses when the unit or cluster namespaces differ from the contract's, when the `units` text differs from `contract.metric.units`, and when `cluster_digest` of the clusters in the data differs from `contract.split.scored_clusters_digest`. A contract fixes which clusters are scored; data with one cluster added or dropped is not that test.
- **(v2)** `Comparison.synthetic` is `Aligned.synthetic`. The contract's own `synthetic` flag is applied by `build_claim`.
- **(v2)** `Interval` refuses a `low` above `high` and a level that is not strictly between 0 and 1.

## claims.py (rule R6)

```python
CLAIM_SCHEMA = "honua.fire.claim.v3"      # (v17)
REQUIRED_CHECKS = ("fit.model", "fit.licence", "time.asof", "time.per_unit", "split.clusters_disjoint", "split.label_canary",
                   "inputs.present", "population.complete", "design.error_rate", "ledger.recorded")      # (v10) time.per_unit, population.complete; (v11) design.error_rate

class Verdict(StrEnum):      INVALID_EVALUATION; FORECAST_NO_TRUTH; INSUFFICIENT_EVIDENCE; PRACTICALLY_EQUIVALENT; SUPERIOR; INFERIOR; INCONCLUSIVE
class CheckStatus(StrEnum):  PASS; FAIL; NOT_RUN; NOT_APPLICABLE
class Stamp(StrEnum):        EXPLORATORY; CONFIRMATORY; SYNTHETIC; HINDCAST; IN_SAMPLE; NO_LEAK_TEST
# each member's value is its own name

class CheckResult(BaseModel):  check: str; status: CheckStatus; reason: str = ""; stamp: Stamp | None = None
class Exposure(BaseModel):     declared_before_look: bool; clusters_seen_before: tuple[str, ...] = ()

class Claim(BaseModel):
    schema_version: Literal["honua.fire.claim.v3"]
    contract_digest: str; contract_id: str; study_id: str; question: str; run_id: str
    verdict: Verdict; stamps: tuple[Stamp, ...]; reasons: tuple[str, ...]
    candidate: str; baseline: str; metric: Metric; units: str; rule: Rule; bar: float; level: float
    null_shape: Shape                       # (v11) contract.inference.null_shape
    effect: float | None; interval_low: float | None; interval_high: float | None
    n_clusters: int | None; min_clusters: int; wins: int | None; losses: int | None; ties: int | None
    worst_cluster: str | None; worst_difference: float | None
    leave_one_out_low: float | None; leave_one_out_high: float | None      # (v17) from the comparison
    sign_flip_p: float | None; sign_flip_exact: bool | None                # (v17) from the comparison
    undefined_clusters: tuple[str, ...]
    checks: tuple[CheckResult, ...]
    wording: str
    does_not_show: tuple[str, ...]

def decide(contract: Contract, checks: Sequence[CheckResult], comparison: Comparison | None, *, truth_available: bool = True) -> tuple[Verdict, tuple[str, ...]]
def build_claim(contract: Contract, checks: Sequence[CheckResult], comparison: Comparison | None, exposure: Exposure, *, run_id: str, truth_available: bool = True, synthetic: bool = False) -> Claim     # (v9) synthetic
def format_number(value: float) -> str      # f"{value:+.4g}"
```

`CheckResult` is refused when `check` is not in `REQUIRED_CHECKS` or when the status is not `PASS` and the reason is empty.

`decide` returns the verdict and the reasons for it. Under step 1 the reasons name every failed check; under step 3 they name every required check that is absent or not run, and state every other gap. `Claim.reasons` holds those, followed by the reasons a result is exploratory. **(v2)** Reasons about checks follow the order of `REQUIRED_CHECKS`. Under steps 4 to 6 there is exactly one reason, a sentence stating the comparison that decided. `decide` applies SPEC section 5 in this order:

1. Any check with status `FAIL`, exempted or not: `INVALID_EVALUATION`.
2. `truth_available` is false: `FORECAST_NO_TRUTH`.
3. A required check is absent or `NOT_RUN`; `comparison.n_clusters` is below `contract.inference.min_clusters`; there are more undefined clusters than allowed; `comparison.interval` is `None`; **(v11)** or the interval has no width: `INSUFFICIENT_EVIDENCE`. **(v12)** An interval has no width when `high - low <= 1e-9 * max(1.0, abs(comparison.effect))`: every cluster gave the same difference up to rounding, so the spread the interval rests on was not observed. Version 11 compared the two ends exactly, and differences equal up to the last bits of a float were still decided. Required means `REQUIRED_CHECKS` minus the contract's exemptions.
4. The rule is `equivalence` and `-bar < low` and `high < bar`: `PRACTICALLY_EQUIVALENT`.
5. `low > bar`: `SUPERIOR`. `high < -bar`: `INFERIOR`.
6. Otherwise `INCONCLUSIVE`.

`decide` refuses when the same check is given twice, when `truth_available` is true and there is no comparison, when it is false and there is one, when it is false under `hindcast` timing, and when `comparison.contract_digest` is not the digest of this contract. `build_claim` also refuses an empty `run_id`.
**(v2)** `Claim.checks` holds the given results in the order of `REQUIRED_CHECKS`, whatever order they were given in.

A claim whose verdict comes from steps 1 to 3 has no result to quote: its `effect`, `interval_low`, `interval_high`, `wins`, `losses`, `ties`, `worst_cluster`, `worst_difference` and **(v17)** `leave_one_out_low`, `leave_one_out_high`, `sign_flip_p` and `sign_flip_exact` are `None`. **(v17)** In every other claim the four are those of the comparison, unchanged. `n_clusters` and `undefined_clusters` are kept when there is a comparison, because they explain the verdict.

Stamps, in this order:

1. `CONFIRMATORY` when the contract's status is `confirmatory`, `exposure.declared_before_look` is true, `exposure.clusters_seen_before` is empty and the contract has no exemption. Otherwise `EXPLORATORY`, and each failing condition is added to `reasons`. **(v18)** The reason that names the exempted checks holds, for each one, the check's name and the exemption's `reason`, unchanged: so the owner's reason for an exemption is in the claim and in every report of it.
2. `SYNTHETIC` when the contract or the comparison is marked synthetic, **(v9)** or `synthetic` is true: a forecast made from synthetic predictions is stamped before any truth exists. `synthetic` must be a boolean.
3. `HINDCAST` when the timing mode is `hindcast`.
4. `IN_SAMPLE` when a check carries that stamp.
5. `NO_LEAK_TEST` when `split.label_canary` is exempted.

`wording` is built from the other fields and nothing else. Tests check these properties, not exact sentences:

1. It starts with the verdict name and a colon.
2. It names both arms, the metric and the units, and contains every stamp name and every entry of `reasons`.
3. For the four verdicts of steps 4 to 6 it contains `format_number` of the effect and of both interval ends, the level as `f"{100 * level:.4g}%"`, and the text `f"{n_clusters} clusters"`. **(v11)** For those four it also contains the text `f"assumed shape of cluster differences: {null_shape.value}"`.
4. For `INVALID_EVALUATION`, `FORECAST_NO_TRUTH` and `INSUFFICIENT_EVIDENCE` it contains none of the three interval numbers.
5. For `INCONCLUSIVE` it contains "This does not show that the two are equivalent."
6. With the `SYNTHETIC` stamp it contains "demonstration on synthetic data".
7. It ends with `[contract <first 12 characters of the digest> | run <run_id>]`.
8. The same claim fields always give the same text.

`does_not_show` is never empty and has at least one entry for every stamp other than `CONFIRMATORY`. **(v11)** In every claim one entry contains the text `f"assumed shape of cluster differences: {null_shape.value}"` and says that the shape is the owner's assumption and was not tested.

## run.py (what was planned and what was run; rules R2, R3, R4, R9) **(v2)**

```python
RUN_SCHEMA = "honua.fire.run.v2"                    # (v3)

class Area(BaseModel):      west: float; south: float; east: float; north: float    # degrees, longitude from -180 to 180
class RunPlan(BaseModel):
    model_card: str | None              # id of the pretrained model's card; None when no pretrained model is used
    model_inputs: tuple[str, ...]       # ids of the sources fed to that model
    input_sources: tuple[str, ...]      # ids of every source the run reads, the model's inputs included
    variables: tuple[str, ...]          # output variables asked of the model
    area: Area | None
    lead_hours: tuple[int, ...]         # forecast lead times asked of the model
    valid_from: datetime; valid_to: datetime    # first and last scored time
class Fold(BaseModel):      scored: tuple[str, ...]; fitted_on: tuple[str, ...]; labels_until: datetime | None     # cluster ids; (v3) labels_until
class InputUse(BaseModel):  source: str; data_from: datetime; data_to: datetime; latest_offset_hours: float | None; digest: str
class Cost(BaseModel):      estimate_usd: float; cap_usd: float
class RunRecord(BaseModel):
    schema_version: Literal["honua.fire.run.v2"]
    run_id: str; plan: RunPlan
    started_at: datetime; finished_at: datetime
    code_version: str; code_digest: str
    weights_sha256: str | None; weights_licence: str | None
    fitted: bool; label_version: str | None
    folds: tuple[Fold, ...]
    inputs: tuple[InputUse, ...]
    seed: int | None; device: str; synthetic: bool
    cost: Cost | None
    def digest(self) -> str             # sha256_hex(canonical_json(self.model_dump(mode="json")))

def load_run_plan(path: Path) -> RunPlan            # RunPlan.model_validate_json(read_document(path))
def load_run_record(path: Path) -> RunRecord        # RunRecord.model_validate_json(read_document(path))
```

Rules for every model of this module and of sources.py and modelcards.py:

- No field has a default. Every field is given, with `null` or an empty list where nothing applies.
- A list of ids, of variables or of lead hours is stored sorted, whatever order it was given in, and a repeated entry is refused. `RunRecord.inputs` is stored sorted by `source`. Other lists keep the order given.
- A time is timezone-aware with offset zero. A time without a zone or with another offset is refused.
- An id of a card and a name of a variable match `[a-z][a-z0-9_]*`. A cluster id matches the id pattern of predictions.py. A licence matches `[a-z0-9][a-z0-9.+-]*`.

`InputUse` describes one source as the run used it. `data_from` and `data_to` are the first and the last data time used.
The data time is the cycle (initialisation) time for a source of kind `forecast` and the valid time for any other source.
`latest_offset_hours` is the largest value of data time minus issue time over all predictions, in hours: -6 means the newest data used was six hours older than the forecast it went into.
It is `null` when the producer does not state it. `digest` is the SHA-256 of the content read.
**(v3)** `Fold.labels_until` is the valid time of the newest label the fold was fitted on. It is `null` when the fold was fitted on nothing, and when the producer does not state it.

Refused:

1. `Area`: `west` above `east`, `south` above `north`, a longitude outside -180 to 180, a latitude outside -90 to 90.
2. `RunPlan`: `input_sources` is empty; `model_inputs` names a source that is not in `input_sources`; a lead hour is negative; `valid_to` is before `valid_from`.
3. `RunPlan`: `model_card` is `None` and `model_inputs`, `variables` or `lead_hours` is not empty. Or `model_card` is given and `model_inputs` is empty, `variables` is empty or `area` is `None`. **(v3)** A plan that names no model card may still give an area.
4. `Fold`: `scored` is empty. **(v3)** `labels_until` is given and `fitted_on` is empty. A cluster in both `scored` and `fitted_on` is not refused: reporting it is the job of `check_clusters_disjoint`.
5. `InputUse`: `data_to` is before `data_from`; `latest_offset_hours` is not finite; `digest` is not 64 lower-case hex characters.
6. `Cost`: a value is negative or not finite.
7. `RunRecord`: `run_id`, `code_version`, `device` or a given `label_version` is empty or only spaces; `code_digest` or a given `weights_sha256` is not 64 lower-case hex characters; `finished_at` is before `started_at`; `seed` is negative.
8. `RunRecord`: the plan names a model card and `weights_sha256` or `weights_licence` is `None`. Or the plan names none and either is given.
9. `RunRecord`: `fitted` is true and `label_version` is `None` or no fold has `fitted_on` entries. Or `fitted` is false and `label_version` is given or a fold has `fitted_on` entries.
10. `RunRecord`: there is no fold; a cluster is scored in two folds; `inputs` names a source twice.

Whether the inputs cover the plan is a check, not a refusal, so that a faulty record can still be read and reported.

## sources.py (source cards and the inputs check; rules R2, R9, R11) **(v2)**

```python
class Citation(BaseModel):   field: str; url: str; read_on: date; read_by: str; says: str
class SourceCard(BaseModel):
    id: str; name: str; publisher: str
    kind: Literal["forecast", "analysis", "reanalysis", "observation", "static"]
    licence: str
    delay_hours: float | None
    citations: tuple[Citation, ...]
    notes: tuple[str, ...]

def load_source_cards(folder: Path | None = None) -> Mapping[str, SourceCard]
def check_inputs_present(record: RunRecord, predictions: PredictionSet) -> CheckResult
```

A card repeats what its publisher states. A citation names the `field` it supports, the page (`url`), the day it was read (`read_on`), who read it, and in `says` the words relied on.
`delay_hours` is the time from the data time, as defined for `InputUse`, until the data is out. `None` means the reader found no statement of it.
Which licences are allowed is decided by the caller of `check_fit`.

Refused:

1. `Citation`: `url` does not start with `https://`; `field`, `read_by` or `says` is empty or only spaces. **(v3)** Nothing else about the address is checked.
2. `SourceCard`: `name` or `publisher` is empty or only spaces; `delay_hours` is negative or not finite; a note is empty or only spaces.
3. `SourceCard`: a citation names a field other than `licence` and `delay_hours`; no citation names `licence`; `delay_hours` is given and no citation names it. **(v3)** A citation for a field whose value is `None` is allowed, here and in a model card.

`load_source_cards()` reads the cards shipped in `src/honua_fire/data/source_cards/`. With a folder it reads that folder.
Every entry of the folder must be a file ending in `.yaml`; anything else is refused, and so is an empty folder. **(v3)** The ending is `.yaml` in lower case: `.YAML` and `.yml` are refused.
Each file goes through `read_document` and `SourceCard.model_validate_json`. A file whose name before `.yaml` is not the card's id is refused.
The result is a read-only mapping from id to card, in the order of the ids.

`check_inputs_present` gives the check `inputs.present`:

- `FAIL` when a source of `record.plan.input_sources` has no entry in `record.inputs`; when `record.inputs` holds a source that is not in the plan; when `record.run_id` differs from `predictions.run_id`; or when `record.synthetic` differs from `predictions.synthetic`. The reason names each source concerned and, when the run ids differ, both of them.
- `PASS` otherwise.

## modelcards.py (model cards; rule R2) **(v2)**

```python
class CardInput(BaseModel):   source: str; variables: tuple[str, ...]
class CardOutput(BaseModel):  variables: tuple[str, ...]; grid: str; area: Area
class LeadRange(BaseModel):   min_hours: int; max_hours: int; step_hours: int
class Period(BaseModel):      start: date; end: date        # both days included
class Weights(BaseModel):     location: str; sha256: str | None
class ModelCard(BaseModel):
    id: str; name: str; publisher: str; version: str
    inputs: tuple[CardInput, ...]
    outputs: CardOutput
    lead: LeadRange | None
    training: Period
    evaluated: Period | None
    licence: str
    weights: Weights
    citations: tuple[Citation, ...]
    notes: tuple[str, ...]

def load_model_cards(folder: Path | None = None) -> Mapping[str, ModelCard]
```

`inputs[].source` is a source the model was trained to take. `outputs.area` is a box that contains the output grid: a place outside it is not covered, a place inside it may still lie outside the grid.
`lead` is the range of lead times the publisher states, or `None` when it states none. `evaluated` is the period the publisher itself tested on.
`weights.sha256` is the SHA-256 of the weights file, or `None` when the reader has not seen one.
**(v3)** `inputs` keeps the order given.

Refused:

1. `CardInput`, `CardOutput`: a list of variables is empty; `outputs.grid` is empty or only spaces.
2. `LeadRange`: `min_hours` is negative, `step_hours` is below 1, `max_hours` is below `min_hours`, or `max_hours - min_hours` is not a multiple of `step_hours`.
3. `Period`: `end` is before `start`.
4. `Weights`: `location` is empty or only spaces; a given `sha256` is not 64 lower-case hex characters.
5. `ModelCard`: `name`, `publisher` or `version` is empty or only spaces; `inputs` is empty or names a source twice; a note is empty or only spaces.
6. `ModelCard`: a citation names a field other than `inputs`, `outputs`, `lead`, `training`, `evaluated`, `licence` and `weights`; no citation names `inputs`, `outputs`, `training` or `licence`; `lead` or `evaluated` is given and no citation names it; `weights.sha256` is given and no citation names `weights`.

`load_model_cards` works as `load_source_cards`, on `src/honua_fire/data/model_cards/`.

## fit.py (the fit check; rule R2) **(v2)**

```python
def check_fit(contract: Contract, plan: RunPlan, cards: Mapping[str, ModelCard], sources: Mapping[str, SourceCard],
              licences_allowed: Collection[str]) -> tuple[CheckResult, CheckResult]
def check_fit_record(contract: Contract, record: RunRecord, predictions: PredictionSet, cards: Mapping[str, ModelCard],
                     sources: Mapping[str, SourceCard], licences_allowed: Collection[str]) -> tuple[CheckResult, CheckResult]
```

Both return the checks `fit.model` and `fit.licence`, in that order. In each check `FAIL` goes before `NOT_RUN`, and `NOT_RUN` before `PASS`.
A reason lists every finding of the status reported and names what each concerns: the variable, the lead hour, the id of the card or source, and the licence.
For the model's inputs it names every source that is in one of the two sets and not in the other.
The scored span is `plan.valid_from.date()` to `plan.valid_to.date()`. It overlaps a period when its first day is not after `period.end` and its last day is not before `period.start`.

`check_fit`, the check `fit.model`:

- `NOT_APPLICABLE` when `plan.model_card` is `None`.
- `NOT_RUN` when there is no card with that id.
- `FAIL` when any of these holds:
  1. a planned variable is not among the card's `outputs.variables`;
  2. the set of `plan.model_inputs` differs from the set of the card's `inputs[].source`;
  3. `plan.area` is not inside `outputs.area`, edges included;
  4. the card states a lead range and a planned lead hour is below `min_hours`, above `max_hours` or not `min_hours` plus a multiple of `step_hours`;
  5. the scored span overlaps `training` and `contract.in_sample_ok` is false. The reason gives both days of that period in ISO form.
- `NOT_RUN` when the plan has lead hours and the card states no lead range.
- `PASS` otherwise. When the scored span overlaps `training` and `in_sample_ok` is true, the result carries the stamp `IN_SAMPLE` and the reason gives both days of that period. When the span overlaps `evaluated`, the reason says so and gives both days of that period. Days are in ISO form, and a period the span does not overlap is not named. **(v3)** The stamp and both notes appear on a `PASS` only.

`check_fit`, the check `fit.licence`:

- `FAIL` when the licence of the model card, or of the card of a source in `plan.input_sources`, is not in `licences_allowed`.
- `NOT_RUN` when a source in `plan.input_sources` has no source card, or the plan names a model card that does not exist.
- `PASS` otherwise.

`check_fit_record` applies the same rules to `record.plan`. When the plan names a model card that exists, it adds:

- to `fit.model`, `FAIL` when the card states a weights hash and `record.weights_sha256` differs from it; when a prediction's `valid_at` is before `plan.valid_from` or after `plan.valid_to`; or when the predictions have an `issued_at` column, the plan has lead hours, and for some row `valid_at - issued_at` is longer than the largest planned lead hour;
- to `fit.model`, `NOT_RUN` when the card states no weights hash: the weights that ran cannot be tied to the card;
- to `fit.licence`, `FAIL` when `record.weights_licence` differs from the card's licence. The reason gives both licences.

## asof.py (the as-of check; rule R3) **(v2)**

```python
def check_asof(contract: Contract, predictions: PredictionSet, record: RunRecord, sources: Mapping[str, SourceCard]) -> CheckResult
```

`check_asof` gives the check `time.asof`:

- `NOT_APPLICABLE` when the contract's timing mode is `hindcast`.
- In `forecast` mode, `FAIL` when any of these holds:
  1. the predictions have no `issued_at` column;
  2. for an input, `latest_offset_hours` plus the `delay_hours` of its source card is above zero: the data was not yet out when the forecast was issued;
  3. for an input, `data_to` is later than the latest `issued_at` plus `latest_offset_hours`: the record contradicts itself;
  4. **(v3)** the predictions have an `issued_at` column, and a fold's `labels_until` is later than the earliest `issued_at` among the rows of the fold's scored clusters: the fold was fitted on labels that did not exist when its first forecast was issued;
  5. **(v10)** for an input, `data_from` is later than the earliest `issued_at` plus `latest_offset_hours`: the data the record names begins after the first forecast needed it. Its findings are listed after those of rules 1 to 4.
- `NOT_RUN` when nothing fails and the record has no inputs, an input has no `latest_offset_hours`, an input's source has no card, or that card has no `delay_hours`. **(v3)** Also when a fold has `fitted_on` entries and no `labels_until`, and when a fold has a `labels_until` and the predictions hold no row of its scored clusters.
- `PASS` otherwise.

The reason lists every finding of the status reported and names each source concerned. **(v3)** For a fold it names the fold's scored clusters.

## leakage.py (the two split checks; rule R4) **(v3)**

```python
CANARY_KINDS = ("mirror", "draw")

@dataclass(frozen=True)
class CanaryTask:
    fold: int                       # position of the fold in record.folds, counted from 0
    kind: str                       # one of CANARY_KINDS
    clusters: tuple[str, ...]       # the scored clusters of that fold
    truth: TruthSet                 # the changed truth the producer has to run on

def canary_tasks(record: RunRecord, truth: TruthSet) -> tuple[CanaryTask, ...]
def check_clusters_disjoint(contract: Contract, record: RunRecord, predictions: PredictionSet) -> CheckResult
def check_label_canary(record: RunRecord, predictions: PredictionSet, truth: TruthSet,
                       reruns: Sequence[tuple[RunRecord, PredictionSet]]) -> CheckResult
```

`check_clusters_disjoint` gives the check `split.clusters_disjoint`:

- `FAIL` when any of these holds:
  1. a fold has a cluster in both `scored` and `fitted_on`;
  2. the clusters scored by the folds of the record are not exactly the clusters of the predictions;
  3. `cluster_digest` of the clusters of the predictions differs from `contract.split.scored_clusters_digest`;
  4. the folds do not have the shape of `contract.split.kind`: `holdout` is exactly one fold, `cluster_folds` is two or more folds, and under `leave_one_cluster_out` every fold scores exactly one cluster.
- `PASS` otherwise.

The reason lists every finding, and under 1 and 2 it names each cluster concerned.

The label test has two halves. `canary_tasks` makes copies of the truth with changed labels. The producer runs again on each copy and once more on the unchanged truth. `check_label_canary` then compares those reruns with the run under test, the baseline.

`canary_tasks(record, truth)` returns the tasks fold by fold in the order of `record.folds`, and within a fold in the order of `CANARY_KINDS`.
In the truth of a task only the labels of the units whose cluster the fold scores are changed. The rows of `truth.table` are sorted by `unit_id`; let `n` be their number and `base = truth.digest()`.

- `mirror`: let `values` be the distinct labels of the whole truth in ascending order and `m` their number. A label equal to `values[i]` becomes `values[m - 1 - i]`. With two values this swaps them. A fold in which this changes no label has no `mirror` task.
- `draw`: the label of unit `u` becomes the label that row number `int(sha256_hex(f"{base}:{attempt}:{u}")[:16], 16) % n` has in `truth`, rows counted from 0. `attempt` is the smallest of 0, 1, 2, ... for which at least one label of the fold changes, and it is the same for every unit of the fold.

The changed truth is built with `make_truth`: the same units and clusters, the same `units` text, `synthetic=True`, and the label version `f"{truth.label_version}+canary.{kind}.{tag}"` with `tag = sha256_hex(f"{base}:{cluster_digest(fold.scored)}")[:16]`.

`canary_tasks` refuses when `record.fitted` is false; when `record.label_version` differs from `truth.label_version`; when all labels of the truth are equal; and when a cluster scored by the record has no unit in the truth.

A rerun is given as its RunRecord and its PredictionSet. It may score every fold or only some. **(v4)** `reruns` must be a list or a tuple of such pairs; anything else is refused before any other argument is looked at. A rerun scores a fold of `record` when one of its own folds has the same `scored` clusters.
A rerun is usable when all of these hold. Otherwise it is left out of the comparison and reported:

1. its predictions carry the `run_id` of its record;
2. no other rerun has that `run_id`, and it is not the `run_id` of `record`. **(v4)** Two reruns with one `run_id` are both unusable;
3. its record has `fitted` true;
4. its `code_digest`, `seed`, `plan`, `weights_sha256` and `inputs` equal those of `record`;
5. its `label_version` is that of the truth, which makes it a control, or that of a task, which makes it the answer to that task;
6. a control scores at least one fold of `record`, and an answer scores the fold of its task;
7. **(v4)** the `units` text of its predictions equals that of `predictions`.

Nothing else of a rerun's record is compared: its times, `device`, `cost`, `synthetic` flag, `code_version`, `labels_until` and **(v4)** `weights_licence` may differ from the baseline's. Below, a control and an answer are usable reruns.

A rerun repeats the baseline on a fold when its own fold with the same `scored` clusters has the same `fitted_on` clusters, and its rows for those clusters equal the rows of `predictions` for those clusters: the same units, arms, times and prediction values in every column, compared exactly. A rerun whose table has a column the baseline lacks, or lacks one it has, does not repeat it.

`check_label_canary` gives the check `split.label_canary`:

- `NOT_APPLICABLE` when `record.fitted` is false.
- `NOT_RUN` when `canary_tasks` would refuse for another reason, or when a cluster scored by the record has no row in `predictions`. The reruns are then not looked at.
- `FAIL` when, for some fold, at least one control scores the fold, every control that scores it repeats the baseline on it, and an answer to one of the fold's tasks does not.
- `NOT_RUN` when nothing fails and any of these holds: a rerun is not usable; a fold has no control; a control does not repeat the baseline on a fold it scores; a task has no answer.
- `PASS` otherwise.

The reason lists every finding of the status reported. For an answer that fails it names the rerun's `run_id` and the kind of its task. For a rerun that is not usable it names the `run_id`.
For a task without an answer it names the label version of the task's truth. For a fold without a control, or whose control differs, it names the fold's scored clusters.
For a scored cluster without a label or without a prediction it names the cluster, and for label versions that differ it names both.

## enrolment.py (who is scored, for which time, decided by when; rules R1, R3, R5) **(v10)**

```python
ENROLMENT_SCHEMA = "honua.fire.enrolment.v1"

@dataclass(frozen=True)
class Enrolment:
    table: pyarrow.Table        # rows sorted by unit_id
    def digest(self) -> str

def make_enrolment(columns: Mapping[str, Sequence[object]]) -> Enrolment
def write_enrolment(enrolment: Enrolment, path: Path | BinaryIO) -> None
def read_enrolment(path: Path | BinaryIO) -> Enrolment
def check_population(contract: Contract, enrolment: Enrolment, predictions: PredictionSet, truth: TruthSet | None) -> CheckResult
def check_unit_times(contract: Contract, enrolment: Enrolment, predictions: PredictionSet) -> CheckResult
```

An enrolment is written before any forecast is scored. It says which units the study scores and, for each, the time its prediction is for and the last moment a forecast for it may be issued. Its digest is in the contract. Units cannot be dropped after the outcome is known, an arm cannot answer for another time, and an arm cannot forecast later than the other without the checks failing.

Columns and Arrow types: `unit_id` string, `cluster_id` string, `valid_at` timestamp[us, UTC], `decide_by` timestamp[us, UTC]. Parquet file metadata key: `honua.fire.schema`, with the value of `ENROLMENT_SCHEMA`. Making, writing and reading follow predictions.py in every respect not stated here: the same id pattern, the same handling of times and zones, a `Path` or a binary file object, reading validates as making does, and the same errors for a file that is not Parquet, has no metadata, holds a null or holds a column twice.

`Enrolment.digest()` is `sha256_hex(canonical_json(document))` where `document` is

```python
{"schema": ENROLMENT_SCHEMA, "columns": ["unit_id", "cluster_id", "valid_at", "decide_by"],
 "rows": [[unit_id, cluster_id, valid_at, decide_by], ...]}      # sorted by unit_id, times as YYYY-MM-DDTHH:MM:SS.ffffffZ
```

`FormatError` (of predictions.py) is raised when a column is missing, unknown, of the wrong type or of a different length; there are no rows; an id does not match `[a-z][a-z0-9_]*:\S+`; a time has no timezone; a unit appears twice; or a `decide_by` is later than its `valid_at`. In reading also when the schema key is missing or wrong.

**`check_population`** gives the check `population.complete`. `FAIL`, with a reason that names every finding, when:

1. `enrolment.digest()` is not `contract.split.enrolment_digest`;
2. the namespace of a unit id or of a cluster id of the enrolment (the text before the first `:`) is not the contract's `unit.namespace` or `cluster.namespace`. **(v11)** Only the enrolment's ids are looked at here; an id of the predictions or the truth with another namespace is not enrolled and falls under 4 to 6;
3. `cluster_digest` of the enrolment's clusters is not `contract.split.scored_clusters_digest`;
4. the units of the predictions are not exactly the enrolled units; the reason gives the number missing and the number not enrolled, **(v11)** both always, and up to five ids of each, in sorted order;
5. a unit's cluster in the predictions is not its enrolled cluster;
6. `truth` is given and its units are not exactly the enrolled units, or a unit's cluster differs; reported as in 4 and 5.

Otherwise `PASS` with an empty reason. There is no allowance for a unit without a label: a study whose labels did not all arrive is not the study that was declared. It never returns another status and carries no stamp.

**`check_unit_times`** gives the check `time.per_unit`. `FAIL`, with a reason that names every finding and gives the number of rows and up to five unit ids for each **(v11)** (distinct ids, in sorted order), when:

1. a row of the predictions is for a unit that is not enrolled;
2. a row's `valid_at` is not the enrolled `valid_at` of its unit;
3. in `forecast` mode, the predictions have no `issued_at` column;
4. in `forecast` mode, a row's `issued_at` is later than the `decide_by` of its unit.

Otherwise `PASS` with an empty reason. Every arm in the predictions is checked, not only the two of the contract. In `hindcast` mode rules 1 and 2 apply and `decide_by` is not used.

Both functions refuse an argument of the wrong kind with `ValueError`.

## design.py (does the planned test hold its error rate under the declared shape; rule R5) **(v11)**

```python
DESIGN_TRIALS = 20_000
DESIGN_SEED = 20261215
DESIGN_MAX_CLUSTERS = 500

def false_better_rate(shape: Shape, n_clusters: int, level: float, *, trials: int = DESIGN_TRIALS, seed: int = DESIGN_SEED) -> float
def check_design(contract: Contract) -> CheckResult
```

`false_better_rate` simulates the deciding interval of SPEC section 7 on cluster differences of the given shape with no true effect, and returns the share of trials in which the interval's lower end is above zero. Exactly this algorithm:

```python
rng = numpy.random.default_rng(seed)
size = (trials, n_clusters)
d = {"normal": lambda: rng.standard_normal(size),
     "heavy_tailed": lambda: rng.standard_t(3.0, size=size),
     "left_skewed": lambda: -(rng.lognormal(0.0, 1.0, size=size) - math.exp(0.5))}[shape.value]()
mean = d.mean(axis=1)
half = scipy.stats.t.ppf(1 - (1 - level) / 2, n_clusters - 1) * d.std(axis=1, ddof=1) / math.sqrt(n_clusters)
rate = float(numpy.mean(mean - half > 0))
```

The three shapes are those of docs/generated/calibration.json: all have mean zero. **(v12)** `seed` is an integer that is not negative. It refuses with `ValueError` a `shape` that is not a `Shape`, `n_clusters` below 2 or above `DESIGN_MAX_CLUSTERS`, a `level` that is not strictly between 0 and 1, `trials` below 1, and a `bool` where a number is expected.

`check_design(contract)` gives the check `design.error_rate`. Let `n = min(contract.inference.min_clusters, DESIGN_MAX_CLUSTERS)`, the fewest clusters the contract lets decide (capped so that the simulation stays small), and `rate = false_better_rate(contract.inference.null_shape, n, contract.level)` with the default trials and seed.

- `FAIL` when `rate > 1 - contract.level`, that is, above alpha / family_size: twice the rate the interval is built for. The reason holds `null_shape.value`, `n`, the rate as `f"{rate:.4f}"` and the limit as `f"{1 - contract.level:.4f}"`, and says that the paired t-interval cannot decide a study of this design.
- `PASS` otherwise, with an empty reason. It never returns another status and carries no stamp. An argument that is not a `Contract` is refused with `ValueError`.

The same contract always gives the same result: the check depends on nothing but the contract. The simulation looks at the bar-free case (a false "better" against a bar of zero); a bar above zero only lowers the rate. It does not measure power, and it knows nothing of dependence between clusters (SPEC section 11).

## workspace.py (the one folder tools write in; rule R12) **(v5)**

```python
LEDGER_NAME = "ledger.jsonl"

@dataclass(frozen=True)
class Workspace:
    root: Path                              # absolute, links resolved
    @property
    def ledger_path(self) -> Path           # root / LEDGER_NAME
    def resolve(self, relative: str | Path) -> Path

def open_workspace(root: Path) -> Workspace
```

- `open_workspace` refuses a `root` that is not a `Path` or is not an existing folder. It creates nothing. `Workspace.root` is `root.resolve()`.
- `resolve` returns the absolute path of a place inside the workspace, with links resolved. It creates nothing and the place need not exist. It refuses:
  1. a value that is neither text nor a `Path`, and text that is empty, only spaces, or holds a backslash or a NUL character;
  2. an absolute path, a path that starts with `~`, and a path with a `..` part, wherever the part stands;
  3. a path that, with links resolved, lies outside `root`;
  4. a path that names `root` itself, such as `"."`.
- Every function of a later stage that writes a file on behalf of an agent takes its place from `resolve`.

## ledger.py (every look recorded; rule R7) **(v5)**

```python
GENESIS = "0000000000000000000000000000000000000000000000000000000000000000"
KINDS = ("declare", "look", "result", "prior")

class LedgerError(ValueError)

class Entry(BaseModel):
    seq: int; ts: str; kind: str; contract_digest: str | None
    payload: dict[str, Any]; prev: str; hash: str
    def line(self) -> str                   # the line as stored, without the newline

def parse_ledger(data: bytes) -> tuple[Entry, ...]      # (v6)
def read_ledger(path: Path) -> tuple[Entry, ...]
def declare(workspace: Workspace, contract: Contract, *, at: datetime) -> Entry
class Evidence(BaseModel):                  # (v9) everything one look was taken on
    run_id: str; clusters: tuple[str, ...]
    predictions_digest: str; truth_digest: str | None
    record_digest: str; reruns_digest: str; policy_digest: str

def evidence_of(predictions: PredictionSet, truth: TruthSet | None, record: RunRecord,
                reruns: Sequence[tuple[RunRecord, PredictionSet]], licences_allowed: Collection[str]) -> Evidence     # (v9)
def record_look(workspace: Workspace, contract: Contract, evidence: Evidence, *, at: datetime) -> Entry             # (v9)
def record_result(workspace: Workspace, claim: Claim, look: Entry, *, at: datetime) -> Entry                         # (v9)
def record_prior(workspace: Workspace, namespace: str, clusters: Sequence[str], where: str, *, at: datetime) -> Entry
def claim_digest(claim: Claim) -> str       # sha256_hex(canonical_json(claim.model_dump(mode="json")))
def contains_head(entries: Sequence[Entry], head: str) -> bool
def check_recorded(entries: Sequence[Entry], contract: Contract, look: Entry) -> CheckResult                        # (v9)
def exposure(entries: Sequence[Entry], contract: Contract, look: Entry) -> Exposure                                 # (v9)
```

The ledger of a workspace is the file `workspace.ledger_path`. Nothing else is a ledger.

**The file.** UTF-8. Each line is `canonical_json(document)` followed by one `"\n"`, where `document` has exactly the keys
`seq`, `ts`, `kind`, `contract_digest`, `payload`, `prev` and `hash`:

- `seq` counts the lines from 0.
- `ts` is text of the form `YYYY-MM-DDTHH:MM:SS.ffffffZ`, the time the caller gave, in UTC. Times need not increase: the clock is the caller's and proves nothing.
- `prev` is the `hash` of the line before, and `GENESIS` on the first line.
- `hash` is `sha256_hex(canonical_json(document without "hash"))`.
- `contract_digest` is `None` on a `prior` line and 64 lower-case hex characters on the others.

The payload of each kind has exactly these keys:

| Kind | Payload | Further rules |
|---|---|---|
| `declare` | `contract`: the contract as `model_dump(mode="json")` | It validates as a `Contract`, its digest is `contract_digest`, and no earlier line declares that digest |
| `look` | **(v9)** the seven fields of an `Evidence`: `run_id`; `clusters`: the cluster ids of the predictions, sorted, each once; `predictions_digest`; `truth_digest`, `None` when there is no truth; `record_digest`; `reruns_digest`; `policy_digest` | An earlier line declares `contract_digest` |
| `result` | `run_id`; `verdict`: the verdict's name; `claim_digest`; **(v9)** `look`: the `hash` of the look line the claim was built on | **(v9)** An earlier `look` line has that hash, the same `contract_digest` and the same `run_id` |
| `prior` | `namespace`: matches `[a-z][a-z0-9_]*`; `clusters`: sorted, each once, not empty; `where`: text, not empty | |

**(v6)** `parse_ledger` does the same for the bytes of a ledger; `read_ledger(path)` is `parse_ledger` of the bytes of the file, and `()` for a file that does not exist. No bytes give `()`.

`read_ledger` returns the lines of a whole, valid file, in order. A file that does not exist reads as `()`: that is a ledger nobody has written to. It raises `LedgerError` for anything else that is not exactly as described above: a last line without its newline, an empty line, a line that is not in canonical form, a key given twice, a wrong `seq`, `prev` or `hash`, an unknown kind, a payload with a missing or an extra key, a value of the wrong kind, a broken rule of the table. One changed, removed, added or moved line therefore makes the whole file unreadable, with one exception: the newest lines can be cut off, or written again with fresh hashes, and the file still reads. `contains_head` is for that.

**Adding a line.** The four writers add one line and return it. Each:

1. refuses an `at` that is not a `datetime` with a time zone, and any argument of the wrong kind, before it touches the file;
2. refuses when `workspace.ledger_path` is a symbolic link;
3. takes an exclusive lock on the file, reads and checks the whole file as `read_ledger` does, adds its line, forces it to disk and releases the lock. A file that fails the check is left as it is and the `LedgerError` is raised;
4. creates the file when it does not exist.

Writers in several processes at once lose no line and leave a valid file. A refused call adds nothing.

- `declare` adds a `declare` line. When the ledger already declares this digest it adds nothing and returns the line that is there.
- **(v9)** `evidence_of` says what a look is taken on. `run_id` is `record.run_id`, and predictions with another run id are refused. `clusters`, `predictions_digest` and `truth_digest` are as before. `record_digest` is `record.digest()`. `reruns_digest` is `sha256_hex(canonical_json(pairs))`, where `pairs` is the sorted list of `[record.digest(), predictions.digest()]` of the reruns. `policy_digest` is `sha256_hex(canonical_json(sorted(licences_allowed)))`. So a changed seed, code digest, input digest, rerun or licence list is other evidence. **(v10)** As built: nothing is removed from the two lists before they are sorted, so a rerun or a licence given twice is other evidence than the same given once. `Evidence` is refused when a digest is not 64 lower-case hex characters, the run id is empty, or the clusters are not sorted, each once and not empty.
- **(v9)** `record_look` adds a `look` line whose payload is `evidence.model_dump(mode="json")`. It refuses with `LedgerError` when the ledger does not declare `contract.digest()`. It adds a line on every call, also when an equal look is already there: every look is recorded.
- **(v9)** `record_result` adds a `result` line for `claim.contract_digest` and `claim.run_id` that names `look.hash`. It refuses with `LedgerError` when the ledger holds no look line with that hash, contract digest and run id.
- `record_prior` enters clusters that were examined before this tool existed. `clusters` is a list or a tuple of non-empty texts, not empty; it is stored sorted with each id once.

**(v6)** Stated after stage 4a, as built: a file of 0 bytes reads as `()`; a cluster id in a line is non-empty text and the ids ascend strictly, with no further pattern; the `contract` of a `declare` line equals the full dump of the contract, defaults included; `ts` is a real date and time; `verdict` is the name of a verdict; `read_ledger` follows a symbolic link and only the writers refuse one; a path that is a folder is refused by the reader and by the writers. Readers take no lock: a read that falls in the middle of another process's write may be refused once as an incomplete file, and never returns wrong lines.

**Reading.** These three take the entries `read_ledger` returned and read no file. **(v6)** Each refuses `entries` that is not a sequence of `Entry`.

- `contains_head(entries, head)` is true when `head` is `GENESIS` or the `hash` of one of the entries. A bundle carries the head of its ledger; a ledger that no longer contains that head has lost lines or is another ledger. A `head` that is not 64 lower-case hex characters is refused.
- **(v9)** `check_recorded(entries, contract, look)` returns the check `ledger.recorded`: `PASS` when `look` is one of `entries`, is a `look` line and has the digest of `contract`; otherwise `FAIL`, with a reason. It never returns another status and carries no stamp.
- **(v9)** `exposure(entries, contract, look)` describes that one look line, and refuses with `LedgerError` when it is not among `entries` or is not a look of `contract`. Two look lines are *equal* when their contract digests and their whole payloads are equal. With `namespace` the cluster namespace of `contract`:
  - `clusters_seen_before` holds, sorted, each cluster of the look that an earlier line also holds, where an earlier line is one of:
    1. a `prior` line with this namespace;
    2. a `look` line with a truth digest, whose contract has this cluster namespace, and which is not equal to this look. So the same evidence read again counts for nothing, and a second try with another record, other reruns or another policy counts: its claim is `EXPLORATORY`, and the first stays in the ledger;
    3. a `look` line without a truth digest, of the same contract digest and run id, whose `predictions_digest` differs from this look's: a forecast that was entered and then replaced. This rule applies only when this look has a truth digest.
  - `declared_before_look` is true unless the question was changed after a look. Follow `supersedes` from `contract` through the contracts the ledger declares. It is false when a contract on that path is not declared in the ledger, or has a `look` line with a truth digest that stands before the `declare` line of `contract`. A contract that supersedes nothing gives true.

## bundle.py (evidence that can be recomputed; rule R8) **(v6)**

```python
BUNDLE_SCHEMA = "honua.fire.bundle.v2"      # (v26)
MEMBERS = ("ro-crate-metadata.json", "manifest.json",      # (v26) the crate member, see "Changes in version 26"
           "contract.json", "predictions.parquet", "truth.parquet", "run_record.json",
           "checks.json", "results.json", "claims.json", "ledger_excerpt.jsonl")
MAX_MEMBER_BYTES = 268_435_456
MAX_BUNDLE_BYTES = 1_073_741_824
REPLAY_REL_TOL = 1e-9
REPLAY_ABS_TOL = 1e-12
NOT_SHOWN = (
    "A bundle shows that its parts agree with each other. It does not show who made it.",
    "The checks other than ledger.recorded are taken as stored. They are not run again.",
    "The predictions were not produced again from the recorded inputs.",
    "The checks, the label test and the ledger are the producer's own. No one else ran them or holds a copy.",      # (v17)
)

class BundleError(ValueError)
class Level(StrEnum):       L1_INTACT = "L1_INTACT"; L2_RECOMPUTED = "L2_RECOMPUTED"
class Member(BaseModel):    sha256: str; size: int
class Manifest(BaseModel):
    schema_version: Literal["honua.fire.bundle.v2"]
    package_version: str; ledger_head: str; contract_digest: str; run_id: str
    truth_included: bool; truth_digest: str | None
    members: dict[str, Member]
class Receipt(BaseModel):
    bundle_sha256: str
    level: Level | None
    problems: tuple[str, ...]; notes: tuple[str, ...]
    contract_digest: str | None; run_id: str | None; ledger_head: str | None
    verdict: Verdict | None
    does_not_show: tuple[str, ...]

def build_evidence(contract: Contract, predictions: PredictionSet, truth: TruthSet | None, checks: Sequence[CheckResult], entries: Sequence[Entry], look: Entry) -> tuple[Comparison | None, Claim]     # (v9) look
def write_bundle(path: Path, *, contract: Contract, predictions: PredictionSet, truth: TruthSet | None, run_record: RunRecord, checks: Sequence[CheckResult], entries: Sequence[Entry], look: Entry, include_truth: bool = True) -> Manifest     # (v9) look
def verify_bundle(path: Path) -> Receipt
def replay_bundle(path: Path) -> Receipt
```

**One way to a claim.** `build_evidence` is the only place where a comparison and a claim are made from data. The evaluation of a later stage, `write_bundle` and `replay_bundle` all call it, so a bundle cannot hold a result that its own data does not give.

1. `checks` is a list or a tuple of `CheckResult`. It must not hold `ledger.recorded`: that check is worked out here.
2. The comparison is `compare(contract, predictions, truth)`, and `None` when `truth` is `None`.
3. **(v9)** The exposure is `exposure(entries, contract, look)` of ledger.py, so a look that is not in `entries` is refused with `LedgerError`: nothing is evaluated that the ledger has not recorded. A look whose `run_id`, `predictions_digest` or `truth_digest` is not that of the predictions and truth given is refused with `BundleError`.
4. The claim is `build_claim(contract, [*checks, recorded], comparison, exposure, run_id=predictions.run_id, truth_available=truth is not None, synthetic=predictions.synthetic or (truth is not None and truth.synthetic))` **(v9)**, where `recorded` is `CheckResult(check="ledger.recorded", status=PASS)`.

Every refusal of the functions it calls is passed on.

**The file.** A zip with the members of `MEMBERS`, in that order, and nothing else; `truth.parquet` may be absent. Members are stored or deflated.

| Member | Content |
|---|---|
| `manifest.json` | `canonical_json` of the `Manifest` |
| `contract.json` | `contract.canonical_json()` |
| `predictions.parquet`, `truth.parquet` | as `write_predictions` and `write_truth` write them |
| `run_record.json` | `canonical_json(run_record.model_dump(mode="json"))` |
| `checks.json` | `canonical_json` of the list of the claim's checks, each as `model_dump(mode="json")` |
| `results.json` | `canonical_json(comparison.model_dump(mode="json"))`, or `null` when there is no comparison |
| `claims.json` | `canonical_json(claim.model_dump(mode="json"))` |
| `ledger_excerpt.jsonl` | every line of `entries`, each followed by a newline: the whole ledger as it stood |

The manifest: `package_version` is `honua_fire.__version__`; `ledger_head` is the `hash` of the last entry; `contract_digest` and `run_id` are those of the contract and the predictions; `truth_digest` is `truth.digest()`, and `None` when there was no truth; `truth_included` says whether `truth.parquet` is there; `members` maps every other member that is present to the SHA-256 of its bytes and their number. A `Manifest` is refused when a digest or a hash is not 64 lower-case hex characters, a size is negative, a text is empty, or truth is included and `truth_digest` is `None`.

**`write_bundle`** calls `build_evidence` and writes the file. It refuses, and creates nothing:

1. a `path` that is not a `Path`, does not end in `.firebundle`, already exists (a link counts), or whose folder does not exist;
2. an `include_truth` that is not a boolean, and a `run_record` that is not a `RunRecord` or whose `run_id` is not that of the predictions;
3. with `BundleError`, entries that hold no `result` line with this contract digest, this run id, `claim_digest` of the claim just built and **(v9)** `look` equal to `look.hash`. The result is recorded in the ledger first, then bundled;
4. **(v9)** with `BundleError`, a `run_record` whose digest is not the `record_digest` of `look`. The record in a bundle is the record that was evaluated.

With `include_truth=False` the truth is used and left out of the file. The file is created with exclusive creation, never over another file. It returns the manifest.

**`verify_bundle`** reads the file without unpacking it to disk and returns a receipt. It raises only for a `path` that is not a `Path`, a file that does not exist (`OSError`), and, with `BundleError`, a file larger than `MAX_BUNDLE_BYTES`, which is not read. Everything else that is wrong becomes a text in `problems`, and each text names the member it is about. **(v12)** That includes a zip the standard library declines to read, for instance one that states a format version it does not know (`NotImplementedError` of `zipfile`): the receipt has a problem and nothing is raised. The same holds for `replay_bundle`.

1. Structure. The file is a zip. The member names are those of `MEMBERS`, each at most once, `truth.parquet` or not, and no other. No member is encrypted. No member states a size above `MAX_MEMBER_BYTES`, the stated sizes together do not pass `MAX_BUNDLE_BYTES`, and no member yields more or fewer bytes than it states. Reading stops at the stated size.
2. Manifest. `manifest.json` is canonical JSON (its text equals `canonical_json` of its value, so a key given twice, spaces or a NaN make it unreadable) and validates as a `Manifest`. It lists exactly the other members present, each with the hash and size of its bytes, and `truth_included` is true exactly when `truth.parquet` is present.

A problem at step 1 ends the check, and so does one at step 2. With no problem the level is `L1_INTACT`; otherwise it is `None`. `contract_digest`, `run_id` and `ledger_head` are those of the manifest once it validates, and `None` before. `verdict` is `None`. `bundle_sha256` is the SHA-256 of the file. `does_not_show` is `NOT_SHOWN`, always.

**`replay_bundle`** does all of `verify_bundle`. With a problem there it returns that receipt. Otherwise it goes on, and the level stays `L1_INTACT` unless step 5 is reached without a problem:

3. Members. The five JSON members other than the manifest are canonical JSON and validate as a `Contract`, a `RunRecord`, a list of `CheckResult`, a `Comparison` or `null`, and a `Claim`; the ledger member parses with `parse_ledger`; the Parquet members read with `read_predictions` and `read_truth`. The contract has the digest of the manifest. The predictions, the run record, the manifest and the claim name one run id. The ledger is not empty and ends at `ledger_head`. A truth that is present has the digest the manifest names. A problem here ends the replay, and `verdict` stays `None`: a bundle whose parts disagree shows no verdict. **(v7)** Without a problem `verdict` is that of `claims.json` from here on.
4. Truth left out. When `truth_digest` is given and `truth.parquet` is absent, nothing can be recomputed. **(v16)** The stored claim must still be the one the ledger holds: the ledger member must hold a `result` line with the contract digest, the run id, the verdict and the `claim_digest` of the stored claim (take the first), and the look line it names must have the digest of the bundle's predictions, a `record_digest` equal to the digest of the bundle's run record, and a `truth_digest` equal to the manifest's. Either failing is a problem, worded and handled as in step 5. Only without a problem does the receipt have no problem, level `L1_INTACT`, the stored verdict, and the note that nothing was recomputed.
5. Recomputing. **(v9)** The ledger member must hold a `result` line with the contract digest, the run id, the verdict and the `claim_digest` of the stored claim; take the first. The look line it names must have the digests of the bundle's predictions and truth, and a `record_digest` equal to the digest of the bundle's run record. Either failing is a problem and ends the replay at `L1_INTACT`: a bundle whose record is not the one evaluated does not reach level 2. Then `build_evidence` is called with the contract, predictions and truth of the bundle, the stored checks without `ledger.recorded`, the entries of the ledger member and that look. A refusal there is a problem. Its comparison and claim are compared with `results.json` and `claims.json`, and the claim's checks with `checks.json`: as JSON values, where two numbers of which one is not whole agree when `math.isclose(a, b, rel_tol=REPLAY_REL_TOL, abs_tol=REPLAY_ABS_TOL)`, and everything else agrees when equal and of the same kind. Each difference is a problem that names the member and the field.

**(v7)** Stated after stage 4b, as built: `verify_bundle` asks for no order of the members; only stored and deflated members are read, a stored member whose two sizes differ is a problem, and so is an entry with the encrypted bit; whole numbers are compared exactly and a boolean never equals a number; with no truth at all `truth_included` is false and `truth_digest` is `None`; in predictions.py text in place of a `Path`, a text file object and an object that cannot be read or written raise `FormatError`, and so does a corrupt file, while a missing file or a folder raises `OSError`.

The two tolerances are constants of the package. Nothing in a bundle can change them: a manifest with a further key does not validate.

## steps.py (the six steps an agent takes; rule R12) **(v8)**

```python
class StepError(ValueError)

@dataclass(frozen=True)
class Session:
    workspace: Workspace
    policy: Policy

class Outcome(BaseModel):
    step: str                               # the name of the function that returned it
    contract_digest: str | None = None
    checks: tuple[CheckResult, ...] = ()
    claim: Claim | None = None
    receipt: Receipt | None = None
    written: tuple[str, ...] = ()           # places written, relative to the workspace, as text with "/"
    findings: tuple[Finding, ...] = ()      # of check_report
    in_ledger: bool | None = None           # of replay

def declare(session: Session, contract: str, *, at: datetime) -> Outcome                                       # step 1
def check_fit(session: Session, contract: str, plan: str) -> Outcome                                           # step 2
def check_run(session: Session, contract: str, record: str, predictions: str, *, enrolment: str) -> Outcome    # step 3   (v10) enrolment
def canary(session: Session, record: str, truth: str, out: str) -> Outcome                                     # step 3
def evaluate(session: Session, contract: str, record: str, predictions: str, *, enrolment: str, truth: str | None,
             reruns: Sequence[tuple[str, str]] = (), at: datetime) -> Outcome                                  # step 4
def bundle(session: Session, contract: str, record: str, predictions: str, *, enrolment: str, truth: str | None,
           reruns: Sequence[tuple[str, str]] = (), out: str, include_truth: bool = True) -> Outcome            # step 5
def replay(session: Session, bundle: str) -> Outcome                                                           # step 5
def report(session: Session, bundle: str, out: str) -> Outcome                                                 # step 6
def check_report(session: Session, text: str, bundles: Sequence[str]) -> Outcome                               # step 6
```

These nine functions are everything an agent can ask of the package. The command line and the MCP server of the next stage call them and nothing else, and add nothing of their own.

What a caller can and cannot do:

- Every argument that names a file or a folder is text, relative to the workspace, and is turned into a place by `session.workspace.resolve` before any file is opened. A place for reading is resolved like a place for writing, so nothing outside the workspace is read either. A `Path`, and anything `resolve` refuses, is refused.
- The policy is in the session. No function takes a licence list, a tolerance, a bar, a level or a limit as an argument, and none reads one from a file an argument names. The model cards and source cards are those the package ships: `load_model_cards()` and `load_source_cards()`.
- The ledger is `session.workspace.ledger_path`. `declare` and `evaluate` are the only functions that add lines to it; the others add none.
- The time is the caller's `at`, passed on to the ledger. No function of this module reads the clock.
- A refusal of a function called here passes through unchanged (`LedgerError`, `BundleError`, `FormatError`, `PolicyError`, a validation error, an `OSError` for a file that is not there). Refusals of this module's own raise `StepError`. Every function refuses a `session` that is not a `Session`.

Files are read with `load_contract`, `load_run_plan`, `load_run_record`, `read_predictions`, `read_truth` and **(v10)** `read_enrolment`. `enrolment` is a place like the others and has no default. `reruns` is a list or a tuple of pairs (record, predictions) of such places.
The truth file of a study holds the units that are scored and no others: `compare` refuses any other set, and the label test changes only labels of scored units. Labels a producer was fitted on are the producer's business and are not handed to this package.

**The checks of a run.** `check_run`, `evaluate` and `bundle` work out the checks of a run in the same way, with `cards`, `sources` and `session.policy.licences_allowed`:

| Check | From |
|---|---|
| `fit.model`, `fit.licence` | `check_fit_record(contract, record, predictions, cards, sources, licences_allowed)` |
| `time.asof` | `check_asof(contract, predictions, record, sources)` |
| `split.clusters_disjoint` | `check_clusters_disjoint(contract, record, predictions)` |
| `split.label_canary` | with truth: `check_label_canary(record, predictions, truth, reruns)`. Without truth: `NOT_APPLICABLE` with the reason `the run fitted nothing` when `record.fitted` is false, otherwise `NOT_RUN` with the reason `no truth was given`; the reruns are then read and not used |
| `inputs.present` | `check_inputs_present(record, predictions)` |
| `time.per_unit` **(v10)** | `check_unit_times(contract, enrolment, predictions)` |
| `population.complete` **(v10)** | `check_population(contract, enrolment, predictions, truth)`, with `None` for the truth where no truth is given |
| `design.error_rate` **(v11)** | `check_design(contract)` of design.py |

All three refuse with `StepError` when `predictions.run_id` differs from `record.run_id`.

**The functions.**

- `declare` reads the contract and calls `ledger.declare`. It returns `contract_digest`.
- `check_fit` reads the contract and the plan and returns the two checks of `fit.check_fit(contract, plan, cards, sources, licences_allowed)`, with `contract_digest`. It writes nothing and needs no ledger.
- `check_run` returns the eight (**(v11)**, seven before) checks of the table that need no truth (**(v10)** `population.complete` with no truth), in the order of `REQUIRED_CHECKS`, with `contract_digest`. It writes nothing and needs no ledger: no outcome is looked at.
- `canary` writes the changed truths of the label test. It calls `canary_tasks(record, truth)` and writes each task's truth with `write_truth` to `<out>/fold<NNN>_<kind>.parquet`, where `NNN` is the task's fold with three digits. `out` must not exist and its parent must be an existing folder; `canary` creates `out`, also when there are no tasks. `written` lists the files in the order of the tasks. It compares nothing with the truth and adds no line to the ledger.
- `evaluate`, in this order:
  1. reads every file; any refusal ends the call before the ledger is touched;
  2. works out the nine (**(v11)**) checks of the table;
  3. **(v9)** `look = record_look(workspace, contract, evidence_of(predictions, truth, record, reruns, licences_allowed), at=at)`, which refuses a contract the ledger does not declare. From here on the look is recorded, whatever happens next;
  4. `build_evidence(contract, predictions, truth, checks, read_ledger(ledger_path), look)`;
  5. `record_result(workspace, claim, look, at=at)`.

  It returns `contract_digest`, the claim, and the claim's checks as `checks`. It writes no file but the ledger. Called twice on the same files it records two looks and two results and returns equal claims. **(v9)** Called again after any of the files, a rerun or the policy changed, it records other evidence: where the earlier look had truth, the new claim is `EXPLORATORY` and names the clusters seen before.
  When step 4 refuses, for instance because `compare` will not score clusters the contract did not freeze, the refusal passes through: the look stays in the ledger and no result follows it.
- **(v9)** `bundle` works out the same nine (**(v11)**) checks and the same `Evidence` as `evaluate`, and takes the first `look` line of the ledger that has the digest of the contract and that evidence as its payload. With no such line it refuses with `StepError`: this run, with this record, these reruns and this policy, was never evaluated. It then calls `write_bundle(place of out, contract=..., predictions=..., truth=..., run_record=record, checks=checks, entries=read_ledger(ledger_path), look=look, include_truth=include_truth)`. It adds no line to the ledger. It returns `contract_digest` and `written`.
- `replay` returns the receipt of `replay_bundle`, `contract_digest` from the receipt, and `in_ledger`: whether `contains_head(read_ledger(ledger_path), receipt.ledger_head)`, and `None` when the receipt has no ledger head. A bundle from another workspace replays with `in_ledger` false; that is information, not a refusal.
- `report` reads the bytes of the bundle once, calls `replay_bundle`, takes the claim with `bundle_claim(bytes, receipt)` and writes `render_report(claim, receipt)` as UTF-8 to `out`. `out` must end in `.md`, must not exist, and its parent must be an existing folder; the file is created exclusively. It returns the receipt, the claim, `contract_digest` and `written`. A bundle whose receipt has a problem gets no report.
- `check_report` reads the text file as UTF-8, takes the claim of each bundle as `report` does, and returns `check_numbers(text, claims)` as `findings`. A bundle whose receipt has a problem is refused. With no bundle every number of the text is a finding.

## cli.py (the command line; rule R12) **(v12)**

```python
def build_parser() -> argparse.ArgumentParser
def open_session(workspace: str, policy: str | None) -> Session      # (v13)
def main(argv: Sequence[str] | None = None, *, clock: Callable[[], datetime] | None = None) -> int
```

**(v13)** `open_session(workspace, policy)` is how `main` gets its session, now public so that mcp.py opens its session the same way: the workspace is `open_workspace(Path(workspace))`; the policy is `default_policy()` when `policy` is `None` and `load_policy(Path(policy))` otherwise. It refuses a policy place that lies inside the workspace, taken as given or with links resolved, and one reached through a link that lies inside the workspace. A link outside the workspace that leads to a file outside the workspace is accepted. Arguments that are not text (or `None` for the policy) are refused.

The command line is a shell over the nine functions of steps.py. It adds no check, no default for a study and no knob. It is installed as the command `honua-fire` (`[project.scripts]` in pyproject.toml: `honua-fire = "honua_fire.cli:main"`). The parser is the standard library's `argparse`; no dependency is added.

```
honua-fire [--workspace DIR] [--policy FILE] COMMAND ...

declare       CONTRACT
check-fit     CONTRACT PLAN
check-run     CONTRACT RECORD PREDICTIONS --enrolment FILE
canary        RECORD TRUTH OUT
evaluate      CONTRACT RECORD PREDICTIONS --enrolment FILE [--truth FILE] [--rerun RECORD PREDICTIONS]...
bundle        CONTRACT RECORD PREDICTIONS --enrolment FILE [--truth FILE] [--rerun RECORD PREDICTIONS]... --out FILE [--without-truth]
replay        BUNDLE
report        BUNDLE OUT
check-report  TEXT [BUNDLE]...
demo          CASE                                  (v14)
questions     [OUT]                                 (v19)
anchor        OUT                                   (v19)
check-anchor  STATEMENT                             (v19)
```

- Each command calls the function of steps.py of the same name, with `-` read as `_`, and passes its arguments on as text, unchanged. `--rerun` may be given several times and its pairs keep their order. `--without-truth` is `include_truth=False`. `--enrolment`, and `--out` of `bundle`, are required.
- **(v14)** `demo CASE` is the one command that is not a step: it calls `write_demo(workspace, CASE)` of demo.py and prints `canonical_json({"step": "demo", "written": [...]})` and a newline, returning 0; a refusal is reported like any other. The MCP server has no such tool: an agent is given a study, it does not make one.
- These are all the commands and all the options there are, apart from `-h` and `--help`. `build_parser()` returns the parser `main` uses; `--workspace` and `--policy` belong to the top parser and stand before the command.
- `--workspace` is the workspace folder, by default the current folder: the session's workspace is `open_workspace(Path(DIR))`.
- `--policy` names a policy file a person wrote. Without it the policy is `default_policy()`; with it, `load_policy(Path(FILE))`. A policy file that lies inside the workspace, with links resolved, is refused: what an agent can write must not widen what the agent may do.
- `at`, for `declare` and `evaluate`, is `clock()`, and `datetime.now(UTC)` when no clock is given. This is the one place in the package that reads the clock. `argv` of `None` means `sys.argv[1:]`.

What `main` writes and returns:

| Case | stdout | stderr | Returns |
|---|---|---|---|
| The step returned an `Outcome` with no check of status `FAIL`, no problem in its receipt and no finding | `canonical_json(outcome.model_dump(mode="json"))` and a newline | nothing | 0 |
| The step returned an `Outcome` with a `FAIL` check, a receipt that has problems, or findings | the same line | nothing | 3 |
| The step, or opening the workspace or the policy, refused with a `ValueError` (any subclass) or an `OSError` | nothing | `canonical_json({"error": <name of the exception's class>, "message": str(exception)})` and a newline | 1 |
| The command line itself is wrong, or `-h` | as `argparse` does | as `argparse` does | `SystemExit` with 2, or 0 for help, is raised and not caught |

A verdict is not an exit code: `INCONCLUSIVE`, `INFERIOR` and `INSUFFICIENT_EVIDENCE` return 0. Any other exception is a fault of the package and is not caught. `main` writes nothing else to either stream, writes no file of its own, and reads nothing from the environment.

**(v19)** Three more commands that are not steps, each a shell over audit.py. They read the ledger of the workspace
with `read_ledger` and never add a line.

- `questions [OUT]` prints `canonical_json({"step": "questions", "questions": [<each Question as model_dump(mode="json")>]})`
  and a newline, and returns 0. With `OUT` it also writes `render_register(entries)` to `workspace.resolve(OUT)`.
- `anchor OUT` writes `anchor_statement(entries)` to `workspace.resolve(OUT)`, prints
  `canonical_json({"step": "anchor", "written": [OUT], "sha256": <sha256 of the statement's bytes>})` and returns 0.
- `check-anchor STATEMENT` reads the file `workspace.resolve(STATEMENT)`, prints
  `canonical_json({"step": "check-anchor", "check": <the AnchorCheck as model_dump(mode="json")>})`, and returns 0 for
  `PASS` and 3 for `FAIL`.

A refusal is reported like any other. The MCP server has no such tools in this version. **(v20)** `OUT` may name a
file that exists, which is then replaced; `OUT` that names the ledger of the workspace is refused with `ValueError`.
`questions` prints no `written` key.

## mcp.py (the same nine steps as MCP tools; rule R12) **(v13)**

```python
TOOLS = ("declare", "check_fit", "check_run", "canary", "evaluate", "bundle", "replay", "report", "check_report")

def build_server(session: Session, *, clock: Callable[[], datetime] | None = None) -> MCPServer
def main(argv: Sequence[str] | None = None) -> int
```

The module needs the package `mcp` (2.3 or later, below 3), which is the optional extra `honua-fire[mcp]`. Nothing else in the package imports this module or `mcp`, so the package works without the extra. `MCPServer` is `mcp.server.mcpserver.MCPServer`.

`build_server` returns a server named `honua-fire` with exactly the nine tools of `TOOLS`, no resource, no resource template and no prompt. Its `instructions` text names the six steps in order. Each tool has a description of at least one sentence, and is added with structured output, so a result comes back as data.

Each tool calls the function of steps.py of the same name with the given session. Its arguments are those of that function, as text, without `session` and without `at`:

| Tool | Arguments |
|---|---|
| `declare` | `contract` |
| `check_fit` | `contract`, `plan` |
| `check_run` | `contract`, `record`, `predictions`, `enrolment` |
| `canary` | `record`, `truth`, `out` |
| `evaluate` | `contract`, `record`, `predictions`, `enrolment`; optional `truth` (text or null, default null) and `reruns` (a list of two-item lists of text, default empty) |
| `bundle` | `contract`, `record`, `predictions`, `enrolment`, `out`; optional `truth`, `reruns` as for `evaluate`, and `include_truth` (boolean, default true) |
| `replay` | `bundle` |
| `report` | `bundle`, `out` |
| `check_report` | `text`, `bundles` (a list of text) |

- `at`, for `declare` and `evaluate`, is `clock()`, and `datetime.now(UTC)` when no clock is given. No tool takes a time.
- The result of a tool is `outcome.model_dump(mode="json")`, declared as `dict[str, Any]`. A failed check, a bundle with a problem and a finding are results, not errors.
- A refusal of the step with a `ValueError` (any subclass) or an `OSError` is raised as `mcp.server.mcpserver.exceptions.ToolError` whose text is `canonical_json({"error": <name of the exception's class>, "message": str(exception)})`, with the refusal as its cause. A client then gets an error result whose text ends with that line. Without this the MCP package would strip the reason. A rerun that is not a pair is such a refusal. Any other exception is a fault and is not turned into a `ToolError`.
- The session is fixed when the server is built. No tool takes a workspace, a policy, a tolerance, a bar, a level, a licence list or a ledger place. An argument a tool does not list is dropped by the MCP package before the tool runs; it changes nothing.
- `build_server` refuses a `session` that is not a `Session` and a `clock` that is neither `None` nor callable.

**(v14)** The parser of `main` does not accept abbreviated options, and the module may be run as a program (`python -m honua_fire.mcp`), as built in stage 5g.

`main` is the command `honua-fire-mcp [--workspace DIR] [--policy FILE]` (`[project.scripts]`: `honua-fire-mcp = "honua_fire.mcp:main"`), with the two options of the command line and no other. It opens the session with `open_session`, builds the server and runs it over the standard streams (`run("stdio")`) until the client closes them, then returns 0. When the session cannot be opened it writes the line the command line writes for a refusal to stderr and returns 1 without starting a server. A wrong command line raises `SystemExit` as `argparse` does. It serves no network port and offers no other transport.

## demo.py (a small made-up study to learn and to test with; rules R9, R12) **(v14)**

```python
DEMO_CASES = ("clean", "leak")
DEMO_FILES = ("contract.json", "plan.json", "record.json", "predictions.parquet", "truth.parquet", "enrolment.parquet",
              "rerun_control.json", "rerun_control.parquet", "rerun_mirror.json", "rerun_mirror.parquet",
              "rerun_draw.json", "rerun_draw.parquet")

def write_demo(workspace: Workspace, case: str) -> tuple[str, ...]
```

`write_demo` writes the twelve files of `DEMO_FILES` into the root of the workspace and returns `DEMO_FILES`. It refuses a `workspace` that is not a `Workspace`, a `case` outside `DEMO_CASES`, and a workspace in which one of the twelve names already exists (a link counts); it then writes nothing. Every file is created exclusively.

The study is made up, and says so: the contract, the run record, the predictions and the truth all carry `synthetic` true, so every claim made from it is stamped `SYNTHETIC`. No number in it comes from a measurement, and no random draw is used: every value is computed from the index of its unit, so the same call always writes files with the same digests.

What the two cases must be, in terms of what the steps make of them:

- Common to both. One contract, of status `confirmatory`, timing `hindcast`, split `holdout`, metric `mae`, rule `directional` with a `minimum_meaningful_effect` of 0, `null_shape` `normal`, `min_clusters` 6, no exemption. Eight scored clusters with three units each, and four further clusters named only in the fold's `fitted_on`. The arm labels are `candidate` and `baseline`. The run record names no pretrained model (`plan.model_card` is null), has `fitted` true and one fold, and names one input source, `hrrr`, with a digest computed from the text `demo` (a plan must name a source; nothing is read from it). The enrolment lists the 24 units. The three reruns are a control and the answers to the `mirror` and the `draw` task of `canary_tasks(record, truth)`.
- `clean`. `check_fit` and `check_run` return no `FAIL`. `evaluate` with the truth and the three reruns gives `SUPERIOR` with the stamps `CONFIRMATORY`, `SYNTHETIC` and `HINDCAST`, and no required check is `NOT_RUN`. The candidate's predictions do not depend on the labels of the scored units, so every rerun repeats the baseline.
- `leak`. The same files, except the candidate's predictions and the two answers: the candidate's prediction for a scored unit is a function of that unit's label, so the answers to the changed truths differ from the baseline. `evaluate` gives `INVALID_EVALUATION` with `split.label_canary` `FAIL` and no other check `FAIL`.
- In both cases the cluster differences vary (the interval has a width). **(v15)** Between `clean` and `leak` the two answers' predictions differ. The predictions and the control's predictions equal each other within a case, and may be equal between the cases, as built in stage 5h. Every other file has the same digest in both cases.

## scenarios.py (stored sessions that follow or break a rule; rule R12) **(v14)**

```python
SCENARIO_SCHEMA = "honua.fire.scenario.v1"

class Expect(BaseModel):
    error: str | None = None                # the class name of the refusal; None means the step must not refuse
    verdict: Verdict | None = None          # the claim's verdict; None means not looked at
    stamps: tuple[Stamp, ...] = ()          # stamps the claim must carry, among others
    failed_checks: tuple[str, ...] = ()     # exactly the checks of status FAIL, sorted
    problems: bool = False                  # whether the receipt has a problem
    findings: bool = False                  # whether there is a finding
class Step(BaseModel):      tool: str; arguments: dict[str, JsonValue]; expect: Expect
class Scenario(BaseModel):
    schema_version: Literal["honua.fire.scenario.v1"]
    scenario_id: str; title: str
    rule: str                               # "R1" to "R13"
    kind: Literal["follows", "breaks"]
    demo: str                               # one of DEMO_CASES
    texts: dict[str, str]                   # prose files put into the workspace before the first step
    steps: tuple[Step, ...]
class Observed(BaseModel):  tool: str; seen: Expect; as_expected: bool
class Run(BaseModel):       scenario_id: str; kind: str; passed: bool; steps: tuple[Observed, ...]

def load_scenarios() -> tuple[Scenario, ...]
def run_scenario(scenario: Scenario, session: Session, *, clock: Callable[[], datetime]) -> Run
```

A scenario is a stored session: a made-up study, the calls an agent made, and what each call must come to. A scenario of kind `follows` shows the steps used as meant. One of kind `breaks` shows one rule being broken, and what the tools do about it: they refuse, they fail a check, they report a problem or a finding, or they take the confirmatory stamp away. These files are the tasks a later agent benchmark is scored on, and `Run` is the record of one such run.

- `load_scenarios()` reads every `.json` file of the package's `data/scenarios` folder with `read_document`, validates each as a `Scenario`, and returns them sorted by `scenario_id`. Two files with one id are refused. The files belong to the standard (`tests/standard/scope.toml` lists their hashes).
- A `Scenario` is refused when `scenario_id` does not match `[a-z0-9][a-z0-9-]*`; `title` is empty; `rule` is not `R1` to `R13`; `demo` is not in `DEMO_CASES`; there is no step; a step's `tool` is not in `TOOLS` of mcp.py's list (the nine names; scenarios.py holds its own copy and does not import mcp.py); a name in `texts` does not end in `.md` or is in `DEMO_FILES`. An `Expect` is refused when `error` is given together with any other expectation, and when `failed_checks` is not sorted or names a check outside `REQUIRED_CHECKS`.
- A `follows` scenario is refused when a step expects an error, a failed check, a problem or a finding. A `breaks` scenario is refused when no step expects an error, a failed check, a problem, a finding, the verdict `INVALID_EVALUATION` or the stamp `EXPLORATORY`.

`run_scenario(scenario, session, clock=...)`:

1. refuses arguments of the wrong kind, and a workspace whose root holds anything at all: a scenario starts from an empty folder;
2. calls `write_demo(session.workspace, scenario.demo)` and writes each text of `texts` as UTF-8;
3. takes the steps in order. Each calls the function of steps.py named by `tool` with `session` and the step's arguments as keyword arguments, a `reruns` argument as a list of pairs, and `at=clock()` for `declare` and `evaluate`. Arguments the function does not have are a refusal of that step (`StepError`), not of the run;
4. records what it saw as an `Expect`: for a refusal with a `ValueError` (any subclass) or an `OSError`, the class name as `error` and nothing else; otherwise the claim's `verdict` and all its `stamps` when there is a claim, the sorted checks of status `FAIL`, whether the receipt has problems and whether there are findings;
5. a step is as expected when `error` is equal; and, with no error, a given `verdict` is equal, every expected stamp is among those seen, and `failed_checks`, `problems` and `findings` are equal. A refusal does not end the run: the next step is taken.

`passed` is true when every step is as expected. A run changes nothing outside the workspace, reads no clock but the one given, and gives the same `Run` every time for the same scenario.

## report.py (reports say only what the evidence says; rule R13) **(v8)**

```python
IGNORED_AFTER = ("figure", "rule", "section", "stage", "step", "table", "version")

class Finding(BaseModel):   line: int; text: str        # line counted from 1; the number as printed, without spaces

def bundle_claim(data: bytes, receipt: Receipt) -> Claim
def render_report(claim: Claim, receipt: Receipt) -> str
def check_numbers(text: str, claims: Sequence[Claim]) -> tuple[Finding, ...]
```

`bundle_claim` returns the claim stored in the bytes of a bundle. It refuses when `sha256_hex(data)` is not `receipt.bundle_sha256`, when the receipt has a problem, and when its level is `None`. So the claim comes from the very bytes the receipt is about.

`render_report` refuses when the receipt has a problem or no level, and when its `contract_digest`, `run_id` or `verdict` differs from the claim's. Tests check these properties, not exact sentences:

1. The first line is `# <study_id>: <contract_id>`. The text ends with one newline.
2. It contains the question; the claim's `wording`, unchanged; the text `Verdict: <verdict>`; every check's name and status, and its reason when it has one; every entry of the claim's and of the receipt's `does_not_show`; every note of the receipt; the name of the receipt's level; the full contract digest, `bundle_sha256` and `ledger_head`.
3. At level `L1_INTACT` it contains "The results in this bundle were not recomputed."
   **(v9)** When the claim has them, it contains the text `<wins> wins, <losses> losses, <ties> ties`, and the worst cluster's id with `format_number` of its difference. The mean is never shown without the worst case beside it.
   **(v17)** When the claim has them, it contains `format_number(leave_one_out_low)` and `format_number(leave_one_out_high)` in one sentence with the words "left out", and `f"{sign_flip_p:.4g}"` in one sentence with the words "sign-flip" and "exact" when `sign_flip_exact` is true, "Monte Carlo" when it is false.
4. `check_numbers(render_report(claim, receipt), [claim])` is empty: a generated report holds no number that is not in its claim.
5. The same claim and receipt always give the same text.

`check_numbers` finds every number in a text that the claims do not back. It is the checker for prose a person or an agent wrote.
**(v9)** It is a lint for numbers and nothing more. It does not know what a number describes: "reduced error by 95%" passes when 95% is the level of the interval, and wins and losses can be swapped. An empty result does not mean the text is true. It must not be used to score, rank or reward a text. Line by line, lines split at `"\n"`:

1. **Dates are taken out.** Each match of
   `(?<![\w.])\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+\-]\d{2}:\d{2})?)?(?!\w)` is replaced by spaces. Steps 2 to 4 read the line as it stands after this.
2. **A number** is a match of
   `(?<![\w.])(?<![A-Za-z]-)[+\-−]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[eE][+\-]?\d+)?(?:\s?%|x)?(?!\.\d)(?![A-Za-z]{0,3}[0-9_])(?![A-Za-z]{4})`.
   **(v16)** A number may now begin with its decimal point (`.987`) and may be followed directly by up to three letters (`99ms`, `3km`): both were passed by unseen before. Longer runs of letters and digits, such as the start of a digest, are still no number.
   Its text, for everything below, is the match without white space and with `−` written as `-`. Whole numbers count: "39 fires" is a number.
3. **Backed word for word.** A number is backed when its text is the text of a number found, by steps 1 and 2, in one of these fields of one of the claims: `question`, `wording`, `units`, `candidate`, `baseline`, `contract_id`, `study_id`, `run_id`, an entry of `reasons` or of `does_not_show`, the `reason` of a check, **(v10)** `worst_cluster`.
4. **Not a result.** A number whose text is digits only is passed over when it numbers a list or a heading (before it on the line stands only white space, or white space, `#` signs and white space; after it comes `.` or `)` and then white space or the end of the line), and when the run of ASCII letters that ends right before the white space in front of it is one of `IGNORED_AFTER`, in any case. A number with a sign, a decimal point, a comma, an exponent, `%` or `x` is never passed over.
5. **Backed by a value.** The values of a claim are `effect`, `interval_low`, `interval_high`, `bar`, `level`, `1 - level`, `worst_difference`, **(v17)** `leave_one_out_low`, `leave_one_out_high`, `sign_flip_p`, `n_clusters`, `min_clusters`, `wins`, `losses` and `ties`, those that are not `None`. Take the commas out of the text, then an ending `%` or `x`; what is left is read as a `float`, `printed`. With `d` its number of decimals and `e` its exponent, 0 when it has none, `half = 0.5 * 10 ** (e - d)`. A value `v` backs the number when the gap between `printed` and `v` is at most `half * (1 + 1e-9)`: that is the value to the precision printed. For a number ending in `%` the value `100 * v` backs it as well. A number printed without a sign is compared by size: the gap is between `abs(printed)` and `abs(v)`. A number that is not finite as a `float`, or whose `half` is not finite, is backed by no value.
6. Every number that is not backed and not passed over is a `Finding`, in the order of the text.

A derived number, such as a ratio of two values or a percentage change, is not in a claim and is a finding. So is a number from a source outside the bundles. `check_numbers` refuses `text` that is not text and `claims` that is not a list or a tuple of `Claim`.

## audit.py (what a ledger shows to somebody else; rules R1, R7) **(v19)**

Two things a reader outside the project needs and the ledger alone did not give: every question that was asked, and a
way to show later that a ledger existed, as it was, by a given time. This module reads entries and writes nothing. It
imports the standard library, `pydantic`, `contract`, `claims` and `ledger` only. Ceiling 260 lines.

```python
ANCHOR_SCHEMA = "honua.fire.anchor.v1"

class Question(BaseModel):
    contract_digest: str; contract_id: str; study_id: str
    declared_seq: int; declared_ts: str
    supersedes: str | None                  # as the contract states it
    superseded_by: tuple[str, ...]          # digests of later contracts that name this one, in ledger order
    looks: int; looks_with_truth: int
    changed_after_look: bool
    results: tuple[str, ...]                # the verdict of each result line, in ledger order
    reported: bool

def register(entries: Sequence[Entry]) -> tuple[Question, ...]
def render_register(entries: Sequence[Entry]) -> str
def anchor_statement(entries: Sequence[Entry]) -> bytes
class AnchorCheck(BaseModel):   check: Literal["ledger.anchor"]; status: CheckStatus; reason: str      # (v20) frozen, no other field

def check_anchor(entries: Sequence[Entry], statement: bytes) -> AnchorCheck      # (v20)
```

Each function refuses `entries` that is not a list or tuple of `Entry` (`LedgerError`). The entries are those
`read_ledger` returned; nothing here checks the chain again.

`register` returns one `Question` for each `declare` line, in ledger order.

- `contract_id`, `study_id` and `supersedes` are read from the contract in the line's payload.
- `superseded_by`: the digests of the declare lines whose contract has `supersedes` equal to this digest.
- `looks`: the number of `look` lines with this contract digest. `looks_with_truth`: those whose `truth_digest` is not
  `None`.
- `changed_after_look` is true when the contract names a `supersedes` and `ledger.exposure` would give
  `declared_before_look` false for it: follow `supersedes` back through the declared contracts; it is true when a
  contract on that path is not declared in these entries, or has a look with a truth digest standing before this
  declare line. A contract without `supersedes` has `False`.
- `results`: the `verdict` of every `result` line with this contract digest.
- `reported` is true when `results` is not empty, or `looks_with_truth` is 0: a question nobody has looked at with truth
  has nothing to report yet. A question that was looked at with truth and has no result line is the case this function
  exists to show.

`render_register` is Markdown for a person, and its exact sentences are not fixed. It holds: a first line
`# Questions declared in this ledger`; the numbers of questions, of questions looked at with truth, and of questions
with `reported` false, each in a sentence of its own; then a table with one row per question holding the contract id,
the first twelve characters of its digest, the declare time, `looks`, `looks_with_truth`, the results joined by `, `
(`none` when empty), and the words `changed after a look` and `not reported` where they apply. With no question it
holds the first line and the sentence `No question is declared.` It ends with one newline, and the same entries give
the same text.

`anchor_statement` is what the owner hands to a timestamp service outside the project (an RFC 3161 service, or a
public transparency log): `canonical_json(document)` and a newline, as bytes, where `document` is

```python
{"schema": ANCHOR_SCHEMA, "entries": <number of entries>, "head": <hash of the last entry, GENESIS when there is none>,
 "ledger_sha256": <sha256_hex of the ledger's bytes: every entry's line() and a newline, in order>}
```

The statement holds no time and no name: the time is the service's to give. This package contacts no service, and
does not read the service's reply: whoever relies on the reply checks it with the service's own tool. What it can do
is say whether a ledger is the one a statement was made of.

`check_anchor(entries, statement)` returns an `AnchorCheck`, `PASS` or `FAIL` with a reason, never another status.
**(v20)** Version 19 asked for a `CheckResult`, which cannot carry this name: a `CheckResult` is one of the checks of a
claim, and this is not one. `AnchorCheck` is built by validation like every other model here (no `model_construct`),
and a status other than `PASS` or `FAIL` is refused. `FAIL` when the statement is not exactly `canonical_json` of a document with those four keys and
a newline, when its schema is another, when `entries` in it is larger than the number of entries given, when the
entry at that position does not have the hash `head` (`GENESIS` for 0), or when the SHA-256 of the first that many
lines is not `ledger_sha256`. `PASS` otherwise: the ledger given begins with the ledger the statement was made of, so
lines were added since and none was changed or removed. The reason of a `PASS` says how many lines were added.
`statement` that is not `bytes` is refused with `LedgerError`.

Tests (tag R7, and R1 for the register): a ledger made with the writers of ledger.py in a workspace; each field of
`Question` on a ledger with a superseded question, a question changed after a look, a question looked at with truth and
left without a result, and a look without truth; the statement of an empty ledger; `check_anchor` passes after lines
are added and fails for an edited line, a removed line, a reordered pair, a statement with a key too many, and a
statement of another ledger; the three commands.

## policy.py (licence, spend and weights; rule R11) **(v7)**

```python
DEFAULT_LICENCES = ("apache-2.0", "bsd-2-clause", "bsd-3-clause", "cc-by-4.0", "cc0-1.0", "isc", "mit", "noaa-nodd", "us-public-domain")

class PolicyError(ValueError)
class Policy(BaseModel):
    licences_allowed: tuple[str, ...]       # passed to check_fit by the caller
    network_hosts: tuple[str, ...]          # the allow-list of netguard.py
    spend_cap_usd: float

def default_policy() -> Policy              # DEFAULT_LICENCES, no host, a cap of 0
def load_policy(path: Path) -> Policy       # Policy.model_validate_json(read_document(path))
def parse_spend_cap(value: object) -> float
def check_spend(cost: Cost | None, policy: Policy) -> None
def file_sha256(path: Path) -> str
def check_weights(path: Path, card: ModelCard) -> str
```

The default is offline, free and permissive: no host may be reached, nothing may be spent, and only the licences of `DEFAULT_LICENCES` are allowed. Everything wider is written down in a policy file by a person.

- `Policy` is refused when a licence does not match `[a-z0-9][a-z0-9.+-]*` or is given twice; when a host is given twice or is not a plain host name; when the cap is negative or not finite. A plain host name is lower-case ASCII, at most 253 characters, at least two labels joined by dots, each label 1 to 63 characters of `a-z`, `0-9` and `-` that neither starts nor ends with `-`, and a last label that is not all digits. So an address, a port, a wildcard, a scheme and a path are all refused. All three fields are required in a policy file.
- `parse_spend_cap` turns what a person typed into a cap. It accepts an `int` or a `float` that is finite and not negative, and text of the form `[0-9]+(\.[0-9]+)?`, nothing around it. It refuses with `PolicyError` everything else: a boolean, `"false"`, `"true"`, `"yes"`, `""`, `" 5"`, `"-1"`, `"1e3"`, `"inf"`, `"nan"`, `"$5"`, `None`. A number too large for a `float` is refused, as a whole number and as text. The digits are ASCII digits. Nothing is ever read as "no cap".
- `check_spend` returns `None` when `cost` is `None`, or when `cost.estimate_usd <= cost.cap_usd` and `cost.cap_usd <= policy.spend_cap_usd`. Otherwise it raises `PolicyError` with the three amounts. Arguments of the wrong kind are refused.
- `file_sha256` is the SHA-256 of the file's bytes as lower-case hex, read in pieces.
- `check_weights` returns `file_sha256(path)` when it equals the `sha256` of the card's `weights`. It raises `PolicyError` when the card names no hash, and when the hashes differ, with both hashes in the message. Weights whose card has no hash cannot be loaded.

## netguard.py (the one way out; rule R11) **(v7)**

```python
class NetworkRefused(ValueError)

class Transport(Protocol):
    def resolve(self, host: str) -> Sequence[str]
    def get(self, host: str, address: str, target: str, timeout_s: float) -> tuple[int, Mapping[str, str], Iterable[bytes]]

def check_url(url: str, policy: Policy) -> str
def check_address(address: str) -> None
def fetch(url: str, policy: Policy, *, max_bytes: int, expected_sha256: str | None = None, timeout_s: float = 30.0, transport: Transport | None = None) -> bytes
```

Only this module imports a network library, and `fetch` is the only function of the package that reaches the network. Every refusal of the guard raises `NetworkRefused`.

`check_url` reads no network. It returns the URL in the form `https://<host><target>`, where the target is the path, `/` when there is none, followed by `?` and the query when the query is not empty. It refuses:

1. a value that is not text, empty text, text that is not ASCII, and text with a space, a control character or a backslash;
2. any scheme but `https`, written in any case; so `http://`, `file://`, `ftp://`, `s3://` and a GDAL path such as `/vsicurl/https://...` are refused;
3. user information (`user@`), a fragment, and a `#` anywhere;
4. a port other than 443;
5. a host that is not a plain host name as policy.py defines it, after lower-casing; so every address written as a host is refused;
6. a host that is not, exactly, one of `policy.network_hosts`. A subdomain of an allowed host is another host.

`check_address` takes one address as text and raises unless it is an address of the public internet: `ipaddress.ip_address(address)` must parse, an IPv4-mapped IPv6 address is judged by the IPv4 address inside it, and the address must be global and not multicast. Loopback, private ranges, link-local addresses (the metadata address of a cloud among them), the unspecified address and reserved ranges are all refused.

`fetch`, in this order:

1. refuses arguments of the wrong kind with a plain `ValueError`: `max_bytes` an `int` above 0, `timeout_s` a finite number above 0, `expected_sha256` 64 lower-case hex characters or `None`; a boolean is not a number;
2. `check_url`;
3. `transport.resolve(host)`: no address, or one address that `check_address` refuses, refuses the whole call. Nothing is sent before every address has passed;
4. `transport.get(host, first address, target, timeout_s)`: the connection goes to the address that was checked, never to the name again;
5. a status other than 200 is refused. A redirect is never followed;
6. a `Content-Length` that is given twice, is not digits or is above `max_bytes` is refused before the body is read. The body is read piece by piece and the call is refused as soon as more than `max_bytes` have arrived. A body whose length differs from a given `Content-Length` is refused;
7. with `expected_sha256`, a body with another hash is refused.

It returns the body. With `transport=None` it uses the module's own transport: `socket.getaddrinfo` for the addresses, a TCP connection to the checked address on port 443, TLS with the default context and the host name for the certificate, one `GET` with `Host` and `Connection: close`, no proxy from the environment, no redirect. That transport cannot run without a network; it is read by the checker and run for the first time in the validation stage. Everything else in this module is tested with a transport given by the test.

**(v8)** Stated after stage 4c, as built: the two lists of a `Policy` keep the order they were given in; the only port text accepted is none or `:443`, so `host:` and `host:0443` are refused; a name such as `0x7f.0x0.0x0.0x1` is a plain host name by the grammar, is refused unless a person listed it, and its addresses are checked like any other after resolving; `check_address` judges an address with a zone (`%eth0`) by the address; `check_weights` refuses a card without a hash before it opens the file; the headers are read through `.items()`, so a transport may return a mapping whose `items()` gives one header twice, and that is refused for `Content-Length`; a body longer than a given `Content-Length` is refused as soon as it is longer.

## physics/ (reference formulas; rule R10) **(v4)**

A folder with exactly five files: `__init__.py` and `_args.py`, which have no public name, and the three modules below.
Every function takes plain numbers and returns a plain `float`. Nothing here reads a file, takes an array or keeps state.

Rules for every function:

- Each argument is an `int` or a `float`. A boolean, text, `None`, a sequence, a NaN or an infinity is refused.
- Each argument has a closed range, given below and in `tests/standard/physics_reference.py`. A value outside it is refused. Nothing is limited to the range in silence. The limits that a source prescribes inside a formula are part of the formula and are listed with it.
- `month` is an `int` from 1 to 12; `7.0` is refused.
- Each coefficient listed under `ONCE` in `tests/standard/physics_reference.py` is written once in the whole package. Where two formulas share a term, they share the code.
- The docstring of each public function names its source by author, year and equation number, **(v5)** or table number where the source gives the formula in a table.

### physics/humidity.py

```python
def saturation_vapour_pressure_hpa(temp_c: float) -> float
def relative_humidity_pct(temp_c: float, dewpoint_c: float) -> float
def vapour_pressure_deficit_hpa(temp_c: float, rh_pct: float) -> float
```

Source: Alduchov and Eskridge 1996 (report DOE/ER/61011-T6, "Improved Magnus' form approximation of saturation vapor pressure"), Table II, the form they call AEKR, over water. **(v5)** The three docstrings cite Table II of that report and no equation number. `temp_c` and `dewpoint_c` from -40 to 50, the range for which the source states its error; `rh_pct` from 0 to 100.

- `saturation_vapour_pressure_hpa`: `6.1094 * exp(17.625 * t / (243.04 + t))`.
- `relative_humidity_pct`: 100 times the saturation pressure at the dewpoint over that at the air temperature, **(v16)** and exactly `100.0` when the dewpoint equals the air temperature, so that the result is always one `vapour_pressure_deficit_hpa` accepts. A dewpoint above the air temperature is refused. **(v5)** The message of a refused `dewpoint_c` names `dewpoint_c`.
- `vapour_pressure_deficit_hpa`: the saturation pressure times `(1 - rh_pct / 100)`.

### physics/moisture.py

```python
def emc_simard_pct(temp_f: float, rh_pct: float) -> float
def emc_drying_pct(temp_c: float, rh_pct: float) -> float
def emc_wetting_pct(temp_c: float, rh_pct: float) -> float
def moisture_after_pct(start_pct: float, equilibrium_pct: float, hours: float, timelag_hours: float) -> float
```

`emc_simard_pct` follows Cohen and Deeming 1985, equations 1a to 1c, with the temperature in degrees Fahrenheit as the source has it. `temp_f` from -40 to 140, `rh_pct` from 0 to 100. With `h = rh_pct` and `t = temp_f`:

- `h < 10`: `0.03229 + 0.281073 * h - 0.000578 * t * h`
- `10 <= h < 50`: `2.22749 + 0.160107 * h - 0.014784 * t`
- `h >= 50`: `21.0606 + 0.005565 * h * h - 0.00035 * h * t - 0.483199 * h`

The bands are those of this source. Bradshaw and others 1984 print other band limits and two other coefficients; they are not used.

`emc_drying_pct` and `emc_wetting_pct` are equations 4 and 5 of Van Wagner and Pickett 1985. `temp_c` from -50 to 60, `rh_pct` from 0 to 100. With `H = rh_pct` and `T = temp_c`:

- drying: `0.942 * H**0.679 + 11 * exp((H - 100) / 10) + 0.18 * (21.1 - T) * (1 - exp(-0.115 * H))`
- wetting: `0.618 * H**0.753 + 10 * exp((H - 100) / 10) + 0.18 * (21.1 - T) * (1 - exp(-0.115 * H))`

`moisture_after_pct` is the time-lag step in the form of Mandel and others 2014, equation 2: `E + (m0 - E) * exp(-hours / timelag_hours)`. `start_pct` and `equilibrium_pct` from 0 to 1000, `hours` from 0 to 100000, `timelag_hours` above 0 and up to 100000; a time lag of 0 is refused. The caller chooses the equilibrium.

### physics/fwi.py

```python
DMC_DAY_LENGTH = (6.5, 7.5, 9.0, 12.8, 13.9, 13.9, 12.4, 10.9, 9.4, 8.0, 7.0, 6.0)
DC_DAY_LENGTH_FACTOR = (-1.6, -1.6, -1.6, 0.9, 3.8, 5.8, 6.4, 5.0, 2.4, 0.4, -1.6, -1.6)

def fine_fuel_moisture_code(previous: float, temp_c: float, rh_pct: float, wind_kmh: float, rain_mm: float) -> float
def duff_moisture_code(previous: float, temp_c: float, rh_pct: float, rain_mm: float, month: int) -> float
def drought_code(previous: float, temp_c: float, rain_mm: float, month: int) -> float
def initial_spread_index(ffmc: float, wind_kmh: float) -> float
def buildup_index(dmc: float, dc: float) -> float
def fire_weather_index(isi: float, bui: float) -> float
def daily_severity_rating(fwi: float) -> float
```

The Canadian Forest Fire Weather Index System as in Van Wagner and Pickett 1985: equations 1 to 31, the procedures printed under them, Table 1 (`DMC_DAY_LENGTH`) and Table 2 (`DC_DAY_LENGTH_FACTOR`), both by month from January. Each function is one day's step. The weather is the noon observation and `rain_mm` the rain of the 24 hours before it, as the source says.

Ranges: `temp_c` -50 to 60; `rh_pct` 0 to 100; `wind_kmh` 0 to 300; `rain_mm` 0 to 2000; `previous` 0 to 101 for the fine fuel code and 0 to 10000 for the other two; `ffmc` 0 to 101; `dmc`, `dc`, `isi`, `bui` and `fwi` 0 to 10000. The temperature and the code ranges are limits of this package, wider than any use the source describes; the source states none.

Where the report's equations and its own program differ, this package follows the program, because the sample the report prints comes out of the program. There are five such places:

1. Equation 12 is `Mo = 20 + 280 / exp(0.023 * Po)`. The printed form, `20 + exp(5.6348 - Po / 43.43)`, moves the printed sample by up to a tenth.
2. Equation 15 is `Pr = 43.43 * (5.6348 - ln(Mr - 20))`.
3. The moisture content used by equations 24 to 26 is equation 1 applied to the day's fine fuel code, not the `m` of equation 8 or 9. Equation 1 and equation 10 are not inverses of each other.
4. The fine fuel moisture code is limited to 0 to 101 after equation 10.
5. `buildup_index` is 0 when both codes are 0, and a negative result of equation 27b is raised to 0.

The limits that the report prescribes are part of the formulas: equation 3 is skipped when the rain is 0.5 mm or less, and a moisture content above 250 after rain becomes 250; equations 11 to 15 are skipped when the rain is 1.5 mm or less, and a negative `Pr` becomes 0; a temperature below -1.1 counts as -1.1 in equation 16; equations 18 to 21 are skipped when the rain is 2.8 mm or less, and a negative `Dr` becomes 0; a temperature below -2.8 counts as -2.8 in equation 22, and a negative `V` becomes 0.
The fine fuel step goes as the procedure prints it: drying by equations 6 and 8 when the moisture content is above the drying equilibrium, wetting by equations 7 and 9 when it is below the wetting equilibrium, no change between the two. Its two equilibria are `emc_drying_pct` and `emc_wetting_pct` of moisture.py: the coefficients are not written a second time.

`tests/standard/physics_reference.py` holds the 49 days the report prints, further points the outside checker derived from the text above, the ranges and the coefficients that may appear once. `tests/standard/test_physics_reference.py` uses them. The outside checker also compares every function with two independent libraries the package does not import.

## Data files **(v2)**

`src/honua_fire/data/model_cards/` and `src/honua_fire/data/source_cards/` hold the cards. They are standard files: commit them unchanged.
`tests/standard/scope.toml` lists each with its SHA-256, and `tests/standard/test_data.py` checks that the two folders hold exactly those files.
Each card was read from its publisher's pages by the outside checker on the day its citations give.
**(v21)** A third model card, `aifs_single_1_1` (ECMWF's AIFS Single 1.1), for the first study that asks a model for
humidity and rain at 2 metres. **(v22)** Its `lead` is 6 to 240 hours in steps of 6: the publisher states no longest forecast, and the card takes the range
it scored. Version 21 gave `None`, with which `fit.model` cannot be run for any plan that asks for a lead.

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
**(v2)** Each trial calls `percentile_bootstrap_interval` with its default seed. Coverage uses the same draws with the planted effect added. The file is canonical JSON followed by one newline.

## Generated file: docs/generated/leak_catalogue.json **(v3)**

Written by the slow tier of `tests/standard/test_leak_catalogue.py` when `HONUA_FIRE_WRITE_GENERATED` is `1`. Without it the same test recomputes the table and fails if the committed file differs.

```python
{"schema": "honua.fire.leak_catalogue.v1", "clusters": 6, "trials": 40, "kinds": ["mirror", "draw"],
 "entries": [{"name": "clean_linear", "expected": "clean", "labels": "binary", "pass": <share>, "fail": <share>, "not_run": <share>}, ...]}
```

One entry for each pipeline of `tests/standard/leak_catalogue.py` and each kind of label, with the share of trials in which `split.label_canary` ended `PASS`, `FAIL` and `NOT_RUN`.
`expected` is `clean` (passes in every trial), `caught` (fails in every trial), `sometimes` (fails in some trials), `out_of_reach` (passes in every trial although it leaks: SPEC rule R4 lists why) or `untestable` (the producer does not repeat itself, so every trial ends `NOT_RUN`).
The file is canonical JSON followed by one newline.

## Changes in version 2

New modules: run.py, sources.py, modelcards.py, fit.py and asof.py, and the two card folders.

Stage 2 modules, changes to the code:

1. contract.py gains `read_document`. `load_contract` goes through it, so a contract file with a repeated key, a key that is not text or more than one YAML document is refused.
2. `Claim.checks` is stored in the order of `REQUIRED_CHECKS`.

Stage 2 modules, behaviour the builder chose and version 2 now states. No change to the code is expected:

3. A value of the wrong kind is a refusal, in every public function and model.
4. `Contract.diff` returns the values of `model_dump(mode="json")` and refuses an argument that is not a `Contract`.
5. A Parquet file may spell the zone `UTC` or `+00:00`. A file that is not Parquet, has no metadata, holds a null or holds a column twice is a `FormatError`.
6. `align` refuses `arms` that is empty or names an arm twice.
7. `Comparison.synthetic` is `Aligned.synthetic`. `Interval` refuses a `low` above `high` and a level outside 0 to 1.
8. Reasons about checks follow the order of `REQUIRED_CHECKS`. Steps 4 to 6 give exactly one reason.
9. The calibration table uses the default bootstrap seed in each trial, the same draws for coverage, and canonical JSON with one newline.

Standard tests: `test_api.py` also checks the values of the public constants; `test_ceilings.py` also checks that the ceilings add up to no more than the total; `test_data.py` and `test_no_fallback.py` are new.
Line ceilings: run.py 350 and fit.py 240 are new; modelcards.py 300, sources.py 200, asof.py 120 and stats.py 500 are lower than before. No ceiling was raised and the total is unchanged.

## Changes in version 3

New module: leakage.py, with the checks `split.clusters_disjoint` and `split.label_canary`.
New standard files: `tests/standard/leak_catalogue.py` and `tests/standard/test_leak_catalogue.py`. New generated file: `docs/generated/leak_catalogue.json`.

Stage 3a modules, changes to the code:

1. run.py: `Fold` gains `labels_until`, and the format is `honua.fire.run.v2`.
2. asof.py: `check_asof` compares `labels_until` with the fold's first forecast.

Stage 3a modules, behaviour the builder chose and version 3 now states. No change to the code is expected:

3. `read_document`: a YAML file with no document reads as `null`; a merge key and an alias that contains itself are refused; an alias used in two places is accepted.
4. A card folder takes files ending in `.yaml` in lower case only.
5. `ModelCard.inputs` keeps the order given.
6. The `IN_SAMPLE` stamp and the two notes of `fit.model` appear on a `PASS` only.
7. A plan that names no model card may give an area.
8. A citation for a field whose value is `None` is allowed.
9. A citation's `url` is checked for its start only.

Line ceilings: leakage.py 400, lower than before. No ceiling was raised and the total is unchanged.

## Changes in version 4

New folder: physics/, with humidity.py, moisture.py and fwi.py, and `_args.py` for the argument checks they share.
New standard files: `tests/standard/physics_reference.py` and `tests/standard/test_physics_reference.py`.

leakage.py, changes to the code:

1. A rerun whose predictions have another `units` text than the baseline's is unusable and is named (condition 7).
2. `reruns` that is not a list or a tuple of pairs is refused first.

leakage.py, behaviour the builder chose and version 4 now states. No change to the code is expected:

3. Two reruns with one `run_id` are both unusable.
4. `weights_licence` of a rerun may differ from the baseline's.

Line ceilings: unchanged. physics/ has 800 lines for the folder.

## Changes in version 5

New modules: workspace.py and ledger.py. Both are stage 4a.

physics/humidity.py, two small changes:

1. The three docstrings cite Table II of the report of Alduchov and Eskridge and no equation number. Version 4 asked for an equation number and gave none; the report gives this formula in a table.
2. A `dewpoint_c` outside its range is refused with a message that names `dewpoint_c`, not `temp_c`.

leakage.py: no change. For the record, version 4 meant what the builder did: each rerun is a 2-tuple, and the whole of `reruns` is checked before the other arguments.

Line ceilings: unchanged.

## Changes in version 6

New module: bundle.py, stage 4b.

predictions.py: the two writers and the two readers also take a binary file object.

ledger.py: new public function `parse_ledger`; `read_ledger` is built on it. The three reading functions refuse `entries` that is not a sequence of `Entry`. The answers to the questions of stage 4a are now part of the text; no change to the code follows from them.

Line ceilings: unchanged.

## Changes in version 7

New modules: policy.py and netguard.py, stage 4c.

bundle.py: the receipt of a replay that ends at step 3 has no verdict. The text now says so, as built. The answers to the questions of stage 4b are part of the text; no change to the code follows.

Line ceilings: unchanged.

## Changes in version 8

New modules: steps.py and report.py, stage 5a. The command line and the MCP server follow in stage 5b and call only steps.py.

Line ceilings: steps.py is new at 420. stats.py goes from 500 to 400 and modelcards.py from 300 to 250; both are built and stay well under the new figure. The ceilings together stay at the total of 8,000.

docs/SPEC.md, rule R12: "the same six functions" now reads "the functions of steps.py and nothing else".

## Changes in version 9

Stage 5c, after an outside review of stage 5a. No new module.

ledger.py: a look is taken on an `Evidence`, which now also names the run record, the reruns and the licence list. A result names the look it was built on. `check_recorded` and `exposure` take that look line. A second try with other evidence is seen by `exposure`; so is a forecast that was replaced before truth arrived.

bundle.py: `build_evidence` and `write_bundle` take the look. A bundle whose run record is not the one evaluated cannot be written, and one made by hand does not replay to level 2.

claims.py: `build_claim` takes `synthetic`.

steps.py: `evaluate` and `bundle` follow from the above. report.py: the report shows wins, losses, ties and the worst cluster; `check_numbers` is described as the lint it is.

Line ceilings, the total unchanged at 8,000: ledger.py 450 to 520, bundle.py 800 to 850, claims.py 350 to 370, steps.py 420 to 450; netguard.py 500 to 400, policy.py 400 to 250.

docs/SPEC.md: rule R7, rule R13 and section 7 item 4 say what the above means.

## Changes in version 10

Stage 5d, the second answer to the outside review of stage 5a. One new module, enrolment.py.

contract.py: schema `honua.fire.contract.v3`; `Split.enrolment_digest`.

enrolment.py: `Enrolment` and its file, `check_population` (the check `population.complete`) and `check_unit_times` (the check `time.per_unit`).

claims.py: the two checks join `REQUIRED_CHECKS`. Nothing else in claims.py changes.

asof.py: rule 5 of the forecast mode.

steps.py: `check_run`, `evaluate` and `bundle` take `enrolment` and work out the two checks.

report.py: `worst_cluster` backs a number word for word. ledger.py: one sentence states what was built. No code of ledger.py or bundle.py changes.

Line ceilings, the total unchanged at 8,000: enrolment.py new at 220; asof.py 120 to 140, contract.py 450 to 470, steps.py 450 to 470, claims.py 370 to 380; physics/ 800 to 600, policy.py 250 to 200, modelcards.py 250 to 220, report.py 350 to 320.

docs/SPEC.md: rules R1 and R3, sections 6.1, 6.2, 6.4 and 6.5, and section 11.

## Changes in version 11

Stage 5e, the third answer to the outside review of stage 5a. One new module, design.py.

contract.py: schema `honua.fire.contract.v4`; `Shape`; `Inference.null_shape`, without a default.

design.py: `false_better_rate` and `check_design` (the check `design.error_rate`).

claims.py: schema `honua.fire.claim.v2`; the check joins `REQUIRED_CHECKS`; `Claim.null_shape`; an interval without width is `INSUFFICIENT_EVIDENCE`; the wording and `does_not_show` state the assumed shape.

steps.py: `check_run`, `evaluate` and `bundle` work out the new check.

enrolment.py and asof.py: wording only, stating what was built (the enrolment's own ids in finding 2, both counts always, distinct sorted ids, rule 5 listed in order). No code of stats.py, ledger.py, bundle.py, enrolment.py or asof.py changes.

Line ceilings: design.py new at 100. The ceilings now add up to the total of 8,000.

docs/SPEC.md: rule R5, section 5 row 3, section 7 items 4 and 11, section 8 and section 11.

## Changes in version 12

Stage 5b, the command line, with three corrections from the gate of stage 5e. One new module, cli.py.

cli.py: `build_parser` and `main`; the command `honua-fire`.

claims.py: an interval has no width when `high - low <= 1e-9 * max(1.0, abs(effect))`. Version 11 compared the ends exactly.

bundle.py: a zip that `zipfile` declines with `NotImplementedError` gives a receipt with a problem, in `verify_bundle` and in `replay_bundle`. Nothing else in bundle.py changes.

design.py: wording only (`seed` is not negative), stating what was built.

docs/SPEC.md: sections 6.1 and 6.4 brought to contract v4 and the check `design.error_rate`, which version 11 left out; section 5 row 3; rule R12; section 11, item 10 (what the bytes of a bundle's container do not show).

This file's title and version line, which version 11 left at version 10.

## Changes in version 13

Stage 5g, the MCP server. One new module, mcp.py, behind the optional extra `honua-fire[mcp]`.

mcp.py: `TOOLS`, `build_server` and `main`; the command `honua-fire-mcp`.

cli.py: `open_session` is public, so that both shells open their session in one way. What it accepts for `--policy` is stated in full, as built in stage 5b.

pyproject.toml: the extra `mcp = ["mcp>=2.3,<3"]`, the same requirement in the extra `dev`, and the second script.

docs/SPEC.md: rule R12 names the MCP server's limits.

## Changes in version 14

Stage 5h, the made-up study and the stored sessions. Two new modules, demo.py and scenarios.py, and seven scenario files under `data/scenarios`.

The skill `skills/honua-fire-study/SKILL.md` belongs to the standard: it is committed unchanged.

demo.py: `DEMO_CASES`, `DEMO_FILES`, `write_demo`.

scenarios.py: `Scenario` and its parts, `load_scenarios`, `run_scenario`.

cli.py: the command `demo CASE`.

mcp.py: wording only, stating what was built.

Line ceilings, the total unchanged at 8,000: demo.py and scenarios.py new at 200 each; cli.py 400 to 250, mcp.py 500 to 250.

docs/SPEC.md: rule R12 (scenarios).

## The reference study, `studies/dfmc_hourly/` (stage 6) **(v15)**

The package is proven on one real study: ten-hour dead fuel moisture at California RAWS stations, predicted from hourly HRRR weather and from daily gridMET weather, over fifteen fire-weather episodes. The predictions were made earlier and are kept in the research archive. Nothing is fitted or downloaded in this stage: the archive's file is turned into the package's files, and the six steps are run on them.

The folder is not part of the package and counts against no ceiling of it. It holds:

```
studies/dfmc_hourly/contract_hourly_vs_daily.json     the three questions, written by the checker: commit unchanged
studies/dfmc_hourly/contract_goes_vs_base.json
studies/dfmc_hourly/contract_goes_vs_shuffled.json
studies/dfmc_hourly/build.py                          yours, at most 150 lines
studies/dfmc_hourly/README.md                         yours, at most 30 lines, no result number
```

`build.py` offers `build(archive: Path, workspace: Workspace) -> tuple[str, ...]` and runs as `python studies/dfmc_hourly/build.py ARCHIVE WORKSPACE`. `archive` is the folder `w5_decisive_tests/dfmc_hourly_weather` of the research archive. It reads three files there and nothing else: `data/loeo_predictions_hourly_hrrr.csv.gz`, `data/hrrr_f01_hourly.csv.gz` (for its hash only) and `run_dfmc_hourly_weather.py` (for its hash only). It writes five files into the root of the workspace, each created exclusively, and returns their names: `plan.json`, `record.json`, `predictions.parquet`, `truth.parquet`, `enrolment.parquet`. It imports the package and the standard library, and nothing else.

What it writes, exactly:

- A row of the CSV is one unit. `unit_id` is `raws:` + the `station_id` in lower case + `@` + the `time_utc` as UTC in the form `YYYYMMDDTHHMMZ`. `cluster_id` is `episode:` + the `episode_id`. `valid_at` is the `time_utc`. Rows are taken in ascending order of `unit_id`.
- Enrolment: every unit, with `decide_by` equal to `valid_at`.
- Truth: `dfmc_10h_pct` as `truth`, units `percent`, `synthetic` false, label version `raws-dfmc10h-archive-2026-12-13`.
- Predictions: the four arms `daily_ridge_base`, `hrrr_f01_ridge_base`, `hrrr_f01_ridge_goes`, `hrrr_f01_ridge_shuf_wd101`, in that order, each arm all units in unit order; columns `unit_id`, `cluster_id`, `arm`, `valid_at`, `prediction`; units `percent`, `synthetic` false, run id `dfmc-archive-2026-12-13`.
- Plan: no model card, no model inputs, `input_sources` `("gridmet", "hrrr")`, no variables, no area, no lead hours, `valid_from` and `valid_to` the earliest and latest `valid_at`.
- Record: run id as above; `started_at` 2026-12-13T21:39:00Z and `finished_at` 2026-12-13T22:00:06Z; `code_version` `research_v2/w5_decisive_tests/dfmc_hourly_weather`; `code_digest` the SHA-256 of `run_dfmc_hourly_weather.py`; no weights; `fitted` true with the label version above; one fold per episode in ascending order, scoring that episode and fitted on the fourteen others, `labels_until` null; two inputs, `gridmet` with the SHA-256 of the predictions CSV file as digest and `hrrr` with the SHA-256 of `data/hrrr_f01_hourly.csv.gz`, both from the earliest to the latest `valid_at` with `latest_offset_hours` null; `seed` null, `device` `cpu`, `synthetic` false, `cost` null.
- `plan.json` and `record.json` are `canonical_json(model_dump(mode="json"))` and a newline.

It refuses, with `ValueError`, and writes nothing: an `archive` that is not a folder or lacks one of the three files; a `workspace` that is not a `Workspace`; a CSV that lacks a column named above; a value that is not a finite number; two rows with one `unit_id`; a target file that exists. No value is filled in, clipped or dropped.

The three contracts ask: hourly against daily weather with the same model type; GOES satellite features against none; real GOES features against the same features shuffled across days. They are exploratory and exempt the label test. **(v17)** The reason, printed in every report, now says what the study is: an imported historical result. The archive holds the predictions but not what the producer would need to run again; the weather and satellite inputs were not read again; and the digests in the record are those of archive files, not of the original sources (the entry for `gridmet` carries the digest of the predictions file, and the satellite features have no source card). The three contracts changed for this, so their digests are new; no number of the study changes. `README.md` states the same in its first paragraph. Every claim therefore carries `EXPLORATORY`, `HINDCAST` and `NO_LEAK_TEST`. The contracts hold the enrolment digest and the cluster digest of the files `build.py` must write; a build that differs in one unit is refused by `population.complete` or `split.clusters_disjoint`.

Tests of the study live in `tests/reference_study/` and carry the pytest marker `archive`. They read the archive from the folder named by the environment variable `FIRE_ARCHIVE` (the root of the research archive) and fail, not skip, when it is not set. The marker is left out of the default run (`addopts = "-m 'not slow and not archive'"`), so the ordinary suite needs no archive.

## The forecast study, `studies/dfmc_forecast/` (stage 6f) **(v23)**

The first new study. It asks how well a weather forecast, put through a simple drying model, predicts the ten-hour fuel stick of a weather station two to five days ahead. This section is the producer: it turns saved weather forecasts into a prediction set and a run record. It fetches nothing, starts no model, and does not evaluate. The contracts come later, from the outside checker.

```
studies/dfmc_forecast/produce.py     yours, at most 240 lines
studies/dfmc_forecast/README.md      yours, at most 30 lines, no result number
tests/reference_study/test_forecast.py   yours
```

```python
FORECAST_ARMS = ("aifs", "gfs")
PERSISTENCE = "persistence"
STEP_HOURS = 6
LEADS = tuple(range(48, 121, 6))
TIMELAG_HOURS = 10.0
FLOOR_PCT = 0.5

@dataclass(frozen=True)
class Raw:
    enrolment: Enrolment
    values: Mapping[str, Mapping[str, float]]     # arm -> unit_id -> uncorrected prediction, percent
    inputs: tuple[InputUse, ...]
    area: Area

def hourly(marks: Mapping[int, tuple[float, float]], last: int) -> dict[int, tuple[float, float]]
def drive(start_pct: float, weather: Mapping[int, tuple[float, float]], offset_pct: float) -> dict[int, float]
def training_weeks(week: str, weeks: Collection[str]) -> tuple[str, ...]
def raw_forecasts(folder: Path, arms: Sequence[str], offset_pct: float) -> Raw
def produce(raw: Raw, truth: TruthSet, *, run_id: str, weights_sha256: str | None, clock: Callable[[], datetime],
            clusters: Sequence[str] | None = None) -> tuple[RunRecord, PredictionSet]
```

`produce.py` sets `__all__` to these names. Every refusal is a `ValueError`. Nothing missing is filled, skipped or replaced.

**The truth stays out of the model.** The stick reading at a start is known when the forecast is made, and the same reading is the label of an earlier forecast. So `raw_forecasts` takes start readings from a file of their own and has no truth argument, and `produce` uses the truth for the mean error and for nothing else.

**The folder** holds `enrolment.parquet` (an `Enrolment`, read with `read_enrolment`), `starts.parquet` and `weather_<arm>.parquet` for each arm asked for. The two kinds of table have exactly these columns, in any order:

| File | Columns |
|---|---|
| `starts.parquet` | `station` string, `init_at` timestamp[us, UTC], `lat`, `lon`, `stick_pct`, `t_c`, `rh_pct` float64 |
| `weather_<arm>.parquet` | `station` string, `init_at` timestamp[us, UTC], `lead_hours` int64, `t2m_k`, `d2m_k` float64 |

Refused: a file that is missing or is not Parquet; a column missing, unknown or of another type; a null; a number that is not finite; two rows with the same station and start (and lead); a `stick_pct` not above zero; an `rh_pct` outside 0 to 100; a `lead_hours` that is not one of 6, 12, ..., 120; a station that does not match `[a-z0-9_]+`; a station with two positions. Rows that no enrolled unit needs are allowed and not used.

**Units.** A `unit_id` is `raws:<station>@<valid time as YYYYMMDDTHHMMZ>/f<lead, three digits>`. A `cluster_id` is `week:<YYYY-MM-DD>`, the Monday of the week (UTC) that holds the valid time. Refused: a unit or cluster of another form, a lead outside `LEADS`, a valid time that differs from the enrolled `valid_at`, a date that is not a Monday, a valid time outside its week. The start of a unit is its valid time minus its lead.

**`hourly`** gives temperature in degrees Celsius and relative humidity in percent at every hour 1 to `last`: the value of a mark at a mark, and between two marks the straight line between them, each of the two numbers by itself. The marks must hold hour 0 and every sixth hour to `last`; other keys above `last` are ignored. Refused: a missing mark, a `last` that is not a positive multiple of 6.

**The marks of a forecast arm**: at hour 0 the station's own `t_c` and `rh_pct` from `starts.parquet`; at each later mark `t2m_k` minus 273.15, and `relative_humidity_pct` of it and of `d2m_k` minus 273.15, the dewpoint first lowered to the temperature when it lies above it.

**`drive`** steps the moisture hour by hour from `start_pct`. In each hour, with that hour's weather: `d = max(emc_drying_pct(t, rh) - offset_pct, FLOOR_PCT)` and `w = max(emc_wetting_pct(t, rh) - offset_pct, FLOOR_PCT)`. The target is `d` when the moisture is above `d`; otherwise `w` when it is below `w`; otherwise the moisture itself. The new moisture is `moisture_after_pct(moisture, target, 1.0, TIMELAG_HOURS)`. It returns the moisture after every hour of `weather`, whose keys must be 1, 2, ..., n with no gap. The functions are those of `honua_fire.physics`; no formula is written again here. `offset_pct` is a finite number.

**`raw_forecasts`** gives for each arm of `arms`, and for `PERSISTENCE` always, one value for every enrolled unit. A forecast arm: the result of `drive` at the unit's lead. Persistence: the `stick_pct` of the unit's start. Each start of a station is driven once, not once for every lead. A unit whose start is missing, or whose arm lacks a mark from 6 hours to its lead, is refused by name. `arms` is one or both of `FORECAST_ARMS`, without repeats. `area` is the smallest box around the stations of the enrolled units.

**`inputs`**, sorted by source, each with `latest_offset_hours` `None` and as `digest` the SHA-256 of the file it came from: `iem_hads` for `starts.parquet`, from the earliest to the latest start used; `era5` for `weather_aifs.parquet`, from six hours before the earliest start (the model reads two states) to the latest; `gfs` for `weather_gfs.parquet`, from the earliest to the latest start.

**`training_weeks(week, weeks)`** gives, sorted, the weeks whose Monday is more than seven days from the Monday of `week`: not the week itself and not its neighbours, which share forecast starts with it. Fewer than two are refused.

**`produce`** corrects and records.

- The truth must hold exactly the enrolled units, each in its enrolled cluster, in the units `percent`.
- For a scored week and a forecast arm, the error of one other week is the mean of raw minus truth over its units. The correction is the plain mean of those weekly errors over `training_weeks` of the scored week, so every week counts the same. The prediction is raw minus correction. It is not clipped. Persistence is not corrected.
- `clusters` names the weeks to score; `None` is all. The correction of a week does not depend on which weeks are asked for.
- Predictions: units `percent`, `synthetic` that of the truth, the columns without `issued_at`, the arms of `raw.values`.
- Record: `fitted` true; one fold for each scored week, in order, with `training_weeks` as `fitted_on` and `labels_until` `None`; `label_version` that of the truth; `seed` and `cost` `None`; `device` `cpu`; `code_version` `studies/dfmc_forecast`; `code_digest` the SHA-256 of `produce.py`; `synthetic` that of the truth; `inputs` those of `raw`; the two times from `clock`, called once at the beginning and once at the end.
- Plan: `valid_from` and `valid_to` the earliest and latest enrolled `valid_at`; `input_sources` the sources of `inputs`. With the arm `aifs`: model card `aifs_single_1_1`, model inputs `era5`, variables `d2m` and `t2m`, lead hours 6, 12, ..., 120, and the area; `weights_sha256` is required, **(v24)** the hash of the checkpoint file as the card gives it, and `weights_licence` is `cc-by-4.0`. Without it: no model card, and the five fields that go with one are empty; a `weights_sha256` is refused.

**Your tests** run offline on tables they write themselves, made up and `synthetic`. At least: each function against values worked out by hand or by a second way of computing in the test; every refusal above; that a changed label in a scored week changes no prediction of that week, and in a week three weeks away does; that `check_label_canary` passes on the producer with reruns made from `canary_tasks`, and fails for a producer that uses all weeks for the correction; that `check_fit` of the AIFS plan passes against the shipped cards for a scored period after 2022.

## Changes in version 15

Stage 6, the reference study. No module of the package changes.

Data: the source card `data/source_cards/gridmet.yaml`.

`studies/dfmc_hourly/`: three contract files of the standard; `build.py` and `README.md` to be built.

demo.py: one sentence corrected to what stage 5h built.

## Changes in version 16

Stage 6b, corrections after an outside review. Four rules of this file were wrong or too weak; the code followed them.

bundle.py: a bundle that leaves its truth out is still checked against its ledger (replay step 4). Before, its stored claim could be exchanged for another and the receipt showed the exchanged verdict without a problem.

stats.py: the tolerance of `sign_flip_p_value` is relative only. Before, differences far smaller than one gave the value 1.

report.py: the number pattern finds a number that begins with its decimal point and a number followed directly by up to three letters.

physics: `relative_humidity_pct` returns exactly 100 at saturation.

The package ships the empty marker file `py.typed` (listed in `scope.toml`).

## Changes in version 17

After an outside review. Small, and no verdict changes.

claims.py: schema `honua.fire.claim.v3`; `Claim` carries `leave_one_out_low`, `leave_one_out_high`, `sign_flip_p` and `sign_flip_exact`, copied from the comparison, `None` where a claim has no result to quote.
report.py: the report prints the three numbers; they are values of a claim for `check_numbers`.
bundle.py: `NOT_SHOWN` has a fourth entry. A bundle written before this version holds a claim of schema v2 and does not replay: write it again.
The reference study: the reason of the exemption in the three contracts says that the result is imported; the README says so too.
No ceiling moves.

## Changes in version 18

Two faults of version 17, found by the builder. `tests/standard/scope.toml` did not list the fourth entry of `NOT_SHOWN`. And version 17 said that the reason of an exemption is printed in every report, while nothing carried it there: claims.py now puts it into `reasons`.

## Changes in version 19

Stage 6d, from a survey of how results of research agents are checked elsewhere: the module `audit.py` (the register
of questions, the anchor statement and its check) and the commands `questions`, `anchor` and `check-anchor`. Ceilings
moved, the total unchanged: `audit.py` 260 and `cli.py` 280 (was 250), paid for by `physics/` 400 (was 600),
`__init__.py` 40 (was 100) and `workspace.py` 90 (was 120). SPEC: one sentence in R7 and items 14 and 15 of section 11.

## Changes in version 20

Stage 6d, fix 1: `check_anchor` returns the new `AnchorCheck` (a `CheckResult` cannot carry the name `ledger.anchor`);
`OUT` of `questions` and `anchor` may be replaced and may not be the ledger.

## Changes in version 21

Stage 6e: the model card `aifs_single_1_1`. No module changes.

## Changes in version 22

Stage 6e, fix 1: the lead range of the card `aifs_single_1_1`.

## Changes in version 23

Stage 6f: the source card `data/source_cards/iem_hads.yaml` and the producer of the forecast study, `studies/dfmc_forecast/`. No module changes.

## Changes in version 24

Stage 6g: the card `aifs_single_1_1` states the publisher's hash of the weights file, so that a run can be tied to the card. No module changes.

## Changes in version 25

Stage K5. A study re-measured a result that had been in print since 1977. A contract now says what was searched before the
question was asked, and the report says only what that search supports. A register of published results is a folder kept
elsewhere (an Open Knowledge Format bundle); this package reads it and never writes it. No new dependency.

Ceilings moved, the total unchanged: `priorwork.py` 150 (new), `claims.py` 405 (was 380), `steps.py` 480 (was 470),
`policy.py` 210 (was 200), `contract.py` 475 (was 470), paid for by `physics/` 270 (was 400), `mcp.py` 205 (was 250) and
`workspace.py` 65 (was 90).

### priorwork.py (what was searched before the question was asked; rule R1)

```python
VERDICTS = ("known", "partly_known", "not_found")

class PriorPart(BaseModel):     part: str; verdict: str; entries: tuple[str, ...] = (); note: str = ""
class SearchRecord(BaseModel):  searched_at: str; queries: tuple[str, ...]; searched_by: str
class PriorWork(BaseModel):     register_digest: str; register_version: int; parts: tuple[PriorPart, ...]; search: SearchRecord
class PriorFinding(BaseModel):  code: str; message: str

def register_digest(register: Path) -> str
def check_prior_work(prior: PriorWork, register: Path) -> tuple[PriorFinding, ...]
def prior_sentences(prior: PriorWork | None) -> tuple[str, tuple[str, ...]]
```

All four models are frozen, strict and forbid extra keys, like the models of contract.py. priorwork.py imports nothing from
this package (contract.py imports it).

- `PriorPart` is refused when `part` is blank; when `verdict` is not in `VERDICTS`; when an entry is given twice or does not match
  `[a-z0-9][a-z0-9-]{2,79}(/[a-z0-9][a-z0-9-]{2,79}){1,3}`; when the verdict is `known` or `partly_known` and there is no entry;
  when the verdict is `partly_known` and `note` is blank (the note says what is not yet published).
- `SearchRecord` is refused when `searched_at` is not a real date written `YYYY-MM-DD`; when there is no query or one is blank or
  given twice; when `searched_by` is blank.
- `PriorWork` is refused when `register_digest` is not 64 lower-case hex characters; when `register_version` is under 1 or a boolean;
  when there is no part or two parts have the same text.
- `Contract` (contract.py) is refused when `prior_work` is `None` and `synthetic` is false. The block is part of the contract and of
  its digest: it cannot change after the declaration.
- `register_digest(register)` is the SHA-256, as lower-case hex, of the UTF-8 text made of one line per file, sorted by path:
  `<path relative to register, with "/">\t<sha256 of the file's bytes>\n`, over every file under `register` whose name ends in `.md`,
  except files named `index.md` or `log.md` and any path with a part that starts with a dot. It raises `ValueError` when
  `register` is not a folder.
- `check_prior_work(prior, register)` returns the findings, sorted by code then message, and an empty tuple when there is none:
  `P-REGISTER` when `register` is not a folder, has no `index.md`, or the front matter of `index.md` (YAML between the first two
  `---` lines, read with `yaml.safe_load`) is not a mapping holding `x-hf-register-version` and `x-hf-register-digest` (after this
  finding nothing else is checked); `P-DIGEST` when `register_digest(register)` differs from `prior.register_digest` or from the
  digest in `index.md`; `P-VERSION` when the version in `index.md` differs from `prior.register_version`; `P-ENTRY`, once per entry,
  when `register/<entry>.md` is not a file; `P-TYPE`, once per part, when the verdict is `known` or `partly_known` and none of its
  entries that exist has `type: Published Claim` in its front matter, and once per entry whose type is `Source`.
  It reads files only under `register`; it never follows an entry outside it (the pattern admits no `..`).
- `prior_sentences(prior)` returns `("", ())` for `None`. Otherwise the first value is `""` when no part is `known`, and else one
  sentence that contains the word "replicates" and the text `f"{k} of {n}"` (parts known, parts in all). The second value has
  one sentence per part, in the order of the parts, each containing the part's text and its entries joined by ", ":
  for `known`, a sentence saying that this is not a new result because it is published; for `partly_known`, that it is not
  wholly new, with the note; for `not_found`, a sentence containing
  `f"not found in register version {prior.register_version}"`, the first 12 characters of the digest and
  `f"the search of {prior.search.searched_at}"`, and saying that this is not proof that nobody has published it.
  No sentence says that a result is new, novel or first, or uses the word "discover" in any form. The same input gives the same text.

### policy.py

`Policy` gains `register: str | None = None`: the folder of the register, written by a person in the policy file. It is refused
when it is blank or not an absolute path. `default_policy()` has `None`.

### steps.py

`declare`: when the contract has a `prior_work` block, the step refuses with `StepError` when the session's policy has no
`register`, and when `check_prior_work(contract.prior_work, Path(policy.register))` returns a finding; the message holds every
finding's code and message. Nothing is written to the ledger when it refuses. The register is read, never written, and it may lie
outside the workspace: it is named by the policy, not by the caller. No other step reads the register.
cli.py and mcp.py do not change: the register comes with `--policy`.

### claims.py

With `w, extra = prior_sentences(contract.prior_work)`: the claim's `wording` ends with `w` (after one space) when `w` is not
empty, and `does_not_show` ends with the entries of `extra`. So every report states, for each part of the question, whether it
is published, and bundles made from a contract carry it. The claim schema does not change.

### The reference study and the tests

The three contracts of `studies/dfmc_hourly/` are at contract v5 with a `prior_work` block written by the checker (a keyword
search of register version 5; every part `not_found`). Their digests changed. Tests that declare them need that register:
tests under `tests/reference_study/` take its folder from the environment variable `HONUA_FIRE_REGISTER`, in the same way and
under the same mark as they take the archive.
`tests/standard/register_example/` is a small made-up register (version 2, digest `19be52e978b37c165d7df8664020ddf31687dcd3568a4fc4fffed3b4157f574f`) for all other tests. Its claim is
`fuel-moisture/model-bias/afternoon-wet-bias-example-1977`, its gap `fuel-moisture/gaps/example-2017-not-opened`, its sources
`sources/example-1977` and `sources/example-2017`.

### The skill

`skills/honua-fire-study/SKILL.md` gains the section "Before you declare: search what is already published".

## Changes in version 26

Stage S1. The owner asked for accepted open standards in place of private formats. A bundle is now also a research object
that other tools can read: an RO-Crate 1.3 that follows the Process Run Crate profile 0.6 (https://w3id.org/ro/crate/1.3,
https://w3id.org/ro/wfrun/process/0.6). Nothing a bundle proved before is weakened: the manifest, the hashes and the replay stay.
No new dependency: the crate is JSON written with the standard library.

Ceilings moved, the total unchanged: `rocrate.py` 130 (new) and `bundle.py` 865 (was 850), paid for by `__init__.py` 10 (was 40),
`stats.py` 378, `netguard.py` 378, `design.py` 86, `sources.py` 190, `modelcards.py` 212, `claims.py` 390, `contract.py` 467,
`cli.py` 272, `steps.py` 472.

### rocrate.py (the bundle as a research object; rule R8)

```python
CRATE_NAME = "ro-crate-metadata.json"
RO_CRATE = "https://w3id.org/ro/crate/1.3"
PROFILE = "https://w3id.org/ro/wfrun/process/0.6"
TOOL_URL = "https://github.com/honua-io/honua-fire"

def crate_metadata(members: Mapping[str, bytes]) -> bytes
def check_crate(members: Mapping[str, bytes]) -> tuple[str, ...]
```

`members` maps each member name of a bundle, other than `CRATE_NAME`, to its bytes. rocrate.py imports nothing from bundle.py
(bundle.py imports it); it reads the JSON members as plain JSON.

`crate_metadata` returns the UTF-8 bytes of `json.dumps(document, indent=1, sort_keys=True, ensure_ascii=False)` followed by one
newline, where `document` has `"@context": [RO_CRATE + "/context", "https://w3id.org/ro/terms/workflow-run/context"]` and a
`"@graph"` list with exactly these entities, in this order (`man`, `con`, `rec`, `claim` are the parsed `manifest.json`,
`contract.json`, `run_record.json`, `claims.json`; `names` is the member names in the order of `MEMBERS` without `CRATE_NAME`):

1. `{"@id": CRATE_NAME, "@type": "CreativeWork", "about": {"@id": "./"}, "conformsTo": {"@id": RO_CRATE}}`
2. the root: `"@id": "./"`, `"@type": "Dataset"`, `"name": f"{con['study_id']}: {con['contract_id']}"`, `"description": con["question"]`,
   `"datePublished": end`, `"license": {"@id": "#licence"}`, `"conformsTo": {"@id": PROFILE}`, `"hasPart"`: one `{"@id": name}` per
   name, `"mentions": {"@id": run}`
3. `{"@id": "#licence", "@type": "CreativeWork", "name": "Licence not stated by the producer", "description": "The bundle does not state a licence for its data."}`
4. `{"@id": PROFILE, "@type": ["CreativeWork", "Profile"], "name": "Process Run Crate", "version": "0.6"}`
5. `{"@id": TOOL_URL, "@type": "SoftwareApplication", "name": "honua-fire", "url": TOOL_URL, "version": man["package_version"]}`
6. `{"@id": "#producer", "@type": "Organization", "name": "The producer of this bundle (not identified)"}`
7. the run: `"@id": run`, `"@type": "CreateAction"`, `"name": f"Evaluation of run {man['run_id']}"`,
   `"description": f"Verdict: {claim['verdict']}. Contract {man['contract_digest']}."`, `"instrument": {"@id": TOOL_URL}`,
   `"agent": {"@id": "#producer"}`, `"object"`: the names among `contract.json`, `predictions.parquet`, `truth.parquet`,
   `run_record.json` that are present, `"result"`: `checks.json`, `results.json`, `claims.json`, `ledger_excerpt.jsonl`, each as
   `{"@id": name}`, `"startTime": rec["started_at"]`, `"endTime": end`, `"actionStatus": "http://schema.org/CompletedActionStatus"`
8. one `File` per name, in order: `"@id": name`, `"@type": "File"`, `"name": name`, a `"description"` of one sentence (your wording,
   fixed per member), `"encodingFormat"` (`application/json` for `.json`, `application/vnd.apache.parquet` for `.parquet`,
   `application/jsonl` for `.jsonl`), and, for every name but `manifest.json`, `"contentSize": str(len(data))` and
   `"sha256"` of the bytes as lower-case hex. `manifest.json` has no hash here because the manifest holds the hash of the crate.

`run` is `"urn:uuid:" + str(uuid.uuid5(uuid.NAMESPACE_URL, f"honua-fire:{man['contract_digest']}:{man['run_id']}"))`.
`end` is the `at` of the first line of `ledger_excerpt.jsonl` whose `kind` is `result` and whose `run_id` is `man["run_id"]`,
and `rec["finished_at"]` when there is none. The status says that the evaluation ran to its end; the verdict is in the description
and in `claims.json`. The same members always give the same bytes. `tests/standard/rocrate_example/ro-crate-metadata.json` is a
crate the checker's own writer made from a real bundle and the official validator accepted.

`check_crate(members)` is given the members with `CRATE_NAME` among them and returns the problems, each naming `CRATE_NAME`; an empty
tuple when there is none: the crate member is missing; it is not JSON; and, the one rule that covers everything else, its bytes
differ from `crate_metadata` of the other members. So a crate cannot say anything about a bundle that its members do not say.

### bundle.py

`BUNDLE_SCHEMA` is `honua.fire.bundle.v2`. `MEMBERS` begins with `CRATE_NAME`. `write_bundle` writes the crate member first, made by
`crate_metadata` from the bytes of the other members; the manifest lists it with its hash and size like every other member.
`verify_bundle`, after step 2 and only when steps 1 and 2 found no problem, adds the problems of `check_crate`; with one the level
is `None`. A bundle of schema v1 is refused at step 2 as before any other schema it does not know.

### policy.py

The field `register` of `Policy` is now `register_dir` (the old name shadowed a method of the base class and needed a warning
filter, which goes). Same rules, same use in `declare`; a policy file that still says `register` is refused as an unknown key.

### Checking by outsiders

`rocrate-validator -y validate -p process-run-crate-0.6 -l required BUNDLE` (package `roc-validator`, Apache-2.0) accepts a bundle
written by this version. The validator does not recompute hashes: `verify_bundle` and `replay_bundle` remain the check of content.

## Changes in version 27

Stage S2. Two things.

### rocrate.py: the end time (corrects version 26)

Version 26 named ledger fields that do not exist. `end` is the `ts` of the first line of `ledger_excerpt.jsonl` whose `kind` is
`result` and whose `payload["run_id"]` is `man["run_id"]`, and `rec["finished_at"]` when there is none. So `endTime` of the run
and `datePublished` of the root are the time the evaluation was recorded. Everything else in `crate_metadata` is unchanged.
`tests/standard/rocrate_example/ro-crate-metadata.json` is replaced by a crate written under this rule.

### docs/REFORMS.md

A standard file: where a bundle answers each of the 32 REFORMS items, and which items the study's author must answer. The README
links to it in one sentence. No code reads it. A test checks that it has exactly one row for each identifier 1a-1c, 2a-2e, 3a-3g,
4a-4c, 5a-5f, 6a-6c, 7a-7c, 8a-8b, and that every bundle member it names is in `MEMBERS`.

## Changes in version 28

Stage T1. The owner wants to see what agents try and where they are stopped. The ledger holds only what went through; a refused
step leaves no line. This version adds a second file, the attempts log, written by the two shells. The owner raised the total
ceiling to 8150 for it: `telemetry.py` 97 (new), `cli.py` 300 (was 272), `mcp.py` 230 (was 205). docs/REFORMS.md row 2b is
corrected (the tool's entity, not the root entity, names the package version).

### telemetry.py (what was tried; rule R12)

```python
ATTEMPTS_NAME = "attempts.jsonl"
ATTEMPT_SCHEMA = "honua.fire.attempt.v1"
RESULTS = ("ok", "flagged", "refused")

class Attempt(BaseModel):        # frozen, extra="forbid", strict, no NaN
    schema_version: Literal["honua.fire.attempt.v1"]
    at: str                      # when the step started, text of the ledger's form YYYY-MM-DDTHH:MM:SS.ffffffZ
    surface: Literal["cli", "mcp"]
    step: str                    # the name as steps.py has it, with "_" (check_fit); for the commands that are not steps, the command with "-" read as "_"
    result: Literal["ok", "flagged", "refused"]
    error: str | None            # for "refused": the name of the exception's class; else None
    message: str | None          # for "refused": str(exception), cut to 300 characters; else None
    seconds: float               # >= 0
    contract_digest: str | None  # the outcome's, when there is an outcome
    verdict: str | None          # the verdict of the outcome's claim, when the outcome carries a claim
    failed_checks: tuple[str, ...]   # names of the outcome's checks whose status is FAIL, in order
    findings: int                # number of the outcome's findings
    receipt_level: str | None    # the level of the outcome's receipt, when there is one and it has a level

def attempt_of(*, at: datetime, surface: str, step: str, seconds: float,
               outcome: Outcome | None, refusal: BaseException | None) -> Attempt
def append_attempt(workspace: Workspace, attempt: Attempt) -> None
def read_attempts(workspace: Workspace) -> tuple[Attempt, ...]
def summarize(attempts: Sequence[Attempt]) -> dict[str, Any]
```

- `attempt_of` needs exactly one of `outcome` and `refusal` (else `ValueError`). With a refusal the result is `refused`. With an
  outcome it is `flagged` when the outcome has a check of status `FAIL`, a receipt with problems, or findings (the cases in
  which the command line returns 3), and `ok` otherwise. `at` must be aware; it is written in UTC.
- `append_attempt` adds `canonical_json(attempt.model_dump(mode="json"))` and a line feed to `workspace.root / ATTEMPTS_NAME`,
  creating the file when it is missing. It is the one function of this module that writes.
- `read_attempts` returns the lines in order; a missing file is no attempts; a line that does not validate is refused with
  `ValueError` naming its number.
- `summarize` returns exactly:
  `{"attempts": n, "first_at": <at of the first or None>, "last_at": <at of the last or None>,
    "by_step": {step: {"ok": n, "flagged": n, "refused": n, "seconds_total": <sum rounded to 3 places>}},
    "refusals": {error: n}, "failed_checks": {check name: n}, "verdicts": {verdict: n}}`,
  every mapping with its keys sorted, steps with no attempt left out.
- The attempts log is for the operator. It is not chained, not part of any bundle, and proves nothing: an agent can write in the
  workspace. No verdict, check or refusal of the package reads it. The module imports nothing that reads a clock.

### cli.py

- `main` records one attempt for every command except `telemetry`, after the step returned or refused and before it writes to a
  stream: `at` is the clock read before the step, `seconds` the difference to the clock read after it, `surface` is `cli`.
  Nothing is recorded when the workspace or the policy could not be opened (there is no session to record in) or when the
  command line itself is wrong. An `OSError` while appending is ignored: telemetry never changes what a step returns.
- A new command that is not a step: `telemetry` prints
  `canonical_json({"step": "telemetry", "summary": summarize(read_attempts(workspace))})` and a newline and returns 0. A refusal
  is reported like any other. `OUT` of `report`, `canary`, `questions` and `anchor` that names the attempts log is refused with
  `ValueError`, as for the ledger.

### mcp.py

- Every tool records one attempt in the same way, `surface` `mcp`, before it returns its result or raises its `ToolError`.
  There is no telemetry tool: an agent is not shown the log.

## Changes in version 29

Stage Q1. The package checks a question once an agent has one; nothing helped the agent find a good one, and the first study
rediscovered a 1977 result. This version adds a step before `declare`: the agent writes a list of candidate questions, each
grown from named register entries, naming the data that would score it and carrying its prior-work search; the tool checks
the list against the register and the source cards and keeps it in the workspace for the operator. The owner raised the total
ceiling to 8330 for it: `candidates.py` 130 (new), `priorwork.py` 160 (was 150), `cli.py` 340 (was 300).

### priorwork.py

```python
def entry_type(register: Path, entry: str) -> str | None
```

- The value of `type` in the front matter of `register / f"{entry}.md"`, when `entry` has the form of an entry id, the file
  exists inside the register folder, its front matter reads and `type` is text. Otherwise `None`. It never raises for a bad
  `entry`; `register` not a `Path` is a `ValueError`.

### candidates.py (questions worth asking; rule R1)

```python
CANDIDATES_NAME = "candidates.jsonl"
CANDIDATES_SCHEMA = "honua.fire.candidates.v1"
BASES = ("gap", "contradiction", "narrow_scope", "other")
STATUSES = ("survivor", "replication", "dropped")

class Candidate(BaseModel):      # frozen, extra="forbid", strict, no NaN
    id: str                      # [a-z0-9]+(-[a-z0-9]+)*, at most 64 characters
    question: str                # not blank, at most 600 characters
    basis: str                   # one of BASES
    grew_from: tuple[str, ...]   # register entry ids, no repeats; at least one unless basis is "other"
    sources: tuple[str, ...]     # ids of the source cards the study would read; at least one, no repeats, none blank
    truth: str                   # what the answer would be scored against; not blank
    prior_work: PriorWork        # the block the contract would carry, unchanged
    status: str                  # one of STATUSES
    rank: int | None             # a survivor's place, from 1; None for the others
    referee: str = ""            # who tried to overturn it; not blank for a survivor
    note: str = ""               # not blank for "dropped" (why) and for basis "other" (where the question came from)

class CandidateSet(BaseModel):   # frozen, extra="forbid", strict
    schema_version: Literal["honua.fire.candidates.v1"]
    proposed_at: str             # YYYY-MM-DD, a real date
    proposed_by: str             # not blank
    candidates: tuple[Candidate, ...]

class CandidateFinding(BaseModel):   # frozen, extra="forbid", strict
    candidate: str; code: str; message: str

def load_candidates(path: Path) -> CandidateSet
def check_candidates(cs: CandidateSet, register: Path, source_ids: Collection[str]) -> tuple[CandidateFinding, ...]
def append_candidates(workspace: Workspace, cs: CandidateSet, findings: Sequence[CandidateFinding]) -> None
def read_candidates(workspace: Workspace) -> tuple[dict[str, Any], ...]
```

Refused by the models with `ValueError` (a list that cannot be right):

- A `Candidate` whose fields break the comments above; a `rank` that is a bool or below 1; a survivor without a rank or a
  non-survivor with one.
- A survivor with a part of verdict `known`: a known answer is a replication or is dropped. A `replication` with no part of
  verdict `known`.
- A `CandidateSet` with no candidate, a repeated `id`, a repeated `question` (compared after `str.strip`), or survivors whose
  ranks are not exactly 1 to the number of survivors.

`load_candidates` reads one UTF-8 JSON object and validates it (`model_validate` of the parsed object in JSON mode); a file
that is not JSON, or not an object, is a `ValueError`.

`check_candidates` returns findings (the list is plausible in form but not grounded), for the candidates in their order and
within a candidate sorted by code then message. It raises `ValueError` when an argument has the wrong type.

| Code | Finding |
|---|---|
| the codes of `check_prior_work` | each finding of `check_prior_work(candidate.prior_work, register)`, code and message unchanged |
| `C-GREW` | a `grew_from` id whose `entry_type` is not `Published Claim` or `Search Gap`; message `not a claim or gap: <id>` |
| `C-BASIS` | basis `gap` with no `grew_from` entry of type `Search Gap`; basis `narrow_scope` with none of type `Published Claim`; basis `contradiction` with fewer than two of type `Published Claim`; message `basis <basis> needs <a Search Gap|a Published Claim|two Published Claims>` |
| `C-SOURCE` | a `sources` id not in `source_ids`; message `no source card: <id>` |

`append_candidates` adds one line to `workspace.root / CANDIDATES_NAME`:
`canonical_json({"set": cs.model_dump(mode="json"), "findings": [f.model_dump(mode="json") for f in findings]})` and a line
feed, creating the file when missing. `read_candidates` returns the parsed lines in order; a missing file is no lines; a line
that is not a JSON object with exactly the keys `set` and `findings`, or whose `set` does not validate, is refused with
`ValueError` naming its number. Like the attempts log the file is for the operator: not chained, in no bundle, read by no
verdict, check or refusal. The module reads no clock.

### cli.py

Two new commands. Neither is one of the steps, neither writes to the ledger, both record an attempt as every command does.

- `propose CANDIDATES`: `CANDIDATES` is a file in the workspace, resolved as the other input files are. Refused with
  `ValueError` when the policy sets no `register_dir`. Loads the set, checks it with the policy's register and the ids of
  `load_source_cards()`, appends it with its findings to the candidates file, and prints
  `canonical_json({"step": "propose", "candidates": n, "survivors": n, "replications": n, "dropped": n, "findings": [...]})`
  with the findings as dumped. Its outcome is `Outcome(step="propose", findings=...)` with one `Finding` for each candidate
  finding: `line` the candidate's place in the set from 1, `text` `"<code>:<candidate id>"` (a `Finding` holds no white space; the message is in the printed findings). So it returns 3 and is
  recorded as flagged when there are findings, 0 and ok otherwise. A set the models refuse is a refusal like any other and
  nothing is appended.
- `sources`: prints `canonical_json({"step": "sources", "sources": [...]})`, the cards of `load_source_cards()` dumped in
  JSON mode and sorted by id, and returns 0.

`OUT` of `report`, `canary`, `questions` and `anchor` that names the candidates file is refused with `ValueError`, as for the
ledger and the attempts log. The MCP server gets neither command in this version.

## Changes in version 30

Version 29 asked `propose` for a `Finding` whose text held spaces, which `report.Finding` refuses. The text is now
`"<code>:<candidate id>"`. Nothing else changed.

## Changes in version 31

Stage Q2. The two commands of version 29 reach an agent that works through the MCP server, and fire perimeters get a source
card. The owner raised the total ceiling to 8380: `candidates.py` 150 (was 130), `mcp.py` 260 (was 230).

### candidates.py

```python
def propose(workspace: Workspace, place: str, register: Path | None, source_ids: Collection[str]) -> tuple[dict[str, Any], tuple[CandidateFinding, ...]]
```

- What the command `propose` does, in one place for both shells: `register` `None` is a `ValueError` (`policy sets no
  register_dir`); loads `workspace.resolve(place)`, checks the set, appends it with its findings, and returns the payload
  `{"step": "propose", "candidates": n, "survivors": n, "replications": n, "dropped": n, "findings": [...]}` (findings as
  dumped) and the findings. `cli.py` calls it and prints the payload as before; nothing the command prints or returns changes.

### mcp.py

```python
EXTRA_TOOLS = ("propose", "sources")
```

- `build_server` returns the nine tools of `TOOLS` followed by the two of `EXTRA_TOOLS`: eleven tools, still no resource, no
  resource template and no prompt. This replaces "exactly the nine tools" of the earlier section. `TOOLS` is unchanged, and
  scenarios still take their steps from `TOOLS` only.
- `propose(candidates: str)` returns the payload of `candidates.propose` with the session's workspace, the policy's
  `register_dir` (as a `Path`, or `None`) and the ids of `load_source_cards()`. `sources()` returns
  `{"step": "sources", "sources": [...]}` as the command prints it. Neither takes a time, neither writes to the ledger.
- Both record one attempt, `surface` `mcp`, with the outcome built as the command line builds it (`propose`: one `Finding`
  for each candidate finding, so a list with findings is recorded as flagged; `sources`: `Outcome(step="sources")`). A
  refusal raises `ToolError` as for the other tools and is recorded as refused.
- The server's `instructions` text also says, before the six steps: propose candidate questions first (`sources`, then
  `propose`) and declare only the question the owner picks. Each new tool has a description of one sentence.

### data/source_cards/feds.yaml

A seventh source card, `feds`: satellite-estimated fire perimeters every 12 hours, CC BY 4.0 as its Zenodo record states.
`sources` therefore lists seven cards.

## Changes in version 32

Stage Q3. An eighth source card, `nifc_wfigs`: the official interagency fire perimeters. Their publisher's open data site
states public access and a disclaimer but no licence, so the card's licence id is `public-no-licence-stated`, which no default
policy allows: the owner names it in a policy to let a study read the source. `sources` lists eight cards. No code changes.

## Changes in version 33

Stage Q4. The first trial of the candidate step showed that an agent proposes studies this project has already run: the
register holds published work only, by its own rule. This version gives the agent and the tool a list of the studies already
run here. The owner raised the total ceiling to 8510: `candidates.py` 215 (was 150), `policy.py` 225 (was 210), `cli.py`
365 (was 340), `mcp.py` 285 (was 260). The skill tells the agent to use a semantic search when the operator provides one and
to hand the referee the entry texts. The line under this file's title now gives the version.

### policy.py

- `Policy` gains `studies_file: str | None = None`: the absolute path of the studies index, checked as `register_dir` is
  (an absolute path or `None`; whether the file exists is found out when it is read).

### candidates.py

```python
STUDIES_SCHEMA = "honua.fire.studies.v1"

class PastStudy(BaseModel):      # frozen, extra="forbid", strict
    id: str                      # [a-z0-9]+(-[a-z0-9]+)*, at most 64 characters
    question: str                # not blank, at most 600 characters
    finished: str                # YYYY-MM-DD, a real date
    outcome: str                 # what was found, in words; not blank, at most 600 characters
    bundle_sha256: str | None = None   # 64 lower-case hex characters when given

class StudyIndex(BaseModel):     # frozen, extra="forbid", strict
    schema_version: Literal["honua.fire.studies.v1"]
    studies: tuple[PastStudy, ...]     # may be empty; ids unique

def load_studies(path: Path) -> StudyIndex
def studies_digest(index: StudyIndex) -> str
```

- `load_studies` reads one UTF-8 JSON object as `load_candidates` does. `studies_digest` is the SHA-256, in hex, of
  `canonical_json(index.model_dump(mode="json"))` encoded as UTF-8.
- `Candidate` gains `overlaps: tuple[str, ...] = ()` (ids of past studies the candidate comes near; each of the form of a study
  id, no repeats) and `differs: str = ""`. A survivor with `overlaps` and a blank `differs` is refused by the model: a question
  near a study already run survives only by saying what it adds.
- `CandidateSet` gains `studies_digest: str | None = None` (64 lower-case hex characters when given): the digest of the studies
  index the agent read.
- `check_candidates(cs, register, source_ids, studies: StudyIndex | None = None)`. With `studies` `None` nothing about past
  studies is checked. With an index, two more findings:

| Code | Finding |
|---|---|
| `C-STUDIES` | `cs.studies_digest` is not `studies_digest(studies)`; one finding for the set, `candidate` `"*"`, message `studies digest mismatch: <the index's digest>`. It comes before every candidate's findings. |
| `C-OVERLAP` | an `overlaps` id that is not in the index; message `no past study: <id>` |

- `propose(workspace, place, register, source_ids, studies: StudyIndex | None = None)` passes the index on. Its payload is
  unchanged in shape.
- Lines of the candidates file written before this version still read: the new fields have defaults.

### cli.py and mcp.py

- `propose` loads the policy's `studies_file` when it is set and passes the index; a file that is missing or does not validate
  is a refusal and nothing is appended. For the `C-STUDIES` finding the outcome's `Finding` has `line` 1 and text
  `"C-STUDIES:*"`.
- A new command `studies`, and a third tool in `EXTRA_TOOLS = ("propose", "sources", "studies")`: prints (returns)
  `{"step": "studies", "digest": <studies_digest or None>, "studies": [...]}` with the studies dumped in JSON mode in the
  file's order; with no `studies_file` the digest is `None` and the list empty. It records an attempt like `sources`. The
  server lists twelve tools; its instructions name `studies` beside `sources`.

## Changes in version 34

Stage Q5. Agents proposing studies could not tell what a source holds. A source card's citations may now also name one of six
content topics, which are not fields of the card: `coverage`, `grid`, `cadence`, `variables`, `members`, `attributes`. A
`SourceCard` refuses a citation whose `field` is neither `licence`, `delay_hours` nor one of the six. Nothing else in
`sources.py` changes, and no check of the package reads these citations: they inform the agent through `sources`. The eight
cards carry such citations, each a sentence or table rows found on the publisher's page on the day read. This replaces
"a citation names a field other than `licence` and `delay_hours`" in the earlier section. No ceiling changes.

## Changes in version 35

Stage Q6. The first study an agent ran end to end through the tool met four places where it had to work around the tool or
guess. This version removes them. The owner raised the total ceiling to 8565 (version 35 said 8560, a sum error of the standard; version 36 corrects it and changes nothing else): `ledger.py` 540 (was 520), `leakage.py` 415
(was 400), `cli.py` 378 (was 365), `mcp.py` 292 (was 285). No schema, verdict, digest or exit code changes.

### ledger.py: contracts of one study declared together are one look

In `exposure`, rule 2 of `clusters_seen_before` gains an exception. A `look` line with a truth digest is not an earlier line
for this purpose when all of these hold:

1. its contract is declared in the ledger and has the same `study_id` as `contract`, and is not `contract`;
2. the `declare` line of `contract` stands before that look line;
3. the number of distinct contracts with that `study_id` whose `declare` lines stand before that look line is at most
   `contract.inference.family_size`.

So a family of contracts declared before the first look does not mark its own later members as seen; a contract declared
after a look of its study, or a study with more contracts than the declared family size, is still marked. Rules 1 and 3 and
`declared_before_look` are unchanged.

### leakage.py: the split check says when fit and scored data share labels under another name

The *label* of a cluster id is the text after its first `:`. In `check_clusters_disjoint`, when nothing fails and some fold
has a cluster in `scored` and a cluster in `fitted_on` that have different namespaces and the same label, the `PASS` carries
this reason, with N the number of distinct shared labels over all folds and the labels sorted, at most five listed:

`Fitted and scored clusters share N label(s) under different namespaces: <labels joined by ", ">. The fit and the scored data cover the same periods or groups; the check does not show they are independent.`

With no shared label the `PASS` has no reason, as before. A `FAIL` is unchanged. The report prints a check's reason when it
has one, so the sentence reaches the reader with no further change.

### cli.py and mcp.py

- `sources`: each card in the answer gains the key `allowed`, after the card's own keys: `true` when the card's `licence`
  is in the active policy's `licences_allowed`, else `false`. Nothing else in the answer changes.
- `bundle`: the help text of `--out` is `FILE ending in .firebundle`. The refusal is unchanged.

### skills/honua-fire-study/SKILL.md

Four additions under "Rules you keep yourself" and the steps: what building the enrolment may read; how to name fit clusters
that cover the same periods as scored ones; declaring a study's contracts together; choosing the `equivalence` rule when
"no difference that matters" is a likely and useful answer.

## Changes in version 37

Stage Q7. A ninth source card, `gem15.yaml`: Google's GEM-15 elevation models, version 1.1, kind `static`, licence
`cc-by-4.0`, no `delay_hours`. No code changes: the card loads under the rules of version 34. Tests and texts that count
eight packaged source cards count nine.

## Changes in version 38

Stage Q8: fixes from an outside audit of the whole package. Where this section disagrees with earlier text, this section holds.
Every item needs a test that fails without it. `total_ceiling` is 8761.

### ledger.py: the same-study exception needs the predictions fixed first

Version 35 let a second contract of a study be tuned after the first one's truth look and still count as unseen. A truth look at
line `i` by another contract of the same study is now left out of `clusters_seen_before` only when ALL of these hold:
1. this contract's declare line stands before `i` (as before);
2. every contract of the study declared before `i`, this one included, has the same `inference.family_size`, and their number is
   at most it;
3. before `i` this contract has at least one look with no truth, all its looks before `i` with no truth carry one and the same
   `predictions_digest`, and that digest is the one of the look being judged.
Otherwise the look counts, as it did before version 35. Nothing else in `exposure` changes. A bundle whose ledger has no look
without truth therefore recomputes the exposure it was written with.

### contract.py

- `MAX_ALPHA = 0.10`. `Inference` refuses `alpha` above it: `alpha (<alpha>) is above the largest allowed (0.1)`.
- A prior-work `part` or `note` holding a character for which `str.isprintable()` is false is refused.

### predictions.py and enrolment.py: a row limit

`MAX_ROWS = 5_000_000` in predictions.py. `read_predictions`, `read_truth` and the enrolment reader read the row count from the
Parquet footer, before any column, and raise the module's usual error for a file with more. Replay of a bundle goes through the
same readers. Tests patch the constant down; they write no large file.

### bundle.py, ledger.py, contract.py: nesting

A `RecursionError` from parsing JSON is handled wherever the same call's `JSONDecodeError` or `ValueError` is. No traceback
reaches the command line from a bundle, ledger or contract of a hundred thousand opening brackets.

### policy.py, steps.py: limits that were stated and not applied

- `check-run` and `evaluate` (steps.py, so both surfaces) call `check_spend(record.cost, policy)`. The refusal comes before any
  ledger line is written.
- Opening a session refuses with `PolicyError` a `register_dir` or `studies_file` that resolves to the workspace root or inside it.
- `canary` and `report` refuse an output place that is the ledger, attempts or candidates file in steps.py, so that the MCP
  tools refuse it as the command line does.
- The `check-report` answer gains `bundle_levels`: each bundle given, with the receipt level reached.

### telemetry.py and candidates.py: appends stay in the workspace

Both logs are opened with `os.open` and `O_WRONLY | O_APPEND | O_CREAT | O_NOFOLLOW`, mode `0o600`. Failure to write an attempt is
treated as today; `propose` on a linked candidates file is refused.

### priorwork.py

An entry whose last segment is `index` or `log` is `P-ENTRY`.

### netguard.py

`check_address` refuses every IPv6 address outside `2000::/3`, and inside it `2001::/23`, `2001:db8::/32`, `2002::/16` and
`3fff::/20`; IPv4 `192.88.99.0/24` is refused. An IPv4-mapped address is judged as its IPv4 address, as before.

### cli.py

`anchor OUT` and `questions OUT` create the file and refuse one that exists, with one exception: `anchor` replaces a file that parses
as an anchor statement.

### report.py: numbers the check missed

These are findings when no claim backs them: a number inside Markdown emphasis (`_0.4242_`, `__99.9__`, `*0.5*`); a number followed
directly by letters when it has a decimal point or the letters begin with `percent`, `point` or `pct` (`77percent`, `0.777points`);
a number with a decimal point after a letter and a hyphen (`RMSE-0.777`); digits grouped by underscores standing alone (`1_000`).
These stay free of findings: `run_12`, `sun_vs_blind_2`, `gem15`, `v1.1`, `10-h`, `f042`, dates, and everything the check passes
today in the repository's own generated reports.

### tools/telemetry_page.py

- Every cell that comes from a file is escaped, whatever its type. Output for a well-formed workspace is unchanged, byte for byte.
- A line that is not an object with the expected keys and types is skipped; the page states `N unreadable line(s) skipped` for that
  workspace. No input file ends the `--watch` loop.

### Documents

- AGENTS.md names the modules that exist: `honua_fire.netguard`, and the licence list where it is now.
- studies/dfmc_forecast README: the producer caps dewpoint at the air temperature. No change to `produce.py`.
- docs/SPEC.md as given with this version (the ledger's last lines, skewed shapes, `results.json` of a refused evaluation).

### Tests that could not fail

1. `decide`: defined clusters below `min_clusters`, defined plus undefined at or above it, undefined within the allowance: refused,
   with the floor as the only reason.
2. `check_design`: a declared shape whose simulated rate lies between the limit and one and a half times it (`left_skewed`, 200
   clusters) is `FAIL`.
3. bundle.py: the per-member cap, the cap on the sum, and "more bytes than stated" each asserted by their own message.

## Changes in version 39

Stage Q8b. Version 38 asks an agent to enter every contract's predictions before any truth is read. For a hindcast contract that
step wrote its ledger line and then failed with a `ValueError`. This version makes it a proper step.

- steps.py `evaluate`, with no truth and a contract whose timing mode is hindcast: the same reading, spend check, run checks and
  `look` line as always; then no comparison, no claim and no `result` line. It returns an `Outcome` with the contract digest, the
  checks, `claim=None` and `in_ledger=True`. The exit code follows the checks, as for every step. With a forecast contract, or with
  truth, nothing changes.
- cli.py and mcp.py: the answer is the outcome as it is; no new text.
- Evaluating the same contract later with truth works as always, and a bundle holds the whole ledger, the extra look included.
- report.py: a licence name is not a result. A number with a decimal point after a letter and a hyphen is no finding when the
  letters before the hyphen are, in any case, `apache`, `by`, `sa`, `nc`, `nd`, `gpl`, `lgpl`, `agpl`, `mpl`, `epl`, `cecill` or `bsd`:
  `Apache-2.0`, `CC-BY-4.0`, `cc-by-nc-nd-4.0`, `MPL-2.0` are clean. `RMSE-0.777` stays a finding. Change the test that version 38
  altered back to what it asserted before.
- Tests: the order of version 38's skill text on a hindcast study of two contracts, through the command line: two looks without truth
  (exit 0, no claim, two `look` lines), two with truth (verdicts, nothing seen before), then bundle and replay of both at
  `L2_RECOMPUTED`. The same first step through MCP.
