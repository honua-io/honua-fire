# honua-fire interface, stages 2 and 3a

Standard file, owned by the outside checker. Commit unchanged. `docs/SPEC.md` says why; this file says what to build.
Version 2. Text marked **(v2)** is new or changed since version 1. The last section lists every change.

It lists every public name of the modules built so far. Each module sets `__all__` to exactly the names listed for it.
`tests/standard/test_api.py` checks this, and the values of the public constants. Everything else starts with an underscore.

Common rules:

- Every refusal raises `ValueError` or a subclass. Nothing returns a default in place of a refusal.
- **(v2)** A value of the wrong kind is refused like any other bad value: text or a boolean where a number is expected, a number or text where a boolean is expected, one string where a sequence is expected.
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
def read_document(path: Path) -> str        # (v2)
def load_contract(path: Path) -> Contract
```

- `canonical_json(value)` equals `json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)`.
- `sha256_hex` hashes text as UTF-8 and returns lower-case hex.
- `min_clusters_floor` is the smallest n with `2 ** (1 - n) <= alpha / family_size`. It refuses an alpha that is not strictly between 0 and 1 and a family size below 1.
- `cluster_digest(ids)` is `sha256_hex(canonical_json(sorted(set(ids))))`.
- `diff` maps a dotted field path such as `"inference.alpha"` to the pair (own value, other value), for every leaf that differs. A list counts as one leaf. Equal contracts give `{}`. **(v2)** The values are those of `model_dump(mode="json")`. An argument that is not a `Contract` is refused.
- **(v2)** `read_document` reads a `.json`, `.yaml` or `.yml` file as UTF-8 and returns its content as canonical JSON text. The ending is compared without regard to case; any other ending is refused. It refuses a file in which a mapping gives the same key twice, at any depth; a YAML file holding more than one document; a key that is not text; and a value JSON cannot express, such as a date or NaN. Every file this package reads as JSON or YAML goes through this function. In a YAML file a date or a time is therefore written as quoted text.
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
- `paired_t_interval(d, level)`: mean ± t(n − 1, 1 − (1 − level) / 2) × s / √n, with s the sample standard deviation (n − 1 in the divisor). Needs at least two finite values and a level strictly between 0 and 1. Equal values give a zero-width interval.
- `percentile_bootstrap_interval`, exactly this algorithm: `rng = numpy.random.default_rng(seed)`; `index = rng.integers(0, n, size=(n_resamples, n))`; `means = d[index].mean(axis=1)`; `low, high = numpy.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])`. Same refusals as the t-interval.
- `sign_flip_p_value(d)`, two-sided. Let `S = sum(d)` and `tol = 1e-12 * max(1.0, abs(S))`. With at most `SIGN_FLIP_EXACT_MAX` values: the share of all 2^n sign choices whose absolute sum is at least `abs(S) - tol`, returned with `True`. With more: `rng = numpy.random.default_rng(SIGN_FLIP_SEED)`; `signs = rng.choice([-1.0, 1.0], size=(SIGN_FLIP_RESAMPLES, n))`; `count` of rows with `abs(signs @ d) >= abs(S) - tol`; the value is `(1 + count) / (1 + SIGN_FLIP_RESAMPLES)`, returned with `False`. Needs at least one finite value.
- `compare` aligns the contract's two arms with the truth, computes the metric per cluster and arm, and fills a `Comparison`. A cluster is undefined when either arm's value is `None`. The worst cluster has the smallest difference; equal differences go to the smaller id. The leave-one-out pair is the lowest and highest mean obtained by removing one defined cluster at a time.
- `compare` refuses when the unit or cluster namespaces differ from the contract's, when the `units` text differs from `contract.metric.units`, and when `cluster_digest` of the clusters in the data differs from `contract.split.scored_clusters_digest`. A contract fixes which clusters are scored; data with one cluster added or dropped is not that test.
- **(v2)** `Comparison.synthetic` is `Aligned.synthetic`. The contract's own `synthetic` flag is applied by `build_claim`.
- **(v2)** `Interval` refuses a `low` above `high` and a level that is not strictly between 0 and 1.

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

`decide` returns the verdict and the reasons for it. Under step 1 the reasons name every failed check; under step 3 they name every required check that is absent or not run, and state every other gap. `Claim.reasons` holds those, followed by the reasons a result is exploratory. **(v2)** Reasons about checks follow the order of `REQUIRED_CHECKS`. Under steps 4 to 6 there is exactly one reason, a sentence stating the comparison that decided. `decide` applies SPEC section 5 in this order:

1. Any check with status `FAIL`, exempted or not: `INVALID_EVALUATION`.
2. `truth_available` is false: `FORECAST_NO_TRUTH`.
3. A required check is absent or `NOT_RUN`; `comparison.n_clusters` is below `contract.inference.min_clusters`; there are more undefined clusters than allowed; or `comparison.interval` is `None`: `INSUFFICIENT_EVIDENCE`. Required means `REQUIRED_CHECKS` minus the contract's exemptions.
4. The rule is `equivalence` and `-bar < low` and `high < bar`: `PRACTICALLY_EQUIVALENT`.
5. `low > bar`: `SUPERIOR`. `high < -bar`: `INFERIOR`.
6. Otherwise `INCONCLUSIVE`.

`decide` refuses when the same check is given twice, when `truth_available` is true and there is no comparison, when it is false and there is one, when it is false under `hindcast` timing, and when `comparison.contract_digest` is not the digest of this contract. `build_claim` also refuses an empty `run_id`.
**(v2)** `Claim.checks` holds the given results in the order of `REQUIRED_CHECKS`, whatever order they were given in.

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

## run.py (what was planned and what was run; rules R2, R3, R4, R9) **(v2)**

```python
RUN_SCHEMA = "honua.fire.run.v1"

class Area(BaseModel):      west: float; south: float; east: float; north: float    # degrees, longitude from -180 to 180
class RunPlan(BaseModel):
    model_card: str | None              # id of the pretrained model's card; None when no pretrained model is used
    model_inputs: tuple[str, ...]       # ids of the sources fed to that model
    input_sources: tuple[str, ...]      # ids of every source the run reads, the model's inputs included
    variables: tuple[str, ...]          # output variables asked of the model
    area: Area | None
    lead_hours: tuple[int, ...]         # forecast lead times asked of the model
    valid_from: datetime; valid_to: datetime    # first and last scored time
class Fold(BaseModel):      scored: tuple[str, ...]; fitted_on: tuple[str, ...]     # cluster ids
class InputUse(BaseModel):  source: str; data_from: datetime; data_to: datetime; latest_offset_hours: float | None; digest: str
class Cost(BaseModel):      estimate_usd: float; cap_usd: float
class RunRecord(BaseModel):
    schema_version: Literal["honua.fire.run.v1"]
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

Refused:

1. `Area`: `west` above `east`, `south` above `north`, a longitude outside -180 to 180, a latitude outside -90 to 90.
2. `RunPlan`: `input_sources` is empty; `model_inputs` names a source that is not in `input_sources`; a lead hour is negative; `valid_to` is before `valid_from`.
3. `RunPlan`: `model_card` is `None` and `model_inputs`, `variables` or `lead_hours` is not empty. Or `model_card` is given and `model_inputs` is empty, `variables` is empty or `area` is `None`.
4. `Fold`: `scored` is empty. A cluster in both `scored` and `fitted_on` is not refused: reporting it is the job of the leak check of stage 3b.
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

1. `Citation`: `url` does not start with `https://`; `field`, `read_by` or `says` is empty or only spaces.
2. `SourceCard`: `name` or `publisher` is empty or only spaces; `delay_hours` is negative or not finite; a note is empty or only spaces.
3. `SourceCard`: a citation names a field other than `licence` and `delay_hours`; no citation names `licence`; `delay_hours` is given and no citation names it.

`load_source_cards()` reads the cards shipped in `src/honua_fire/data/source_cards/`. With a folder it reads that folder.
Every entry of the folder must be a file ending in `.yaml`; anything else is refused, and so is an empty folder.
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
- `PASS` otherwise. When the scored span overlaps `training` and `in_sample_ok` is true, the result carries the stamp `IN_SAMPLE` and the reason gives both days of that period. When the span overlaps `evaluated`, the reason says so and gives both days of that period. Days are in ISO form, and a period the span does not overlap is not named.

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
  3. for an input, `data_to` is later than the latest `issued_at` plus `latest_offset_hours`: the record contradicts itself.
- `NOT_RUN` when nothing fails and the record has no inputs, an input has no `latest_offset_hours`, an input's source has no card, or that card has no `delay_hours`.
- `PASS` otherwise.

The reason lists every finding of the status reported and names each source concerned.

## Data files **(v2)**

`src/honua_fire/data/model_cards/` and `src/honua_fire/data/source_cards/` hold the cards. They are standard files: commit them unchanged.
`tests/standard/scope.toml` lists each with its SHA-256, and `tests/standard/test_data.py` checks that the two folders hold exactly those files.
Each card was read from its publisher's pages by the outside checker on the day its citations give.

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
