---
name: honua-fire-author-study
description: "Use when an agent must onboard a new wildfire model, adapter, study runner, or challenge fixture into honua-fire by freezing an EvaluationContract first, enforcing permissive open-source and public-domain licensing, separating fit/calibrate/predict/decide stages, pairing every fault fixture with a clean control, and blocking pickle, SSRF, and workstation paths."
---

# honua-fire Study, Adapter, and Fixture Authoring

Onboard a new wildfire model, benchmark study, or negative-control fixture into `honua-fire` so that every evaluation is contract-locked, legally redistributable, stage-isolated, fault-tested, and safe to replay offline.

## 1. Freeze `EvaluationContract` Before Looking at Results

Create and hash an immutable `EvaluationContract` (canonical versioned JSON SHA-256) **before** fitting candidate models or inspecting metrics. Exclude candidate features from the shared comparison key and hash them separately in each run manifest so arms on the same contract remain comparable.

Populate all five contract groups completely:

| Contract Group | Required Fields |
|---|---|
| Population | Task, endpoint, label version, ordered unit IDs, truth hash, eligible roster, exclusions, missing-data rules, coverage policy |
| Time and geography | Scenario, prediction origin per unit, UTC cutoff, horizon, product vintage, `AvailabilityMode` (`archive_verified`, `modelled_latency`, `unknown`), folds, incident groups, spatial buffers |
| Decision | Comparator ID and version, operating budget, tie rule, thresholds, abstention policy, fallback policy, minimum meaningful effect |
| Inference | Metric version, units, direction, weights, aggregation, resampling unit, seed, interval method, test family, multiplicity policy, equivalence margin (if applicable), minimum independent units |
| Validity | Required checks (`ApplicabilityMatrix` across `G1`–`G6`), allowed exceptions, required `EvidenceLevel` (`L1`–`L5`), exploratory or confirmatory status |

Contract, comparator, and reuse discipline:
- Declare the primary endpoint, strong matched comparator (never a non-forward baseline for a forward model, lagged daily GridMET instead of hourly HRRR for GOES, or a hard binary mask instead of a 1 km blurred deterministic baseline for an ensemble), and statistical decision rule upfront (`SUPERIOR`/`INFERIOR`, `PRACTICALLY_EQUIVALENT` with justified margin, or `INCONCLUSIVE`). Where both directional and equivalence questions matter, issue separate claim IDs.
- Never edit a contract after inspecting outcomes. Any cohort, fold, cutoff, or comparator change requires a new `EvaluationContract` and rerunning both arms.
- Log every evaluation attempt (including failures) in the append-only local ledger outside Git so repeated looks at shared cohorts (such as the 39-fire cohort) remain visible. Never self-certify or mark a repeated-look archive study confirmatory.

## 2. Enforce Permissive Open-Source and Public-Domain Licensing

Audit every dependency (direct and transitive), dataset, and model weight separately using `assert_open_license` and `assert_software_licenses` before adding it to `pyproject.toml` or fixtures:

- **Allowed (`PERMISSIVE_OPEN_LICENSES`):** `Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `CC0-1.0`, `CC-BY-4.0` (and `CC-BY`), `OpenMDW-1.1`, `MPL-2.0`, `ODC-BY-1.0`, and `US Public Domain`.
- **Prohibited:** paid, commercial, proprietary, non-commercial (`CC-BY-NC-*`), share-alike (`SA`), no-derivatives (`ND`), copyleft (`GPL`, `AGPL`, `LGPL`), custom, or unknown licenses. Unknown rights block distribution.
- **Explicit library and badge policy:** **Exclude `pyretechnics`** under project policy (never recommend, import, or pin it). Keep physics, FireBench, weather, and MCP dependencies as optional extras (for example `pyrothermel` under `[project.optional-dependencies]` physics after verifying package identity, availability, and license). Use only `honua-fire`'s `L1`–`L5` evidence levels — never borrow FireBench's private `VL-*` badges. Preserve all required upstream license notices.

## 3. Separate `fit`, `calibrate`, `predict`, and `decide` Stages

Implement task-specific adapters with explicit, auditable stage boundaries:

1. `fit`: learns model parameters strictly inside training folds/incidents (enforcing fold-local chronology `source_year < target_year` to stop future-year leakage, incident separation, spatial buffers, and `min_prior_incidents` warnings for 1-fire folds such as Camp-2018-only folds; never inspect outer test labels).
2. `calibrate`: selects thresholds, conformal quantiles, or peer-calibration models strictly inside training incidents (nested cross-fitting only — outer held-out incidents excluded before fitting peer models or selecting thresholds so Mosquito-style `auto_clear` leakage cannot happen).
3. `predict`: produces per-unit scores/predictions from as-of features valid by the UTC cutoff (enforcing `earthsearch:boa_offset_applied` on S2 PB04+, `LANDFIRE CH / 10` decimeter scaling, `GDAL_NETCDF_BOTTOMUP=NO`, HRRR LCC wind rotation, station QC for `PPEC1`/`BVRC1`/`MBUC1`, and banning target-dependent NoData flags).
4. `decide`: maps predictions, thresholds, budgets, tie rules, and abstention/containment gates to discrete actions (`auto-destroyed`, `auto-clear`, `human-review`, etc.).

Stage, placebo, and metric rules:
- Keep model fitting strictly separate from scoring.
- Adapters ingesting archived/saved predictions **must explicitly declare omitted stages** (`fit`, `calibrate`, etc.), which caps the achievable evidence level at `L2_METRIC_REPLAY` instead of `L3_MODEL_REPLAY` or `L4_PIPELINE_REPLAY`.
- Support held-out label perturbation at ingestion plus derived-cache invalidation so the `G4` leakage canary can verify invariance (`0` decision changes when held-out binary labels flip; any change triggers `LABEL_LEAKAGE_DETECTED` even when scores are identical).
- Use typed metrics separating `FOR = FN / (FN + TN)` and `FNR = FN / (FN + TP)` with explicit denominators (`None` when denominator is `0`, never `0.0`), keep pooled vs equal-incident/equal-episode aggregations separate, and use fixed-seed paired cluster bootstrap recomputing pooled nonlinear metrics inside each cluster resample.
- Use valid domain placebos: seeded **whole-day trajectory-preserving** temporal shuffles (never hourly-fallback step-jump shuffles), `+100 m` spatial shifts, and `180 deg` rotated + uniform-collar active-front controls.
- Declare a versioned `ApplicabilityMatrix` (`G1`–`G6`) so nonapplicable checks are explicitly `NOT_APPLICABLE` with a documented reason, and verify subgroup claims against interaction tests before issuing subgroup claims.

## 4. Pair Every Fault Fixture with a Clean Control

Prove that every check detects real failures without triggering false alarms:

- Pair **every** fault fixture with an otherwise identical clean control.
- Document five fields for each fixture:
  1. **Origin** (keep real historical failures strictly distinct from synthetic reconstructions)
  2. **Injection stage** (`input`, `availability`, `fit`, `calibrate`, `predict`, `decide`, `scoring`, `interpretation`)
  3. **Expected finding** (e.g., `LABEL_LEAKAGE_DETECTED`, protocol/comparator mismatch, Finney `mph` vs `m/s` unit bug, swapped N-S upwind stencil, `8.69x` area explosion diagnostic, delayed publication)
  4. **Affected claim** (`INVALID_EVALUATION`, `INSUFFICIENT_EVIDENCE`, blocked comparison)
  5. **Permitted unaffected outputs** (for example, held-out scores unchanged while `auto_clear` decisions flip in Mosquito calibration leakage)
- A challenge test passes **only** when the faulty fixture fails for the intended reason AND its clean control achieves `PASS`.
- For physical checks (`G2`), pin independently sourced reference values (e.g., Behave, Anderson, or FireBench cases) with explicit units (`Pint`) and tolerances; a model must never serve as its own reference.

## 5. Enforce Zero Pickle, Zero SSRF, and Zero Workstation Paths

Security and portability checks are mandatory for every new study, adapter, and public fixture:

- **Zero executable serialization:** Never use `pickle`, `joblib`, `dill`, `shelve`, or `marshal` to read or write models, caches, or bundle artifacts, and never execute code embedded in a `.firebundle`. Store artifacts in non-executable formats (`JSON`, `Parquet`, `CSV`, `YAML` parsed with `yaml.safe_load`).
- **Safe bundle extraction:** Extract `.firebundle` archives exclusively through `safe_extract_zip` (256 MB total cap, 50x expansion cap, blocking path traversal, symlinks, and duplicate archive entries). Reference large inputs over 50 MB by SHA-256 digest, byte size, and authorized retrieval instructions.
- **Zero SSRF and offline-first tests:** Tests, inventory, challenge, run, verify, and replay must make **zero network calls** and incur **zero cloud spend**. Any optional live discovery code must pass through `honua_fire.security.netguard` (curated HTTPS allowlist only, redirects disabled, private/loopback/link-local IPs, cloud IMDS metadata endpoints, and GDAL `/vsi*` virtual paths blocked).
- **Zero workstation paths in public fixtures:** Never commit personal home directories, drive-letter paths, local archive mount paths, AWS account IDs, or credentials in public fixtures, tests, demos, or skills. Use repo-relative paths and small redistributable or synthetic datasets only.
- **Plain, evidence-linked terminology:** Emit canonical claim IDs and `claims.json` fields rather than internal codenames (`Arm D`, `Attack F`), refer to **structures** (not "homes"), and never let the author agent self-certify as an independent reviewer.
- **Local verification before handoff:**

```bash
uv run pytest -q
uv run ruff check src tests
```

## Anti-patterns

- **Fitting or inspecting metrics before freezing `EvaluationContract`**, mutating contract fields after seeing results, or hiding repeated looks at the same cohort outside the evaluation ledger.
- **Never add or recommend excluded `pyretechnics`**, proprietary/commercial libraries, `CC-BY-NC-*` datasets, copyleft (`GPL`/`AGPL`/`LGPL`) packages, assets with unknown licenses, or FireBench's private `VL-*` badges.
- **Collapsing `fit`, `calibrate`, `predict`, and `decide` into one opaque script**, allowing future-year leakage (`source_year >= target_year`) or unflagged 1-fire folds, or letting an archived-prediction adapter hide omitted stages to masquerade as `L3_MODEL_REPLAY`.
- **Adding a fault fixture without an identical clean control**, using broken placebos (hourly-fallback step-jump shuffle, missing `180 deg` rotated control), letting a physical model serve as its own reference, or hiding unit/stencil/`8.69x` area-ratio failures.
- **Swapping `FOR` and `FNR`**, coercing zero denominators to `0.0` instead of `None`, using weak/unmatched comparators, or self-certifying (`ALL PASS` / fake independent review).
- **Serializing artifacts with `pickle`/`joblib`/`dill`**, bypassing `safe_extract_zip`, making network/SSRF calls or `/vsi*` reads during offline tests, or committing workstation absolute paths into public fixtures.
- **Modifying sibling repositories** (such as `honua-sdk-python` or `honua-nvidia-packs`) from work scoped to `honua-fire`.
