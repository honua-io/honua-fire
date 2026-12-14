---
name: honua-fire-audit
description: "Use when an agent must audit, reproduce, verify, replay, compare, or summarize wildfire modeling claims with honua-fire using offline evidence bundles, L1-L5 evidence levels, and strict ClaimState rules without hallucinating metrics or bypassing guardrails."
---

# honua-fire Claim Audit and Offline Reproduction

Audit whether a wildfire modeling claim survives an independent, offline check. Report only what the evidence bundle, replay receipt, and `claims.json` actually support. Never tune parameters to match historical numbers, never smooth over negative findings, and never upgrade an integrity check into a claim of scientific skill.

## 1. Run the Canonical Offline Audit Workflow

All commands support `--json` for machine-readable output and run locally with zero cloud spend and zero network access during evaluation, verification, and replay:

```bash
# 1. Freeze the offline inventory (relative paths, SHA-256 digests, evidence ceilings, missing-input gaps)
uv run honua-fire inventory --root "$FIRE_ARCHIVE" --suite california --out runs/inventory.json --json

# 2. Prove the checks work on paired fault + clean control challenge fixtures
uv run honua-fire challenge --suite california --offline --out runs/challenges --json

# 3. Run all eligible study arms offline against the frozen inventory
uv run honua-fire run --suite california --inventory runs/inventory.json --offline --out runs/ca --json

# 4. Verify a .firebundle offline (manifest completeness, SHA-256 digests, metric & claim recomputation)
uv run honua-fire verify demos/triage_mini.firebundle --json

# 5. Replay using a locally installed, registered adapter (writes a separate immutable receipt; never mutates input)
uv run honua-fire replay demos/triage_mini.firebundle --mode cached-inputs --offline --json

# 6. Compare two bundles only when their immutable EvaluationContract digests match
uv run honua-fire compare runs/ca/e1_candidate.firebundle runs/ca/e1_baseline.firebundle --json

# 7. Join the frozen inventory with all outcomes into a suite report and coverage matrix
uv run honua-fire summarize-suite runs/ca --inventory runs/inventory.json --out runs/report --json
```

Execution rules:
- Treat machine-readable outcomes distinctly: **successful evaluation** (including a valid `INCONCLUSIVE`), **blocked evaluation**, **comparison mismatch**, **integrity failure**, **replay divergence**, and **runtime error**.
- A `challenge` passes **only** when the intended fault is caught for the intended reason AND its paired clean control passes.
- `compare` must refuse mismatched `EvaluationContract` digests and report field-level differences; never force a comparison across changed cohorts, protocols, cutoffs, or comparators.
- Never mutate a submitted `.firebundle` and never execute code embedded inside a received bundle. `replay` always saves a separate receipt bound to the original bundle digest.

## 2. Enforce Strict `L1`–`L5` Evidence Levels

Report the achieved evidence level per arm alongside the actor and receipt for each attempt. Use **only** `honua-fire`'s `L1`–`L5` scale (never borrow FireBench's private `VL-*` badges). Never inflate the level beyond the retrieved bytes and executed stages:

| Level | Enum Name | What the Reviewer Actually Did | Minimum Required Evidence |
|---|---|---|---|
| `L1` | `L1_INTEGRITY` | Checked archive files against a manifest | File sizes and SHA-256 digests. Record separately whether a trusted external digest or signature exists. |
| `L2` | `L2_METRIC_REPLAY` | Recomputed paired metrics, intervals, and conclusions | Aligned truth, predictions, baseline, unit IDs, weights, folds, and scoring rules at required resolution. |
| `L3` | `L3_MODEL_REPLAY` | Refit the model and regenerated predictions | `L2` plus cached features, training labels, calibration inputs, pinned code, and environment lock. |
| `L4` | `L4_PIPELINE_REPLAY` | Rebuilt features from original versioned sources | `L3` plus source snapshots, preprocessing code, and temporal availability evidence. |
| `L5` | `L5_INDEPENDENT_REPLICATION` | An external team independently reconstructed and tested the finding | Separate protocol, inputs, implementation, results, reviewer identity, and discrepancies linked to original evidence. |

Strict level ceilings and anti-self-certification rules:
- An internally consistent archive (`L1` / `INTACT`) does **not** authenticate its author or validate its science.
- An external team re-running `L2` metric replay remains `L2` (`L2_METRIC_REPLAY`), never `L5`.
- Archived predictions without feature vectors (for example, archived Clay scores without Clay feature vectors) cap at `L2_METRIC_REPLAY` — never claim `L3` (`L3_MODEL_REPLAY`) without retrievable features and refitting.
- **Zero self-certification:** the same author or agent must never declare "ALL PASS", toggle an "independent" flag on an author replay, or label an AI self-review an "External Adversarial Review". Keep independent validation (`L5`) explicitly pending until external evidence exists.
- A results JSON alone supports at most an attributed historical summary — never count historical summary imports as reruns.
- A SHA-256 hash without retrievable bytes cannot advance the level; archived feature matrices support claims only from that boundary onward.

## 3. Inspect Check Families (`G1`–`G6`) and Concrete Research Pitfalls

Every study uses a versioned applicability matrix across six check families, distinguishing `PASS`, `FAIL`, `NOT_RUN`, and `NOT_APPLICABLE` (every omission requires a reason; a `FAIL` or missing required check blocks the dependent claim):

- **`G1` Inputs (radiometry, NetCDF, scaling, sensors, rights):**
  - Check Sentinel-2 PB04+ `earthsearch:boa_offset_applied` before applying `-1000` DN BOA correction (never double-subtract).
  - Verify `LANDFIRE CH / 10` decimeter canopy-height scaling, `GDAL_NETCDF_BOTTOMUP=NO` axis orientation, and HRRR Lambert Conformal Conic (LCC) grid-to-earth wind rotation.
  - Enforce station sensor QC and exclusion sensitivity (for example, stuck-zero `PPEC1`, spiking `BVRC1`, and mislocated `MBUC1`).
- **`G2` Physics (units, stencils, spread diagnostics):**
  - Pin independently sourced Behave/Anderson/FireBench golden values with explicit units (`mph` vs `m/s` Finney speed-unit check) and test 0/90/180/270-degree wind rotations to catch swapped N-S upwind stencils.
  - Always report absolute spread-area ratios alongside Dice — never hide an `8.69x` area explosion behind a relative Dice delta.
- **`G3` Availability (chronology, fold coverage, temporal clock):**
  - Enforce fold-local chronology (`source_year < target_year`, preventing future-year leakage that previously inflated Clay gain by 72%), incident separation, and spatial station buffers (e.g., 25 km).
  - Flag single-fire training folds (such as Camp-2018-only folds via `min_prior_incidents`).
  - Keep `archive_verified`, `modelled_latency`, and `unknown` availability modes distinct.
- **`G4` Leakage (conformal & calibration canary):**
  - Run the held-out label perturbation canary before all fitted/calibration stages (for example, the Mosquito calibration audit). Any change in held-out thresholds or `auto_clear` decisions **must trigger `LABEL_LEAKAGE_DETECTED`**, even when held-out scores are bit-exact identical.
- **`G5` Comparison (comparator identity, protocol separation, evaluation ledger):**
  - Reject weak or unmatched comparators: never compare forward models against non-forward baselines, GOES against 1-day-lagged daily GridMET instead of hourly HRRR, or ensembles against hard binary masks instead of a 1 km blurred deterministic baseline.
  - Never mix Protocol A (LOEO) vs Protocol B (prior-year + 25 km), `f00` analysis vs `f01` forecast, `HGBR` vs `Ridge`, retrospective clear-scene top-20% vs operational Day `+3/+7/+14/+30` fixed-count budgets, or 38-fire vs 24-fire cohorts.
  - Check the append-only local evaluation ledger for repeated looks at the same cohort (e.g., repeated looks at the 39-fire cohort) and display known prior looks.
- **`G6` Interpretation (domain placebos, subgroups, typed metrics):**
  - Require valid domain placebos: seeded **whole-day trajectory-preserving** continuous temporal shuffle (never an hourly-fallback step-jump shuffle), `+100 m` spatial shift for localization, and `180 deg` rotated + uniform-collar controls for active-front spread.
  - Reject subgroup claims contradicted by the study's own interaction test (for example, claiming a coastal lift across 5/12 episodes when the interaction test contradicts it).

## 4. Quote `claims.json` Verbatim and Apply Exact `ClaimState` Rules

Always generate reviewer prose directly from `claims.json` and quote its exact fields verbatim: `claim_id`, `state` (`ClaimState`), `contract_digest`, `evidence_level`, `run_id`, comparator, effect estimate in native units, confidence/equivalence interval, denominators, and blocking/caveat text.

Claims are evaluated in strict order under the seven canonical `ClaimState` values:

1. `INVALID_EVALUATION` — A required check failed or the declared protocol was violated. Preserve the diagnostic and do not salvage a positive headline from the invalid run.
2. `FORECAST_NO_TRUTH` — A valid prospective scenario has no observed outcome. No skill verdict is available.
3. `INSUFFICIENT_EVIDENCE` — A required input, check, comparator, or replay level is unavailable.
4. `PRACTICALLY_EQUIVALENT` — A prespecified equivalence test passed within a justified decision margin. Publish both the margin and the interval.
5. `SUPERIOR` or `INFERIOR` — The appropriate interval lies wholly above the positive decision threshold or below its negative counterpart (use zero only for a declared directional comparison).
6. `INCONCLUSIVE` — A valid comparison cannot resolve the question (for example, an interval crossing zero).

Non-negotiable interpretation and prose rules:
- **Never call `INCONCLUSIVE` a "tie", "parity", "no difference", "beats", or "equivalence".** Never infer equivalence from overlapping intervals or a zero-crossing confidence interval.
- **Never generalize statewide from `n=2` incidents** (for example, Eaton <-> Palisades sharing imagery supports descriptive transfer reporting only, regardless of roof count).
- **Never call `INTACT` "verified" on forecasts** (or on any bundle). `INTACT` means bytes match the manifest (`L1_INTEGRITY`); on a prospective forecast (`FORECAST_NO_TRUTH`) there is no observed truth and zero verified skill.
- **Keep `FOR` and `FNR` separate, keep pooled and equal-incident/equal-episode aggregations separate, and preserve zero denominators:**
  - `FOR` (False Omission Rate) = `FN / (FN + TN)` among auto-cleared structures.
  - `FNR` (False Negative Rate) = `FN / (FN + TP)` among destroyed structures.
  - When a denominator is zero, report the rate as `None` / undefined — never coerce `0/0` to `0.0`.
- **Prevent prose drift from evidence:** never reuse stale summaries from an earlier wave, never leak opaque internal codenames (`Arm D`, `Attack F`) into external reports, say **structures** (not "homes") unless the dataset strictly filters single-family residences, and keep exploratory/historical wording even for favorable results. No operational certification or incident-response recommendations.

## 5. Preserve Negative Results, Missing Arms, and Discrepancies

- **Historical numbers are audit references, never tuning targets.** If recomputed results diverge from historical reports, preserve both runs, record both in the discrepancy table, and isolate the first divergent input, fold, prediction, metric, or claim.
- **Never hide missing arms or unavailable inputs.** In `summarize-suite`, every planned arm from `inventory.json` must appear exactly once per protocol and cutoff. Missing prerequisites (such as absent day-specific `data/causal_chips/` or omitted Clay feature vectors) must surface as `INSUFFICIENT_EVIDENCE` or unavailable refit — never substitute retrospective clear-scene chips or silently drop the arm.
- **Keep intentional challenge failures separate** from scientific suite totals, and always include the bundle's "What this does not show" limitations and discrepancy table in reviewer summaries.

## Anti-patterns

- **Hallucinating or paraphrasing `claims.json` metrics**, reusing stale one-wave-behind summaries, using internal codenames (`Arm D`, `Attack F`), or calling structures "homes".
- **Calling `INCONCLUSIVE` (CI crossing 0) "beats", "ties", or "practically equivalent"**, generalizing from `n=2` Eaton/Palisades incidents, or hyping a subgroup claim contradicted by the study's own interaction test (e.g., coastal 5/12 episodes).
- **Calling an `INTACT` bundle or `FORECAST_NO_TRUTH` run "verified"**, or conflating `L1_INTEGRITY` file checksums with scientific validity or forecast skill.
- **Self-certifying ("ALL PASS")**, labeling an AI review "External Adversarial Review", labeling an author replay `L5_INDEPENDENT_REPLICATION`, claiming `L3` without feature vectors, or borrowing FireBench's private `VL-*` badges.
- **Ignoring Mosquito-style calibration leakage** (where held-out `auto_clear` decisions flip while scores stay identical), future-year leakage (`source_year >= target_year`), or Camp-2018-only 1-fire folds.
- **Accepting weak/unmatched comparators** (forward vs non-forward, GOES vs lagged GridMET instead of hourly HRRR, ensembles vs hard binary masks instead of 1 km blurred deterministic), broken placebos (hourly-fallback step-jump shuffle, missing `180 deg` rotated control), or hidden `8.69x` area explosions behind Dice deltas.
- **Swapping `FOR` and `FNR`**, swapping pooled vs equal-incident/equal-episode metrics, coercing zero denominators to `0.0` instead of `None`, or substituting retrospective chips for missing `data/causal_chips/`.
- **Mutating a received `.firebundle`**, running network calls during `verify`/`replay`, or executing code embedded inside an untrusted bundle.
