# honua-fire specification: what counts as a fair test

Version 2, draft. Written by the outside checker. The owner accepted version 1 as a draft that may change; section 12 lists what changed.

MUST and MUST NOT mark requirements that a test enforces. Every rule names what it cannot catch.

## 1. Purpose

An AI agent does fire-science research with NVIDIA models. This package decides what that agent may claim.
It does not make a model better. It makes the claim about a model trustworthy, or it refuses to make one.

## 2. Terms

| Term | Meaning |
|---|---|
| Unit | One scored thing: a station-hour, a structure. Has a `unit_id`. |
| Cluster | A group of units that are not independent of each other: a fire, a station, an episode. Has a `cluster_id`. Clusters are the independent replicates. |
| Arm | One model or baseline that predicts every unit. A comparison has a candidate arm and a baseline arm. |
| Contract | The frozen question (section 6.1). |
| Look | Any comparison of predictions with held-out truth. |
| Check | A named test with status `PASS`, `FAIL`, `NOT_RUN` or `NOT_APPLICABLE`. The last two MUST carry a reason. |
| Verdict | One of seven claim states, computed by rule (section 5). |
| Stamp | A label that travels with a verdict: `EXPLORATORY` or `CONFIRMATORY`, and where they apply `SYNTHETIC`, `HINDCAST`, `IN_SAMPLE`, `NO_LEAK_TEST`. |
| Bundle | One file holding everything needed to recompute a verdict (section 6.6). |

Identifiers: every `unit_id` and `cluster_id` is `<namespace>:<local id>`, for example `raws:KCASANTA12:2024-07-01T12Z`.
The namespace is declared in the contract. Stable identifiers are what lets the ledger recognise the same fire twice.

## 3. The six steps

| Step | Requires | Writes |
|---|---|---|
| 1 `declare` | A complete contract | A `declare` line in the ledger |
| 2 `check-fit` | The contract and a run plan | Check results for model fit and licences |
| 3 `run` | Inputs present | A PredictionSet and a RunRecord |
| 4 `evaluate` | A `declare` line for this contract earlier in the ledger | A `look` line before any number is computed, then a `result` line |
| 5 `bundle` | A result | A `.firebundle` |
| 6 `report` | A bundle | Text generated from the claim record |

A verdict is `CONFIRMATORY` only when all of these hold: the contract asked for it; its `declare` line comes before
its first look; no earlier ledger line, under any contract, names a cluster scored in this evaluation; no check is exempted.
Otherwise it is `EXPLORATORY` and the reason is printed. A second look under the same contract is exploratory.
A changed contract is a new contract with `supersedes` set.

## 4. Rules

### R1 Frozen question
- **Requirement.** A contract is immutable. Its digest is the SHA-256 of its canonical JSON. Evaluation MUST refuse a digest that has no `declare` line. The contract names the digest of an enrolment: the units that will be scored. Predictions and truth MUST cover exactly those units. Two results are compared only when their contract digests are equal; otherwise the field-level differences are shown.
- **Prevents.** Choosing the metric, the split, the bar or the scored rows after seeing results. A review of this project turned a worse result into a better one by leaving out half of the station-hours under one unchanged contract.
- **Tested by.** Changing any field changes the digest. Evaluating an undeclared contract fails.
- **Cannot catch.** A question frozen after a look taken outside this tool.

### R2 Fit for the question
- **Requirement.** Each pretrained model has a model card (section 6.7). `check-fit` MUST fail when the model lacks a requested output variable, when an input source differs from the one it was trained on, when the area or lead time is outside its range, or when a licence is not allowed. When any scored time falls inside the model's training period the check fails unless the contract sets `in_sample_ok`, and then the verdict carries `IN_SAMPLE`. `evaluate` repeats the check against what the RunRecord says was run.
- **Prevents.** Two real mistakes from this project: a plan to get humidity from NVIDIA's GEFS-to-HRRR CorrDiff model, which has no humidity output; and GFS data fed to a checkpoint trained on ERA5.
- **Tested by.** Both mistakes are refused. A card field without a source and read date fails loading.
- **Cannot catch.** An error in the model's own documentation. Cards are dated so stale ones are visible.

### R3 Time honesty
- **Requirement.** In `forecast` mode every prediction has an `issued_at` time, and every input declares the latest data time it used relative to issue. Each source card states its delivery delay. The check fails when data time plus delay is later than issue time. A fold that was fitted on labels states the time of the newest label it used, and the check fails when that is later than the fold's first forecast. In `hindcast` mode the check is `NOT_APPLICABLE` and the verdict carries `HINDCAST`. The enrolment gives each unit the time its prediction is for and the time by which its forecast must be issued. A second check, `time.per_unit`, fails when a prediction is for another time or, in `forecast` mode, was issued later than that.
- **Prevents.** Scoring a "forecast" that used data which only arrived later, such as next-day gridded weather. In this project, made-up timing records were labelled as checked against the archive.
- **Tested by.** A planted late input fails. A fold fitted on labels newer than its first forecast fails. The same run declared as a hindcast passes with the stamp.
- **Cannot catch.** A producer that mis-declares what it used. A label that was observed before the forecast and published after it: the record gives the time of the label, not the day it became available.

### R4 No leakage
- **Requirement.** A cluster MUST NOT be scored by a model fitted on that cluster's labels. The RunRecord lists, for every fold, the clusters scored and the clusters fitted on, and the check compares them. When a run fits anything on study labels the label test is also required. For every fold the tool issues copies of the truth in which only the labels of that fold's scored clusters are changed, once mirrored and once drawn from other rows. The producer runs again on each copy and once more on the unchanged truth, and the fold's predictions MUST be identical in every one of these runs. When the run on the unchanged truth already differs, the producer does not repeat itself and the test is `NOT_RUN`: it cannot tell a leak from noise. A changed truth is marked synthetic, so a verdict computed on it by mistake carries `SYNTHETIC`. A run that fits nothing says so and the label test is `NOT_APPLICABLE`.
- **Prevents.** A calibration step that quietly reads held-out labels. The earlier code had two leak detectors and missed 8 of 21 planted leaks.
- **Tested by.** A catalogue of planted leaks, `tests/standard/leak_catalogue.py`. Each is caught, or is listed here as out of reach with the reason. Clean pipelines pass. The test writes the rates to `docs/generated/leak_catalogue.json`.
- **Cannot catch.** Leakage inside a pretrained model's own training data (R2 covers the stated training period only). A feature copied from the label before the data reached the producer: changing the label does not change the feature. The same row under another id in a training cluster: its label is not changed with the scored one. A value tuned on scored labels in an earlier run and kept outside the run: the reruns read the kept value. A producer that ignores the labels it is given. A record that says nothing was fitted when something was. A choice made with scored labels that neither changed truth flips: the catalogue gives the rate for one such case.

### R5 Honest statistics
- **Requirement.** Section 7. One estimand, one deciding interval, a bar set in advance, a floor on the number of clusters, and a declared shape of the cluster differences under which the planned test holds its error rate.
- **Prevents.** Treating thousands of rows from a few fires as thousands of independent results, and intervals that are too narrow. In this project's fuel-moisture study the earlier bootstrap put the satellite add-on's gain at 0.02 to 0.17 points, a win. The interval required here gives −0.005 to 0.17, no verdict.
- **Tested by.** Known-answer tests, a simulation that measures how often the tool says "better" when nothing is better, and a contract that declares rare large losses, which MUST come out `INVALID_EVALUATION`.
- **Cannot catch.** Rare, very different clusters that the sample does not contain (section 11).

### R6 Verdict by rule
- **Requirement.** One function maps contract, checks and numbers to a verdict (section 5). Claim text is generated from the verdict. No other code path writes a verdict or a claim sentence.
- **Prevents.** A favourable label written by hand next to the numbers. In this project one script stamped its result as checked whatever the numbers were.
- **Tested by.** A truth table over every branch of the rule.
- **Cannot catch.** A wrong rule. The rule is section 5 of this file, and it is short so it can be reviewed.

### R7 Every look recorded
- **Requirement.** One append-only ledger file per workspace. Each line holds the hash of the line before it. Appends are locked. `evaluate` writes its `look` line before computing. A look names everything it was taken on: predictions, truth, run record, reruns and the licence list. A result names its look. A second try on other evidence stays in the ledger beside the first, and its claim is exploratory. The head hash is copied into every bundle. Clusters examined before this tool existed are entered with a `prior` line.
- **Prevents.** Running a test many times and reporting the best one. In the earlier code, recording a look was optional.
- **Tested by.** Editing or reordering a line, or removing any line but the last ones, is detected. Two writers at once lose nothing. The same cluster under a second contract is recognised.
- **Cannot catch.** Looks taken outside the tool and not declared. A ledger file deleted whole, or with its last lines cut off, unless a bundle already carries its head hash. **(v19)** A ledger written afresh after the fact, unless an anchor statement of it was given to an outside timestamp service before: the tool writes the statement and checks a ledger against it, and the timestamp itself is checked with the service's own tool.

### R8 Evidence can be recomputed
- **Requirement.** One bundle format. `verify` checks every member against the manifest. `replay` recomputes cluster values, interval and verdict from the predictions and truth in the bundle, using the installed package, and compares them with the stored results. Tolerances are package constants. Every receipt states the level reached (section 9) and that a bundle shows consistency, not who made it.
- **Prevents.** A bundle whose stored verdict does not follow from its own data. The earlier replay accepted invented results once the hashes were recomputed, and read its tolerance from the bundle under test.
- **Tested by.** Editing stored results and fixing the hashes still fails replay. A tolerance written inside a bundle is ignored.
- **Cannot catch.** Predictions that did not come from the model the RunRecord names. **(v17)** Check results, reruns of the label test and a ledger that the producer made up: a replay recomputes the arithmetic from the data in the bundle and runs no check again (section 11, item 11).

### R9 Nothing invented
- **Requirement.** A missing input, file or package MUST stop the step or yield `NOT_RUN` with a reason. No code path may put a default, a zero or a generated value in place of missing data. The only generated values in the package are the changed labels of the leak test, which are never scored. Data marked `synthetic` forces the `SYNTHETIC` stamp and the wording "demonstration on synthetic data".
- **Prevents.** From this project: missing weather features returned as zeros; fuel-moisture classes invented by multiplying another class; a synthetic fire run enabled by default.
- **Tested by.** Removing each optional input makes the step refuse. A lint rejects broad exception handlers.
- **Cannot catch.** A producer outside this package that fills gaps before writing its predictions.

### R10 Reference physics
- **Requirement.** Each formula exists once, cites its source, states its range of validity and is tested against published values. A formula with a failing reference value is removed or the suite fails.
- **Prevents.** Two copies of one index with different limits. In this project a physics suite passed while one fuel model missed its tolerance.
- **Tested by.** Published tables as test data. A changed constant fails. Each coefficient is written once in the package, and a test counts. The outside checker compares every formula with independent libraries that the package does not import, and records each library's version and licence.
- **Cannot catch.** An error in the published values. Use of a formula outside its stated range by code outside this package.

### R11 Licence, network, cost
- **Requirement.** Offline by default. All outbound traffic goes through one guard with an allow-list. Adapters load model weights only when the file hash equals the hash on the model card, and the RunRecord carries that hash. Licences of data and weights are recorded and checked against policy. Any action that costs money needs a cap given as a number; text such as `"false"` is rejected, not read as a yes.
- **Prevents.** From this project: an upload that went around the network guard; a setting where the text "false" switched cloud spending on; weights loaded without a hash check.
- **Tested by.** Past attacks on these points, kept as tests. Only the guard module may import network libraries.
- **Cannot catch.** Licence terms that changed after the card was read.

### R12 The agent cannot go around
- **Requirement.** Agent-facing tools write only inside one workspace folder, cannot set tolerances or bars outside the contract, and cannot evaluate without the ledger. The command line and the MCP server call the functions of `steps.py` and nothing else: one function for each of the six steps, and a second where a step has two actions. The command line and the MCP server take their policy from a file outside the workspace or use the default, and read the clock; nothing else does. The MCP server is started by a person for one workspace and one policy: no tool can change either, and it speaks only over the standard streams of the process that started it.
- **Prevents.** In the earlier code one tool wrote its receipt to any path the caller named.
- **Tested by.** A tool asked to write outside the workspace refuses. Stored sessions on a made-up study, shipped with the package, are replayed against the tools: one follows the six steps, and each of the others breaks one rule and must come to the refusal, the failed check, the finding or the lost confirmatory stamp its file states.
- **Cannot catch.** An agent with a shell can run its own code beside the tools. Then no claim record exists, and nothing this tool reports will contain that work.

### R13 Reports say only what the evidence says
- **Requirement.** Report text is generated from claim records. A checker MUST find every result-like number in a prose file in the bundle, to the precision printed. The checker is a lint: it does not know what a number describes, and a clean result MUST NOT be used as a score or a reward.
- **Prevents.** Headline numbers in a skill or README that no code computes. In this project a test passed by finding such numbers as text in a skill file.
- **Tested by.** A changed digit in a report fails the checker.
- **Cannot catch.** Numbers written as words, and claims that contain no number.

## 5. Verdict

Apply in this order. The first that matches is the verdict. All reasons are kept.

| Order | Verdict | When |
|---|---|---|
| 1 | `INVALID_EVALUATION` | Any check is `FAIL`, exempted or not |
| 2 | `FORECAST_NO_TRUTH` | Valid forecast, truth not yet observed |
| 3 | `INSUFFICIENT_EVIDENCE` | A required check is `NOT_RUN`, fewer clusters than the floor, more undefined clusters than the contract allows, no interval, or an interval without width (every cluster gave the same difference, up to rounding) |
| 4 | `PRACTICALLY_EQUIVALENT` | Rule is `equivalence` and the interval lies wholly inside (−margin, +margin) |
| 5 | `SUPERIOR` | The interval's lower end is above the bar |
| 5 | `INFERIOR` | The interval's upper end is below minus the bar |
| 6 | `INCONCLUSIVE` | Anything else |

The bar is `minimum_meaningful_effect` under the `directional` rule and the margin under the `equivalence` rule.
A contract that is not usable, or data that does not match it, is refused before any verdict exists.
An interval that merely crosses zero does not show equivalence; only an interval wholly inside the margin does. `INCONCLUSIVE` is a result and is reported as one.

## 6. File formats

All JSON is canonical: sorted keys, no extra spaces, ASCII, no NaN. Digests are SHA-256 hex.

### 6.1 Contract (`honua.fire.contract.v5`)

| Field | Content |
|---|---|
| `contract_id`, `study_id`, `question` | Names, and the question in one plain sentence |
| `unit`, `cluster` | Namespace and description of each |
| `arms` | `candidate` and `baseline` arm names |
| `metric` | One of `rmse`, `mae`, `auroc`, `brier`, and the units |
| `decision` | `rule` and its threshold: `minimum_meaningful_effect` for `directional` (zero allowed), `equivalence_margin` for `equivalence` (above zero). Exactly one is given |
| `inference` | `alpha` (default 0.05), `family_size` (how many comparisons share this alpha), `min_clusters` (never below the floor of section 7), `undefined_clusters_allowed` (default 0), `null_shape` (the shape assumed for the cluster differences when nothing is better: `normal`, `heavy_tailed` or `left_skewed`; no default) |
| `timing` | `mode`: `forecast` or `hindcast` |
| `split` | `kind`: `holdout`, `leave_one_cluster_out` or `cluster_folds`, the digest of the sorted scored cluster ids, and the digest of the enrolment: the units that will be scored, each with the time its prediction is for and the time by which its forecast must be issued |
| `exempt` | Checks not required, each with a reason. Only `split.label_canary` may be exempted, and the verdict then carries `NO_LEAK_TEST` |
| `status` | `exploratory` or `confirmatory` requested |
| `synthetic`, `in_sample_ok`, `supersedes` | Optional |

Free-text policy fields are gone. Every field is used by a rule or printed in the report.

### 6.2 PredictionSet and TruthSet (Parquet)

PredictionSet columns: `unit_id`, `cluster_id`, `arm`, `valid_at` (UTC, the time the prediction is for), `prediction` (float), and `issued_at` (UTC) in forecast mode.
TruthSet columns: `unit_id`, `cluster_id`, `truth` (float). File metadata: schema name, units, `synthetic`, and `run_id` or `label_version`.
Every arm MUST cover exactly the same units as the truth, and both MUST cover exactly the units of the enrolment the contract names. An enrolment is a Parquet file with the columns `unit_id`, `cluster_id`, `valid_at` and `decide_by`. Duplicates, non-finite values and unknown columns are errors.
The digest is taken over rows sorted by arm and unit, each written as a canonical JSON array, so it does not depend on how the file was encoded.

### 6.3 RunPlan and RunRecord (`honua.fire.run.v2`)

RunPlan, the input of `check-fit`: model card id or null, the sources fed to the model, every source the run reads, requested variables, area, lead hours, and the first and last scored time.
RunRecord: the plan that was run, `run_id`, times, code version and digest, weights hash and licence, `fitted` (did this run fit anything on study labels), `folds` (for each fold the clusters scored, the clusters fitted on and the time of the newest label fitted on), `inputs` (source id, data time range, latest data time relative to issue, content digest), `seed`, `device`, `synthetic`, `cost` (estimate and cap).

### 6.4 Checks

`fit.model`, `fit.licence`, `time.asof`, `time.per_unit`, `split.clusters_disjoint`, `split.label_canary`, `inputs.present`,
`population.complete`, `design.error_rate`, `ledger.recorded`. All are required unless exempted in the contract. A check may add a stamp to the verdict.

### 6.5 Ledger line

`seq`, `ts`, `kind` (`declare`, `look`, `result`, `prior`), `contract_digest`, `payload`, `prev` (hash of the previous line, 64 zeros for the first), `hash`.
A `look` payload holds the scored cluster ids and the digests of the predictions, the truth, the run record, the reruns and the licence list. A `result` payload names the look it was built on. A `prior` payload holds cluster ids and where they were examined.

### 6.6 Bundle (`.firebundle`, a zip)

`manifest.json` (members with hash and size, package version, ledger head), `contract.json`, `predictions.parquet`,
`truth.parquet`, `run_record.json`, `checks.json`, `results.json`, `claims.json`, `ledger_excerpt.jsonl`.
When truth may not be redistributed it is left out, and the bundle can reach level L1 only.

### 6.7 Model card and source card (YAML)

Model card: `id`, `name`, `publisher`, `version`, `inputs` (each source the model was trained to take, with its variables), `outputs` (variables, grid, a box that contains the grid),
`lead` (the range of lead hours, when the publisher states one), `training` (first and last day), `evaluated` (the period the publisher itself tested on),
`licence`, `weights` (location, hash), `notes`, and `citations`: for each field the address read, the day, who read it and the words relied on.
Source card: `id`, `name`, `publisher`, `kind`, `licence`, `delay_hours`, `notes` and `citations`.
The cards are standard files. The outside checker reads them from the publishers' pages; the builder commits them unchanged.

## 7. Statistics

1. **Estimand.** The metric is computed inside each cluster for each arm. The difference is oriented so that positive means the candidate is better. The effect is the mean of the cluster differences. Every cluster counts once. Pooled numbers may be shown as description and never decide a verdict.
2. **Deciding interval.** A two-sided paired t-interval on the cluster differences, at level 1 − alpha / family_size. No seed, no resampling.
3. **Why not the bootstrap that decided before.** Measured on simulated differences with no true effect, at a stated 2.5%: the percentile bootstrap said "better" 8.0% of the time with 5 clusters, 4.6% with 10, 3.8% with 15 and 3.1% with 30 to 50. The paired t-interval stayed between 2.2% and 2.5%. These figures are from the checker's own simulation (4,000 trials per cell). The generated table of item 10 replaces them once it exists.
4. **Bar.** `SUPERIOR` needs the lower end above the bar. With no real difference and cluster differences that are roughly symmetric, the chance of a false "better" is about alpha / 2. This is not a bound: with rare large losses it was 10% to 18% in simulation (section 11, item 3), and no method on the mean repairs that with few clusters.
5. **Several comparisons.** `family_size` comparisons share alpha by division (Bonferroni).
6. **Floor.** The number of clusters MUST be at least the smallest n for which 2^(1−n) is no more than alpha / family_size: 6 for one comparison at 0.05, 8 for four. Below that, no exact sign-flip test can reach the required level, and the interval would rest on the normal assumption alone.
7. **Undefined clusters.** A cluster with no rows, or with one class under `auroc`, is undefined. It is listed in the claim and counts against `undefined_clusters_allowed`.
8. **Reported with every result.** Wins, losses and ties by cluster, the worst cluster, the effect with each cluster left out in turn, and a sign-flip p-value as a cross-check that does not assume a normal shape (exact up to 20 clusters, Monte Carlo with a fixed seed above). **(v17)** The claim carries the lowest and the highest effect with one cluster left out and the sign-flip p-value, and the report prints them.
9. **Second interval, on request.** A percentile bootstrap with a pinned algorithm, for re-deriving archived numbers. It never decides.
10. **Calibration.** A slow test simulates cluster differences for 6, 8, 10, 15, 20, 30 and 50 clusters under normal, heavy-tailed and left-skewed shapes, at least 4,000 trials per cell, fixed seeds, and writes the table to a generated file. For the normal shape, in every cell: with no true effect the false "better" rate MUST be at most 3.3%, and with a planted effect the interval MUST contain it in 93.6% to 96.4% of trials. The other shapes are reported and quoted in section 11.
11. **Design check.** The contract states the shape its owner assumes for the cluster differences when nothing is better: normal, heavy-tailed or left-skewed (rare large losses). The check `design.error_rate` simulates the deciding interval under that shape at the contract's smallest allowed number of clusters and at its level, with a fixed seed. When the false "better" rate is above alpha / family_size, the check is `FAIL` and no verdict on the effect exists. The shape is an assumption. It is frozen with the question and printed with every claim, and a reader who does not share it should not accept the claim.

Metric definitions: `rmse` is the square root of the mean squared error; `mae` the mean absolute error; `brier` the mean squared error of a probability against 0 or 1; `auroc` the chance that a random positive scores above a random negative, ties counting half. Lower is better for the first three, higher for `auroc`.

## 8. Claim record

Verdict, stamps, arms, metric and units, effect, interval, bar, the assumed shape of the cluster differences, number of clusters with wins and losses, worst cluster, the lowest and highest effect with one cluster left out, the sign-flip p-value,
undefined clusters, checks with reasons, evidence level, contract digest, run id, generated wording, and a list of what the result does not show.
A claim whose verdict comes from rows 1 to 3 of section 5 carries no effect, no interval and no win counts: a refused evaluation has no result to quote. The bundle's `results.json` still holds the recomputed cluster values, so that a reader can check the refusal; they are not a result.

## 9. Evidence levels

| Level | Meaning |
|---|---|
| L1 intact | Every file in the bundle matches the manifest |
| L2 recomputed | Cluster values, interval and verdict recomputed from the bundle's predictions and truth |
| L3 re-run | Predictions regenerated from the recorded inputs and compared |

## 10. NVIDIA seams

- **Earth-2.** Models run through `earth2studio`. An adapter writes a PredictionSet and a RunRecord. Each supported model has a card.
- **GeoNeMo.** Skills follow the Agent Skills format with `SKILL.md`, `skill-card.md` and `evals/scenarios.json` holding success, failure and non-activation cases, a reference trace, and traces that each break one rule. A claim record can be published to the GeoNeMo knowledge base under the extension namespace `honua.fire-claim/v1`, with the bundle digest as evidence. GeoNeMo checks the shape of that record. Only this package checks the science.
- **NeMo Gym.** Known-answer scenarios are stored as data with their expected outcome. The verifier is pure, offline and repeatable, so stored runs can be scored again. The environment itself is built after validation.

## 11. What this tool does not do

1. It cannot see looks taken outside it unless they are declared. `CONFIRMATORY` means confirmed by the ledger, nothing more. Every cluster this project has already examined is declared as a `prior` line, so results on those fires and episodes stay `EXPLORATORY`. A confirmatory test needs clusters nobody has scored yet.
2. A bundle shows that a verdict follows from its data. It does not show who made the data or which model produced it.
3. With strongly skewed cluster differences and few clusters, no interval on the mean holds its stated error rate. In simulation, a method that held 2.5% on normal data said "better" 10% to 18% of the time when rare large losses were possible. A claim covers the kinds of cluster that were tested. Every claim prints the number of clusters and the worst one. The contract's declared shape decides whether the design check passes: an owner who declares rare large losses gets no verdict below about 450 clusters, and an owner who declares a normal shape gets one. The tool cannot tell from one study which of them is right, and it does not model dependence between clusters, such as fires under one weather system.
4. Cluster and unit identifiers are only as stable as their source.
5. Model cards repeat the publisher's documentation.
6. Truth data is checked for finite values and declared units, not for sensor faults.
7. Equal weight per cluster is a choice. A result can differ from one where large fires count for more.
8. One run record describes both arms. The tool cannot show that the two arms used the same information, only that neither forecast was issued after its unit's cutoff and that every declared input was out in time.
9. An enrolment has no allowance for a label that never arrives. Such a study has to be declared again, and the new contract is exploratory.
10. A bundle is identified by what its members hold, and every member is checked against the manifest. The bytes of the zip container around them (times, attributes and the fields no reader uses) are not checked, so two files that differ only there are the same bundle and both replay. Compare bundles by their manifest, not by the hash of the file.
11. **(v17)** A replayed bundle proves the arithmetic: that the verdict follows from the predictions and the truth in it. It does not prove that the checks were honestly run. The producer runs the checks and the label test, supplies their results and keeps the ledger; a workspace restored from a copy forgets a look. Closing this needs a runner and a registry that the producer does not control, and those do not exist yet. Until they do, this project presents every result as exploratory, whatever stamp the claim carries.
12. **(v17)** The interval treats clusters as independent replicates. Episodes that share one weather system, or fires of one season and region, are not independent, and the tool cannot test it. What makes the clusters independent is the owner's statement, not a result.
13. **(v17)** A contract states the size of its family of comparisons, and the level is corrected for it. Nothing forces every member of the family to be reported: a reader has to ask for the others.
14. **(v19)** The register of questions lists every question a ledger declares, with its looks and results, so that a question that was asked and not reported can be seen. It cannot list a question tried in another workspace, or outside the tool, before the one that was declared here.
15. **(v19)** Predictions are taken as given. That they came from the stated weights is shown only by running the stated request again with those weights; the producer's adapter has to offer that, and somebody else has to do it.

## 12. Change control

This file and the tests under `tests/standard/` are the standard. The builder commits them unchanged. Their hashes are checked at every gate.
A change is a new version, and the outside checker records the hashes of every version.

Version 2, 2026-12-14. Sections 6.3 and 6.7 follow the interface of stage 3a: a plan names the sources fed to the model and the scored span; a card has a name, a publisher, notes and, for a model, the publisher's own test period; a model card no longer lists training sources apart from its inputs; a source card has no coverage and no namespace until a check uses them. The cards became standard files. `docs/API.md` lists the changes to the interface.

Version 3, 2026-12-14. Rule R4 states the label test in full: every fold, two kinds of change, a run on the unchanged truth, and what it cannot catch. Rule R3 covers the labels a fold was fitted on as well as its inputs, so a fold states the time of its newest label and the run format is `honua.fire.run.v2`. The catalogue of planted leaks is a standard file. `docs/API.md` lists the changes to the interface.

Version 12, 2026-12-15. Sections 6.1 and 6.4 name the contract of schema v4, its declared shape and the check `design.error_rate`. Section 5 states an interval without width up to rounding. Rule R12 states where the command line takes its policy and its time from. Section 11 gains item 10 on the container of a bundle.

Version 13, 2026-12-15. Rule R12 states that the MCP server's workspace and policy are fixed when it is started and that it serves no network port.

Version 14, 2026-12-15. Rule R12 names the stored sessions shipped with the package and what replaying them shows.

Version 17, 2026-12-16. After an outside review. Rule R8 and section 11 state what a replay proves and what it does not (items 11 to 13: honest checks, independent clusters, the whole family). Sections 7 and 8: the claim carries the leave-one-out range and the sign-flip p-value, and the report prints them.
