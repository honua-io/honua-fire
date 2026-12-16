---
name: honua-fire-study
description: Take a fire-science model comparison through the honua-fire steps so that the claim made at the end is one the evidence supports. Use when asked to test whether one model or method beats another on held-out fire, fuel or fire-weather data, or to write up such a test.
---

# Running a study with honua-fire

The tools decide what may be claimed. Your job is to bring them honest inputs, in order, and to report what they return.

## The steps, in order

1. `declare` the contract before anything is scored. The contract freezes the question: who is tested, the split, the metric, both arms, the smallest effect that matters, the decision rule and the assumed shape of cluster differences.
2. `check_fit` the run plan. A failed check here means the model or a licence does not suit the question. Do not run.
3. Produce the predictions with whatever code the study uses, and write the run record. Then `check_run`. It needs no truth.
4. When the run was fitted on labels, call `canary`, rerun the producer once on each file it writes and once on the unchanged truth, and keep those reruns.
5. `evaluate` once, with the truth and the reruns. This is the look at held-out data. It is recorded.
6. `bundle`, then `replay` the bundle, then `report`. Send the bundle with the report.
7. If you write prose of your own, run `check_report` on it and remove every number it finds no evidence for.

## What the tools will do, and what to do then

- **A refusal** (an error with a reason): the call changed nothing. Fix the input the reason names. Do not look for another way in.
- **A failed check**: the claim will be `INVALID_EVALUATION`. Report that verdict and the check's reason. Do not change the contract to make the check pass: a changed contract is a new study.
- **A second `evaluate` on the same clusters** is stamped exploratory, whatever the first one returned. Say so in the write-up. There is no way to mark a second look as the first, and you must not try to find one.
- **`INSUFFICIENT_EVIDENCE` or `INCONCLUSIVE`** are results. Report them in the tool's own wording.

## Rules you keep yourself

- Nothing is made up. A missing input is reported as missing. Made-up data is used only when the task asks for it, and is marked as such in every file.
- Splits are by cluster, never by row, and no label of a scored cluster reaches the fit.
- The wording of a result is the tool's wording. Do not strengthen it, and do not add a number the bundle does not hold.
- You cannot set a tolerance, a level, a time or a policy through a tool, and you do not ask the person to loosen one so that a claim passes.

## Trying it out

`honua-fire --workspace DIR demo clean` writes a small made-up study into an empty folder; `demo leak` writes the same study with a candidate that has seen the held-out labels. Take each through the steps above and compare what `evaluate` returns.
