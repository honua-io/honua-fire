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
- Building the enrolment before `declare` may read whether a truth value exists and whether it lies in the valid range the contract's unit description states. It reads nothing else of the truth: no model is run against it, no error is computed, no value is printed or plotted.
- When the fit data and the scored data cover the same periods or groups under different units (other stations in the same weeks), give the fit clusters another namespace and the same label (`week_fit:2025-06-02` beside `week:2025-06-02`). The split check then passes and says the labels are shared; repeat that sentence in your write-up. Do not rename a cluster to hide an overlap of the same units.
- Declare all contracts of one study before the first `evaluate`, give them one `study_id`, and set `family_size` to their number. Then run `evaluate` without `--truth` once for each contract, so that every contract's predictions are on the ledger before any truth is read. Only then evaluate with `--truth`. In that order their looks do not count against each other; in any other order they do.
- A `directional` contract can only return `SUPERIOR`, `INFERIOR` or `INCONCLUSIVE`. When "no difference that matters" is a likely and useful answer, declare the `equivalence` rule with a margin, or a second contract with it, before the look. The tool cannot call two arms equivalent afterwards.
- `bundle --out` needs a file name ending in `.firebundle`. `sources` shows for each card whether the active policy allows it.

## Trying it out

`honua-fire --workspace DIR demo clean` writes a small made-up study into an empty folder; `demo leak` writes the same study with a candidate that has seen the held-out labels. Take each through the steps above and compare what `evaluate` returns.

## Finding a question worth asking

Do not start from what is easy to run. Start from what the field has left open and what the data can settle.

1. Read the register for your topic: the search gaps (things readers looked for and did not find), pairs of published claims
   that disagree, and claims whose scope is narrow (one station, one season, one fuel).
2. Run `honua-fire sources` to see which data sources have a card. A question no card can score is not a candidate yet.
   Run `honua-fire studies` to see what has already been run here: the register holds published work only. A candidate
   near a past study names it in `overlaps` and says in `differs` what it adds, or it is dropped. Put the digest that
   `studies` prints in the list as `studies_digest`.
3. Write several candidates, not one. Each names the register entries it grew from, the sources it would read, what it would
   be scored against, and its prior-work search as described in the next section.
4. Have a second reader, briefed as a sceptical referee, try to show each candidate is already answered or would not matter to
   a fire scientist. Give the referee the text of the entries and past studies you cite; it may not be able to open them. Mark each `survivor` (with a rank), `replication` or `dropped` (with the reason).
5. Run `honua-fire propose candidates.json`. It checks the list against the register and the source cards and keeps it for
   the operator. Fix what it flags.
6. Show the ranked list to the owner. Declare only the question the owner picks, word for word, with that candidate's
   `prior_work` block.

## Before you declare: search what is already published

A measured result is not a finding until you know it is not already in print. Do this before `declare`, not after the run.

1. Split the question into parts that could each be known on their own (the effect, its cause, the method, the baseline).
2. Search the register for each part with several wordings (the field's words and plain words: "afternoon" and "1400 LST",
   "sun" and "radiation"). Read the entries you find and the search gaps beside them. Keyword search misses plain wording:
   when the operator gives you a semantic search over the register and the wider literature, use it too. A hit outside the
   register is a lead to read, not an entry; name the search in your queries.
3. Give each part a verdict: `known` (a published claim answers it), `partly_known` (say in the note what is left), or
   `not_found`. List the nearest entries even for `not_found`.
4. Have a second reader, briefed as a sceptical referee who expects the result to be known, try to overturn each `not_found`.
5. Write the `prior_work` block with the register's version and digest, the parts and the search record. `declare` refuses
   without it.

The tool checks that the entries exist in that version of the register. It cannot check that you chose the right ones. A
part marked `known` makes the study a replication, which is a fine thing to run and must be called that. Never write that a
result is new: the strongest true sentence is that it was not found in this version of the register and this search.

## Attempts log

The CLI and MCP server append each invocation (including refusals) to `attempts.jsonl` in the workspace so the operator can inspect what was tried. The log is not chained, is not part of any bundle, and has no MCP tool; only the operator runs `honua-fire telemetry` to summarize it.
