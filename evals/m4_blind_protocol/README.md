# M4 Independent Blind Evaluation Protocol

This protocol implements **Plan v4 Section 1 (M4)** and **Section 6** so an external wildfire scientist or GIS reviewer can evaluate a frozen `honua-fire` release candidate offline against withheld faults and realistic clean controls — without tuning bias, network calls, or self-certification.

## 1. Core Scientific-Integrity Rules

1. **Freeze before disclosure:** The release candidate code digest, acceptance rules, and author identities/organizations are locked in an immutable `ReleaseCandidateFreeze` *before* the external reviewer discloses any blind cases.
2. **No author self-certification:** `independent_validation_status` defaults to `PENDING_EXTERNAL_REVIEWER`. An author or member of the release-candidate organization can **never** flip an `"independent"` flag on a self-authored run — attempting to do so raises `SelfCertificationError`. External validation advances to `EXTERNAL_EVIDENCE_LINKED` only when a disjoint external reviewer links verifiable external attestation evidence.
3. **Intended-reason detection:** A fault counts as detected **only** when `honua-fire` flags it *and* matches the intended fault reason (`honua_matched_reason=True`). Flagging a case for an unrelated reason counts as a miss.
4. **Head-to-head baseline comparison:** Every assessed blind case is compared side-by-side against ordinary metric-only reproduction (`L2_METRIC_REPLAY`) on the exact same cases, exposing where `honua-fire` catches failures that metric reproduction misses.
5. **Exact denominators (`None` on `0/0`):** Detection rates by fault family (`G1_INPUTS`–`G6_INTERPRETATION`) and false-positive rates on clean controls report exact numerators and denominators. Zero denominators yield `None` (`N/A`), never `0.0`.
6. **Publish attempt #1 immutably before tuning:** The first evaluation attempt is written to an append-only JSONL ledger (`publish_attempt`) before any code or threshold tuning. Attempting to overwrite attempt #1 raises `ImmutableAttemptError`; any post-tuning rerun is recorded separately as `attempt_number >= 2` (`post_tuning_followup`).
7. **Retire disclosed cases and reserve unseen slots:** Once disclosed, evaluated cases move to `retired_to_regression` via `retire_disclosed_cases` and are blocked from reuse in future blind rounds, while `reserved_unseen_slot_ids` remain held back for future releases.

## 2. How an External Reviewer Submits a Blind Manifest Offline

1. Copy [`schema_example.yaml`](schema_example.yaml) to a local offline manifest (use repo-relative paths only — zero workstation paths, zero network calls, zero `pickle` files).
2. Include both:
   - **Withheld faults** across check families (`G1_INPUTS`, `G2_PHYSICS`, `G3_AVAILABILITY`, `G4_LEAKAGE`, `G5_COMPARISON`, `G6_INTERPRETATION`), distinguishing `historical_failure`, `synthetic_reconstruction`, and `previously_unseen_fault`, with documented `injection_stage`, `expected_finding`, `affected_claim`, and `permitted_unaffected_outputs`.
   - **Realistic clean controls** (`is_clean_control: true`, `origin: realistic_clean_alternative`, `injection_stage: none`) so false-positive rate is measured honestly alongside detection rate.
   - **Reserved unseen slots** (`reserved_unseen_slot_ids`) withheld for subsequent release evaluations.
3. Verify the manifest loads cleanly offline:

```python
from honua_fire.evals import (
    ReleaseCandidateFreeze,
    evaluate_blind_suite,
    load_blind_manifest,
    publish_attempt,
    retire_disclosed_cases,
)

manifest = load_blind_manifest("evals/m4_blind_protocol/schema_example.yaml")
```

4. Run the frozen `honua-fire` release candidate offline against the withheld cases (recording `BlindCaseOutcome` per case, including `ASSESSED`, `UNASSESSABLE`, `ENVIRONMENT_FAILURE`, review duration, and ordinary `L2` metric-only outcome).
5. Generate the `BlindEvalReport` JSON + Markdown summary, publish immutable attempt #1 via `publish_attempt(report, ledger_path)`, and retire disclosed cases into regression via `retire_disclosed_cases(manifest)`.
