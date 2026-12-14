# honua-fire

An **Apache-2.0** Python framework for **auditing, stress-testing, and reproducing wildfire modeling claims** against data availability, label leakage, weak baselines, and decision-level outcomes.

> **Scope & Limitations:** `honua-fire` is a research evaluation and verification toolkit. It does **not** issue operational incident-response, dispatch, or evacuation recommendations. Historical California study replays are exploratory audits only and do not certify prospective field performance.

---

## Why This Exists

Applied wildfire AI experiments routinely break in ways that standard score-level metrics miss:
- **Calibration leakage invisible to held-out scores:** On the 2022 Mosquito fire holdout (`667` structures), flat leave-one-fire-out peer calibration kept held-out scores bit-exact (`0.0` diff) when held-out labels were flipped, yet shifted the decision threshold and flipped **8 held-out triage decisions** (`0` flips under clean nested calibration).
- **Pre-preprocessing cross-year leakage:** Computing out-of-fire features across all years leaks future/held-out labels into earlier training rows even when held-out features stay constant.
- **Unattainable ceilings before training:** Even a clairvoyant hindsight per-fire selector over four saved Day +3 rankings across 24 California fires yields `+1.83` captures/fire (`exact 95% bootstrap lower bound = 0.875`), falling below a `+1.0`/fire bar before spending compute on selector models.
- **Static bias mistaken for dynamic weather skill:** Downscaled wind models can beat an uncalibrated baseline while failing to beat a frozen pre-issue field on unseen stations.
- **Overclaimed intervals & missing-truth forecasts:** Zero-crossing intervals get called "ties", missing sensor coverage gets encoded as `0.0`, and prospective forecasts without observed ground truth get presented as verified.

`honua-fire` turns those failure modes into **executable, immutable, offline-reproducible checks**.

---

## Workspace Architecture (3 Separate Installable Packages)

This repository is a **`uv` workspace** with three independent Apache-2.0 wheels so downstream users install only what they need:

| Package | Path | Purpose |
|---|---|---|
| **`honua-fire`** *(core)* | `src/honua_fire/` | Lean scientific core: immutable `EvaluationContract` (SHA-256), typed biostatistics (`FOR` vs. `FNR`, `None` on `0/0`), unified `paired_cluster_mean_ci` (`percentile` / `bca` / `studentized` / sign-flip + Holm adjustment), exact `Fraction` multinomial bootstrap, `.firebundle` verification & fresh-process replay, `preflight` & `diagnose` tools, Anderson (1982) physics checks (`pyrothermel`), regional open-data catalog (`discover`), hash-chained exposure/eval ledger, and `netguard` security. |
| **`honua-fire-ca-archive`** *(optional)* | `packages/honua-fire-ca-archive/` | Historical California `E1–E6` study reconciliation, archive inventory scanner, and Mosquito fixture. |
| **`honua-fire-evals`** *(optional)* | `packages/honua-fire-evals/` | 30-case agent scientific-correctness benchmark, blind-eval harness, and strict structured-verdict schema + deterministic renderer (`AgentVerdictPayload` → `render_verified_response`). |

Installing core `honua-fire` alone excludes the historical California archive parsers and the agent evaluation harness; lazy compatibility shims raise an explicit `ImportError` naming the optional package if invoked without it.

---

## 60-Second Offline Quickstart

Zero cloud spend and zero network calls required:

```bash
# Install the full dev workspace (all 3 packages + pytest + ruff + pyrothermel)
uv sync --extra dev

# 1. Verify the bundled demo archive offline (< 0.05 s)
uv run honua-fire verify demos/triage_mini.firebundle --json

# 2. Replay the demo offline without mutating its SHA-256
uv run honua-fire replay demos/triage_mini.firebundle --mode cached-inputs --offline --json

# 3. Run the pre-preprocessing leakage canary (leaky exits 4; clean exits 0)
uv run honua-fire preflight leak --leaky --json
uv run honua-fire preflight leak --clean --json

# 4. Run regional open-data discovery on Lahaina, Maui (stamps FORECAST_NO_TRUTH)
uv run honua-fire discover \
  --bbox="-156.71,20.85,-156.63,20.92" \
  --date 2023-08-08T18:00:00Z \
  --task active-front \
  --json

# 5. Run the 30-case offline agent scientific-correctness benchmark
uv run honua-fire eval-skills --json

# 6. Run tests and lint
uv run pytest -q
uv run ruff check src packages tests
```

---

## CLI Workflow (`preflight` → `discover` → `run` → `verify` → `diagnose`)

```text
honua-fire preflight {feasibility, regime, leak, exposure}
honua-fire discover   --bbox ... --date ... --task ...
honua-fire run        --suite california --offline ...
honua-fire verify     <bundle> [--fresh-process]
honua-fire replay     <bundle> --mode {archived-predictions,cached-inputs} --offline
honua-fire compare    <left.firebundle> <right.firebundle>
honua-fire diagnose   {info-value, failure-audit, summarize}
honua-fire challenge  --suite california --offline
honua-fire eval-skills
```

- **Exit codes:** `0` OK · `1` runtime error · `2` blocked/unfeasible/insufficient · `3` contract/comparison mismatch · `4` integrity/leakage failure · `5` replay divergence.
- **Evidence depth (`L1–L5`):** Bundles explicitly separate **producer-declared depth** from **verifier-reproduced depth** (`L1_INTEGRITY`, `L2_METRIC_REPLAY`, `L3_MODEL_REPLAY`, `L4_PIPELINE_REPLAY`, `L5_INDEPENDENT_REPLICATION`).
- **Ordered scientific claim states:** `INVALID_EVALUATION` → `FORECAST_NO_TRUTH` → `INSUFFICIENT_EVIDENCE` → `PRACTICALLY_EQUIVALENT` *(requires prespecified equivalence margin)* → `SUPERIOR` / `INFERIOR` → `INCONCLUSIVE` *(zero-crossing intervals never imply equivalence)*.

---

## Licensing & Dependency Transparency

- **Repository source license:** **Apache License 2.0** ([LICENSE](LICENSE)).
- **Python package metadata vs. bundled binaries:** `honua_fire.governance.assert_software_licenses()` audits declared package metadata against a permissive open-source allowlist and excludes commercial/copyleft Python packages (such as `pyretechnics` or `firebench`/`shapely` pulling `LGPL-2.1` GEOS). Strict bundled-wheel inspection separately surfaces native libraries shipped inside upstream wheels (e.g., SciPy's bundled `libquadmath` under `LGPL-2.1-or-later` and NumPy/SciPy/scikit-learn GCC runtimes with `GCC-exception-3.1`), which require separate per-platform distribution review.
- **External model weights & containers:** `audit_model_weight_licenses()` tracks external AI weights and containers (such as NVIDIA NIMs or Earth-2 checkpoints under the *NVIDIA AI Foundation Models Community License* / *NVIDIA AI Product Agreement*) separately from Honua's Apache-2.0 code.
- **Security defaults:** `honua_fire.security.netguard` enforces offline mode by default, blocks SSRF/IMDS/private-IP/`/vsi*` paths, bounds zip extraction (`256 MiB` / `50×` ratio), and forbids `pickle` loading. Cloud dispatch is disabled by default and requires explicit opt-in plus a positive cost cap.
