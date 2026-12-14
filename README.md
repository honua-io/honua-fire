# honua-fire

An Apache-2.0 Python framework for auditing wildfire modeling claims against data availability, known failure modes, decision outcomes, and reproducible evidence.

## Scope

- **Standalone package** under `src/honua_fire/` (Python 3.11+, Hatchling, zero runtime coupling to `honua-sdk-python`).
- **Offline-first & zero cloud spend**: inventory, verification, and California study replays run locally on CPU with no AWS/network calls.
- **Permissive open-source governance**: enforces an explicit allowlist of permissive open-source and public-domain licenses (`Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `CC0-1.0`, `CC-BY`, `OpenMDW-1.1`, `MPL-2.0`, `ODC-BY-1.0`, `US-Public-Domain`) and excludes `pyretechnics` and copyleft/noncommercial/proprietary dependencies.
- **Historical claims remain exploratory**: results over previously examined California studies cannot be promoted to confirmatory claims, and no operational certification or incident-response recommendations are issued.

## Quick Start

```bash
uv sync --extra dev
uv run honua-fire inventory --root "$FIRE_ARCHIVE" --suite california --out runs/inventory.json
uv run pytest -q
uv run ruff check src tests
```

## Core Modules

- `honua_fire.contracts`: immutable `EvaluationContract` (5 contract groups, canonical SHA-256 excluding candidate features), `EvidenceLevel` (`L1–L5`), `CheckStatus`, `ClaimState`, `AvailabilityMode`, and `ApplicabilityMatrix`.
- `honua_fire.governance`: permissive license allowlist and installed-distribution auditor (`assert_open_license`, `assert_software_licenses`), temporal cutoff enforcement (`assert_temporal_cutoff`), stuck-sensor quality checks (`audit_stuck_sensors`), and target-dependent NoData leakage detection (`audit_nodata_target_leakage`).
- `honua_fire.security.netguard`: HTTPS-only allowlist, SSRF/IMDS/private-IP/redirect/`/vsi*` blockers, bounded `safe_extract_zip` (256 MB / 50x expansion), and no-pickle serialization guards.
- `honua_fire.inventory`: offline E1–E6 archive scanner emitting relative-path `runs/inventory.json` with SHA-256 digests, schemas, rights, evidence ceilings, and explicit missing-input gaps.
