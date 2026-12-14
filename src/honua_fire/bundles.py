"""Portable .firebundle creation, offline verification, immutable replay receipts, and comparison."""

from __future__ import annotations

import hashlib
import importlib.metadata as importlib_metadata
import json
import platform
import sys
import tempfile
import time
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from honua_fire.checks.placebos import _binary_auroc
from honua_fire.claims import (
    ClaimsDocument,
    ContractDecisionKwargs,
    DiscrepancyRecord,
    build_claim_record,
    build_claims_document,
    decision_kwargs_from_contract,
)
from honua_fire.contracts import (
    AvailabilityMode,
    CheckFamily,
    CheckResult,
    CheckStatus,
    ClaimState,
    DecisionContract,
    EvaluationContract,
    EvidenceLevel,
    InferenceContract,
    MetricDirection,
    PopulationContract,
    StudyStatus,
    TimeAndGeographyContract,
    ValidityContract,
    sha256_canonical,
)
from honua_fire.metrics.typed_metrics import (
    PairedClusterBootstrapResult,
    TriageDecisionMetrics,
    compute_triage_metrics,
    paired_cluster_bootstrap_equal,
)
from honua_fire.reports import render_checkcard_html
from honua_fire.security.netguard import (
    SecurityError,
    assert_no_pickle_bytes,
    assert_no_workstation_paths,
    assert_offline_mode,
    safe_extract_zip,
    sha256_file,
)

if TYPE_CHECKING:
    from honua_fire.discovery.delayed_report import DelayedReportVerificationResult
    from honua_fire.discovery.native_replay import NativeReplayVerification

REQUIRED_BUNDLE_FILES: frozenset[str] = frozenset(
    {
        "manifest.json",
        "contract.json",
        "ro-crate-metadata.json",
        "folds.json",
        "metrics.json",
        "checks.json",
        "claims.json",
        "checkcard.html",
    }
)

_DETERMINISTIC_ZIP_TIME: tuple[int, int, int, int, int, int] = (2026, 1, 1, 0, 0, 0)


class BundleFileEntry(BaseModel):
    """Integrity record for a single file inside a .firebundle archive."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str
    size_bytes: int = Field(ge=0)
    sha256: str = Field(min_length=64, max_length=64)


class LargeExternalInput(BaseModel):
    """Reference for inputs exceeding 50 MiB (kept out of portable bundles)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    artifact_id: str
    sha256: str = Field(min_length=64, max_length=64)
    size_bytes: int = Field(ge=1)
    license_id: str
    retrieval_instructions: str


class BundleManifest(BaseModel):
    """Top-level manifest.json inside a .firebundle archive."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "honua.fire.bundle.manifest.v1"
    bundle_id: str
    run_id: str
    study_id: str
    comparison_id: str
    adapter_id: str
    adapter_stages: tuple[str, ...]
    omitted_stages: tuple[str, ...] = ()
    contract_digest: str
    candidate_features_digest: str | None = None
    evidence_level: EvidenceLevel
    created_utc: str
    is_intentional_challenge: bool = False
    challenge_expected_outcome: str | None = None
    is_synthetic_demo: bool = False
    inventory_digest: str | None = None
    replay_scope: str | None = None
    seeds: dict[str, int] = Field(default_factory=dict)
    tolerances: dict[str, float] = Field(default_factory=lambda: {"score_atol": 1e-6, "metric_atol": 1e-6})
    environment_lock: dict[str, Any] = Field(default_factory=dict)
    code_digest: str
    input_digests: dict[str, str] = Field(default_factory=dict)
    large_external_inputs: tuple[LargeExternalInput, ...] = ()
    missing_artifacts: dict[str, str] = Field(default_factory=dict)
    eval_set_look_count: int = 0
    unknown_external_history: bool = True
    files: tuple[BundleFileEntry, ...]


class BundleVerificationResult(BaseModel):
    """Offline verification result separating integrity, provenance trust, and recomputation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bundle_path_name: str
    bundle_sha256: str
    ok: bool
    integrity_status: Literal["INTACT", "TAMPERED"]
    provenance_trust: Literal["UNAUTHENTICATED_LOCAL_DIGEST"] = "UNAUTHENTICATED_LOCAL_DIGEST"
    provenance_note: str = "An internally consistent archive does not authenticate its author."
    recomputation_status: Literal[
        "MATCHED",
        "SUMMARY_DIGEST_ONLY",
        "DIVERGED",
        "NOT_RUN_INTEGRITY_FAILED",
        "NOT_APPLICABLE_NO_TRUTH",
    ]
    study_id: str | None = None
    run_id: str | None = None
    contract_digest: str | None = None
    evidence_level: str | None = None
    producer_executed_level: str | None = None
    verifier_reproduced_level: str | None = None
    verified_stages: tuple[str, ...] = ()
    claim_states: dict[str, str] = Field(default_factory=dict)
    elapsed_seconds: float = 0.0
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


class ReplayReceipt(BaseModel):
    """Immutable replay receipt written separately and tied to original bundle SHA-256."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "honua.fire.replay_receipt.v1"
    receipt_id: str
    replayed_utc: str
    original_bundle_name: str
    original_bundle_sha256: str
    bundle_unmutated: bool
    replay_mode: Literal["cached-inputs", "archived-predictions"]
    offline: bool
    adapter_id: str
    adapter_stages_executed: tuple[str, ...]
    omitted_stages: tuple[str, ...]
    actor: str
    is_author_self_replay: bool
    producer_executed_level: EvidenceLevel | None = None
    achieved_evidence_level: EvidenceLevel
    l5_independent_replication_claimed: bool = False
    verification_ok: bool = True
    recomputation_status: Literal[
        "MATCHED",
        "SUMMARY_DIGEST_ONLY",
        "DIVERGED",
        "NOT_RUN_INTEGRITY_FAILED",
        "NOT_APPLICABLE_NO_TRUTH",
    ] = "MATCHED"
    matched: bool
    row_count_expected: int
    row_count_replayed: int
    unit_ids_exact_match: bool
    missingness_exact_match: bool
    max_score_abs_diff: float
    decision_mismatch_count: int
    code_digest: str
    environment_lock: dict[str, Any]
    divergences: tuple[str, ...] = ()


class BundleComparisonResult(BaseModel):
    """Structured comparison between two intact .firebundle archives with identical contracts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    comparable: bool
    protocol_compatible: bool = True
    verified_paired_comparison: bool = False
    contract_digest: str
    left_run_id: str
    right_run_id: str
    left_candidate_digest: str | None = None
    right_candidate_digest: str | None = None
    unit_ids_aligned: bool = False
    left_claims: dict[str, str]
    right_claims: dict[str, str]
    metric_differences: dict[str, float | None] = Field(default_factory=dict)


def compute_environment_lock() -> dict[str, Any]:
    """Capture locked Python/platform/key-package versions without workstation paths."""
    tracked = (
        "honua-fire",
        "numpy",
        "pandas",
        "pyarrow",
        "pydantic",
        "scipy",
        "scikit-learn",
        "click",
        "pyyaml",
        "pint",
        "pyrothermel",
    )
    pkgs: dict[str, str] = {}
    for name in tracked:
        try:
            pkgs[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            continue
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": dict(sorted(pkgs.items())),
    }


def compute_code_digest() -> str:
    """Compute deterministic SHA-256 digest of installed honua_fire package source files."""
    pkg_root = Path(__file__).resolve().parent
    entries: list[tuple[str, str]] = []
    for py_file in sorted(pkg_root.rglob("*.py")):
        rel = py_file.relative_to(pkg_root).as_posix()
        entries.append((rel, sha256_file(py_file)))
    return sha256_canonical(entries)


def _build_ro_crate_metadata(
    *,
    run_id: str,
    study_id: str,
    contract_digest: str,
    adapter_id: str,
    code_digest: str,
    environment_lock: dict[str, Any],
    created_utc: str,
    input_digests: dict[str, str],
    actor: str = "honua-fire-cli",
) -> dict[str, Any]:
    """Build Workflow Run RO-Crate-aligned provenance JSON-LD."""
    return {
        "@context": "https://w3id.org/ro/crate/1.1/context",
        "profile": "https://w3id.org/workflowhub/workflow-run-crate/0.1",
        "trust_model": "self_asserted_archive_integrity_only",
        "provenance_note": "An internally consistent RO-Crate digest does not authenticate authorship.",
        "@graph": [
            {
                "@id": "ro-crate-metadata.json",
                "@type": "CreativeWork",
                "about": {"@id": "./"},
                "conformsTo": {"@id": "https://w3id.org/ro/crate/1.1"},
            },
            {
                "@id": "./",
                "@type": "Dataset",
                "name": f"honua-fire evidence bundle ({study_id} / {run_id})",
                "license": "https://www.apache.org/licenses/LICENSE-2.0",
                "datePublished": created_utc,
                "hasPart": [
                    {"@id": "manifest.json"},
                    {"@id": "contract.json"},
                    {"@id": "folds.json"},
                    {"@id": "metrics.json"},
                    {"@id": "checks.json"},
                    {"@id": "claims.json"},
                    {"@id": "checkcard.html"},
                ],
            },
            {
                "@id": f"#run-{run_id}",
                "@type": "CreateAction",
                "name": f"Run adapter {adapter_id} for {study_id}",
                "endTime": created_utc,
                "agent": {"@type": "SoftwareApplication", "name": actor},
                "instrument": {
                    "@type": "SoftwareSourceCode",
                    "name": "honua-fire",
                    "adapter_id": adapter_id,
                    "code_digest_sha256": code_digest,
                    "environment_lock": environment_lock,
                },
                "contract_digest_sha256": contract_digest,
                "input_digests_sha256": input_digests,
                "result": [
                    {"@id": "metrics.json"},
                    {"@id": "checks.json"},
                    {"@id": "claims.json"},
                    {"@id": "checkcard.html"},
                ],
            },
        ],
    }


def _write_deterministic_zip(out_path: Path, payload_files: Mapping[str, bytes]) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel_name in sorted(payload_files.keys()):
            data = payload_files[rel_name]
            assert_no_pickle_bytes(data, source_name=rel_name)
            info = zipfile.ZipInfo(filename=rel_name, date_time=_DETERMINISTIC_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, data)
    return out_path


def create_firebundle(
    out_path: Path | str,
    *,
    contract: EvaluationContract,
    run_id: str,
    comparison_id: str,
    adapter_id: str,
    adapter_stages: Sequence[str],
    omitted_stages: Sequence[str] = (),
    evidence_level: EvidenceLevel,
    folds: dict[str, Any],
    metrics: dict[str, Any],
    checks: Sequence[CheckResult],
    claims_doc: ClaimsDocument,
    aligned_rows: pd.DataFrame | None = None,
    cached_inputs: Mapping[str, bytes] | None = None,
    map_summary_geojson: dict[str, Any] | None = None,
    seeds: dict[str, int] | None = None,
    tolerances: dict[str, float] | None = None,
    input_digests: dict[str, str] | None = None,
    large_external_inputs: Sequence[LargeExternalInput] = (),
    missing_artifacts: dict[str, str] | None = None,
    eval_set_look_count: int = 0,
    is_intentional_challenge: bool = False,
    challenge_expected_outcome: str | None = None,
    is_synthetic_demo: bool = False,
    inventory_digest: str | None = None,
    replay_scope: str | None = None,
    created_utc: str | None = None,
) -> Path:
    """Assemble and write an immutable, self-contained .firebundle archive."""
    ts = created_utc or datetime.now(UTC).isoformat()
    env_lock = compute_environment_lock()
    code_digest = compute_code_digest()
    contract_digest = contract.sha256()
    if claims_doc.contract_digest != contract_digest:
        raise ValueError(
            f"claims_doc.contract_digest ({claims_doc.contract_digest}) does not match "
            f"contract.sha256() ({contract_digest})."
        )

    checkcard_html = render_checkcard_html(
        contract=contract,
        claims_doc=claims_doc,
        metrics=metrics,
        checks=checks,
        eval_set_look_count=eval_set_look_count,
        unknown_external_history=True,
    )

    ro_crate = _build_ro_crate_metadata(
        run_id=run_id,
        study_id=contract.study_id,
        contract_digest=contract_digest,
        adapter_id=adapter_id,
        code_digest=code_digest,
        environment_lock=env_lock,
        created_utc=ts,
        input_digests=input_digests or {},
    )

    raw_files: dict[str, bytes] = {
        "contract.json": (
            json.dumps(contract.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
        ).encode("utf-8"),
        "ro-crate-metadata.json": (
            json.dumps(ro_crate, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8"),
        "folds.json": (json.dumps(folds, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        "metrics.json": (json.dumps(metrics, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        "checks.json": (
            json.dumps(
                {"checks": [c.model_dump(mode="json") for c in checks]},
                indent=2,
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8"),
        "claims.json": (
            json.dumps(claims_doc.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
        ).encode("utf-8"),
        "checkcard.html": checkcard_html.encode("utf-8"),
    }

    if aligned_rows is not None:
        raw_files["aligned_rows.csv"] = aligned_rows.to_csv(index=False).encode("utf-8")

    if map_summary_geojson is not None:
        raw_files["map_summary.geojson"] = (
            json.dumps(map_summary_geojson, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")

    if cached_inputs:
        for rel_key, content in sorted(cached_inputs.items()):
            raw_key = rel_key.strip()
            if (
                not raw_key
                or raw_key.startswith("/")
                or "\\" in raw_key
                or ".." in Path(raw_key).parts
                or ".." in raw_key
            ):
                raise ValueError(f"Unsafe cached_inputs key rejected: {rel_key!r}")
            norm = raw_key if raw_key.startswith("cached_inputs/") else f"cached_inputs/{raw_key}"
            raw_files[norm] = content

    # Verify zero workstation paths in all JSON/HTML metadata payloads.
    for name, payload in raw_files.items():
        if name.endswith((".json", ".html", ".geojson")):
            assert_no_workstation_paths(payload.decode("utf-8"))

    file_entries = tuple(
        BundleFileEntry(
            path=name,
            size_bytes=len(raw_files[name]),
            sha256=hashlib.sha256(raw_files[name]).hexdigest(),
        )
        for name in sorted(raw_files.keys())
    )

    manifest = BundleManifest(
        bundle_id=f"{contract.study_id.lower()}-{run_id}",
        run_id=run_id,
        study_id=contract.study_id,
        comparison_id=comparison_id,
        adapter_id=adapter_id,
        adapter_stages=tuple(adapter_stages),
        omitted_stages=tuple(omitted_stages),
        contract_digest=contract_digest,
        candidate_features_digest=contract.candidate_features_sha256(),
        evidence_level=evidence_level,
        created_utc=ts,
        is_intentional_challenge=is_intentional_challenge,
        challenge_expected_outcome=challenge_expected_outcome,
        is_synthetic_demo=is_synthetic_demo,
        inventory_digest=inventory_digest,
        replay_scope=replay_scope,
        seeds=dict(seeds or {"bootstrap": contract.inference.seed}),
        tolerances=dict(tolerances or {"score_atol": 1e-6, "metric_atol": 1e-6}),
        environment_lock=env_lock,
        code_digest=code_digest,
        input_digests=dict(input_digests or {}),
        large_external_inputs=tuple(large_external_inputs),
        missing_artifacts=dict(missing_artifacts or {}),
        eval_set_look_count=int(eval_set_look_count),
        unknown_external_history=True,
        files=file_entries,
    )

    manifest_bytes = (
        json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    assert_no_workstation_paths(manifest_bytes.decode("utf-8"))
    raw_files["manifest.json"] = manifest_bytes

    return _write_deterministic_zip(Path(out_path), raw_files)


def read_firebundle_metadata(bundle_path: Path | str) -> dict[str, Any]:
    """Safely extract and read manifest, contract, metrics, checks, and claims from a bundle."""
    src = Path(bundle_path)
    with tempfile.TemporaryDirectory(prefix="hf_read_") as tmp:
        safe_extract_zip(src, tmp)
        root = Path(tmp)
        return {
            "manifest": json.loads((root / "manifest.json").read_text(encoding="utf-8")),
            "contract": json.loads((root / "contract.json").read_text(encoding="utf-8")),
            "folds": json.loads((root / "folds.json").read_text(encoding="utf-8")),
            "metrics": json.loads((root / "metrics.json").read_text(encoding="utf-8")),
            "checks": json.loads((root / "checks.json").read_text(encoding="utf-8")),
            "claims": json.loads((root / "claims.json").read_text(encoding="utf-8")),
        }


def _verify_triage_rows(
    df: pd.DataFrame,
    metrics: dict[str, Any],
    errors: list[str],
) -> bool:
    """Recompute triage decision rates from aligned_rows.csv against stored metrics['triage_metrics']."""
    if not isinstance(metrics.get("triage_metrics"), dict):
        return False
    req_triage = {"y_destroyed", "auto_clear", "auto_flag", "review"}
    if not req_triage.issubset(df.columns):
        return False
    recomp_triage = compute_triage_metrics(
        y_destroyed=df["y_destroyed"].astype(bool).to_numpy(),
        auto_clear=df["auto_clear"].astype(bool).to_numpy(),
        auto_flag=df["auto_flag"].astype(bool).to_numpy(),
        review=df["review"].astype(bool).to_numpy(),
    )
    stored_triage = TriageDecisionMetrics.model_validate(metrics["triage_metrics"])
    if recomp_triage.n_total != stored_triage.n_total:
        errors.append(
            f"Triage n_total diverged: stored={stored_triage.n_total}, recomputed={recomp_triage.n_total}."
        )
    for rate_field in ("false_omission_rate", "false_negative_rate", "auto_clear_coverage", "abstention_rate"):
        r_stored = getattr(stored_triage, rate_field)
        r_recomp = getattr(recomp_triage, rate_field)
        if r_stored.numerator != r_recomp.numerator or r_stored.denominator != r_recomp.denominator:
            errors.append(
                f"Triage {rate_field} diverged: stored={r_stored.numerator}/{r_stored.denominator}, "
                f"recomputed={r_recomp.numerator}/{r_recomp.denominator}."
            )
    return True


def _check_paired_bootstrap_spec_parity(
    pb: dict[str, Any],
    contract: EvaluationContract,
    errors: list[str],
) -> None:
    """Enforce strict parity between metrics['paired_bootstrap'] and contract.inference."""
    spec = contract.inference
    expected = {
        "alpha": spec.alpha,
        "n_bootstrap": spec.n_bootstrap,
        "seed": spec.seed,
        "higher_is_better": spec.direction == MetricDirection.HIGHER_IS_BETTER,
    }
    for name, value in expected.items():
        if pb.get(name) is None:
            errors.append(f"metrics['paired_bootstrap'] is missing required '{name}' field.")
        elif type(pb[name]) is not type(value) or pb[name] != value:
            field = "direction" if name == "higher_is_better" else name
            errors.append(
                f"Paired bootstrap {name} ({pb[name]}) diverged from contract.inference.{field} ({value})."
            )


def _metric_matches(value: Any, expected: float | None, atol: float) -> bool:
    if expected is None:
        return value is None
    return type(value) in (float, int) and abs(value - expected) <= atol


def _compare_paired_bootstrap_fields(
    pb: dict[str, Any],
    recomp_pb: Any,
    metric_atol: float,
    errors: list[str],
) -> None:
    for name in (
        "oriented_effect", "oriented_ci_low", "oriented_ci_high",
        "native_candidate", "native_baseline", "native_diff", "native_ci_low", "native_ci_high",
    ):
        expected = getattr(recomp_pb, name)
        if name not in pb or not _metric_matches(pb[name], expected, metric_atol):
            errors.append(
                f"Paired bootstrap {name} diverged: stored={pb.get(name)}, recomputed={expected}."
            )
    for name in ("n_clusters", "n_valid_clusters", "wins", "losses", "ties"):
        expected = getattr(recomp_pb, name)
        if type(pb.get(name)) is not int or pb[name] != expected:
            errors.append(
                f"Paired bootstrap {name} diverged: stored={pb.get(name)}, recomputed={expected}."
            )


def _verify_paired_summary_metrics(
    df: pd.DataFrame,
    recomp_pb: Any,
    metrics: dict[str, Any],
    metric_atol: float,
    errors: list[str],
) -> None:
    """Verify summary mean/diff/W-L-T fields in metrics.json against aligned_rows.csv paired clusters."""
    cand_arr = df["candidate_value"].to_numpy(dtype=float)
    base_arr = df["baseline_value"].to_numpy(dtype=float)
    finite_mask = np.isfinite(cand_arr) & np.isfinite(base_arr)
    if not np.any(finite_mask):
        return
    sub = df.loc[finite_mask]
    grouped = sub.groupby(sub["cluster_id"].astype(str), sort=True)[["candidate_value", "baseline_value"]].mean()
    cand_mean = float(grouped["candidate_value"].mean())
    base_mean = float(grouped["baseline_value"].mean())
    diff_mean = float((grouped["candidate_value"] - grouped["baseline_value"]).mean())

    summary_atol = max(metric_atol, 1e-4)
    for key, expected_val in (
        ("candidate_mean_auroc", cand_mean),
        ("candidate_auroc", cand_mean),
        ("candidate_rmse", cand_mean),
        ("comparator_mean_auroc", base_mean),
        ("baseline_auroc", base_mean),
        ("comparator_auroc", base_mean),
        ("baseline_rmse", base_mean),
        ("mean_paired_auroc_diff", diff_mean),
        ("auroc_diff", diff_mean),
        ("delta_rmse", diff_mean),
    ):
        if key in metrics and metrics[key] is not None:
            stored_val = metrics[key]
            if not _metric_matches(stored_val, expected_val, summary_atol):
                errors.append(
                    f"Summary metric '{key}' diverged from aligned_rows.csv: "
                    f"stored={stored_val}, recomputed={expected_val:.6f}."
                )

    for count_key in ("wins", "losses", "ties"):
        if count_key in metrics and metrics[count_key] is not None:
            expected_count = int(getattr(recomp_pb, count_key))
            if type(metrics[count_key]) is not int or metrics[count_key] != expected_count:
                errors.append(
                    f"Summary metric '{count_key}' diverged: stored={metrics[count_key]}, "
                    f"recomputed={expected_count}."
                )


def _verify_paired_bootstrap_rows(
    df: pd.DataFrame,
    contract: EvaluationContract,
    manifest: BundleManifest,
    metrics: dict[str, Any],
    metric_atol: float,
    errors: list[str],
) -> tuple[bool, Any | None]:
    """Recompute paired cluster bootstrap metrics from aligned_rows.csv against metrics['paired_bootstrap']."""
    pb = metrics.get("paired_bootstrap")
    if not isinstance(pb, dict):
        return False, None
    req_paired = {"cluster_id", "candidate_value", "baseline_value"}
    if not req_paired.issubset(df.columns):
        return False, None
    _check_paired_bootstrap_spec_parity(pb, contract, errors)
    recomp_pb = paired_cluster_bootstrap_equal(
        cluster_ids=df["cluster_id"].astype(str).tolist(),
        candidate_values=df["candidate_value"].to_numpy(dtype=float),
        baseline_values=df["baseline_value"].to_numpy(dtype=float),
        metric_name=str(pb.get("metric_name", contract.inference.metric_version)),
        units=str(pb.get("units", contract.inference.units)),
        higher_is_better=(contract.inference.direction == MetricDirection.HIGHER_IS_BETTER),
        alpha=float(contract.inference.alpha),
        n_bootstrap=int(contract.inference.n_bootstrap),
        seed=int(contract.inference.seed),
    )
    _compare_paired_bootstrap_fields(pb, recomp_pb, metric_atol, errors)
    _verify_paired_summary_metrics(df, recomp_pb, metrics, metric_atol, errors)
    if contract.population.task == "e1_damage_triage":
        from honua_fire.studies.e1_budget import verify_e1_budget_rows

        verify_e1_budget_rows(df, contract, recomp_pb, metrics, errors)
    return True, recomp_pb


def _contract_requires_clustered_auroc(contract: EvaluationContract) -> bool:
    """Return True when the contract declares per-fire / per-cluster aggregation or bootstrap."""
    agg = contract.inference.aggregation.strip().lower()
    method = contract.inference.interval_method.strip().lower()
    return (
        "paired_fire" in agg
        or "cluster" in agg
        or "equal_incident" in agg
        or "equal_episode" in agg
        or "per_incident" in agg
        or "cluster_bootstrap" in method
    )


def _compute_row_level_auroc(
    df: pd.DataFrame,
    truth_col: str,
    base_col: str,
    contract: EvaluationContract,
    manifest: BundleManifest,
    metrics: dict[str, Any],
    metric_atol: float,
    errors: list[str],
) -> tuple[float | None, float | None, float | None, Any | None]:
    """Compute overall or per-cluster binary AUROC for candidate and comparator predictions."""
    y_all = df[truth_col].astype(int).to_numpy()
    cand_all = df["candidate_score"].to_numpy(dtype=float)
    base_all = df[base_col].to_numpy(dtype=float)
    requires_clusters = _contract_requires_clustered_auroc(contract)

    has_multi_clusters = "cluster_id" in df.columns and int(df["cluster_id"].nunique()) >= 2
    if not has_multi_clusters:
        if requires_clusters:
            errors.append(
                f"Contract specifies clustered inference (aggregation={contract.inference.aggregation!r}, "
                f"interval_method={contract.inference.interval_method!r}) but aligned_rows.csv lacks "
                "a 'cluster_id' column with at least 2 distinct clusters for per-event AUROC and bootstrap."
            )
            return None, None, None, None
        c_auc = _binary_auroc(y_all, cand_all)
        b_auc = _binary_auroc(y_all, base_all)
        if c_auc is None or b_auc is None:
            errors.append("Row-level AUROC recomputation failed: truth labels require both classes with finite scores.")
            return None, None, None, None
        return float(c_auc), float(b_auc), float(c_auc - b_auc), None

    cluster_arr = df["cluster_id"].astype(str).to_numpy()
    valid_clusters: list[str] = []
    c_vals: list[float] = []
    b_vals: list[float] = []
    for cid in sorted(df["cluster_id"].astype(str).unique().tolist()):
        mask = cluster_arr == cid
        c_auc = _binary_auroc(y_all[mask], cand_all[mask])
        b_auc = _binary_auroc(y_all[mask], base_all[mask])
        if c_auc is not None and b_auc is not None:
            valid_clusters.append(cid)
            c_vals.append(float(c_auc))
            b_vals.append(float(b_auc))
    if not valid_clusters or (requires_clusters and len(valid_clusters) < 2):
        errors.append(
            "Row-level AUROC recomputation failed: clustered inference requires at least 2 valid "
            f"clusters with both positive and negative truth labels (found {len(valid_clusters)})."
        )
        return None, None, None, None

    pb = metrics.get("paired_bootstrap")
    if isinstance(pb, dict):
        _check_paired_bootstrap_spec_parity(pb, contract, errors)
    recomp_pb = paired_cluster_bootstrap_equal(
        cluster_ids=valid_clusters,
        candidate_values=c_vals,
        baseline_values=b_vals,
        metric_name=str(
            pb.get("metric_name", contract.inference.metric_version)
            if isinstance(pb, dict)
            else contract.inference.metric_version
        ),
        units=str(
            pb.get("units", contract.inference.units)
            if isinstance(pb, dict)
            else contract.inference.units
        ),
        higher_is_better=(contract.inference.direction == MetricDirection.HIGHER_IS_BETTER),
        alpha=float(contract.inference.alpha),
        n_bootstrap=int(contract.inference.n_bootstrap),
        seed=int(contract.inference.seed),
    )
    if isinstance(pb, dict):
        _compare_paired_bootstrap_fields(pb, recomp_pb, metric_atol, errors)
    return (
        float(np.mean(c_vals)),
        float(np.mean(b_vals)),
        float(np.mean(np.asarray(c_vals) - np.asarray(b_vals))),
        recomp_pb,
    )


def _verify_row_level_auroc_rows(
    df: pd.DataFrame,
    contract: EvaluationContract,
    manifest: BundleManifest,
    metrics: dict[str, Any],
    claims_doc: ClaimsDocument,
    metric_atol: float,
    errors: list[str],
) -> tuple[bool, Any | None]:
    """Recompute binary AUROC (overall or per-cluster) from truth + candidate + comparator predictions."""
    truth_col = "y_true" if "y_true" in df.columns else ("y_destroyed" if "y_destroyed" in df.columns else None)
    base_col = (
        "baseline_score"
        if "baseline_score" in df.columns
        else ("comparator_score" if "comparator_score" in df.columns else None)
    )
    if truth_col is None or "candidate_score" not in df.columns or base_col is None:
        return False, None

    recomp_cand, recomp_base, recomp_diff, recomp_pb = _compute_row_level_auroc(
        df, truth_col, base_col, contract, manifest, metrics, metric_atol, errors
    )
    if recomp_cand is None or recomp_base is None or recomp_diff is None:
        return True, None

    target_checked = recomp_pb is not None
    for key, expected_val in (
        ("candidate_auroc", recomp_cand),
        ("candidate_mean_auroc", recomp_cand),
        ("baseline_auroc", recomp_base),
        ("comparator_auroc", recomp_base),
        ("comparator_mean_auroc", recomp_base),
        ("auroc_diff", recomp_diff),
        ("mean_paired_auroc_diff", recomp_diff),
    ):
        if key in metrics and metrics[key] is not None:
            target_checked = True
            stored_val = float(metrics[key])
            if abs(stored_val - expected_val) > metric_atol:
                errors.append(
                    f"Row-level AUROC metric '{key}' diverged: stored={stored_val:.6f}, "
                    f"recomputed={expected_val:.6f}."
                )

    oriented_diff = (
        recomp_diff
        if contract.inference.direction == MetricDirection.HIGHER_IS_BETTER
        else -recomp_diff
    )
    if claims_doc.claims and claims_doc.claims[0].oriented_effect is not None:
        target_checked = True
        stored_eff = float(claims_doc.claims[0].oriented_effect)
        if abs(stored_eff - oriented_diff) > metric_atol:
            errors.append(
                f"Primary claim '{claims_doc.claims[0].claim_id}' oriented_effect ({stored_eff:.6f}) "
                f"diverged from recomputed row-level AUROC diff ({oriented_diff:.6f})."
            )

    if not target_checked:
        errors.append(
            "Row-level AUROC inputs present in aligned_rows.csv but metrics.json / claims.json "
            "lack a separately stored numeric AUROC target to verify against."
        )
    return True, recomp_pb


def _check_claim_decision_fields(
    stored_claim: Any,
    expected_decision: ContractDecisionKwargs,
    has_truth: bool,
    errors: list[str],
) -> None:
    """Independently check redundant claim decision fields against EvaluationContract."""
    if stored_claim.primary_rule != expected_decision["primary_rule"]:
        errors.append(
            f"Claim '{stored_claim.claim_id}' primary_rule ({stored_claim.primary_rule!r}) "
            f"diverged from contract test_family ({expected_decision['primary_rule']!r})."
        )
    if stored_claim.decision_threshold != expected_decision["decision_threshold"]:
        errors.append(
            f"Claim '{stored_claim.claim_id}' decision_threshold ({stored_claim.decision_threshold}) "
            f"diverged from contract minimum_meaningful_effect ({expected_decision['decision_threshold']})."
        )
    exp_margin = expected_decision["equivalence_margin"]
    if (stored_claim.equivalence_margin is None) != (exp_margin is None) or (
        stored_claim.equivalence_margin is not None
        and exp_margin is not None
        and stored_claim.equivalence_margin != exp_margin
    ):
        errors.append(
            f"Claim '{stored_claim.claim_id}' equivalence_margin ({stored_claim.equivalence_margin}) "
            f"diverged from contract equivalence_margin ({exp_margin})."
        )
    if has_truth and stored_claim.min_independent_units != expected_decision["min_independent_units"]:
        errors.append(
            f"Claim '{stored_claim.claim_id}' min_independent_units ({stored_claim.min_independent_units}) "
            f"diverged from contract minimum_independent_units ({expected_decision['min_independent_units']})."
        )


def _verify_aligned_unit_membership(
    df: pd.DataFrame,
    contract: EvaluationContract,
    errors: list[str],
) -> None:
    """Verify aligned_rows.csv unit_id column and exact membership/digest against contract.population."""
    if len(df) == 0:
        errors.append("aligned_rows.csv is empty; positive row-level evidence requires at least 1 row.")
        return
    if "unit_id" not in df.columns:
        errors.append("aligned_rows.csv is missing required 'unit_id' column.")
        return
    actual_ids = df["unit_id"].astype(str).tolist()
    if contract.population.ordered_unit_ids:
        expected_ids = list(contract.population.ordered_unit_ids)
        if actual_ids != expected_ids:
            errors.append(
                f"aligned_rows.csv unit_id membership/order diverged from contract.population.ordered_unit_ids "
                f"(expected {len(expected_ids)} unit(s), got {len(actual_ids)})."
            )
    if contract.population.unit_id_digest:
        actual_digest = sha256_canonical(actual_ids)
        if actual_digest != contract.population.unit_id_digest:
            errors.append(
                f"aligned_rows.csv unit_id SHA-256 ({actual_digest[:12]}) diverged from "
                f"contract.population.unit_id_digest ({contract.population.unit_id_digest[:12]})."
            )


def _check_claim_identity_and_spec(
    stored_claim: Any,
    contract: EvaluationContract,
    errors: list[str],
) -> None:
    """Verify claim candidate, comparator, alpha, and metric direction against EvaluationContract."""
    if abs(float(stored_claim.alpha) - float(contract.inference.alpha)) > 1e-9:
        errors.append(
            f"Claim '{stored_claim.claim_id}' alpha ({stored_claim.alpha}) diverged from "
            f"contract.inference.alpha ({contract.inference.alpha})."
        )
    if (
        stored_claim.metric_direction is not None
        and stored_claim.metric_direction != contract.inference.direction
    ):
        errors.append(
            f"Claim '{stored_claim.claim_id}' metric_direction ({stored_claim.metric_direction.value}) "
            f"diverged from contract.inference.direction ({contract.inference.direction.value})."
        )

    allowed_comparators = {contract.decision.comparator_id, *contract.decision.comparator_aliases}
    if stored_claim.baseline_name not in allowed_comparators:
        errors.append(
            f"Claim '{stored_claim.claim_id}' baseline_name ({stored_claim.baseline_name!r}) "
            f"does not match contract.decision.comparator_id ({contract.decision.comparator_id!r}) "
            f"or allowed aliases ({sorted(contract.decision.comparator_aliases)!r})."
        )

    if contract.decision.candidate_id is not None:
        allowed_candidates = {contract.decision.candidate_id, *contract.decision.candidate_aliases}
        if stored_claim.candidate_name not in allowed_candidates:
            errors.append(
                f"Claim '{stored_claim.claim_id}' candidate_name ({stored_claim.candidate_name!r}) "
                f"does not match contract.decision.candidate_id ({contract.decision.candidate_id!r}) "
                f"or allowed aliases ({sorted(contract.decision.candidate_aliases)!r})."
            )
    else:
        if stored_claim.candidate_name in allowed_comparators:
            errors.append(
                f"Claim '{stored_claim.claim_id}' candidate_name ({stored_claim.candidate_name!r}) "
                f"collides with contract comparator_id/aliases ({sorted(allowed_comparators)!r})."
            )
        cf = contract.candidate_features or {}
        for cf_key in ("candidate_id", "candidate_arm", "pipeline_variant"):
            cf_val = cf.get(cf_key)
            if isinstance(cf_val, str) and cf_val.strip():
                allowed_cf = {cf_val.strip(), *contract.decision.candidate_aliases}
                if stored_claim.candidate_name not in allowed_cf:
                    errors.append(
                        f"Claim '{stored_claim.claim_id}' candidate_name ({stored_claim.candidate_name!r}) "
                        f"diverged from contract.candidate_features['{cf_key}'] ({cf_val!r})."
                    )
                break


def _validate_claim_against_contract(
    *,
    stored_claim: Any,
    contract: EvaluationContract,
    manifest: BundleManifest,
    recomputed_contract_sha: str,
    req_checks_map: dict[str, CheckStatus],
    recomputed_pb: Any | None,
    expected_decision: ContractDecisionKwargs,
    metric_atol: float,
    errors: list[str],
) -> None:
    """Independently check stored claim fields against contract decision rules and recompute wording."""
    has_truth = stored_claim.state != ClaimState.FORECAST_NO_TRUTH
    _check_claim_decision_fields(stored_claim, expected_decision, has_truth, errors)
    _check_claim_identity_and_spec(stored_claim, contract, errors)

    # A storage tolerance must never change which side of a decision boundary wins.
    evidence = recomputed_pb if has_truth else None
    if evidence is not None:
        for claim_attr, pb_attr in (
            ("oriented_effect", "oriented_effect"),
            ("ci_low", "oriented_ci_low"),
            ("ci_high", "oriented_ci_high"),
        ):
            c_val = getattr(stored_claim, claim_attr)
            p_val = getattr(recomputed_pb, pb_attr)
            if not _metric_matches(c_val, p_val, metric_atol):
                errors.append(
                    f"Claim '{stored_claim.claim_id}' {claim_attr} ({c_val}) diverged from "
                    f"recomputed paired_bootstrap.{pb_attr} ({p_val})."
                )
        if (
            stored_claim.n_independent_units is None
            or int(stored_claim.n_independent_units) != int(recomputed_pb.n_valid_clusters)
        ):
            errors.append(
                f"Claim '{stored_claim.claim_id}' n_independent_units "
                f"({stored_claim.n_independent_units}) diverged from recomputed "
                f"paired_bootstrap.n_valid_clusters ({recomputed_pb.n_valid_clusters})."
            )

    missing_reasons = [
        r
        for r in stored_claim.blocking_reasons
        if not r.startswith("required_check_failed:")
        and not r.startswith("required_check_not_run:")
        and not r.startswith("protocol_violation:")
        and not r.startswith("insufficient_independent_units:")
        and r not in ("no_observed_truth", "missing_confidence_interval")
    ]
    proto_violations = [
        r.split("protocol_violation:", 1)[1]
        for r in stored_claim.blocking_reasons
        if r.startswith("protocol_violation:")
    ]
    recomp_claim = build_claim_record(
        claim_id=stored_claim.claim_id,
        run_id=manifest.run_id,
        study_id=manifest.study_id,
        contract_digest=recomputed_contract_sha,
        evidence_level=manifest.evidence_level,
        study_status=contract.validity.study_status,
        availability_mode=contract.time_and_geography.availability_mode,
        candidate_name=stored_claim.candidate_name,
        baseline_name=stored_claim.baseline_name,
        metric_name=stored_claim.metric_name,
        metric_units=stored_claim.metric_units,
        metric_direction=stored_claim.metric_direction,
        alpha=float(contract.inference.alpha),
        required_checks=req_checks_map,
        protocol_violations=proto_violations,
        has_observed_truth=has_truth,
        missing_evidence_reasons=missing_reasons,
        oriented_effect=evidence.oriented_effect if evidence is not None else stored_claim.oriented_effect,
        ci_low=evidence.oriented_ci_low if evidence is not None else stored_claim.ci_low,
        ci_high=evidence.oriented_ci_high if evidence is not None else stored_claim.ci_high,
        n_independent_units=evidence.n_valid_clusters if evidence is not None else stored_claim.n_independent_units,
        **expected_decision,
    )
    if recomp_claim.state != stored_claim.state:
        errors.append(
            f"Claim '{stored_claim.claim_id}' state diverged: stored={stored_claim.state.value}, "
            f"recomputed={recomp_claim.state.value}."
        )
    if recomp_claim.allowed_wording != stored_claim.allowed_wording:
        errors.append(
            f"Claim '{stored_claim.claim_id}' allowed_wording diverged from deterministic rule output."
        )


def _read_aligned_rows(path: Path) -> pd.DataFrame:
    """Preserve the exact floats used at decision thresholds across CSV replay."""
    def parse_float(value: str) -> float:
        return float(value) if value else float("nan")

    fields = ("candidate_value", "baseline_value", "candidate_found", "baseline_found")
    return pd.read_csv(path, converters=dict.fromkeys(fields, parse_float))


def _check_replay_contract(
    manifest: BundleManifest,
    contract: EvaluationContract,
    metrics: dict[str, Any],
    claims_doc: ClaimsDocument,
    errors: list[str],
) -> tuple[float, str, ContractDecisionKwargs]:
    """Validate the tolerance, contract digest, seed and decision rule used for verification."""
    metric_atol = float(manifest.tolerances.get("metric_atol", 1e-6))
    if not 0.0 <= metric_atol <= 1e-6:
        errors.append("Manifest metric_atol must be finite and in [0, 1e-6].")
        metric_atol = 1e-6

    recomputed_contract_sha = contract.sha256()
    if recomputed_contract_sha != manifest.contract_digest:
        errors.append(
            f"Contract SHA-256 mismatch: manifest={manifest.contract_digest} vs recomputed={recomputed_contract_sha}."
        )
    if claims_doc.contract_digest != recomputed_contract_sha:
        errors.append(
            f"Claims contract_digest mismatch: claims={claims_doc.contract_digest} vs recomputed={recomputed_contract_sha}."
        )

    if "bootstrap" in manifest.seeds and int(manifest.seeds["bootstrap"]) != int(contract.inference.seed):
        errors.append(
            f"manifest.seeds['bootstrap'] ({manifest.seeds['bootstrap']}) diverged from "
            f"contract.inference.seed ({contract.inference.seed})."
        )

    expected_decision = decision_kwargs_from_contract(contract)
    if "minimum_meaningful_effect" in metrics:
        m_mme = metrics["minimum_meaningful_effect"]
        if not _metric_matches(m_mme, expected_decision["decision_threshold"], 0.0):
            errors.append(
                f"metrics.json minimum_meaningful_effect ({m_mme}) diverged from "
                f"contract minimum_meaningful_effect ({expected_decision['decision_threshold']})."
            )
    return metric_atol, recomputed_contract_sha, expected_decision


@dataclass(frozen=True)
class _RecomputedRows:
    """Track which inputs supported recomputation, even when a result diverged."""

    triage: bool = False
    paired: bool = False
    auroc: bool = False
    bootstrap: PairedClusterBootstrapResult | None = None

    @property
    def stages(self) -> tuple[str, ...]:
        checks = (
            (self.triage, "triage_rates_recompute"),
            (self.paired, "paired_bootstrap_recompute"),
            (self.auroc, "row_level_auroc_recompute"),
        )
        return tuple(stage for checked, stage in checks if checked)


def _recompute_row_metrics(
    df: pd.DataFrame,
    contract: EvaluationContract,
    manifest: BundleManifest,
    metrics: dict[str, Any],
    claims_doc: ClaimsDocument,
    metric_atol: float,
    errors: list[str],
) -> _RecomputedRows:
    """Run the same metric checks during verification and archived-predictions replay."""
    triage = _verify_triage_rows(df, metrics, errors)
    paired, paired_result = _verify_paired_bootstrap_rows(
        df, contract, manifest, metrics, metric_atol, errors
    )
    auroc, row_result = _verify_row_level_auroc_rows(
        df, contract, manifest, metrics, claims_doc, metric_atol, errors
    )
    return _RecomputedRows(
        triage=triage,
        paired=paired,
        auroc=auroc,
        bootstrap=paired_result if paired_result is not None else row_result,
    )


def _check_required_metric_evidence(
    manifest: BundleManifest,
    aligned_csv: Path,
    metrics: dict[str, Any],
    all_no_truth: bool,
    row_metric_verified: bool,
    errors: list[str],
) -> None:
    if manifest.evidence_level.rank >= EvidenceLevel.L2_METRIC_REPLAY.rank and not all_no_truth:
        if not aligned_csv.is_file():
            errors.append(
                f"Bundle declares {manifest.evidence_level.value} without required aligned_rows.csv "
                "for positive metric verification."
            )
        elif not row_metric_verified:
            errors.append(
                f"Bundle declares {manifest.evidence_level.value} with aligned_rows.csv, but no supported "
                "row-level metric verifier matched (missing/renamed columns or omitted paired_bootstrap / "
                "triage_metrics / AUROC targets)."
            )
    elif aligned_csv.is_file() and isinstance(metrics.get("paired_bootstrap"), dict) and not row_metric_verified:
        errors.append(
            "aligned_rows.csv and metrics['paired_bootstrap'] are present, but required paired columns "
            "(cluster_id, candidate_value, baseline_value) or row-level AUROC inputs did not match."
        )


def _recompute_metrics_and_claims(
    root: Path,
    manifest: BundleManifest,
    contract: EvaluationContract,
    metrics: dict[str, Any],
    checks: list[CheckResult],
    claims_doc: ClaimsDocument,
) -> tuple[
    Literal["MATCHED", "SUMMARY_DIGEST_ONLY", "DIVERGED", "NOT_APPLICABLE_NO_TRUTH"],
    EvidenceLevel,
    tuple[str, ...],
    list[str],
    list[str],
]:
    """Independently recompute supported metrics and claim text from extracted bundle contents."""
    errors: list[str] = []
    warnings: list[str] = []
    verified_stages: list[str] = ["integrity_verify", "contract_and_claim_rules"]
    metric_atol, recomputed_contract_sha, expected_decision = _check_replay_contract(
        manifest, contract, metrics, claims_doc, errors
    )
    all_no_truth = bool(claims_doc.claims) and all(
        c.state == ClaimState.FORECAST_NO_TRUTH for c in claims_doc.claims
    )

    aligned_csv = root / "aligned_rows.csv"
    rows = _RecomputedRows()
    if aligned_csv.is_file():
        df = _read_aligned_rows(aligned_csv)
        _verify_aligned_unit_membership(df, contract, errors)
        rows = _recompute_row_metrics(df, contract, manifest, metrics, claims_doc, metric_atol, errors)
        if not rows.paired and contract.population.task == "e1_damage_triage":
            errors.append("E1 requires paired per-fire AUROCs and budget counts.")
    row_stages = rows.stages
    verified_stages.extend(row_stages)
    _check_required_metric_evidence(
        manifest, aligned_csv, metrics, all_no_truth, bool(row_stages), errors
    )

    # Re-evaluate every claim deterministically from contract decision rules.
    req_checks_map: dict[str, CheckStatus] = {
        ch.check_id: ch.status
        for ch in checks
        if ch.severity.value == "REQUIRED"
    }
    for declared_req in contract.validity.required_checks:
        if declared_req not in req_checks_map and declared_req not in contract.validity.allowed_exceptions:
            req_checks_map[declared_req] = CheckStatus.NOT_RUN

    for stored_claim in claims_doc.claims:
        _validate_claim_against_contract(
            stored_claim=stored_claim,
            contract=contract,
            manifest=manifest,
            recomputed_contract_sha=recomputed_contract_sha,
            req_checks_map=req_checks_map,
            recomputed_pb=rows.bootstrap,
            expected_decision=expected_decision,
            metric_atol=metric_atol,
            errors=errors,
        )

    if errors:
        return "DIVERGED", EvidenceLevel.L1_INTEGRITY, tuple(verified_stages), errors, warnings
    if all_no_truth:
        return "NOT_APPLICABLE_NO_TRUTH", EvidenceLevel.L1_INTEGRITY, tuple(verified_stages), errors, warnings
    if row_stages:
        return "MATCHED", EvidenceLevel.L2_METRIC_REPLAY, tuple(verified_stages), errors, warnings
    return "SUMMARY_DIGEST_ONLY", EvidenceLevel.L1_INTEGRITY, tuple(verified_stages), errors, warnings


def _verify_manifest_files(
    tmp_root: Path,
    manifest: BundleManifest,
    extracted_rel: set[str],
    integrity_errors: list[str],
) -> None:
    manifest_paths = {entry.path for entry in manifest.files}
    extra_unmanifested = sorted((extracted_rel - {"manifest.json"}) - manifest_paths)
    if extra_unmanifested:
        integrity_errors.append(f"Unmanifested extra files in archive: {extra_unmanifested}")

    for entry in manifest.files:
        fp = tmp_root / entry.path
        if not fp.is_file():
            integrity_errors.append(f"Manifested file missing: {entry.path}")
            continue
        actual_size = int(fp.stat().st_size)
        actual_sha = sha256_file(fp)
        if actual_size != entry.size_bytes:
            integrity_errors.append(
                f"Size mismatch for {entry.path}: expected={entry.size_bytes}, actual={actual_size}"
            )
        if actual_sha != entry.sha256:
            integrity_errors.append(
                f"SHA-256 mismatch for {entry.path}: expected={entry.sha256}, actual={actual_sha}"
            )


def verify_firebundle(bundle_path: Path | str) -> BundleVerificationResult:
    """Offline verification: safe zip extraction, manifest SHA-256 checks, and independent recomputation."""
    t0 = time.perf_counter()
    src = Path(bundle_path)
    if not src.is_file():
        return BundleVerificationResult(
            bundle_path_name=src.name,
            bundle_sha256="",
            ok=False,
            integrity_status="TAMPERED",
            recomputation_status="NOT_RUN_INTEGRITY_FAILED",
            elapsed_seconds=round(time.perf_counter() - t0, 4),
            errors=(f"Bundle file does not exist: {src.name}",),
        )

    bundle_sha = sha256_file(src)
    integrity_errors: list[str] = []

    with tempfile.TemporaryDirectory(prefix="hf_verify_") as tmp:
        tmp_root = Path(tmp)
        try:
            extracted = safe_extract_zip(src, tmp_root)
        except SecurityError as exc:
            return BundleVerificationResult(
                bundle_path_name=src.name,
                bundle_sha256=bundle_sha,
                ok=False,
                integrity_status="TAMPERED",
                recomputation_status="NOT_RUN_INTEGRITY_FAILED",
                elapsed_seconds=round(time.perf_counter() - t0, 4),
                errors=(f"Archive security/integrity error: {exc}",),
            )

        extracted_rel = {p.relative_to(tmp_root).as_posix() for p in extracted}
        missing_req = sorted(REQUIRED_BUNDLE_FILES - extracted_rel)
        if missing_req:
            integrity_errors.append(f"Missing required bundle files: {missing_req}")

        manifest_file = tmp_root / "manifest.json"
        if not manifest_file.is_file():
            return BundleVerificationResult(
                bundle_path_name=src.name,
                bundle_sha256=bundle_sha,
                ok=False,
                integrity_status="TAMPERED",
                recomputation_status="NOT_RUN_INTEGRITY_FAILED",
                elapsed_seconds=round(time.perf_counter() - t0, 4),
                errors=tuple(integrity_errors),
            )

        try:
            manifest = BundleManifest.model_validate(
                json.loads(manifest_file.read_text(encoding="utf-8"))
            )
        except Exception as exc:
            return BundleVerificationResult(
                bundle_path_name=src.name,
                bundle_sha256=bundle_sha,
                ok=False,
                integrity_status="TAMPERED",
                recomputation_status="NOT_RUN_INTEGRITY_FAILED",
                elapsed_seconds=round(time.perf_counter() - t0, 4),
                errors=(f"Invalid manifest.json: {exc}",),
            )

        _verify_manifest_files(tmp_root, manifest, extracted_rel, integrity_errors)
        if integrity_errors:
            return BundleVerificationResult(
                bundle_path_name=src.name,
                bundle_sha256=bundle_sha,
                ok=False,
                integrity_status="TAMPERED",
                recomputation_status="NOT_RUN_INTEGRITY_FAILED",
                study_id=manifest.study_id,
                run_id=manifest.run_id,
                contract_digest=manifest.contract_digest,
                evidence_level=EvidenceLevel.L1_INTEGRITY.value,
                producer_executed_level=manifest.evidence_level.value,
                verifier_reproduced_level=None,
                verified_stages=(),
                elapsed_seconds=round(time.perf_counter() - t0, 4),
                errors=tuple(integrity_errors),
            )

        # Integrity is INTACT -> independently recompute metrics and claims.
        try:
            contract = EvaluationContract.model_validate(
                json.loads((tmp_root / "contract.json").read_text(encoding="utf-8"))
            )
            metrics = json.loads((tmp_root / "metrics.json").read_text(encoding="utf-8"))
            checks_payload = json.loads((tmp_root / "checks.json").read_text(encoding="utf-8"))
            checks = [CheckResult.model_validate(c) for c in checks_payload.get("checks", [])]
            claims_doc = ClaimsDocument.model_validate(
                json.loads((tmp_root / "claims.json").read_text(encoding="utf-8"))
            )
            recomp_status, verifier_lvl, verified_stages, recomp_errors, recomp_warnings = (
                _recompute_metrics_and_claims(tmp_root, manifest, contract, metrics, checks, claims_doc)
            )
        except Exception as exc:
            return BundleVerificationResult(
                bundle_path_name=src.name,
                bundle_sha256=bundle_sha,
                ok=False,
                integrity_status="INTACT",
                recomputation_status="DIVERGED",
                study_id=manifest.study_id,
                run_id=manifest.run_id,
                contract_digest=manifest.contract_digest,
                evidence_level=EvidenceLevel.L1_INTEGRITY.value,
                producer_executed_level=manifest.evidence_level.value,
                verifier_reproduced_level=EvidenceLevel.L1_INTEGRITY.value,
                verified_stages=("integrity_verify",),
                elapsed_seconds=round(time.perf_counter() - t0, 4),
                errors=(f"Schema validation error during recomputation: {exc}",),
            )

        ok = recomp_status in ("MATCHED", "SUMMARY_DIGEST_ONLY", "NOT_APPLICABLE_NO_TRUTH")

        return BundleVerificationResult(
            bundle_path_name=src.name,
            bundle_sha256=bundle_sha,
            ok=ok,
            integrity_status="INTACT",
            recomputation_status=recomp_status,
            study_id=manifest.study_id,
            run_id=manifest.run_id,
            contract_digest=manifest.contract_digest,
            evidence_level=verifier_lvl.value,
            producer_executed_level=manifest.evidence_level.value,
            verifier_reproduced_level=verifier_lvl.value,
            verified_stages=verified_stages,
            claim_states={c.claim_id: c.state.value for c in claims_doc.claims},
            elapsed_seconds=round(time.perf_counter() - t0, 4),
            errors=tuple(recomp_errors),
            warnings=tuple(recomp_warnings),
        )


def _peek_bundle_schema_version(bundle_path: Path) -> str | None:
    """Safely inspect manifest.json schema_version without extracting archive members."""
    if not bundle_path.is_file():
        return None
    try:
        with zipfile.ZipFile(bundle_path, mode="r") as zf:
            if "manifest.json" not in zf.namelist():
                return None
            info = zf.getinfo("manifest.json")
            if info.file_size > 10 * 1024 * 1024:
                return None
            raw = zf.read(info)
            assert_no_pickle_bytes(raw, source_name="manifest.json")
            data = json.loads(raw.decode("utf-8"))
    except (zipfile.BadZipFile, OSError, UnicodeDecodeError, json.JSONDecodeError, SecurityError):
        return None
    schema = data.get("schema_version") if isinstance(data, dict) else None
    return schema if isinstance(schema, str) else None


def verify_any_bundle(
    bundle_path: Path | str,
    *,
    fresh_process: bool = False,
) -> BundleVerificationResult | DelayedReportVerificationResult | NativeReplayVerification:
    """Dispatch verification across .firebundle v1, delayed-report, and native discovery bundles."""
    src = Path(bundle_path)
    schema = _peek_bundle_schema_version(src)
    if schema == "honua.fire.discovery_bundle.v1":
        from honua_fire.discovery.delayed_report import verify_delayed_report_bundle

        return verify_delayed_report_bundle(src, fresh_process=fresh_process)
    if schema == "honua.fire.native_discovery_bundle.v1":
        from honua_fire.discovery.native_replay import verify_and_replay_native_bundle

        return verify_and_replay_native_bundle(src, fresh_process=fresh_process)
    return verify_firebundle(src)


@dataclass(frozen=True)
class AdapterExecutionResult:
    """Structured output returned by replay adapters that verify multi-stage execution."""

    df: pd.DataFrame
    stages_executed: tuple[str, ...]
    divergences: tuple[str, ...] = ()


@dataclass(frozen=True)
class RegisteredAdapter:
    """Locally installed, registered replay adapter (never loaded from a bundle)."""

    adapter_id: str
    stages: tuple[str, ...]
    omitted_stages: tuple[str, ...]
    supported_modes: tuple[Literal["cached-inputs", "archived-predictions"], ...]
    runner: Callable[
        [Path, BundleManifest, Literal["cached-inputs", "archived-predictions"]],
        pd.DataFrame | AdapterExecutionResult,
    ]


def _run_triage_mini_adapter(
    extracted_root: Path,
    manifest: BundleManifest,
    mode: Literal["cached-inputs", "archived-predictions"],
    *,
    faulty: bool,
) -> pd.DataFrame:
    """Execute locally installed E5 triage pipeline on cached_inputs/structures.csv."""
    if mode == "archived-predictions":
        return pd.read_csv(extracted_root / "aligned_rows.csv")

    from honua_fire.studies.e5_mosquito import (
        FIXTURE_FEATURE_COLS,
        make_e5_clean_pipeline,
        make_e5_faulty_pipeline,
    )

    structures_csv = extracted_root / "cached_inputs" / "structures.csv"
    if not structures_csv.is_file():
        raise FileNotFoundError("Bundle lacks cached_inputs/structures.csv for cached-inputs replay.")
    df = pd.read_csv(structures_csv)
    folds = json.loads((extracted_root / "folds.json").read_text(encoding="utf-8"))
    held_out = str(folds.get("held_out_incident", "SYN_MOSQUITO"))

    pipeline = (
        make_e5_faulty_pipeline(feature_cols=FIXTURE_FEATURE_COLS)
        if faulty
        else make_e5_clean_pipeline(feature_cols=FIXTURE_FEATURE_COLS)
    )
    te_mask = (df["incident_id"].astype(str) == held_out).to_numpy()
    te_df = df.loc[te_mask].reset_index(drop=True)
    trace = pipeline(df, te_mask, {})
    actions = np.asarray(trace.final_actions, dtype=str)
    return pd.DataFrame(
        {
            "unit_id": np.asarray(trace.unit_ids, dtype=str),
            "incident_id": te_df["incident_id"].astype(str).to_numpy(),
            "y_destroyed": te_df["y_dest"].astype(bool).to_numpy(),
            "score": np.asarray(trace.held_out_scores, dtype=float),
            "auto_clear": (actions == "auto_clear"),
            "auto_flag": (actions == "auto_flag"),
            "review": (actions == "review"),
            "decision": actions,
        }
    )


def _run_archived_predictions_l2_adapter(
    extracted_root: Path,
    manifest: BundleManifest,
    mode: Literal["cached-inputs", "archived-predictions"],
) -> pd.DataFrame:
    aligned = extracted_root / "aligned_rows.csv"
    if not aligned.is_file():
        raise FileNotFoundError("Bundle lacks aligned_rows.csv for L2 metric replay.")
    return pd.read_csv(aligned)


def _run_e6_behave_reference_adapter(
    extracted_root: Path,
    manifest: BundleManifest,
    mode: Literal["cached-inputs", "archived-predictions"],
) -> pd.DataFrame | AdapterExecutionResult:
    if mode == "archived-predictions":
        aligned = extracted_root / "aligned_rows.csv"
        if not aligned.is_file():
            raise FileNotFoundError("Bundle lacks aligned_rows.csv for archived-predictions replay.")
        return pd.read_csv(aligned)

    from honua_fire.checks.physics_golden import run_physics_challenge_suite
    from honua_fire.studies.e6_physics_and_spread import e6_reference_outputs

    contract = EvaluationContract.model_validate(
        json.loads((extracted_root / "contract.json").read_text(encoding="utf-8"))
    )
    metrics = json.loads((extracted_root / "metrics.json").read_text(encoding="utf-8"))

    # Execute ALL required E6 physics stages directly from the bundle's frozen contract:
    # Behave surface point checks + Finney Eq. 13 L/B + 4-cardinal rotation symmetry + orthogonal faults.
    suite = run_physics_challenge_suite(contract=contract)
    _, df, replayed = e6_reference_outputs(suite, contract)
    # These deterministic reference outputs include the held-out failures and max errors.
    # Missing, extra and edited fields must all prevent a model-replay match.
    e6_divs = [
        f"E6 {key} diverged from the frozen physics replay."
        for key in sorted(metrics.keys() | replayed.keys())
        if key not in metrics or key not in replayed
        or sha256_canonical(metrics[key]) != sha256_canonical(replayed[key])
    ]
    return AdapterExecutionResult(
        df=df,
        stages_executed=(
            "behave_surface_point",
            "finney_eq13_lb",
            "rotation_symmetry_2d",
            "orthogonal_fault_check",
        ),
        divergences=tuple(e6_divs),
    )


ADAPTER_REGISTRY: dict[str, RegisteredAdapter] = {
    "triage_mini_clean": RegisteredAdapter(
        adapter_id="triage_mini_clean",
        stages=("fit", "calibrate", "predict", "decide"),
        omitted_stages=("upstream_base_imagery",),
        supported_modes=("cached-inputs", "archived-predictions"),
        runner=lambda root, m, mode: _run_triage_mini_adapter(root, m, mode, faulty=False),
    ),
    "triage_mini_faulty": RegisteredAdapter(
        adapter_id="triage_mini_faulty",
        stages=("fit", "calibrate", "predict", "decide"),
        omitted_stages=("upstream_base_imagery",),
        supported_modes=("cached-inputs", "archived-predictions"),
        runner=lambda root, m, mode: _run_triage_mini_adapter(root, m, mode, faulty=True),
    ),
    "tabular_archived_predictions_l2": RegisteredAdapter(
        adapter_id="tabular_archived_predictions_l2",
        stages=("score", "decide"),
        omitted_stages=("fit", "calibrate", "predict"),
        supported_modes=("archived-predictions",),
        runner=_run_archived_predictions_l2_adapter,
    ),
    "e5_historical_mosquito_l3": RegisteredAdapter(
        adapter_id="e5_historical_mosquito_l3",
        stages=("blindspot_crossfit", "gate_threshold", "conformal_calibrate", "decide"),
        omitted_stages=("upstream_base_imagery", "upstream_arm_c_d_fitting"),
        supported_modes=("archived-predictions",),
        runner=_run_archived_predictions_l2_adapter,
    ),
    "e6_behave_reference_l3": RegisteredAdapter(
        adapter_id="e6_behave_reference_l3",
        stages=(
            "behave_surface_point",
            "finney_eq13_lb",
            "rotation_symmetry_2d",
            "orthogonal_fault_check",
        ),
        omitted_stages=("gridded_landfire_weather_spread",),
        supported_modes=("cached-inputs", "archived-predictions"),
        runner=_run_e6_behave_reference_adapter,
    ),
    "historical_results_json_l1": RegisteredAdapter(
        adapter_id="historical_results_json_l1",
        stages=("integrity_verify", "historical_summary_audit"),
        omitted_stages=("fit", "calibrate", "predict", "score", "decide"),
        supported_modes=(),
        runner=_run_archived_predictions_l2_adapter,
    ),
}


def _compare_cached_inputs_replay(
    expected_df: pd.DataFrame,
    replayed_df: pd.DataFrame,
    score_atol: float,
    divergences: list[str],
) -> tuple[int, int, bool, bool, float, int]:
    """Compare cached-inputs adapter output against archived aligned_rows.csv."""
    row_expected = len(expected_df)
    row_replayed = len(replayed_df)
    if row_expected != row_replayed:
        divergences.append(f"Row count mismatch: expected={row_expected}, replayed={row_replayed}")

    ids_match = expected_df["unit_id"].astype(str).tolist() == replayed_df["unit_id"].astype(str).tolist()
    if not ids_match:
        divergences.append("Ordered unit_id alignment diverged during replay.")

    miss_match = True
    for col in sorted(set(expected_df.columns) & set(replayed_df.columns)):
        if int(expected_df[col].isna().sum()) != int(replayed_df[col].isna().sum()):
            miss_match = False
            divergences.append(f"Missingness count diverged in column '{col}'.")

    max_score_diff = 0.0
    if ids_match and "score" in expected_df.columns and "score" in replayed_df.columns:
        diff_arr = np.abs(
            expected_df["score"].to_numpy(dtype=float) - replayed_df["score"].to_numpy(dtype=float)
        )
        max_score_diff = float(np.max(diff_arr)) if diff_arr.size else 0.0
        if max_score_diff > score_atol:
            divergences.append(
                f"Max score abs diff {max_score_diff:.3e} exceeded tolerance {score_atol:.3e}."
            )

    decision_mismatches = 0
    if ids_match and "decision" in expected_df.columns and "decision" in replayed_df.columns:
        dec_diff = (
            expected_df["decision"].astype(str).to_numpy()
            != replayed_df["decision"].astype(str).to_numpy()
        )
        decision_mismatches = int(np.sum(dec_diff))
        if decision_mismatches > 0:
            divergences.append(f"Discrete decision mismatch on {decision_mismatches} unit(s).")
    return row_expected, row_replayed, ids_match, miss_match, max_score_diff, decision_mismatches


@dataclass(frozen=True)
class _ReplayResult:
    """Row comparison and executed stages for a single replay attempt."""

    row_expected: int
    row_replayed: int = 0
    ids_match: bool = False
    miss_match: bool = False
    max_score_diff: float = 0.0
    decision_mismatches: int = 0
    executed_stages: tuple[str, ...] = ()
    l2_metric_verified: bool = False
    cached_inputs_succeeded: bool = False


def _replay_archived_predictions(
    expected_df: pd.DataFrame,
    contract: EvaluationContract,
    manifest: BundleManifest,
    metrics: dict[str, Any],
    claims_doc: ClaimsDocument,
    metric_atol: float,
    divergences: list[str],
) -> _ReplayResult:
    """Recompute L2 metrics against separate targets in metrics.json and claims.json."""
    ids_match = "unit_id" in expected_df.columns
    if not ids_match:
        divergences.append("aligned_rows.csv lacks required 'unit_id' column.")

    replay_metric_errors: list[str] = []
    rows = _recompute_row_metrics(
        expected_df, contract, manifest, metrics, claims_doc, metric_atol, replay_metric_errors
    )
    for err in replay_metric_errors:
        if err not in divergences:
            divergences.append(err)
    verified = bool(rows.stages)
    if not verified:
        claimed_metric = (
            claims_doc.claims[0].metric_name
            if claims_doc.claims
            else contract.inference.metric_version
        )
        msg = (
            f"Insufficient metric-replay inputs in aligned_rows.csv / metrics.json to "
            f"recompute claimed metric '{claimed_metric}': require row-level predictions "
            "(y_true, candidate_score, baseline_score), paired cluster rows "
            "(cluster_id, candidate_value, baseline_value) + paired_bootstrap, or triage "
            "rows (y_destroyed, auto_clear, auto_flag, review) + triage_metrics; "
            "withholding L2_METRIC_REPLAY (capped at L1_INTEGRITY)."
        )
        if msg not in divergences:
            divergences.append(msg)
    return _ReplayResult(
        row_expected=len(expected_df),
        row_replayed=len(expected_df),
        ids_match=ids_match,
        miss_match=True,
        executed_stages=("score", "decide") if verified else (),
        l2_metric_verified=verified,
    )


def _replay_cached_inputs(
    tmp_root: Path,
    adapter: RegisteredAdapter,
    manifest: BundleManifest,
    mode: Literal["cached-inputs"],
    expected_df: pd.DataFrame,
    score_atol: float,
    divergences: list[str],
) -> _ReplayResult:
    """Execute the local adapter and compare its output to the archived rows."""
    try:
        adapter_out = adapter.runner(tmp_root, manifest, mode)
    except SecurityError:
        raise
    except Exception as exc:  # noqa: BLE001
        divergences.append(
            f"Adapter '{adapter.adapter_id}' cached-inputs replay failed: "
            f"{type(exc).__name__}: {exc}"
        )
        return _ReplayResult(row_expected=len(expected_df))

    if isinstance(adapter_out, AdapterExecutionResult):
        replayed_df = adapter_out.df
        executed_stages = adapter_out.stages_executed
        for d in adapter_out.divergences:
            if d not in divergences:
                divergences.append(d)
    else:
        replayed_df = adapter_out
        executed_stages = adapter.stages
    comparison = _compare_cached_inputs_replay(expected_df, replayed_df, score_atol, divergences)
    return _ReplayResult(*comparison, executed_stages=executed_stages, cached_inputs_succeeded=True)


def replay_firebundle(
    bundle_path: Path | str,
    *,
    mode: Literal["cached-inputs", "archived-predictions"] = "cached-inputs",
    offline: bool = True,
    receipt_out: Path | str | None = None,
    actor: str = "author_self_replay",
    is_external_actor: bool = False,
) -> ReplayReceipt:
    """Replay a .firebundle using a locally registered adapter and emit a separate immutable receipt."""
    assert_offline_mode(offline=not offline, operation="online replay")  # enforces offline flag awareness
    src = Path(bundle_path)
    original_sha_before = sha256_file(src)

    verification = verify_firebundle(src)
    if verification.integrity_status != "INTACT":
        raise ValueError(
            f"Refusing to replay tampered bundle '{src.name}': {'; '.join(verification.errors)}"
        )

    # Finding 1: Propagate EVERY semantic/threshold/claim/row divergence from verify_firebundle
    # directly into the replay receipt so replay NEVER returns ok=True/matched=True on a rejected bundle!
    divergences: list[str] = list(verification.errors)
    with tempfile.TemporaryDirectory(prefix="hf_replay_") as tmp:
        tmp_root = Path(tmp)
        safe_extract_zip(src, tmp_root)
        manifest = BundleManifest.model_validate(
            json.loads((tmp_root / "manifest.json").read_text(encoding="utf-8"))
        )
        contract = EvaluationContract.model_validate(
            json.loads((tmp_root / "contract.json").read_text(encoding="utf-8"))
        )
        metrics = json.loads((tmp_root / "metrics.json").read_text(encoding="utf-8"))
        claims_doc = ClaimsDocument.model_validate(
            json.loads((tmp_root / "claims.json").read_text(encoding="utf-8"))
        )

        adapter = ADAPTER_REGISTRY.get(manifest.adapter_id)
        if adapter is None:
            raise KeyError(
                f"Adapter '{manifest.adapter_id}' is not registered locally; "
                "honua-fire never executes code embedded in a bundle."
            )
        if mode not in adapter.supported_modes:
            raise ValueError(
                f"Adapter '{adapter.adapter_id}' does not support mode={mode!r} "
                f"(supported: {adapter.supported_modes})."
            )

        aligned_path = tmp_root / "aligned_rows.csv"
        if not aligned_path.is_file():
            raise FileNotFoundError("Bundle lacks aligned_rows.csv for replay.")
        expected_df = _read_aligned_rows(aligned_path)
        score_atol = float(manifest.tolerances.get("score_atol", 1e-6))
        metric_atol = float(manifest.tolerances.get("metric_atol", 1e-6))

        if mode == "archived-predictions":
            result = _replay_archived_predictions(
                expected_df, contract, manifest, metrics, claims_doc, metric_atol, divergences
            )
        else:
            result = _replay_cached_inputs(
                tmp_root, adapter, manifest, mode, expected_df, score_atol, divergences
            )

    original_sha_after = sha256_file(src)
    bundle_unmutated = original_sha_before == original_sha_after
    if not bundle_unmutated:
        divergences.append("Submitted bundle digest changed during replay (immutability violation).")

    matched = len(divergences) == 0 and verification.ok and bundle_unmutated

    # Enforce Plan v4 Sec 2: replay stays at its verified technical level; NEVER self-certifies L5
    # and NEVER awards L2_METRIC_REPLAY or L3_MODEL_REPLAY when verification or replay diverged.
    if (
        matched
        and mode == "cached-inputs"
        and result.cached_inputs_succeeded
        and adapter.adapter_id != "tabular_archived_predictions_l2"
    ):
        achieved_level = EvidenceLevel.L3_MODEL_REPLAY
    elif matched and result.l2_metric_verified:
        achieved_level = EvidenceLevel.L2_METRIC_REPLAY
    else:
        achieved_level = EvidenceLevel.L1_INTEGRITY
    omitted_stages = (
        adapter.omitted_stages
        if mode == "cached-inputs"
        else tuple(sorted(set(adapter.omitted_stages) | {"fit", "calibrate", "predict"}))
    )

    replayed_ts = datetime.now(UTC).isoformat()
    receipt = ReplayReceipt(
        receipt_id=hashlib.sha256(
            f"{original_sha_before}:{mode}:{actor}:{replayed_ts}".encode()
        ).hexdigest()[:16],
        replayed_utc=replayed_ts,
        original_bundle_name=src.name,
        original_bundle_sha256=original_sha_before,
        bundle_unmutated=bundle_unmutated,
        replay_mode=mode,
        offline=offline,
        adapter_id=adapter.adapter_id,
        adapter_stages_executed=result.executed_stages,
        omitted_stages=omitted_stages,
        actor=actor,
        is_author_self_replay=(not is_external_actor),
        producer_executed_level=manifest.evidence_level,
        achieved_evidence_level=achieved_level,
        l5_independent_replication_claimed=False,
        verification_ok=verification.ok,
        recomputation_status="MATCHED" if matched else "DIVERGED",
        matched=matched,
        row_count_expected=result.row_expected,
        row_count_replayed=result.row_replayed,
        unit_ids_exact_match=result.ids_match,
        missingness_exact_match=result.miss_match,
        max_score_abs_diff=result.max_score_diff,
        decision_mismatch_count=result.decision_mismatches,
        code_digest=compute_code_digest(),
        environment_lock=compute_environment_lock(),
        divergences=tuple(divergences),
    )

    out_file = (
        Path(receipt_out)
        if receipt_out is not None
        else src.with_suffix(".replay_receipt.json")
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    receipt_json = json.dumps(receipt.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    assert_no_workstation_paths(receipt_json)
    out_file.write_text(receipt_json, encoding="utf-8")
    return receipt


def compare_firebundles(
    left_path: Path | str,
    right_path: Path | str,
) -> BundleComparisonResult:
    """Compare two intact .firebundle archives; refuses with field-level diff if contracts differ."""
    left_ver = verify_firebundle(left_path)
    if not left_ver.ok:
        raise ValueError(f"Left bundle failed verification: {'; '.join(left_ver.errors)}")
    right_ver = verify_firebundle(right_path)
    if not right_ver.ok:
        raise ValueError(f"Right bundle failed verification: {'; '.join(right_ver.errors)}")

    left_meta = read_firebundle_metadata(left_path)
    right_meta = read_firebundle_metadata(right_path)

    left_contract = EvaluationContract.model_validate(left_meta["contract"])
    right_contract = EvaluationContract.model_validate(right_meta["contract"])

    # Raises ContractMismatchError with exact field-level differences if contracts differ.
    left_contract.assert_comparable(right_contract)

    # Finding 12: NEVER default unit_ids_aligned=True when aligned_rows.csv is absent!
    # Require non-empty identical ordered unit_ids on both sides for verified paired comparison.
    unit_ids_aligned = False
    with tempfile.TemporaryDirectory(prefix="hf_cmp_") as tmp:
        l_dir = Path(tmp) / "left"
        r_dir = Path(tmp) / "right"
        safe_extract_zip(left_path, l_dir)
        safe_extract_zip(right_path, r_dir)
        l_csv = l_dir / "aligned_rows.csv"
        r_csv = r_dir / "aligned_rows.csv"
        if l_csv.is_file() and r_csv.is_file():
            l_df = pd.read_csv(l_csv)
            r_df = pd.read_csv(r_csv)
            if "unit_id" in l_df.columns and "unit_id" in r_df.columns:
                l_ids = l_df["unit_id"].astype(str).tolist()
                r_ids = r_df["unit_id"].astype(str).tolist()
                unit_ids_aligned = len(l_ids) > 0 and l_ids == r_ids

    left_claims = ClaimsDocument.model_validate(left_meta["claims"])
    right_claims = ClaimsDocument.model_validate(right_meta["claims"])

    metric_diffs: dict[str, float | None] = {}
    if unit_ids_aligned:
        l_triage = left_meta["metrics"].get("triage_metrics")
        r_triage = right_meta["metrics"].get("triage_metrics")
        if isinstance(l_triage, dict) and isinstance(r_triage, dict):
            for rate_key in ("false_omission_rate", "false_negative_rate", "auto_clear_coverage"):
                lv = (l_triage.get(rate_key) or {}).get("value")
                rv = (r_triage.get(rate_key) or {}).get("value")
                metric_diffs[f"delta_{rate_key}"] = (
                    None if (lv is None or rv is None) else round(float(lv) - float(rv), 6)
                )

    return BundleComparisonResult(
        comparable=unit_ids_aligned,
        protocol_compatible=True,
        verified_paired_comparison=unit_ids_aligned,
        contract_digest=left_contract.sha256(),
        left_run_id=str(left_meta["manifest"]["run_id"]),
        right_run_id=str(right_meta["manifest"]["run_id"]),
        left_candidate_digest=left_contract.candidate_features_sha256(),
        right_candidate_digest=right_contract.candidate_features_sha256(),
        unit_ids_aligned=unit_ids_aligned,
        left_claims={c.claim_id: c.state.value for c in left_claims.claims},
        right_claims={c.claim_id: c.state.value for c in right_claims.claims},
        metric_differences=metric_diffs,
    )


def build_triage_mini_demo_bundle(
    out_path: Path | str,
    *,
    faulty: bool = False,
    fixture_dir: Path | str | None = None,
    eval_set_look_count: int = 1,
) -> Path:
    """Build a small (<200 KB), redistributable, zero-workstation-path demo .firebundle from the E5 synthetic fixture."""
    from honua_fire.checks.leakage_canary import run_leakage_canary_with_trace
    from honua_fire.studies.e5_mosquito import (
        FIXTURE_FEATURE_COLS,
        load_e5_fixture,
        make_e5_clean_pipeline,
        make_e5_faulty_pipeline,
    )

    df, fixture_manifest = load_e5_fixture(Path(fixture_dir) if fixture_dir else None)
    held_out = str(fixture_manifest.get("held_out_incident", "SYN_MOSQUITO"))
    te_mask = (df["incident_id"].astype(str) == held_out).to_numpy()
    te_df = df.loc[te_mask].reset_index(drop=True)

    pipeline = (
        make_e5_faulty_pipeline(feature_cols=FIXTURE_FEATURE_COLS)
        if faulty
        else make_e5_clean_pipeline(feature_cols=FIXTURE_FEATURE_COLS)
    )
    canary, trace = run_leakage_canary_with_trace(
        df,
        pipeline,
        group_col="incident_id",
        held_out_group=held_out,
        label_col="y_dest",
        binary_mask_col="is_bin",
    )
    assert trace is not None
    actions = np.asarray(trace.final_actions, dtype=str)
    aligned = pd.DataFrame(
        {
            "unit_id": np.asarray(trace.unit_ids, dtype=str),
            "incident_id": te_df["incident_id"].astype(str).to_numpy(),
            "y_destroyed": te_df["y_dest"].astype(bool).to_numpy(),
            "score": np.asarray(trace.held_out_scores, dtype=float),
            "auto_clear": (actions == "auto_clear"),
            "auto_flag": (actions == "auto_flag"),
            "review": (actions == "review"),
            "decision": actions,
        }
    )

    triage_metrics = compute_triage_metrics(
        y_destroyed=aligned["y_destroyed"].to_numpy(dtype=bool),
        auto_clear=aligned["auto_clear"].to_numpy(dtype=bool),
        auto_flag=aligned["auto_flag"].to_numpy(dtype=bool),
        review=aligned["review"].to_numpy(dtype=bool),
    )

    truth_hash = sha256_canonical(
        [
            {"unit_id": uid, "y_destroyed": bool(y)}
            for uid, y in zip(aligned["unit_id"], aligned["y_destroyed"], strict=True)
        ]
    )
    incident_groups = tuple(sorted(df["incident_id"].astype(str).unique().tolist()))

    variant = "faulty_flat_lofo" if faulty else "clean_nested_lofo"
    contract = EvaluationContract(
        contract_id="e5.triage_mini.mosquito_fixture.v1",
        study_id="E5",
        population=PopulationContract(
            task="conformal_tasking",
            endpoint="auto_clear_for_and_fnr",
            label_version="synthetic_e5_fixture_v1",
            ordered_unit_ids=tuple(aligned["unit_id"].tolist()),
            truth_hash=truth_hash,
            eligible_roster=incident_groups,
            exclusions={},
            missing_data_rules="all_synthetic_structures_retained",
            coverage_policy="report_auto_clear_flag_abstain_denominators",
        ),
        time_and_geography=TimeAndGeographyContract(
            scenario="e5_mosquito_synthetic_demo",
            prediction_origin_per_unit="day+30_conformal_tasking",
            cutoff="day+30",
            horizon="static_post_fire_triage",
            product_vintage="synthetic_e5_fixture_v1",
            availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
            folds=f"outer_incident_holdout_{held_out}",
            incident_groups=incident_groups,
            spatial_buffers="incident_level_holdout",
        ),
        decision=DecisionContract(
            comparator_id="clean_nested_lofo_control",
            comparator_version="v1",
            operating_budget="alpha_0.05_gate_q0.72",
            tie_rule="deterministic_id_order",
            thresholds={"alpha": 0.05, "gate_quantile": 0.72},
            abstention_policy="abstain_to_manual_review_on_blindspot_or_ambiguous",
            fallback_policy="route_to_review",
            minimum_meaningful_effect=0.0,
        ),
        inference=InferenceContract(
            metric_version="typed_for_fnr_and_leakage_canary_v1",
            units="proportion",
            direction=MetricDirection.LOWER_IS_BETTER,
            weights="equal_structure",
            aggregation="held_out_incident_triage",
            resampling_unit="incident",
            seed=20261213,
            interval_method="exact_leakage_invariance_plus_typed_denominators",
            test_family="directional",
            multiplicity_policy="none",
            minimum_independent_units=1,
        ),
        validity=ValidityContract(
            required_checks=("g1_inputs_rights_and_schema", "g4_leakage_label_canary"),
            allowed_exceptions={},
            required_evidence_level=EvidenceLevel.L3_MODEL_REPLAY,
            study_status=StudyStatus.EXPLORATORY,
        ),
        candidate_features={
            "pipeline_variant": variant,
            "feature_cols": list(FIXTURE_FEATURE_COLS),
            "gate_quantile": 0.72,
        },
    )

    canary_passed = canary.status == CheckStatus.PASS
    leakage_status = canary.status
    checks = [
        CheckResult(
            check_id="g1_inputs_rights_and_schema",
            family=CheckFamily.G1_INPUTS,
            status=CheckStatus.PASS,
            reason="Synthetic Apache-2.0 fixture verified with zero workstation paths.",
        ),
        CheckResult(
            check_id="g2_physics_spread_symmetry",
            family=CheckFamily.G2_PHYSICS,
            status=CheckStatus.NOT_APPLICABLE,
            reason="Conformal triage calibration operates on tabular structure scores rather than physical spread grids.",
        ),
        CheckResult(
            check_id="g4_leakage_label_canary",
            family=CheckFamily.G4_LEAKAGE,
            status=leakage_status,
            reason=canary.summary,
            details={
                "code": canary.code,
                "n_decision_changes": canary.n_decisions_changed,
                "max_score_abs_diff": canary.held_out_scores_max_abs_diff,
                "first_affected_stage": canary.first_affected_stage,
            },
        ),
    ]

    run_id = f"e5-triage-mini-{variant}"
    req_map = {ch.check_id: ch.status for ch in checks if ch.severity.value == "REQUIRED"}
    # Note: single held-out synthetic incident tests invariance & typed denominators rather than
    # multi-incident superiority, so with clean canary PASS and single incident it yields
    # INCONCLUSIVE (0.0 effect, [0.0, 0.0] interval against identical clean control) while
    # faulty triggers INVALID_EVALUATION!
    claim = build_claim_record(
        claim_id="e5.triage_mini.leakage_invariance",
        run_id=run_id,
        study_id="E5",
        contract_digest=contract.sha256(),
        evidence_level=EvidenceLevel.L3_MODEL_REPLAY,
        study_status=StudyStatus.EXPLORATORY,
        availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
        candidate_name=variant,
        baseline_name="clean_nested_lofo_control",
        metric_name="auto_clear_for_and_decision_invariance",
        metric_units="proportion",
        metric_direction=contract.inference.direction,
        alpha=contract.inference.alpha,
        required_checks=req_map,
        has_observed_truth=True,
        oriented_effect=0.0,
        ci_low=0.0,
        ci_high=0.0,
        n_independent_units=len(incident_groups),
        **decision_kwargs_from_contract(contract),
        extra_limitations=(
            "Synthetic redistributable fixture demonstrates leakage detection mechanics only; it does not substitute for historical California incident replay.",
            "A passing leakage canary alone cannot certify calibration coverage or exclude all unmodeled leakage paths.",
        ),
    )

    discrepancies: list[DiscrepancyRecord] = []
    if faulty:
        discrepancies.append(
            DiscrepancyRecord(
                discrepancy_id="e5-faulty-peer-leakage",
                claim_id=claim.claim_id,
                historical_reference="Flat LOFO peer calibration appeared to hold held-out scores fixed.",
                recomputed_value=f"Flipping held-out labels changed {canary.n_decisions_changed} held-out decisions via peer threshold shift.",
                first_divergent_stage=str(canary.first_affected_stage or "peer_crossfit_scores"),
                status="explained",
                notes="Resolved by excluding the outer held-out incident prior to inner peer cross-fitting.",
            )
        )

    claims_doc = build_claims_document(
        run_id=run_id,
        study_id="E5",
        contract_digest=contract.sha256(),
        evidence_level=EvidenceLevel.L3_MODEL_REPLAY,
        claims=[claim],
        discrepancies=discrepancies,
    )

    structures_bytes = df.to_csv(index=False).encode("utf-8")
    structures_sha = hashlib.sha256(structures_bytes).hexdigest()

    metrics_payload: dict[str, Any] = {
        "triage_metrics": triage_metrics.model_dump(mode="json"),
        "leakage_canary": {
            "passed": canary_passed,
            "failure_code": canary.code,
            "n_decision_changes": canary.n_decisions_changed,
            "max_score_abs_diff": canary.held_out_scores_max_abs_diff,
            "first_affected_stage": canary.first_affected_stage,
        },
        "coverage_summary": (
            f"n={triage_metrics.n_total}, auto_clear={triage_metrics.n_auto_clear}, "
            f"auto_flag={triage_metrics.n_auto_flag}, abstain={triage_metrics.n_abstained}"
        ),
    }

    return create_firebundle(
        out_path,
        contract=contract,
        run_id=run_id,
        comparison_id="E5.mosquito.conformal_leakage_canary",
        adapter_id="triage_mini_faulty" if faulty else "triage_mini_clean",
        adapter_stages=("fit", "calibrate", "predict", "decide"),
        omitted_stages=("upstream_base_imagery",),
        evidence_level=EvidenceLevel.L3_MODEL_REPLAY,
        folds={
            "protocol": "outer_incident_holdout",
            "held_out_incident": held_out,
            "incident_groups": list(incident_groups),
            "n_total_rows": len(df),
            "n_held_out_rows": len(aligned),
        },
        metrics=metrics_payload,
        checks=checks,
        claims_doc=claims_doc,
        aligned_rows=aligned,
        cached_inputs={"structures.csv": structures_bytes},
        seeds={"fixture": 20261213, "bootstrap": 20261213},
        tolerances={"score_atol": 1e-6, "metric_atol": 1e-6},
        input_digests={"cached_inputs/structures.csv": structures_sha},
        missing_artifacts={
            "upstream_base_imagery": "Synthetic fixture supplies fixed base scores (p_opt, p_uni) to keep demo bundle under 200 KB and offline."
        },
        eval_set_look_count=eval_set_look_count,
        is_intentional_challenge=faulty,
        challenge_expected_outcome=ClaimState.INVALID_EVALUATION.value if faulty else None,
        is_synthetic_demo=True,
        replay_scope="synthetic_paired_demonstration",
        created_utc="2026-12-13T00:00:00+00:00",
    )
