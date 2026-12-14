"""Pure Apache-2.0 Honua GP ``execute(context) -> GpResult`` contract and runner.

Duck-typed via ``typing.Protocol`` to match ``honua-nvidia-packs`` and Honua Server
without depending on either repository. Emits ``honua.gp.trace.v1`` provenance
traces, ``honua.gp.provenance.v1`` manifests, and RFC 7946 ``map_summary.geojson``
summaries while preserving core ``claims.json`` wording, ``L1-L5`` evidence levels,
limitations, and failure states unchanged.

Cloud/Batch dispatch is DISABLED by default (``allow_cloud_dispatch=False``); any
separately enabled cloud execution requires an explicit positive ``max_cost_usd``
budget cap.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import tempfile
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from honua_fire.bundles import (
    build_triage_mini_demo_bundle,
    compare_firebundles,
    read_firebundle_metadata,
    replay_firebundle,
    verify_firebundle,
)
from honua_fire.contracts import (
    ClaimState,
    ContractMismatchError,
    EvidenceLevel,
    canonical_json_dumps,
)
from honua_fire.security.netguard import (
    DEFAULT_ALLOWED_HOSTS,
    NetworkPolicyError,
    SecurityError,
    assert_no_vsi_path,
    validate_url,
)

BROKER_MAX_TOTAL_BYTES: int = 64 * 1024 * 1024  # 64 MiB Job Artifact Broker cap
EXPERIMENTAL_FORECAST_BANNER: str = "Experimental scenario — no observed outcome"
TRACE_SCHEMA_VERSION: str = "honua.gp.trace.v1"
PROVENANCE_SCHEMA_VERSION: str = "honua.gp.provenance.v1"


class CloudDispatchBlockedError(PermissionError):
    """Raised when cloud/batch dispatch is requested while disabled or without a valid cost cap."""


def enforce_cloud_dispatch_policy(
    *,
    cloud_dispatch_requested: bool = False,
    allow_cloud_dispatch: bool = False,
    max_cost_usd: float | None = None,
    estimated_cost_usd: float | None = None,
) -> dict[str, Any]:
    """Enforce Plan v4 M6 cloud-dispatch policy (disabled by default; explicit budget cap if enabled)."""
    if not cloud_dispatch_requested and not allow_cloud_dispatch:
        return {
            "cloud_dispatch_enabled": False,
            "max_cost_usd": None,
            "mode": "local_offline_cpu",
        }

    if cloud_dispatch_requested and not allow_cloud_dispatch:
        raise CloudDispatchBlockedError(
            "Cloud dispatch is disabled by default (allow_cloud_dispatch=False). "
            "Enable allow_cloud_dispatch=True explicitly and provide a positive max_cost_usd budget."
        )

    if max_cost_usd is None or not isinstance(max_cost_usd, (int, float)) or isinstance(max_cost_usd, bool):
        raise CloudDispatchBlockedError(
            "Cloud dispatch requires an explicit positive numeric max_cost_usd budget cap."
        )
    budget = float(max_cost_usd)
    if not math.isfinite(budget) or budget <= 0.0:
        raise CloudDispatchBlockedError(
            f"Cloud dispatch max_cost_usd must be finite and > 0, got {max_cost_usd!r}."
        )

    if estimated_cost_usd is not None:
        est = float(estimated_cost_usd)
        if not math.isfinite(est) or est < 0.0:
            raise CloudDispatchBlockedError(f"Invalid estimated_cost_usd: {estimated_cost_usd!r}.")
        if est > budget:
            raise CloudDispatchBlockedError(
                f"Estimated cloud cost (${est:.2f}) exceeds max_cost_usd budget (${budget:.2f})."
            )

    return {
        "cloud_dispatch_enabled": True,
        "max_cost_usd": round(budget, 4),
        "estimated_cost_usd": round(float(estimated_cost_usd), 4) if estimated_cost_usd is not None else None,
        "mode": "cloud_budget_capped",
    }


def _validate_remote_urls_if_any(params: Mapping[str, Any]) -> None:
    """Route any user-supplied remote URLs or paths through honua_fire.security.netguard."""
    url_keys = ("remote_url", "catalog_url", "probe_url", "endpoint_url", "stac_url")
    for key in url_keys:
        val = params.get(key)
        if isinstance(val, str) and val.strip():
            validate_url(val, allowed_hosts=DEFAULT_ALLOWED_HOSTS, resolve_dns=False)
    for key in ("bundle_path", "left_bundle_path", "right_bundle_path", "out_path"):
        val = params.get(key)
        if isinstance(val, str) and val.strip():
            assert_no_vsi_path(val)
    extra_urls = params.get("remote_urls")
    if isinstance(extra_urls, Sequence) and not isinstance(extra_urls, (str, bytes)):
        for url in extra_urls:
            if isinstance(url, str) and url.strip():
                validate_url(url, allowed_hosts=DEFAULT_ALLOWED_HOSTS, resolve_dns=False)


# ---------------------------------------------------------------------------
# Duck-Typed Honua GP Contract (matching honua-nvidia-packs/packs/common/contract.py)
# ---------------------------------------------------------------------------


class GpStatus:
    SUCCEEDED = "succeeded"
    FAILED = "failed"


@dataclass(frozen=True)
class GpResult:
    status: str
    message: str | None = None

    @classmethod
    def succeeded(cls, message: str | None = None) -> GpResult:
        return cls(status=GpStatus.SUCCEEDED, message=message)

    @classmethod
    def failed(cls, message: str) -> GpResult:
        if not message:
            raise ValueError("GpResult.failed() requires a non-empty message.")
        return cls(status=GpStatus.FAILED, message=message)

    @property
    def ok(self) -> bool:
        return self.status == GpStatus.SUCCEEDED


@dataclass(frozen=True)
class Artifact:
    name: str
    path: Path
    size_bytes: int


@dataclass(frozen=True)
class CheckpointRecord:
    stage_name: str
    artifact_name: str
    path: Path
    size_bytes: int
    uri: str | None = None


class StageCheckpointProtocol(Protocol):
    def save(
        self,
        stage_name: str,
        local_path: str | os.PathLike[str],
        *,
        artifact_name: str | None = None,
    ) -> CheckpointRecord: ...

    @property
    def saved(self) -> tuple[CheckpointRecord, ...]: ...


class LocalStageCheckpointer:
    def __init__(self, *, on_save: Any = None) -> None:
        self._on_save = on_save
        self._saved: list[CheckpointRecord] = []

    def save(
        self,
        stage_name: str,
        local_path: str | os.PathLike[str],
        *,
        artifact_name: str | None = None,
    ) -> CheckpointRecord:
        cleaned_stage = str(stage_name).strip()
        if not cleaned_stage or any(ch in cleaned_stage for ch in "/\\: "):
            raise ValueError(f"Invalid checkpoint stage_name: {stage_name!r}")
        resolved = Path(local_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Checkpoint path does not exist: {resolved}")
        name = artifact_name or f"ckpt_{cleaned_stage}_{resolved.name}"
        if any(ch in name for ch in "/\\:") or name in {".", ".."}:
            raise ValueError(f"Invalid checkpoint artifact_name: {name!r}")
        size = resolved.stat().st_size
        uri = self._on_save(cleaned_stage, name, resolved, size) if callable(self._on_save) else None
        rec = CheckpointRecord(
            stage_name=cleaned_stage,
            artifact_name=name,
            path=resolved,
            size_bytes=size,
            uri=uri,
        )
        self._saved.append(rec)
        return rec

    @property
    def saved(self) -> tuple[CheckpointRecord, ...]:
        return tuple(self._saved)


class OutputSizeExceeded(RuntimeError):
    pass


class OutputSink:
    def __init__(self, *, max_total_bytes: int = BROKER_MAX_TOTAL_BYTES) -> None:
        if max_total_bytes <= 0:
            raise ValueError("max_total_bytes must be positive.")
        self._max_total_bytes = max_total_bytes
        self._artifacts: list[Artifact] = []
        self._total_bytes = 0

    def add_artifact(self, name: str, path: str | os.PathLike[str]) -> Artifact:
        if not name or any(ch in name for ch in "/\\:") or name in {".", ".."}:
            raise ValueError(f"Artifact name {name!r} must be a simple file name.")
        if any(a.name.casefold() == name.casefold() for a in self._artifacts):
            raise ValueError(f"Artifact name {name!r} is already registered.")
        resolved = Path(path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Artifact {name!r} does not exist: {resolved}")
        size = resolved.stat().st_size
        projected = self._total_bytes + size
        if projected > self._max_total_bytes:
            raise OutputSizeExceeded(
                f"Adding artifact {name!r} ({size} bytes) exceeds cap of "
                f"{self._max_total_bytes} bytes (already staged {self._total_bytes} bytes)."
            )
        artifact = Artifact(name=name, path=resolved, size_bytes=size)
        self._artifacts.append(artifact)
        self._total_bytes = projected
        return artifact

    @property
    def artifacts(self) -> tuple[Artifact, ...]:
        return tuple(self._artifacts)

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    @property
    def max_total_bytes(self) -> int:
        return self._max_total_bytes


class ProgressReporter(Protocol):
    def report(self, pct: float, phase: str) -> None: ...


class Logger(Protocol):
    def info(self, message: str) -> None: ...
    def warn(self, message: str) -> None: ...


class JobCancelled(RuntimeError):
    pass


class CancellationToken:
    def __init__(self) -> None:
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled

    def raise_if_cancelled(self) -> None:
        if self._cancelled:
            raise JobCancelled("Job was cancelled.")


class GpContextProtocol(Protocol):
    """Structural protocol matching honua-nvidia-packs / honua-customcode-harness."""

    params: Mapping[str, Any]
    inputs: Mapping[str, Path]
    client: Any
    output: Any
    progress: ProgressReporter
    log: Logger
    cancellation: Any
    workdir: Path
    checkpoint: StageCheckpointProtocol | None


@dataclass(frozen=True)
class GpContext:
    params: Mapping[str, Any]
    inputs: Mapping[str, Path]
    client: Any
    output: OutputSink
    progress: ProgressReporter
    log: Logger
    cancellation: CancellationToken
    workdir: Path = field(default_factory=lambda: Path(tempfile.gettempdir()) / "honua_fire_gp")
    checkpoint: StageCheckpointProtocol | None = field(default_factory=LocalStageCheckpointer)


def create_local_context(
    *,
    params: Mapping[str, Any],
    workdir: Path,
    inputs: Mapping[str, Path] | None = None,
    client: Any = None,
    max_total_bytes: int = BROKER_MAX_TOTAL_BYTES,
) -> GpContext:
    """Construct a local GpContext matching honua-customcode-harness semantics."""
    workdir.mkdir(parents=True, exist_ok=True)

    class _SimpleLog:
        def info(self, message: str) -> None:
            print(f"[honua-fire-gp] INFO  {message}", file=sys.stderr, flush=True)

        def warn(self, message: str) -> None:
            print(f"[honua-fire-gp] WARN  {message}", file=sys.stderr, flush=True)

    log = _SimpleLog()

    class _SimpleProgress:
        def report(self, pct: float, phase: str) -> None:
            clamped = max(0.0, min(100.0, float(pct)))
            log.info(f"progress {clamped:5.1f}% — {phase}")

    return GpContext(
        params=dict(params),
        inputs={k: Path(v) for k, v in (inputs or {}).items()},
        client=client,
        output=OutputSink(max_total_bytes=max_total_bytes),
        progress=_SimpleProgress(),
        log=log,
        cancellation=CancellationToken(),
        workdir=workdir,
    )


# ---------------------------------------------------------------------------
# Provenance Builder (`honua.gp.trace.v1` + `honua.gp.provenance.v1`)
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class TraceStep:
    step_index: int
    step_id: str
    name: str
    started_at: str
    duration_ms: float
    status: str
    details: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


class ProvenanceBuilder:
    """Builds ``honua.gp.trace.v1`` DAG traces and ``honua.gp.provenance.v1`` manifests."""

    def __init__(
        self,
        *,
        process_id: str,
        job_id: str | None = None,
        attempt_id: str | None = None,
        model_id: str = "honua-fire-evaluator",
        model_weights_sha256: str = "deterministic-offline-core",
        compute_device: str = "cpu",
    ) -> None:
        self.process_id = process_id
        self.job_id = job_id or f"local-{uuid.uuid4().hex[:12]}"
        self.attempt_id = attempt_id or "1"
        self.model_id = model_id
        self.model_weights_sha256 = model_weights_sha256
        self.compute_device = compute_device
        self.created_at = datetime.now(UTC).isoformat()
        self._steps: list[TraceStep] = []

    def record_step(
        self,
        *,
        step_id: str,
        name: str,
        duration_ms: float,
        details: dict[str, Any] | None = None,
        warnings: list[str] | None = None,
        status: str = "ok",
    ) -> TraceStep:
        step = TraceStep(
            step_index=len(self._steps) + 1,
            step_id=step_id,
            name=name,
            started_at=datetime.now(UTC).isoformat(),
            duration_ms=round(float(duration_ms), 2),
            status=status,
            details=dict(details or {}),
            warnings=list(warnings or []),
        )
        self._steps.append(step)
        return step

    def start_timer(self) -> float:
        return time.perf_counter()

    def elapsed_ms(self, t0: float) -> float:
        return (time.perf_counter() - t0) * 1000.0

    def write_trace(self, path: Path) -> dict[str, Any]:
        payload = {
            "schemaVersion": TRACE_SCHEMA_VERSION,
            "processId": self.process_id,
            "jobId": self.job_id,
            "attemptId": self.attempt_id,
            "createdAt": self.created_at,
            "computeDevice": self.compute_device,
            "model": {
                "id": self.model_id,
                "weightsSha256": self.model_weights_sha256,
            },
            "steps": [
                {
                    "index": s.step_index,
                    "stepId": s.step_id,
                    "name": s.name,
                    "startedAt": s.started_at,
                    "durationMs": s.duration_ms,
                    "status": s.status,
                    "details": s.details,
                    "warnings": s.warnings,
                }
                for s in self._steps
            ],
            "totalDurationMs": round(sum(s.duration_ms for s in self._steps), 2),
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    def write_provenance(
        self,
        path: Path,
        *,
        inputs: dict[str, Any],
        summary: dict[str, Any],
        artifact_paths: dict[str, Path],
    ) -> dict[str, Any]:
        artifacts_meta = {
            name: {
                "sizeBytes": p.stat().st_size,
                "sha256": _sha256_file(p),
            }
            for name, p in artifact_paths.items()
            if p.is_file()
        }
        payload = {
            "schemaVersion": PROVENANCE_SCHEMA_VERSION,
            "processId": self.process_id,
            "jobId": self.job_id,
            "attemptId": self.attempt_id,
            "createdAt": self.created_at,
            "compute": {
                "device": self.compute_device,
                "cloudDispatchEnabled": bool(summary.get("cloud_dispatch_enabled", False)),
            },
            "model": {
                "id": self.model_id,
                "weightsSha256": self.model_weights_sha256,
            },
            "inputs": inputs,
            "summary": summary,
            "artifacts": artifacts_meta,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload


# ---------------------------------------------------------------------------
# Map Summary GeoJSON & Core Claim Envelope Helpers
# ---------------------------------------------------------------------------


def _bbox_to_polygon_coords(bbox: Sequence[float]) -> list[list[list[float]]]:
    minx, miny, maxx, maxy = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    return [
        [
            [minx, miny],
            [maxx, miny],
            [maxx, maxy],
            [minx, maxy],
            [minx, miny],
        ]
    ]


def build_map_summary_geojson(
    *,
    bbox_wgs84: Sequence[float] | None,
    scenario_mode: Literal["historical_audit", "prospective_forecast", "discovery", "verification"],
    evidence_level: str,
    evidence_id: str,
    claim_state: str,
    claim_id: str,
    claim_text: str,
    limitations: Sequence[str],
    checks_not_run: Sequence[str] = (),
    failure_state: str | None = None,
    contract_digest: str | None = None,
    run_id: str | None = None,
    extra_properties: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an RFC 7946 FeatureCollection carrying verbatim core claim and caveat metadata."""
    is_prospective = (
        scenario_mode == "prospective_forecast"
        or claim_state == ClaimState.FORECAST_NO_TRUTH.value
    )
    banner = EXPERIMENTAL_FORECAST_BANNER if is_prospective else None

    props: dict[str, Any] = {
        "schema_version": "honua.fire.map_summary.v1",
        "scenario_mode": scenario_mode,
        "evidence_level": evidence_level,
        "evidence_id": evidence_id,
        "claim_state": claim_state,
        "claim_id": claim_id,
        "claim_text": claim_text,
        "limitations": list(limitations),
        "checks_not_run": list(checks_not_run),
        "failure_state": failure_state,
        "contract_digest": contract_digest,
        "run_id": run_id,
    }
    if banner is not None:
        props["banner"] = banner
        props["prospective_warning"] = banner
    if extra_properties:
        for k, v in extra_properties.items():
            if k not in props:
                props[k] = v

    if bbox_wgs84 is not None and len(bbox_wgs84) == 4:
        geometry: dict[str, Any] | None = {
            "type": "Polygon",
            "coordinates": _bbox_to_polygon_coords(bbox_wgs84),
        }
        bbox_list = [float(x) for x in bbox_wgs84]
    else:
        geometry = None
        bbox_list = None

    fc: dict[str, Any] = {
        "type": "FeatureCollection",
        "properties": dict(props),
        "features": [
            {
                "type": "Feature",
                "id": evidence_id,
                "geometry": geometry,
                "properties": dict(props),
            }
        ],
    }
    if bbox_list is not None:
        fc["bbox"] = bbox_list
    return fc


def _extract_bundle_envelope(bundle_path: Path) -> dict[str, Any]:
    """Extract verbatim claim_text, claim_id, evidence_level, checks_not_run, and limitations from a bundle."""
    meta = read_firebundle_metadata(bundle_path)
    manifest = meta["manifest"]
    claims_doc = meta["claims"]
    checks_raw = meta.get("checks", [])
    claims_list = claims_doc.get("claims", [])
    primary_claim = claims_list[0] if claims_list else {}

    checks_not_run = [
        f"{c.get('check_id')}: {c.get('reason', '')}"
        for c in checks_raw
        if isinstance(c, Mapping) and c.get("status") in {"NOT_RUN", "NOT_APPLICABLE"}
    ]
    limitations = list(claims_doc.get("what_this_does_not_show", []))
    claim_state = str(primary_claim.get("state", ClaimState.INSUFFICIENT_EVIDENCE.value))
    failure_state: str | None = (
        claim_state
        if claim_state in {ClaimState.INVALID_EVALUATION.value, ClaimState.INSUFFICIENT_EVIDENCE.value}
        else None
    )

    return {
        "run_id": str(manifest.get("run_id", "")),
        "study_id": str(manifest.get("study_id", "")),
        "evidence_id": str(manifest.get("bundle_id", manifest.get("run_id", ""))),
        "evidence_level": str(manifest.get("evidence_level", EvidenceLevel.L1_INTEGRITY.value)),
        "contract_digest": str(manifest.get("contract_digest", "")),
        "claim_id": str(primary_claim.get("claim_id", "")),
        "claim_state": claim_state,
        "claim_text": str(primary_claim.get("allowed_wording", "")),
        "claims": claims_list,
        "limitations": limitations,
        "checks_not_run": checks_not_run,
        "failure_state": failure_state,
    }


# ---------------------------------------------------------------------------
# Core Unified Action Executors (shared by Honua GP, OGC Processes, and MCP)
# ---------------------------------------------------------------------------


def _is_maui_bbox(bbox: Sequence[float]) -> bool:
    minx, miny, maxx, maxy = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    cx = 0.5 * (minx + maxx)
    cy = 0.5 * (miny + maxy)
    return (-161.0 <= cx <= -154.0) and (18.5 <= cy <= 22.5)


def run_core_discover(
    *,
    bbox_wgs84: Sequence[float],
    as_of_time: str,
    task: str = "damage_triage",
    local_layers: Sequence[str] | None = None,
    probe_live: bool = False,
    allow_cloud_dispatch: bool = False,
    max_cost_usd: float | None = None,
) -> dict[str, Any]:
    """Execute regional data discovery (delegating to M5 catalog.resolver when installed)."""
    if len(bbox_wgs84) != 4:
        raise ValueError(f"bbox_wgs84 must have 4 coordinates [minx, miny, maxx, maxy], got {bbox_wgs84!r}.")
    cloud_policy = enforce_cloud_dispatch_policy(
        cloud_dispatch_requested=False,
        allow_cloud_dispatch=allow_cloud_dispatch,
        max_cost_usd=max_cost_usd,
    )
    if local_layers:
        for lp in local_layers:
            assert_no_vsi_path(str(lp))

    # Delegate directly to M5 catalog.resolver.discover_aoi
    try:
        from honua_fire.catalog.resolver import discover_aoi

        report = discover_aoi(
            bbox_wgs84=tuple(float(x) for x in bbox_wgs84),
            as_of_time=as_of_time,
            task=task,
            local_layers=list(local_layers) if local_layers else None,
            probe_live=probe_live,
        )
        raw = report.model_dump(mode="json")
        claim_state = report.claim_state.value
        evidence_level = report.evidence_level.value
        evidence_id = report.report_id
        missing_truth = bool(report.missing_truth_labels)
        is_prospective = bool(
            report.is_prospective
            or report.claim_state == ClaimState.FORECAST_NO_TRUTH
            or report.experimental_banner
        )
        banner = report.experimental_banner or (EXPERIMENTAL_FORECAST_BANNER if is_prospective else None)
        limitations = list(report.what_this_does_not_show) or list(report.regional_caveats)
        if banner and banner not in limitations:
            limitations.insert(0, banner)
        if not limitations:
            limitations = ["Catalog eligibility does not guarantee retrieved observation bytes."]

        gaps_text = "; ".join(g.reason for g in report.unsupported_gaps) if report.unsupported_gaps else ""
        if not report.scenario_supported:
            claim_text = (
                f"{claim_state}: Scenario unsupported for {report.region_display_name} "
                f"({report.canonical_task}) — {gaps_text or 'missing required inputs'}."
            )
            if banner:
                claim_text = f"{banner} — {claim_text}"
        elif is_prospective:
            claim_text = (
                f"{banner} — {claim_state} for {report.region_display_name} ({report.canonical_task}); "
                f"missing_truth_labels={missing_truth}, in_california_evidence_totals={report.in_california_evidence_totals}."
            )
        else:
            claim_text = (
                f"{claim_state}: Regional catalog discovery for {report.region_display_name} "
                f"({report.canonical_task}, snapshot={report.snapshot_id}); no skill verdict available from discovery alone."
            )

        failure_state = (
            claim_state
            if (not report.scenario_supported or claim_state == ClaimState.INVALID_EVALUATION.value)
            else None
        )
        checks_not_run = ["skill_scoring_not_run_during_discovery"]
        if missing_truth:
            checks_not_run.append("ground_truth_skill_evaluation_unavailable_missing_labels")

        map_summary = build_map_summary_geojson(
            bbox_wgs84=bbox_wgs84,
            scenario_mode="prospective_forecast" if is_prospective else "discovery",
            evidence_level=evidence_level,
            evidence_id=evidence_id,
            claim_state=claim_state,
            claim_id=f"discover.{report.region_id}.{report.canonical_task}",
            claim_text=claim_text,
            limitations=limitations,
            checks_not_run=checks_not_run,
            failure_state=failure_state,
            extra_properties={
                "region_id": report.region_id,
                "region_display_name": report.region_display_name,
                "missing_truth_labels": missing_truth,
                "in_california_evidence_totals": report.in_california_evidence_totals,
                "scenario_supported": report.scenario_supported,
                "snapshot_sha256": report.snapshot_sha256,
            },
        )
        return {
            "ok": failure_state is None,
            "action": "discover",
            "evidence_id": evidence_id,
            "evidence_level": evidence_level,
            "claim_id": f"discover.{report.region_id}.{report.canonical_task}",
            "claim_state": claim_state,
            "claim_text": claim_text,
            "banner": banner,
            "limitations": limitations,
            "checks_not_run": checks_not_run,
            "failure_state": failure_state,
            "cloud_policy": cloud_policy,
            "discovery": raw,
            "map_summary": map_summary,
        }
    except ImportError:
        pass

    # Deterministic offline fallback when M5 resolver is not yet present
    is_maui = _is_maui_bbox(bbox_wgs84)
    region = "lahaina_maui_hi" if is_maui else "paradise_ca_conus"
    claim_state = ClaimState.FORECAST_NO_TRUTH.value if is_maui else ClaimState.INSUFFICIENT_EVIDENCE.value
    limitations = (
        [
            EXPERIMENTAL_FORECAST_BANNER,
            "HRRR 3 km is CONUS-only; Maui falls back to GFS 0.25 deg / Hawaii regional products.",
            "LANDFIRE HI invasive grass (guinea/buffelgrass) fuel mismatch caveat applies.",
            "No local CAL FIRE DINS ground-truth labels exist in Hawaii; Maui is excluded from California evidence totals.",
        ]
        if is_maui
        else [
            "Offline discovery catalog snapshot only; catalog eligibility does not certify retrieved bytes.",
        ]
    )
    claim_text = (
        f"{EXPERIMENTAL_FORECAST_BANNER} — Lahaina, Maui prospective scenario ({task}) using GFS fallback; "
        "missing local damage truth labels, excluded from California evidence totals."
        if is_maui
        else f"Offline catalog eligibility snapshot for {region} ({task}); no live retrieval performed."
    )
    evidence_id = f"discover-{region}-{task}"
    map_summary = build_map_summary_geojson(
        bbox_wgs84=bbox_wgs84,
        scenario_mode="prospective_forecast" if is_maui else "discovery",
        evidence_level=EvidenceLevel.L1_INTEGRITY.value,
        evidence_id=evidence_id,
        claim_state=claim_state,
        claim_id=f"discover.{region}.{task}",
        claim_text=claim_text,
        limitations=limitations,
        checks_not_run=["skill_scoring_not_run_during_discovery"],
        failure_state=None if is_maui else claim_state,
        extra_properties={
            "region": region,
            "missing_truth_labels": is_maui,
            "excluded_from_california_totals": is_maui,
        },
    )
    return {
        "ok": True,
        "action": "discover",
        "evidence_id": evidence_id,
        "evidence_level": EvidenceLevel.L1_INTEGRITY.value,
        "claim_id": f"discover.{region}.{task}",
        "claim_state": claim_state,
        "claim_text": claim_text,
        "banner": EXPERIMENTAL_FORECAST_BANNER if is_maui else None,
        "limitations": limitations,
        "checks_not_run": ["skill_scoring_not_run_during_discovery"],
        "failure_state": None if is_maui else claim_state,
        "cloud_policy": cloud_policy,
        "discovery": {
            "region": region,
            "as_of_time": as_of_time,
            "task": task,
            "missing_truth_labels": is_maui,
            "probe_live": False,
        },
        "map_summary": map_summary,
    }


def run_core_evaluate(
    *,
    study_id: str = "E5_MINI",
    faulty: bool = False,
    out_dir: Path | str | None = None,
    bbox_wgs84: Sequence[float] | None = None,
    cloud_dispatch_requested: bool = False,
    allow_cloud_dispatch: bool = False,
    max_cost_usd: float | None = None,
    estimated_cost_usd: float | None = None,
) -> dict[str, Any]:
    """Run an offline evaluation study and produce a verifiable bundle + verbatim core claim envelope."""
    cloud_policy = enforce_cloud_dispatch_policy(
        cloud_dispatch_requested=cloud_dispatch_requested,
        allow_cloud_dispatch=allow_cloud_dispatch,
        max_cost_usd=max_cost_usd,
        estimated_cost_usd=estimated_cost_usd,
    )

    norm_study = study_id.strip().upper()
    if norm_study not in {"E5_MINI", "E5", "E5_MOSQUITO", "TRIAGE_MINI"}:
        raise ValueError(
            f"Unsupported offline interface study_id {study_id!r}; "
            "supported offline demo targets: 'E5_MINI', 'E5_MOSQUITO', 'TRIAGE_MINI'."
        )

    base_dir = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="hf_run_"))
    base_dir.mkdir(parents=True, exist_ok=True)
    bundle_name = "e5_faulty.firebundle" if faulty else "e5_clean.firebundle"
    bundle_path = build_triage_mini_demo_bundle(base_dir / bundle_name, faulty=faulty)
    env = _extract_bundle_envelope(bundle_path)

    map_summary = build_map_summary_geojson(
        bbox_wgs84=bbox_wgs84,
        scenario_mode="historical_audit",
        evidence_level=env["evidence_level"],
        evidence_id=env["evidence_id"],
        claim_state=env["claim_state"],
        claim_id=env["claim_id"],
        claim_text=env["claim_text"],
        limitations=env["limitations"],
        checks_not_run=env["checks_not_run"],
        failure_state=env["failure_state"],
        contract_digest=env["contract_digest"],
        run_id=env["run_id"],
        extra_properties={"faulty_mode": faulty, "bundle_name": bundle_path.name},
    )
    return {
        "ok": env["failure_state"] is None,
        "action": "run",
        "bundle_path": str(bundle_path),
        "cloud_policy": cloud_policy,
        **env,
        "map_summary": map_summary,
    }


def _verification_status_label(
    integrity_status: str,
    recomputation_status: str,
) -> Literal["matched", "summary_digest_only", "not_applicable_no_truth", "diverged", "integrity_failed"]:
    if integrity_status != "INTACT":
        return "integrity_failed"
    if recomputation_status == "DIVERGED":
        return "diverged"
    if recomputation_status == "SUMMARY_DIGEST_ONLY":
        return "summary_digest_only"
    if recomputation_status == "NOT_APPLICABLE_NO_TRUTH":
        return "not_applicable_no_truth"
    return "matched"


def run_core_verify(
    *,
    bundle_path: Path | str,
    bbox_wgs84: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Verify a .firebundle offline and return unified integrity, recomputation, and core claims."""
    assert_no_vsi_path(str(bundle_path))
    src = Path(bundle_path)
    ver = verify_firebundle(src)
    status_label = _verification_status_label(ver.integrity_status, ver.recomputation_status)
    verified_level = ver.verifier_reproduced_level or EvidenceLevel.L1_INTEGRITY.value

    if ver.integrity_status == "INTACT" and ver.ok:
        env = _extract_bundle_envelope(src)
        failure_state = env["failure_state"]
        stored_claim_state = env["claim_state"]
        stored_claim_text = env["claim_text"]
    elif ver.integrity_status == "INTACT":
        raw_env = _extract_bundle_envelope(src)
        stored_claim_state = raw_env["claim_state"]
        stored_claim_text = raw_env["claim_text"]
        failure_state = f"RECOMPUTATION_{ver.recomputation_status}"
        env = {
            "run_id": raw_env["run_id"],
            "study_id": raw_env["study_id"],
            "evidence_id": raw_env["evidence_id"],
            "evidence_level": EvidenceLevel.L1_INTEGRITY.value,
            "contract_digest": raw_env["contract_digest"],
            "claim_id": raw_env["claim_id"],
            "claim_state": ClaimState.INVALID_EVALUATION.value,
            "claim_text": (
                f"INVALID_EVALUATION: bundle '{src.name}' failed independent verification "
                f"({ver.recomputation_status}): {'; '.join(ver.errors)}"
            ),
            "claims": [],
            "limitations": list(raw_env["limitations"]),
            "checks_not_run": list(raw_env["checks_not_run"]),
            "failure_state": failure_state,
        }
    else:
        stored_claim_state = None
        stored_claim_text = None
        env = {
            "run_id": ver.run_id or "",
            "study_id": ver.study_id or "",
            "evidence_id": ver.bundle_sha256[:16] if ver.bundle_sha256 else src.name,
            "evidence_level": EvidenceLevel.L1_INTEGRITY.value,
            "contract_digest": ver.contract_digest or "",
            "claim_id": "integrity_failure",
            "claim_state": ClaimState.INVALID_EVALUATION.value,
            "claim_text": (
                f"INVALID_EVALUATION: bundle '{src.name}' failed integrity verification "
                f"({ver.integrity_status}): {'; '.join(ver.errors)}"
            ),
            "claims": [],
            "limitations": [ver.provenance_note],
            "checks_not_run": ["recomputation_skipped_due_to_integrity_failure"],
            "failure_state": "INTEGRITY_FAILURE",
        }
        failure_state = "INTEGRITY_FAILURE"

    effective_level = verified_level if ver.ok else EvidenceLevel.L1_INTEGRITY.value
    map_summary = build_map_summary_geojson(
        bbox_wgs84=bbox_wgs84,
        scenario_mode="verification",
        evidence_level=effective_level,
        evidence_id=env["evidence_id"],
        claim_state=env["claim_state"],
        claim_id=env["claim_id"],
        claim_text=env["claim_text"],
        limitations=env["limitations"],
        checks_not_run=env["checks_not_run"],
        failure_state=failure_state,
        contract_digest=env["contract_digest"],
        run_id=env["run_id"],
        extra_properties={
            "integrity_status": ver.integrity_status,
            "provenance_trust": ver.provenance_trust,
            "recomputation_status": ver.recomputation_status,
            "producer_executed_level": ver.producer_executed_level,
            "verifier_reproduced_level": ver.verifier_reproduced_level,
            "verified_stages": list(ver.verified_stages),
        },
    )
    return {
        "ok": ver.ok,
        "action": "verify",
        "status": status_label,
        "integrity_status": ver.integrity_status,
        "provenance_trust": ver.provenance_trust,
        "provenance_note": ver.provenance_note,
        "recomputation_status": ver.recomputation_status,
        "producer_executed_level": ver.producer_executed_level,
        "verifier_reproduced_level": ver.verifier_reproduced_level,
        "verified_stages": list(ver.verified_stages),
        "bundle_sha256": ver.bundle_sha256,
        "errors": list(ver.errors),
        "warnings": list(ver.warnings),
        **env,
        "evidence_level": effective_level,
        "stored_claim_state": stored_claim_state,
        "stored_claim_text": stored_claim_text,
        "failure_state": failure_state,
        "map_summary": map_summary,
    }


def run_core_replay(
    *,
    bundle_path: Path | str,
    mode: Literal["cached-inputs", "archived-predictions"] = "cached-inputs",
    offline: bool = True,
    receipt_out: Path | str | None = None,
    actor: str = "author_self_replay",
    bbox_wgs84: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Replay a .firebundle offline without mutating it, consuming the unified verification outcome."""
    assert_no_vsi_path(str(bundle_path))
    src = Path(bundle_path)
    receipt = replay_firebundle(
        src,
        mode=mode,
        offline=offline,
        receipt_out=receipt_out,
        actor=actor,
    )
    raw_env = _extract_bundle_envelope(src)
    replay_ok = bool(receipt.matched and receipt.verification_ok and receipt.bundle_unmutated)
    producer_level = (
        receipt.producer_executed_level.value
        if receipt.producer_executed_level is not None
        else raw_env["evidence_level"]
    )
    verifier_level = receipt.achieved_evidence_level.value

    if replay_ok:
        env = raw_env
        failure_state = raw_env["failure_state"]
        status_label = "matched"
    else:
        failure_state = "REPLAY_DIVERGENCE"
        status_label = "diverged"
        env = {
            **raw_env,
            "evidence_level": verifier_level,
            "claim_state": ClaimState.INVALID_EVALUATION.value,
            "claim_text": (
                f"INVALID_EVALUATION: bundle '{src.name}' failed replay verification "
                f"({receipt.recomputation_status}): {'; '.join(receipt.divergences)}"
            ),
            "claims": [],
            "failure_state": failure_state,
        }

    map_summary = build_map_summary_geojson(
        bbox_wgs84=bbox_wgs84,
        scenario_mode="verification",
        evidence_level=verifier_level,
        evidence_id=receipt.receipt_id,
        claim_state=env["claim_state"],
        claim_id=env["claim_id"],
        claim_text=env["claim_text"],
        limitations=env["limitations"],
        checks_not_run=env["checks_not_run"],
        failure_state=failure_state,
        contract_digest=env["contract_digest"],
        run_id=env["run_id"],
        extra_properties={
            "bundle_unmutated": receipt.bundle_unmutated,
            "replay_matched": receipt.matched,
            "verification_ok": receipt.verification_ok,
            "recomputation_status": receipt.recomputation_status,
            "producer_executed_level": producer_level,
            "verifier_reproduced_level": verifier_level,
            "verified_stages": list(receipt.adapter_stages_executed),
            "is_author_self_replay": receipt.is_author_self_replay,
        },
    )
    return {
        "ok": replay_ok,
        "action": "replay",
        "status": status_label,
        "recomputation_status": receipt.recomputation_status,
        "producer_executed_level": producer_level,
        "verifier_reproduced_level": verifier_level,
        "verified_stages": list(receipt.adapter_stages_executed),
        "errors": list(receipt.divergences),
        "receipt": receipt.model_dump(mode="json"),
        **env,
        "evidence_id": receipt.receipt_id,
        "evidence_level": verifier_level,
        "stored_claim_state": raw_env["claim_state"],
        "stored_claim_text": raw_env["claim_text"],
        "failure_state": failure_state,
        "map_summary": map_summary,
    }


def run_core_compare(
    *,
    left_bundle_path: Path | str,
    right_bundle_path: Path | str,
    bbox_wgs84: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compare two .firebundle archives; distinguishes protocol compatibility from verified paired alignment."""
    assert_no_vsi_path(str(left_bundle_path))
    assert_no_vsi_path(str(right_bundle_path))
    try:
        cmp_res = compare_firebundles(left_bundle_path, right_bundle_path)
    except ContractMismatchError as exc:
        diff_dict = {k: [v[0], v[1]] for k, v in exc.differences.items()}
        claim_text = f"INVALID_EVALUATION: comparison refused — {exc}"
        map_summary = build_map_summary_geojson(
            bbox_wgs84=bbox_wgs84,
            scenario_mode="verification",
            evidence_level=EvidenceLevel.L1_INTEGRITY.value,
            evidence_id=f"compare-mismatch-{exc.left_digest[:8]}-{exc.right_digest[:8]}",
            claim_state=ClaimState.INVALID_EVALUATION.value,
            claim_id="compare.contract_mismatch",
            claim_text=claim_text,
            limitations=["Only identical EvaluationContracts with aligned rows may be compared."],
            checks_not_run=["paired_metric_comparison_blocked_by_contract_mismatch"],
            failure_state="CONTRACT_MISMATCH",
            extra_properties={"differences": diff_dict},
        )
        return {
            "ok": False,
            "action": "compare",
            "comparable": False,
            "protocol_compatible": False,
            "verified_paired_comparison": False,
            "evidence_id": f"compare-mismatch-{exc.left_digest[:8]}-{exc.right_digest[:8]}",
            "evidence_level": EvidenceLevel.L1_INTEGRITY.value,
            "claim_id": "compare.contract_mismatch",
            "claim_state": ClaimState.INVALID_EVALUATION.value,
            "claim_text": claim_text,
            "limitations": ["Only identical EvaluationContracts with aligned rows may be compared."],
            "checks_not_run": ["paired_metric_comparison_blocked_by_contract_mismatch"],
            "failure_state": "CONTRACT_MISMATCH",
            "left_digest": exc.left_digest,
            "right_digest": exc.right_digest,
            "differences": diff_dict,
            "map_summary": map_summary,
        }

    left_env = _extract_bundle_envelope(Path(left_bundle_path))
    right_env = _extract_bundle_envelope(Path(right_bundle_path))
    paired_ok = bool(cmp_res.verified_paired_comparison)

    if paired_ok:
        effective_env = left_env
        effective_failure = left_env["failure_state"]
        effective_level = left_env["evidence_level"]
    else:
        effective_failure = "UNALIGNED_OR_MISSING_ROWS"
        effective_level = EvidenceLevel.L1_INTEGRITY.value
        effective_env = {
            **left_env,
            "evidence_level": effective_level,
            "claim_state": ClaimState.INSUFFICIENT_EVIDENCE.value,
            "claim_text": (
                f"INSUFFICIENT_EVIDENCE: bundles share compatible contract {cmp_res.contract_digest[:12]} "
                "(protocol_compatible=True) but lack non-empty identical aligned unit_ids for a verified "
                "paired comparison (unit_ids_aligned=False)."
            ),
            "checks_not_run": list(
                dict.fromkeys([*left_env["checks_not_run"], "paired_unit_id_alignment_failed_or_missing"])
            ),
            "failure_state": effective_failure,
        }

    map_summary = build_map_summary_geojson(
        bbox_wgs84=bbox_wgs84,
        scenario_mode="historical_audit" if paired_ok else "verification",
        evidence_level=effective_level,
        evidence_id=f"compare-{cmp_res.contract_digest[:12]}",
        claim_state=effective_env["claim_state"],
        claim_id=effective_env["claim_id"],
        claim_text=effective_env["claim_text"],
        limitations=effective_env["limitations"],
        checks_not_run=effective_env["checks_not_run"],
        failure_state=effective_failure,
        contract_digest=cmp_res.contract_digest,
        run_id=cmp_res.left_run_id,
        extra_properties={
            "comparable": paired_ok,
            "protocol_compatible": cmp_res.protocol_compatible,
            "verified_paired_comparison": paired_ok,
            "unit_ids_aligned": cmp_res.unit_ids_aligned,
            "right_run_id": cmp_res.right_run_id,
            "right_claim_state": right_env["claim_state"],
            "metric_differences": cmp_res.metric_differences,
        },
    )
    return {
        "ok": paired_ok,
        "action": "compare",
        "comparable": paired_ok,
        "protocol_compatible": cmp_res.protocol_compatible,
        "verified_paired_comparison": paired_ok,
        "comparison": cmp_res.model_dump(mode="json"),
        **effective_env,
        "evidence_level": effective_level,
        "failure_state": effective_failure,
        "right_claim_id": right_env["claim_id"],
        "right_claim_state": right_env["claim_state"],
        "right_claim_text": right_env["claim_text"],
        "map_summary": map_summary,
    }


# ---------------------------------------------------------------------------
# Honua GP Entrypoint: execute(context) -> GpResult
# ---------------------------------------------------------------------------


def execute(context: GpContextProtocol) -> GpResult:
    """Honua GP duck-typed entrypoint emitting ``honua.gp.trace.v1`` and ``map_summary.geojson``."""
    params = dict(context.params)
    action = str(params.get("action", "run")).strip().lower()
    workdir = Path(context.workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    prov = ProvenanceBuilder(
        process_id=f"honua-fire-{action}",
        job_id=str(params.get("job_id")) if params.get("job_id") else None,
        compute_device="cpu",
    )

    context.progress.report(5.0, f"validating policy for {action}")
    context.cancellation.raise_if_cancelled()

    t_pol = prov.start_timer()
    try:
        _validate_remote_urls_if_any(params)
        cloud_policy = enforce_cloud_dispatch_policy(
            cloud_dispatch_requested=bool(params.get("cloud_dispatch_requested", False)),
            allow_cloud_dispatch=bool(params.get("allow_cloud_dispatch", False)),
            max_cost_usd=params.get("max_cost_usd"),
            estimated_cost_usd=params.get("estimated_cost_usd"),
        )
    except (CloudDispatchBlockedError, NetworkPolicyError, SecurityError) as exc:
        prov.record_step(
            step_id="policy_guard",
            name="Enforce offline/cloud-dispatch and netguard policies",
            duration_ms=prov.elapsed_ms(t_pol),
            status="failed",
            details={"error": str(exc)},
        )
        trace_path = workdir / "trace.json"
        prov.write_trace(trace_path)
        context.output.add_artifact("trace.json", trace_path)
        context.log.warn(f"Policy refusal: {exc}")
        return GpResult.failed(str(exc))

    prov.record_step(
        step_id="policy_guard",
        name="Enforce offline/cloud-dispatch and netguard policies",
        duration_ms=prov.elapsed_ms(t_pol),
        details=cloud_policy,
    )

    context.progress.report(25.0, f"executing core action '{action}'")
    context.cancellation.raise_if_cancelled()

    t_exec = prov.start_timer()
    try:
        if action == "discover":
            bbox = params.get("bbox_wgs84")
            if bbox is None:
                raise ValueError("action='discover' requires 'bbox_wgs84'.")
            payload = run_core_discover(
                bbox_wgs84=bbox,
                as_of_time=str(params.get("as_of_time", datetime.now(UTC).isoformat())),
                task=str(params.get("task", "damage_triage")),
                local_layers=params.get("local_layers"),
                probe_live=bool(params.get("probe_live", False)),
                allow_cloud_dispatch=bool(params.get("allow_cloud_dispatch", False)),
                max_cost_usd=params.get("max_cost_usd"),
            )
        elif action == "run":
            payload = run_core_evaluate(
                study_id=str(params.get("study_id", "E5_MINI")),
                faulty=bool(params.get("faulty", False)),
                out_dir=workdir / "bundles",
                bbox_wgs84=params.get("bbox_wgs84"),
                cloud_dispatch_requested=bool(params.get("cloud_dispatch_requested", False)),
                allow_cloud_dispatch=bool(params.get("allow_cloud_dispatch", False)),
                max_cost_usd=params.get("max_cost_usd"),
                estimated_cost_usd=params.get("estimated_cost_usd"),
            )
        elif action == "verify":
            bpath = params.get("bundle_path") or context.inputs.get("bundle")
            if not bpath:
                raise ValueError("action='verify' requires params['bundle_path'] or inputs['bundle'].")
            payload = run_core_verify(bundle_path=bpath, bbox_wgs84=params.get("bbox_wgs84"))
        elif action == "replay":
            bpath = params.get("bundle_path") or context.inputs.get("bundle")
            if not bpath:
                raise ValueError("action='replay' requires params['bundle_path'] or inputs['bundle'].")
            receipt_out = workdir / "replay_receipt.json"
            payload = run_core_replay(
                bundle_path=bpath,
                mode=params.get("mode", "cached-inputs"),
                offline=bool(params.get("offline", True)),
                receipt_out=receipt_out,
                actor=str(params.get("actor", "author_self_replay")),
                bbox_wgs84=params.get("bbox_wgs84"),
            )
        elif action == "compare":
            lpath = params.get("left_bundle_path") or context.inputs.get("left_bundle")
            rpath = params.get("right_bundle_path") or context.inputs.get("right_bundle")
            if not lpath or not rpath:
                raise ValueError("action='compare' requires left_bundle_path and right_bundle_path.")
            payload = run_core_compare(
                left_bundle_path=lpath,
                right_bundle_path=rpath,
                bbox_wgs84=params.get("bbox_wgs84"),
            )
        else:
            raise ValueError(
                f"Unknown action {action!r}; expected one of 'discover', 'run', 'verify', 'replay', 'compare'."
            )
    except Exception as exc:  # noqa: BLE001
        prov.record_step(
            step_id=f"execute_{action}",
            name=f"Execute honua-fire {action}",
            duration_ms=prov.elapsed_ms(t_exec),
            status="failed",
            details={"error": str(exc)},
        )
        trace_path = workdir / "trace.json"
        prov.write_trace(trace_path)
        context.output.add_artifact("trace.json", trace_path)
        return GpResult.failed(f"honua-fire {action} failed: {exc}")

    prov.record_step(
        step_id=f"execute_{action}",
        name=f"Execute honua-fire {action}",
        duration_ms=prov.elapsed_ms(t_exec),
        status="ok" if payload.get("ok") else "failed",
        details={
            "claim_id": payload.get("claim_id"),
            "claim_state": payload.get("claim_state"),
            "evidence_level": payload.get("evidence_level"),
            "failure_state": payload.get("failure_state"),
        },
    )

    context.progress.report(80.0, "writing trace, provenance, result, and map_summary.geojson")
    t_out = prov.start_timer()
    result_path = workdir / "result.json"
    map_path = workdir / "map_summary.geojson"
    trace_path = workdir / "trace.json"
    prov_path = workdir / "provenance.json"

    map_geojson = payload["map_summary"]
    result_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    map_path.write_text(json.dumps(map_geojson, indent=2, sort_keys=True), encoding="utf-8")

    prov.record_step(
        step_id="emit_artifacts",
        name="Write result.json, map_summary.geojson, trace.json, provenance.json",
        duration_ms=prov.elapsed_ms(t_out),
    )
    prov.write_trace(trace_path)
    prov.write_provenance(
        prov_path,
        inputs={"action": action, "params_sha256": hashlib.sha256(canonical_json_dumps(
            {k: str(v) for k, v in params.items()}
        ).encode("utf-8")).hexdigest()},
        summary={
            "claim_id": payload.get("claim_id"),
            "claim_state": payload.get("claim_state"),
            "claim_text": payload.get("claim_text"),
            "evidence_level": payload.get("evidence_level"),
            "evidence_id": payload.get("evidence_id"),
            "failure_state": payload.get("failure_state"),
            "cloud_dispatch_enabled": cloud_policy["cloud_dispatch_enabled"],
        },
        artifact_paths={
            "result.json": result_path,
            "map_summary.geojson": map_path,
            "trace.json": trace_path,
        },
    )

    for art_name, art_path in (
        ("result.json", result_path),
        ("map_summary.geojson", map_path),
        ("trace.json", trace_path),
        ("provenance.json", prov_path),
    ):
        context.output.add_artifact(art_name, art_path)

    context.progress.report(100.0, "complete")
    if payload.get("ok"):
        return GpResult.succeeded(str(payload.get("claim_text") or f"honua-fire {action} succeeded."))
    return GpResult.failed(
        str(payload.get("claim_text") or f"honua-fire {action} blocked ({payload.get('failure_state')}).")
    )
