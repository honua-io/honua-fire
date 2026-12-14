"""Cross-contract dataset exposure tracking ledger and confirmatory isolation gate.

Tracks every fire incident and spatial footprint touched across *different*
``EvaluationContract`` hashes so that previously inspected, diagnosed, or
trained incidents (and spatially proximate neighbors across renamed inventories
such as USGS vs. DINS) cannot silently enter a confirmatory panel.

Like ``EvaluationLedger``, the exposure ledger is append-only JSONL stored
outside Git worktrees and always sets ``unknown_external_history=True``.
"""

from __future__ import annotations

import json
import math
import os
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from honua_fire.contracts import canonical_json_dumps
from honua_fire.ledger import is_inside_git_worktree

ExposureRole = Literal[
    "train",
    "calibrate",
    "select_model",
    "diagnose",
    "evaluate_dev",
    "evaluate_confirm",
]

ExposureStatus = Literal["UNTOUCHED_LOCAL", "SEEN_FEATURES_ONLY", "EXPOSED_LABELS"]


class ExposureContaminationError(ValueError):
    """Raised when a proposed confirmatory cohort contains label-exposed incidents."""


def default_exposure_ledger_path() -> Path:
    """Return the default external exposure ledger path outside any Git worktree."""
    env_override = os.environ.get("HONUA_FIRE_EXPOSURE_LEDGER_PATH", "").strip()
    if env_override:
        return Path(env_override).expanduser().resolve()
    xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg_data).expanduser() if xdg_data else (Path.home() / ".local" / "share")
    return (base / "honua-fire" / "dataset_exposure_ledger.jsonl").resolve()


def haversine_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in meters between two WGS84 coordinates."""
    radius_m = 6_371_008.8
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    return float(2.0 * radius_m * math.asin(min(1.0, math.sqrt(a))))


class ExposureRecord(BaseModel):
    """Single immutable append-only record of an incident touch across contracts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "honua.fire.exposure.v1"
    record_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    recorded_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    study_id: str = Field(min_length=1)
    contract_digest: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    incident_id: str = Field(min_length=1)
    incident_group_id: str | None = None
    panel_id: str = "default"
    role: ExposureRole
    labels_accessed: bool = True
    centroid_lat: float | None = Field(default=None, ge=-90.0, le=90.0)
    centroid_lon: float | None = Field(default=None, ge=-180.0, le=180.0)
    n_units: int | None = Field(default=None, ge=0)
    unit_ids_digest: str | None = None
    notes: str = ""


class CandidateIncidentSpec(BaseModel):
    """Candidate incident proposed for a future evaluation or confirmation panel."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    incident_id: str = Field(min_length=1)
    incident_group_id: str | None = None
    centroid_lat: float | None = Field(default=None, ge=-90.0, le=90.0)
    centroid_lon: float | None = Field(default=None, ge=-180.0, le=180.0)


class IncidentExposureMatch(BaseModel):
    """Matched prior exposure found in the local cross-contract ledger."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    match_reason: Literal["incident_id", "incident_group_id", "spatial_proximity"]
    prior_incident_id: str
    prior_study_id: str
    prior_contract_digest: str
    prior_role: ExposureRole
    labels_accessed: bool
    distance_m: float | None = None


class IncidentExposureSummary(BaseModel):
    """Cross-contract exposure status for one proposed incident."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    incident_id: str
    status: ExposureStatus
    n_prior_contracts: int = Field(ge=0)
    matches: tuple[IncidentExposureMatch, ...] = ()


class CohortExposureReport(BaseModel):
    """Aggregate cross-contract exposure audit for a proposed evaluation cohort."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    proposed_study_id: str = Field(min_length=1)
    proximity_buffer_m: float = Field(ge=0.0)
    n_candidates: int = Field(ge=0)
    n_untouched_local: int = Field(ge=0)
    n_seen_features_only: int = Field(ge=0)
    n_exposed_labels: int = Field(ge=0)
    confirmatory_eligible: bool
    unknown_external_history: Literal[True] = True
    history_disclaimer: str
    incidents: tuple[IncidentExposureSummary, ...] = ()


def _match_record(
    candidate: CandidateIncidentSpec,
    record: ExposureRecord,
    *,
    proximity_buffer_m: float,
) -> IncidentExposureMatch | None:
    if record.incident_id == candidate.incident_id:
        return IncidentExposureMatch(
            match_reason="incident_id",
            prior_incident_id=record.incident_id,
            prior_study_id=record.study_id,
            prior_contract_digest=record.contract_digest,
            prior_role=record.role,
            labels_accessed=record.labels_accessed,
            distance_m=0.0,
        )
    if (
        candidate.incident_group_id
        and record.incident_group_id
        and candidate.incident_group_id == record.incident_group_id
    ):
        return IncidentExposureMatch(
            match_reason="incident_group_id",
            prior_incident_id=record.incident_id,
            prior_study_id=record.study_id,
            prior_contract_digest=record.contract_digest,
            prior_role=record.role,
            labels_accessed=record.labels_accessed,
        )
    if (
        proximity_buffer_m > 0.0
        and candidate.centroid_lat is not None
        and candidate.centroid_lon is not None
        and record.centroid_lat is not None
        and record.centroid_lon is not None
    ):
        dist = haversine_distance_m(
            candidate.centroid_lat,
            candidate.centroid_lon,
            record.centroid_lat,
            record.centroid_lon,
        )
        if dist <= proximity_buffer_m:
            return IncidentExposureMatch(
                match_reason="spatial_proximity",
                prior_incident_id=record.incident_id,
                prior_study_id=record.study_id,
                prior_contract_digest=record.contract_digest,
                prior_role=record.role,
                labels_accessed=record.labels_accessed,
                distance_m=round(dist, 2),
            )
    return None


class DatasetExposureLedger:
    """Append-only JSONL ledger tracking dataset exposure across contract hashes."""

    def __init__(
        self,
        path: Path | str | None = None,
        *,
        forbid_git_worktree: bool = True,
    ) -> None:
        resolved = (
            default_exposure_ledger_path()
            if path is None
            else Path(path).expanduser().resolve()
        )
        if forbid_git_worktree and is_inside_git_worktree(resolved):
            raise ValueError(
                "Dataset exposure ledger must be stored outside Git worktrees "
                "(set HONUA_FIRE_EXPOSURE_LEDGER_PATH or pass an external path)."
            )
        self.path = resolved

    def record(self, entry: ExposureRecord) -> ExposureRecord:
        """Append one incident-exposure record without modifying prior lines."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = canonical_json_dumps(entry.model_dump(mode="json")) + "\n"
        with self.path.open("a", encoding="utf-8") as fp:
            fp.write(line)
        return entry

    def record_many(self, entries: Sequence[ExposureRecord]) -> list[ExposureRecord]:
        """Append multiple exposure records atomically in order."""
        return [self.record(entry) for entry in entries]

    def read_records(
        self,
        *,
        incident_id: str | None = None,
        contract_digest: str | None = None,
    ) -> list[ExposureRecord]:
        """Read exposure records in chronological order."""
        if not self.path.is_file():
            return []
        records: list[ExposureRecord] = []
        with self.path.open("r", encoding="utf-8") as fp:
            for raw in fp:
                line = raw.strip()
                if not line:
                    continue
                rec = ExposureRecord.model_validate(json.loads(line))
                if incident_id is not None and rec.incident_id != incident_id:
                    continue
                if contract_digest is not None and rec.contract_digest != contract_digest:
                    continue
                records.append(rec)
        return records

    def audit_candidate_cohort(
        self,
        candidates: Sequence[CandidateIncidentSpec],
        *,
        proposed_study_id: str,
        proximity_buffer_m: float = 100.0,
    ) -> CohortExposureReport:
        """Audit proposed incidents against ALL prior contracts in the ledger."""
        prior = self.read_records()
        summaries: list[IncidentExposureSummary] = []
        untouched = 0
        features_only = 0
        exposed = 0

        for cand in candidates:
            matches = [
                m
                for rec in prior
                if (m := _match_record(cand, rec, proximity_buffer_m=proximity_buffer_m))
                is not None
            ]
            contracts = {m.prior_contract_digest for m in matches}
            if any(m.labels_accessed for m in matches):
                status: ExposureStatus = "EXPOSED_LABELS"
                exposed += 1
            elif matches:
                status = "SEEN_FEATURES_ONLY"
                features_only += 1
            else:
                status = "UNTOUCHED_LOCAL"
                untouched += 1
            summaries.append(
                IncidentExposureSummary(
                    incident_id=cand.incident_id,
                    status=status,
                    n_prior_contracts=len(contracts),
                    matches=tuple(matches),
                )
            )

        disclaimer = (
            f"Local exposure ledger audited {len(candidates)} candidate incident(s) "
            f"across {len({r.contract_digest for r in prior})} prior contract(s) with "
            f"proximity_buffer_m={proximity_buffer_m:.1f}: {exposed} label-exposed, "
            f"{features_only} features-only, {untouched} locally untouched. "
            "External unrecorded exposure outside this local ledger remains unknown."
        )
        return CohortExposureReport(
            proposed_study_id=proposed_study_id,
            proximity_buffer_m=proximity_buffer_m,
            n_candidates=len(candidates),
            n_untouched_local=untouched,
            n_seen_features_only=features_only,
            n_exposed_labels=exposed,
            confirmatory_eligible=(exposed == 0 and len(candidates) > 0),
            history_disclaimer=disclaimer,
            incidents=tuple(summaries),
        )

    def assert_confirmatory_isolation(
        self,
        candidates: Sequence[CandidateIncidentSpec],
        *,
        proposed_study_id: str,
        proximity_buffer_m: float = 100.0,
    ) -> CohortExposureReport:
        """Fail closed if any candidate incident or neighbor had prior label exposure."""
        report = self.audit_candidate_cohort(
            candidates,
            proposed_study_id=proposed_study_id,
            proximity_buffer_m=proximity_buffer_m,
        )
        if not report.confirmatory_eligible:
            exposed_ids = [
                item.incident_id for item in report.incidents if item.status == "EXPOSED_LABELS"
            ]
            raise ExposureContaminationError(
                f"Confirmatory cohort for {proposed_study_id!r} blocked: "
                f"{report.n_exposed_labels} incident(s) already label-exposed across prior "
                f"contracts ({exposed_ids[:10]})."
            )
        return report
