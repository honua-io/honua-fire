"""Cross-contract dataset exposure tracking ledger and confirmatory isolation gate.

Tracks every fire incident and spatial footprint touched across *different*
``EvaluationContract`` hashes so that previously inspected, diagnosed, or
trained incidents (and spatially proximate neighbors across renamed inventories
such as USGS vs. DINS) cannot silently enter a confirmatory panel.

Like ``EvaluationLedger``, the exposure ledger is append-only JSONL stored
outside Git worktrees and always sets ``unknown_external_history=True``.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import uuid
import zipfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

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


class ExposureLedgerIntegrityError(ValueError):
    """Raised when the append-only exposure ledger is corrupt or tamper-chain broken."""


def _norm_id(value: str | None) -> str:
    return value.strip().upper() if value else ""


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
    prev_record_sha256: str | None = None
    record_sha256: str | None = None


def _compute_record_sha256(record: ExposureRecord) -> str:
    payload = record.model_dump(mode="json", exclude={"record_sha256"})
    return hashlib.sha256(canonical_json_dumps(payload).encode("utf-8")).hexdigest()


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
    ledger_exists_and_nonempty: bool = False
    unknown_external_history: Literal[True] = True
    history_disclaimer: str
    incidents: tuple[IncidentExposureSummary, ...] = ()


def _match_record(
    candidate: CandidateIncidentSpec,
    record: ExposureRecord,
    *,
    proximity_buffer_m: float,
) -> IncidentExposureMatch | None:
    if _norm_id(record.incident_id) == _norm_id(candidate.incident_id):
        return IncidentExposureMatch(
            match_reason="incident_id",
            prior_incident_id=record.incident_id,
            prior_study_id=record.study_id,
            prior_contract_digest=record.contract_digest,
            prior_role=record.role,
            labels_accessed=record.labels_accessed,
            distance_m=0.0,
        )
    cand_group = _norm_id(candidate.incident_group_id)
    rec_group = _norm_id(record.incident_group_id)
    if cand_group and rec_group and cand_group == rec_group:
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


def _extract_bundle_centroids(
    zf: zipfile.ZipFile,
) -> dict[tuple[str, str], tuple[float, float]]:
    if "inputs.json" not in zf.namelist():
        return {}
    raw_inputs = json.loads(zf.read("inputs.json").decode("utf-8"))
    if not isinstance(raw_inputs, list):
        return {}
    coords: dict[tuple[str, str], tuple[list[float], list[float]]] = {}
    for row in raw_inputs:
        lat_lon = _parse_row_lat_lon(row)
        if lat_lon is None:
            continue
        key = (str(row.get("panel_id", "default")), str(row.get("event_id", "")))
        if key[1]:
            lats, lons = coords.setdefault(key, ([], []))
            lats.append(lat_lon[0])
            lons.append(lat_lon[1])
    return {
        key: (sum(lats) / len(lats), sum(lons) / len(lons))
        for key, (lats, lons) in coords.items()
        if lats
    }


def _parse_row_lat_lon(row: Any) -> tuple[float, float] | None:
    if not isinstance(row, dict) or "lat" not in row or "lon" not in row:
        return None
    lat, lon = row.get("lat"), row.get("lon")
    if isinstance(lat, bool) or isinstance(lon, bool):
        return None
    if not isinstance(lat, (int, float)) or not isinstance(lon, (int, float)):
        return None
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None
    return float(lat), float(lon)


def _read_bundle_exposure_payload(
    path: Path,
) -> tuple[dict[str, Any], bytes, bytes, dict[tuple[str, str], tuple[float, float]]]:
    with zipfile.ZipFile(path, mode="r") as zf:
        names = set(zf.namelist())
        if "manifest.json" not in names or "actions.csv" not in names:
            raise ValueError(f"Bundle {path.name!r} missing manifest.json or actions.csv.")
        manifest_bytes = zf.read("manifest.json")
        actions_bytes = zf.read("actions.csv")
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        expected_hash = manifest.get("files", {}).get("actions.csv")
        if expected_hash and hashlib.sha256(actions_bytes).hexdigest() != expected_hash:
            raise ValueError(f"Bundle {path.name!r} actions.csv failed SHA-256 verification.")
        centroids = _extract_bundle_centroids(zf)
    return manifest, manifest_bytes, actions_bytes, centroids


def _collect_bundle_event_sites(actions_bytes: bytes) -> dict[tuple[str, str], set[str]]:
    event_sites: dict[tuple[str, str], set[str]] = {}
    reader = csv.DictReader(io.StringIO(actions_bytes.decode("utf-8")))
    for row in reader:
        event_id = str(row.get("event_id") or "").strip()
        if not event_id:
            continue
        panel_id = str(row.get("panel_id") or "default").strip() or "default"
        site_id = str(row.get("site_id") or "").strip()
        sites = event_sites.setdefault((panel_id, event_id), set())
        if site_id:
            sites.add(site_id)
    return event_sites


def _verify_firebundle_member_hash(
    manifest: dict[str, Any],
    member_name: str,
    data: bytes,
    bundle_name: str,
) -> None:
    files_list = manifest.get("files")
    if not isinstance(files_list, list):
        return
    for entry in files_list:
        if isinstance(entry, dict) and entry.get("path") == member_name:
            expected = entry.get("sha256")
            if expected and hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Bundle {bundle_name!r} {member_name} failed SHA-256 verification.")
            return


def _collect_firebundle_incident_units(
    contract: dict[str, Any],
    aligned_bytes: bytes | None,
) -> dict[str, set[str]]:
    incident_units: dict[str, set[str]] = {}
    if aligned_bytes is not None:
        reader = csv.DictReader(io.StringIO(aligned_bytes.decode("utf-8")))
        fields = set(reader.fieldnames or ())
        inc_col = next((c for c in ("incident_id", "event_id", "cluster_id") if c in fields), None)
        unit_col = next((c for c in ("unit_id", "site_id") if c in fields), None)
        if inc_col is not None:
            for row in reader:
                inc_id = str(row.get(inc_col) or "").strip()
                if not inc_id:
                    continue
                units = incident_units.setdefault(inc_id, set())
                if unit_col is not None:
                    uid = str(row.get(unit_col) or "").strip()
                    if uid:
                        units.add(uid)
    for section, key in (
        ("time_and_geography", "incident_groups"),
        ("population", "eligible_roster"),
    ):
        for raw_inc in contract.get(section, {}).get(key) or ():
            inc_id = str(raw_inc).strip()
            if inc_id:
                incident_units.setdefault(inc_id, set())
    return incident_units


def _extract_firebundle_exposure_entries(
    path: Path,
    *,
    role: ExposureRole,
    labels_accessed: bool,
    notes: str,
) -> list[ExposureRecord]:
    with zipfile.ZipFile(path, mode="r") as zf:
        names = set(zf.namelist())
        if "manifest.json" not in names or "contract.json" not in names:
            raise ValueError(f"Bundle {path.name!r} missing manifest.json or contract.json.")
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        contract_bytes = zf.read("contract.json")
        _verify_firebundle_member_hash(manifest, "contract.json", contract_bytes, path.name)
        aligned_bytes = zf.read("aligned_rows.csv") if "aligned_rows.csv" in names else None
        if aligned_bytes is not None:
            _verify_firebundle_member_hash(manifest, "aligned_rows.csv", aligned_bytes, path.name)

    study_id = str(manifest.get("study_id") or "").strip()
    contract_digest = str(manifest.get("contract_digest") or "").strip()
    if not study_id or not contract_digest:
        raise ValueError(f"Bundle {path.name!r} manifest missing study_id or contract_digest.")
    contract = json.loads(contract_bytes.decode("utf-8"))
    incident_units = _collect_firebundle_incident_units(contract, aligned_bytes)
    if not incident_units:
        raise ValueError(f"Bundle {path.name!r} contains no incidents to record.")

    run_id = str(manifest.get("run_id") or "").strip() or f"firebundle:{path.name}"
    panel_id = str(manifest.get("comparison_id") or "default").strip() or "default"
    entries: list[ExposureRecord] = []
    for inc_id, units in sorted(incident_units.items()):
        sorted_units = sorted(units)
        unit_digest = (
            hashlib.sha256(canonical_json_dumps(sorted_units).encode("utf-8")).hexdigest()
            if sorted_units
            else None
        )
        entries.append(
            ExposureRecord(
                study_id=study_id,
                contract_digest=contract_digest,
                run_id=run_id,
                incident_id=inc_id,
                panel_id=panel_id,
                role=role,
                labels_accessed=labels_accessed,
                n_units=len(sorted_units) if sorted_units else None,
                unit_ids_digest=unit_digest,
                notes=notes,
            )
        )
    return entries


def _is_firebundle_archive(path: Path) -> bool:
    with zipfile.ZipFile(path, mode="r") as zf:
        names = set(zf.namelist())
        if "manifest.json" not in names:
            return False
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
    if manifest.get("schema_version") == "honua.fire.bundle.manifest.v1":
        return True
    return "contract.json" in names and "actions.csv" not in names


def _parse_and_verify_ledger_line(
    line: str,
    *,
    line_num: int,
    expected_prev_sha256: str | None,
    has_prior: bool,
) -> tuple[ExposureRecord, str | None]:
    try:
        rec = ExposureRecord.model_validate(json.loads(line))
    except (json.JSONDecodeError, ValidationError, TypeError) as exc:
        raise ExposureLedgerIntegrityError(
            f"Corrupt exposure ledger JSON at line {line_num}: {exc}"
        ) from exc

    if rec.record_sha256 is not None:
        actual = _compute_record_sha256(rec)
        if actual != rec.record_sha256:
            raise ExposureLedgerIntegrityError(
                f"Tampered exposure record at line {line_num}: record_sha256 mismatch."
            )
    if not has_prior and rec.prev_record_sha256 is not None:
        raise ExposureLedgerIntegrityError(
            f"Broken exposure ledger chain at line {line_num}: unexpected prev_record_sha256 on first record."
        )
    if has_prior and (rec.prev_record_sha256 is not None or expected_prev_sha256 is not None):
        if rec.prev_record_sha256 != expected_prev_sha256:
            raise ExposureLedgerIntegrityError(
                f"Broken exposure ledger chain at line {line_num}: prev_record_sha256 mismatch."
            )
    return rec, rec.record_sha256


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
        """Append one tamper-evident incident-exposure record without modifying prior lines."""
        prior = self.read_records()
        prev_hash = prior[-1].record_sha256 if prior else None
        chained = entry.model_copy(update={"prev_record_sha256": prev_hash, "record_sha256": None})
        stamped = chained.model_copy(update={"record_sha256": _compute_record_sha256(chained)})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = canonical_json_dumps(stamped.model_dump(mode="json")) + "\n"
        with self.path.open("a", encoding="utf-8") as fp:
            fp.write(line)
        return stamped

    def record_many(self, entries: Sequence[ExposureRecord]) -> list[ExposureRecord]:
        """Append multiple exposure records atomically in order."""
        return [self.record(entry) for entry in entries]

    def record_from_bundle(
        self,
        bundle_path: Path | str,
        *,
        role: ExposureRole,
        labels_accessed: bool = True,
        notes: str = "",
    ) -> list[ExposureRecord]:
        """Record incident exposures automatically from a .firebundle, native, or delayed-report zip."""
        path = Path(bundle_path).resolve()
        if _is_firebundle_archive(path):
            entries = _extract_firebundle_exposure_entries(
                path, role=role, labels_accessed=labels_accessed, notes=notes
            )
            return self.record_many(entries)
        manifest, manifest_bytes, actions_bytes, centroids = _read_bundle_exposure_payload(path)
        study_id = str(manifest.get("study_id") or "").strip()
        contract_digest = str(
            manifest.get("spec_digest") or manifest.get("rule_digest") or ""
        ).strip()
        if not study_id or not contract_digest:
            raise ValueError(
                f"Bundle {path.name!r} manifest missing study_id or spec_digest/rule_digest."
            )
        event_sites = _collect_bundle_event_sites(actions_bytes)
        if not event_sites:
            raise ValueError(f"Bundle {path.name!r} actions.csv contains no events to record.")

        run_id = f"bundle:{path.name}:{hashlib.sha256(manifest_bytes).hexdigest()[:12]}"
        entries: list[ExposureRecord] = []
        for (panel_id, event_id), sites in sorted(event_sites.items()):
            centroid = centroids.get((panel_id, event_id))
            sorted_sites = sorted(sites)
            unit_digest = (
                hashlib.sha256(canonical_json_dumps(sorted_sites).encode("utf-8")).hexdigest()
                if sorted_sites
                else None
            )
            entries.append(
                ExposureRecord(
                    study_id=study_id,
                    contract_digest=contract_digest,
                    run_id=run_id,
                    incident_id=event_id,
                    panel_id=panel_id,
                    role=role,
                    labels_accessed=labels_accessed,
                    centroid_lat=round(centroid[0], 6) if centroid is not None else None,
                    centroid_lon=round(centroid[1], 6) if centroid is not None else None,
                    n_units=len(sorted_sites) if sorted_sites else None,
                    unit_ids_digest=unit_digest,
                    notes=notes,
                )
            )
        return self.record_many(entries)

    def read_records(
        self,
        *,
        incident_id: str | None = None,
        contract_digest: str | None = None,
    ) -> list[ExposureRecord]:
        """Read and integrity-verify exposure records in chronological order."""
        if not self.path.is_file():
            return []
        records: list[ExposureRecord] = []
        norm_filter = _norm_id(incident_id) if incident_id is not None else None
        prev_sha256: str | None = None
        seen_any = False
        with self.path.open("r", encoding="utf-8") as fp:
            for line_num, raw in enumerate(fp, start=1):
                line = raw.strip()
                if not line:
                    continue
                rec, prev_sha256 = _parse_and_verify_ledger_line(
                    line,
                    line_num=line_num,
                    expected_prev_sha256=prev_sha256,
                    has_prior=seen_any,
                )
                seen_any = True
                if norm_filter is not None and _norm_id(rec.incident_id) != norm_filter:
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
        require_existing_ledger: bool = False,
    ) -> CohortExposureReport:
        """Audit proposed incidents against ALL prior contracts in the ledger."""
        prior = self.read_records()
        ledger_nonempty = bool(self.path.is_file() and len(prior) > 0)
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

        ledger_gate_ok = ledger_nonempty or not require_existing_ledger
        missing_note = (
            " Blocked because exposure ledger is missing or empty (require_existing_ledger=True)."
            if not ledger_gate_ok
            else ""
        )
        disclaimer = (
            f"Local exposure ledger audited {len(candidates)} candidate incident(s) "
            f"across {len({r.contract_digest for r in prior})} prior contract(s) with "
            f"proximity_buffer_m={proximity_buffer_m:.1f}: {exposed} label-exposed, "
            f"{features_only} features-only, {untouched} locally untouched.{missing_note} "
            "External unrecorded exposure outside this local ledger remains unknown."
        )
        return CohortExposureReport(
            proposed_study_id=proposed_study_id,
            proximity_buffer_m=proximity_buffer_m,
            n_candidates=len(candidates),
            n_untouched_local=untouched,
            n_seen_features_only=features_only,
            n_exposed_labels=exposed,
            confirmatory_eligible=(exposed == 0 and len(candidates) > 0 and ledger_gate_ok),
            ledger_exists_and_nonempty=ledger_nonempty,
            history_disclaimer=disclaimer,
            incidents=tuple(summaries),
        )

    def assert_confirmatory_isolation(
        self,
        candidates: Sequence[CandidateIncidentSpec],
        *,
        proposed_study_id: str,
        proximity_buffer_m: float = 100.0,
        require_existing_ledger: bool = False,
    ) -> CohortExposureReport:
        """Fail closed if any candidate incident or neighbor had prior label exposure."""
        report = self.audit_candidate_cohort(
            candidates,
            proposed_study_id=proposed_study_id,
            proximity_buffer_m=proximity_buffer_m,
            require_existing_ledger=require_existing_ledger,
        )
        if not report.confirmatory_eligible:
            if require_existing_ledger and not report.ledger_exists_and_nonempty:
                raise ExposureContaminationError(
                    f"Confirmatory cohort for {proposed_study_id!r} blocked: "
                    f"exposure ledger {self.path.name!r} is missing or empty "
                    "(require_existing_ledger=True)."
                )
            exposed_ids = [
                item.incident_id for item in report.incidents if item.status == "EXPOSED_LABELS"
            ]
            raise ExposureContaminationError(
                f"Confirmatory cohort for {proposed_study_id!r} blocked: "
                f"{report.n_exposed_labels} incident(s) already label-exposed across prior "
                f"contracts ({exposed_ids[:10]})."
            )
        return report


def record_bundle_exposure_if_configured(
    bundle_path: Path | str,
    *,
    role: ExposureRole = "evaluate_dev",
    exposure_ledger_path: Path | str | None = None,
    labels_accessed: bool = True,
    notes: str = "",
) -> list[ExposureRecord]:
    """Record bundle incident exposures when an explicit path or env var is configured.

    Uses ``exposure_ledger_path`` if provided, otherwise ``HONUA_FIRE_EXPOSURE_LEDGER_PATH``.
    Returns ``[]`` without touching the filesystem when neither is set. Raises ``ValueError``
    if the configured path lies inside a Git worktree.
    """
    target: Path | str | None = exposure_ledger_path
    if target is None:
        env_override = os.environ.get("HONUA_FIRE_EXPOSURE_LEDGER_PATH", "").strip()
        if not env_override:
            return []
        target = env_override
    ledger = DatasetExposureLedger(target)
    return ledger.record_from_bundle(
        bundle_path,
        role=role,
        labels_accessed=labels_accessed,
        notes=notes,
    )
