"""Append-only local evaluation ledger stored outside Git (Plan v4 Section 4)."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from honua_fire.contracts import ClaimState, EvidenceLevel, canonical_json_dumps

if TYPE_CHECKING:
    from honua_fire.discovery.exposure import ExposureRecord, ExposureRole

LedgerStatus = Literal["success", "blocked", "failed", "challenge_pass", "challenge_fail"]


def default_ledger_path() -> Path:
    """Return the default external ledger path outside any Git repository."""
    env_override = os.environ.get("HONUA_FIRE_LEDGER_PATH", "").strip()
    if env_override:
        return Path(env_override).expanduser().resolve()
    xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg_data).expanduser() if xdg_data else (Path.home() / ".local" / "share")
    return (base / "honua-fire" / "eval_ledger.jsonl").resolve()


def is_inside_git_worktree(path: Path) -> bool:
    """Return True if path resides inside a real Git repository worktree."""
    resolved = path.expanduser().resolve()
    probe = resolved if resolved.is_dir() else resolved.parent
    for parent in (probe, *probe.parents):
        git_marker = parent / ".git"
        if git_marker.is_file() or (git_marker.is_dir() and (git_marker / "HEAD").is_file()):
            return True
    return False


class LedgerEntry(BaseModel):
    """Single immutable append-only record of an evaluation attempt."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "honua.fire.ledger.v1"
    entry_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    recorded_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    run_id: str = Field(min_length=1)
    study_id: str = Field(min_length=1)
    contract_digest: str = Field(min_length=1)
    candidate_id: str = Field(min_length=1)
    comparator_id: str = Field(min_length=1)
    status: LedgerStatus
    claim_state: ClaimState | None = None
    evidence_level: EvidenceLevel = EvidenceLevel.L2_METRIC_REPLAY
    actor: str = "local_user"
    notes: str = ""


class LedgerLookSummary(BaseModel):
    """Known prior evaluation looks recorded locally plus mandatory unknown-history flag."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_digest: str
    known_prior_looks: int = Field(ge=0)
    successful_looks: int = Field(ge=0)
    failed_or_blocked_looks: int = Field(ge=0)
    unknown_external_history: bool = True
    history_disclaimer: str


class EvaluationLedger:
    """Append-only JSONL evaluation attempt ledger stored outside Git."""

    def __init__(
        self,
        path: Path | str | None = None,
        *,
        forbid_git_worktree: bool = True,
    ) -> None:
        resolved = default_ledger_path() if path is None else Path(path).expanduser().resolve()
        if forbid_git_worktree and is_inside_git_worktree(resolved):
            raise ValueError(
                "Evaluation ledger must be stored outside Git worktrees "
                "(set HONUA_FIRE_LEDGER_PATH or pass an external path)."
            )
        self.path = resolved

    def append(self, entry: LedgerEntry) -> LedgerEntry:
        """Append one attempt (including failures) without modifying prior lines."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = canonical_json_dumps(entry.model_dump(mode="json")) + "\n"
        with self.path.open("a", encoding="utf-8") as fp:
            fp.write(line)
        return entry

    def read_entries(
        self,
        *,
        contract_digest: str | None = None,
        study_id: str | None = None,
    ) -> list[LedgerEntry]:
        """Read recorded ledger entries in chronological order."""
        if not self.path.is_file():
            return []
        entries: list[LedgerEntry] = []
        with self.path.open("r", encoding="utf-8") as fp:
            for raw_line in fp:
                line = raw_line.strip()
                if not line:
                    continue
                entry = LedgerEntry.model_validate(json.loads(line))
                if contract_digest is not None and entry.contract_digest != contract_digest:
                    continue
                if study_id is not None and entry.study_id != study_id:
                    continue
                entries.append(entry)
        return entries

    def look_summary(self, contract_digest: str) -> LedgerLookSummary:
        """Summarize known local looks for a contract while flagging unknown external history."""
        matching = self.read_entries(contract_digest=contract_digest)
        total = len(matching)
        successful = sum(1 for e in matching if e.status in ("success", "challenge_pass"))
        failed_or_blocked = total - successful
        disclaimer = (
            f"Local append-only ledger records {total} known evaluation attempt(s) "
            f"({successful} successful, {failed_or_blocked} failed/blocked) for contract "
            f"{contract_digest[:12]}. External or unrecorded prior looks outside this local "
            "ledger are unknown and cannot be certified absent."
        )
        return LedgerLookSummary(
            contract_digest=contract_digest,
            known_prior_looks=total,
            successful_looks=successful,
            failed_or_blocked_looks=failed_or_blocked,
            unknown_external_history=True,
            history_disclaimer=disclaimer,
        )

    def record_evaluation_and_exposure(
        self,
        entry: LedgerEntry,
        *,
        bundle_path: Path | str | None = None,
        exposure_records: Sequence[ExposureRecord] | None = None,
        exposure_role: ExposureRole = "evaluate_dev",
        exposure_ledger_path: Path | str | None = None,
        labels_accessed: bool = True,
        exposure_notes: str = "",
    ) -> tuple[LedgerEntry, list[ExposureRecord]]:
        """Append an evaluation attempt and link cross-contract dataset exposure when configured."""
        from honua_fire.discovery.exposure import (
            DatasetExposureLedger,
            record_bundle_exposure_if_configured,
        )

        env_target = os.environ.get("HONUA_FIRE_EXPOSURE_LEDGER_PATH", "").strip()
        resolved_target: Path | str | None = (
            exposure_ledger_path if exposure_ledger_path is not None else (env_target or None)
        )
        exp_ledger = (
            DatasetExposureLedger(resolved_target) if resolved_target is not None else None
        )

        recorded_entry = self.append(entry)
        recorded_exposures: list[Any] = []
        if exp_ledger is not None:
            if bundle_path is not None:
                recorded_exposures.extend(
                    record_bundle_exposure_if_configured(
                        bundle_path,
                        role=exposure_role,
                        exposure_ledger_path=exp_ledger.path,
                        labels_accessed=labels_accessed,
                        notes=exposure_notes or entry.notes,
                    )
                )
            if exposure_records:
                recorded_exposures.extend(exp_ledger.record_many(exposure_records))
        return recorded_entry, recorded_exposures
