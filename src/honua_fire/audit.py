"""Register of declared questions and ledger anchor statements (rules R1, R7)."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict

from honua_fire.claims import CheckResult, CheckStatus
from honua_fire.contract import Contract, canonical_json, sha256_hex
from honua_fire.ledger import GENESIS, Entry, LedgerError

__all__ = [
    "ANCHOR_SCHEMA",
    "Question",
    "register",
    "render_register",
    "anchor_statement",
    "check_anchor",
]

ANCHOR_SCHEMA = "honua.fire.anchor.v1"

_ANCHOR_KEYS = frozenset({"schema", "entries", "head", "ledger_sha256"})
_HEX64 = re.compile(r"[0-9a-f]{64}")


class Question(BaseModel):
    """Summary of one contract declared in a workspace ledger."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)

    contract_digest: str
    contract_id: str
    study_id: str
    declared_seq: int
    declared_ts: str
    supersedes: str | None
    superseded_by: tuple[str, ...]
    looks: int
    looks_with_truth: int
    changed_after_look: bool
    results: tuple[str, ...]
    reported: bool


def _req_entries(entries: Sequence[Entry]) -> tuple[Entry, ...]:
    if not isinstance(entries, list | tuple):
        raise LedgerError("entries must be a list or tuple of Entry")
    for item in entries:
        if not isinstance(item, Entry):
            raise LedgerError(f"entry must be an Entry, got {type(item).__name__}")
    return tuple(entries)


def _ledger_bytes(entries: Sequence[Entry]) -> bytes:
    return "".join(f"{entry.line()}\n" for entry in entries).encode("utf-8")


def _changed_after_look(
    entries: tuple[Entry, ...],
    declared: dict[str, Contract],
    contract: Contract,
    digest: str,
    declare_idx: int,
) -> bool:
    current = contract.supersedes
    visited = {digest}
    while current is not None:
        if current in visited or current not in declared:
            return True
        visited.add(current)
        if any(
            entry.kind == "look"
            and entry.contract_digest == current
            and entry.payload["truth_digest"] is not None
            for entry in entries[:declare_idx]
        ):
            return True
        current = declared[current].supersedes
    return False


def _build_question(
    checked: tuple[Entry, ...],
    declares: list[tuple[int, Entry, str, Contract]],
    declared_map: dict[str, Contract],
    item: tuple[int, Entry, str, Contract],
) -> Question:
    idx, entry, digest, contract = item
    superseded_by = tuple(d for _, _, d, other in declares if other.supersedes == digest)
    look_rows = [r for r in checked if r.kind == "look" and r.contract_digest == digest]
    looks_with_truth = sum(1 for r in look_rows if r.payload["truth_digest"] is not None)
    results = tuple(
        str(r.payload["verdict"])
        for r in checked
        if r.kind == "result" and r.contract_digest == digest
    )
    return Question(
        contract_digest=digest,
        contract_id=contract.contract_id,
        study_id=contract.study_id,
        declared_seq=entry.seq,
        declared_ts=entry.ts,
        supersedes=contract.supersedes,
        superseded_by=superseded_by,
        looks=len(look_rows),
        looks_with_truth=looks_with_truth,
        changed_after_look=_changed_after_look(checked, declared_map, contract, digest, idx),
        results=results,
        reported=bool(results) or looks_with_truth == 0,
    )


def register(entries: Sequence[Entry]) -> tuple[Question, ...]:
    """Return one Question per declare line in ledger order."""
    checked = _req_entries(entries)
    declares: list[tuple[int, Entry, str, Contract]] = []
    declared_map: dict[str, Contract] = {}
    for idx, entry in enumerate(checked):
        if entry.kind == "declare" and entry.contract_digest is not None:
            contract = Contract.model_validate_json(canonical_json(entry.payload["contract"]))
            declares.append((idx, entry, entry.contract_digest, contract))
            declared_map[entry.contract_digest] = contract
    return tuple(_build_question(checked, declares, declared_map, item) for item in declares)


def render_register(entries: Sequence[Entry]) -> str:
    """Render the register of declared questions as deterministic Markdown."""
    questions = register(entries)
    lines = ["# Questions declared in this ledger", ""]
    if not questions:
        lines.append("No question is declared.")
        return "\n".join(lines) + "\n"

    n_total = len(questions)
    n_looked = sum(1 for q in questions if q.looks_with_truth > 0)
    n_unreported = sum(1 for q in questions if not q.reported)
    lines.extend(
        [
            f"This ledger declares {n_total} {'question' if n_total == 1 else 'questions'}.",
            f"{n_looked} of them {'was' if n_looked == 1 else 'were'} looked at with truth.",
            f"{n_unreported} of them {'remains' if n_unreported == 1 else 'remain'} unreported.",
            "",
            "| Contract | Digest | Declared | Looks | Truth looks | Results | Flags |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for q in questions:
        results_text = ", ".join(q.results) if q.results else "none"
        flags: list[str] = []
        if q.changed_after_look:
            flags.append("changed after a look")
        if not q.reported:
            flags.append("not reported")
        flags_text = ", ".join(flags) if flags else "-"
        lines.append(
            f"| {q.contract_id} | {q.contract_digest[:12]} | {q.declared_ts} "
            f"| {q.looks} | {q.looks_with_truth} | {results_text} | {flags_text} |"
        )
    return "\n".join(lines) + "\n"


def anchor_statement(entries: Sequence[Entry]) -> bytes:
    """Build the canonical JSON anchor statement bytes for a ledger."""
    checked = _req_entries(entries)
    head = checked[-1].hash if checked else GENESIS
    doc = {
        "schema": ANCHOR_SCHEMA,
        "entries": len(checked),
        "head": head,
        "ledger_sha256": sha256_hex(_ledger_bytes(checked)),
    }
    return f"{canonical_json(doc)}\n".encode()


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key!r}")
        out[key] = val
    return out


def _bad_const(token: str) -> Any:
    raise ValueError(f"non-JSON constant: {token!r}")


def _anchor_result(status: CheckStatus, reason: str) -> CheckResult:
    return CheckResult.model_construct(check="ledger.anchor", status=status, reason=reason)


def _validate_anchor_fields(doc: dict[str, Any]) -> str:
    if doc["schema"] != ANCHOR_SCHEMA:
        return f"Anchor statement schema {doc['schema']!r} is not {ANCHOR_SCHEMA!r}."
    count = doc["entries"]
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        return "Anchor statement entries count must be a non-negative integer."
    for key in ("head", "ledger_sha256"):
        if not isinstance(doc[key], str) or _HEX64.fullmatch(doc[key]) is None:
            return f"Anchor statement {key} must be 64 lower-case hex characters."
    return ""


def _parse_anchor(statement: bytes) -> tuple[dict[str, Any] | None, str]:
    try:
        text = statement.decode("utf-8")
    except UnicodeDecodeError as exc:
        return None, f"Anchor statement is not valid UTF-8: {exc}"
    if not text.endswith("\n"):
        return None, "Anchor statement must end with a newline."
    raw_body = text[:-1]
    try:
        doc = json.loads(raw_body, object_pairs_hook=_unique_pairs, parse_constant=_bad_const)
    except (json.JSONDecodeError, ValueError) as exc:
        return None, f"Anchor statement is not valid JSON: {exc}"
    if not isinstance(doc, dict) or set(doc.keys()) != _ANCHOR_KEYS:
        return None, "Anchor statement must be a JSON object with the four anchor keys."
    if raw_body != canonical_json(doc):
        return None, "Anchor statement is not in canonical JSON form."
    err = _validate_anchor_fields(doc)
    return (None, err) if err else (doc, "")


def check_anchor(entries: Sequence[Entry], statement: bytes) -> CheckResult:
    """Check whether entries begin with the ledger described by statement."""
    checked = _req_entries(entries)
    if not isinstance(statement, bytes):
        raise LedgerError("statement must be bytes")
    doc, err = _parse_anchor(statement)
    if doc is None:
        return _anchor_result(CheckStatus.FAIL, err)
    count: int = doc["entries"]
    if count > len(checked):
        return _anchor_result(
            CheckStatus.FAIL, f"Anchor statement names {count} entries, ledger has {len(checked)}."
        )
    expected_head = GENESIS if count == 0 else checked[count - 1].hash
    if doc["head"] != expected_head:
        return _anchor_result(
            CheckStatus.FAIL, f"Ledger head at entry {count} does not match statement head."
        )
    if doc["ledger_sha256"] != sha256_hex(_ledger_bytes(checked[:count])):
        return _anchor_result(
            CheckStatus.FAIL, f"SHA-256 of first {count} ledger entries does not match statement."
        )
    added = len(checked) - count
    noun = "line" if added == 1 else "lines"
    return _anchor_result(
        CheckStatus.PASS, f"Ledger matches anchor of {count} entries with {added} {noun} added."
    )
