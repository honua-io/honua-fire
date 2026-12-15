"""Append-only hash-chained workspace ledger (rule R7)."""

from __future__ import annotations

import errno
import fcntl
import json
import os
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from honua_fire.claims import CheckResult, CheckStatus, Claim, Exposure, Verdict
from honua_fire.contract import Contract, canonical_json, sha256_hex
from honua_fire.predictions import PredictionSet, TruthSet
from honua_fire.workspace import Workspace

__all__ = [
    "GENESIS",
    "KINDS",
    "LedgerError",
    "Entry",
    "parse_ledger",
    "read_ledger",
    "declare",
    "record_look",
    "record_result",
    "record_prior",
    "claim_digest",
    "contains_head",
    "check_recorded",
    "exposure",
]

GENESIS = "0000000000000000000000000000000000000000000000000000000000000000"
KINDS = ("declare", "look", "result", "prior")

_T = TypeVar("_T")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_NS_RE = re.compile(r"[a-z][a-z0-9_]*")
_TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z")
_LINE_KEYS = frozenset({"seq", "ts", "kind", "contract_digest", "payload", "prev", "hash"})
_PAYLOAD_KEYS = {
    "declare": frozenset({"contract"}),
    "look": frozenset({"run_id", "clusters", "predictions_digest", "truth_digest"}),
    "result": frozenset({"run_id", "verdict", "claim_digest"}),
    "prior": frozenset({"namespace", "clusters", "where"}),
}
_VERDICTS = frozenset(item.value for item in Verdict)


class LedgerError(ValueError):
    """Raised when a ledger file is malformed or an operation violates ledger rules."""


def _req(value: object, expected: type[_T], label: str) -> _T:
    if not isinstance(value, expected):
        raise ValueError(f"{label} must be a {expected.__name__}")
    return value


def _req_hex64(value: object, label: str) -> str:
    if not isinstance(value, str) or _HEX64.fullmatch(value) is None:
        raise ValueError(f"{label} must be 64 lower-case hex characters")
    return value


def _req_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be non-empty text")
    return value


def _fmt_at(at: object) -> str:
    if not isinstance(at, datetime) or at.tzinfo is None or at.utcoffset() is None:
        raise ValueError("at must be a timezone-aware datetime")
    u = at.astimezone(UTC)
    return f"{u.year:04d}-{u.strftime('%m-%dT%H:%M:%S.%fZ')}"


def _req_clusters(value: object) -> None:
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(item, str) or not item.strip() for item in value)
    ):
        raise ValueError("clusters must be a non-empty list of non-empty texts")
    if any(value[i] >= value[i + 1] for i in range(len(value) - 1)):
        raise ValueError("clusters must be sorted with each id once")


def _check_declare(digest: str, payload: dict[str, Any]) -> None:
    raw = payload["contract"]
    if not isinstance(raw, dict):
        raise ValueError("declare contract must be a JSON object")
    try:
        raw_json = canonical_json(raw)
    except TypeError as exc:
        raise ValueError(f"declare contract is not JSON-serializable: {exc}") from exc
    contract = Contract.model_validate_json(raw_json)
    if raw_json != contract.canonical_json() or contract.digest() != digest:
        raise ValueError("declare contract does not match contract_digest")


def _check_payload(kind: str, digest: str | None, payload: dict[str, Any]) -> None:
    if set(payload.keys()) != _PAYLOAD_KEYS[kind]:
        raise ValueError(f"{kind} payload keys mismatch")
    if kind == "declare":
        assert digest is not None
        _check_declare(digest, payload)
    elif kind == "look":
        _req_text(payload["run_id"], "run_id")
        _req_clusters(payload["clusters"])
        _req_hex64(payload["predictions_digest"], "predictions_digest")
        if payload["truth_digest"] is not None:
            _req_hex64(payload["truth_digest"], "truth_digest")
    elif kind == "result":
        _req_text(payload["run_id"], "run_id")
        if not isinstance(payload["verdict"], str) or payload["verdict"] not in _VERDICTS:
            raise ValueError(f"unknown verdict: {payload['verdict']!r}")
        _req_hex64(payload["claim_digest"], "claim_digest")
    else:
        ns = payload["namespace"]
        if not isinstance(ns, str) or _NS_RE.fullmatch(ns) is None:
            raise ValueError(f"invalid namespace: {ns!r}")
        _req_clusters(payload["clusters"])
        _req_text(payload["where"], "where")


class Entry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)
    seq: int
    ts: str
    kind: str
    contract_digest: str | None
    payload: dict[str, Any]
    prev: str
    hash: str

    @model_validator(mode="after")
    def _validate(self) -> Entry:
        if self.seq < 0 or _TS_RE.fullmatch(self.ts) is None:
            raise ValueError("invalid seq or ts")
        datetime.strptime(self.ts, "%Y-%m-%dT%H:%M:%S.%fZ")
        if self.kind not in KINDS:
            raise ValueError(f"unknown kind: {self.kind!r}")
        _req_hex64(self.prev, "prev")
        if self.seq == 0 and self.prev != GENESIS:
            raise ValueError("first entry prev must be GENESIS")
        if (self.kind == "prior") != (self.contract_digest is None):
            raise ValueError("contract_digest must be None iff kind is prior")
        if self.contract_digest is not None:
            _req_hex64(self.contract_digest, "contract_digest")
        _check_payload(self.kind, self.contract_digest, self.payload)
        _req_hex64(self.hash, "hash")
        body = {k: v for k, v in self.model_dump(mode="json").items() if k != "hash"}
        if self.hash != sha256_hex(canonical_json(body)):
            raise ValueError("entry hash mismatch")
        return self

    def line(self) -> str:
        return canonical_json(self.model_dump(mode="json"))


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise LedgerError(f"duplicate JSON key: {key!r}")
        out[key] = val
    return out


def _bad_const(token: str) -> Any:
    raise LedgerError(f"non-JSON constant: {token!r}")


def _parse_line(raw_line: str, seq: int, prev: str) -> Entry:
    if not raw_line:
        raise LedgerError(f"empty line at {seq}")
    try:
        doc = json.loads(raw_line, object_pairs_hook=_unique_pairs, parse_constant=_bad_const)
        if not isinstance(doc, dict) or set(doc.keys()) != _LINE_KEYS:
            raise LedgerError(f"bad keys at line {seq}")
        if raw_line != canonical_json(doc):
            raise LedgerError(f"line {seq} is not in canonical form")
        entry = Entry.model_validate(doc)
    except (json.JSONDecodeError, TypeError, ValidationError, ValueError) as exc:
        raise LedgerError(f"invalid ledger line {seq}: {exc}") from exc
    if entry.seq != seq or entry.prev != prev:
        raise LedgerError(f"chain mismatch at line {seq}")
    return entry


def _parse_bytes(raw: bytes) -> tuple[tuple[Entry, ...], dict[str, Entry], set[tuple[str, str]]]:
    if not raw:
        return (), {}, set()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise LedgerError(f"ledger is not valid UTF-8: {exc}") from exc
    if not text.endswith("\n"):
        raise LedgerError("ledger must end with a newline")
    entries: list[Entry] = []
    declared: dict[str, Entry] = {}
    looked: set[tuple[str, str]] = set()
    prev = GENESIS
    for idx, raw_line in enumerate(text[:-1].split("\n")):
        entry = _parse_line(raw_line, idx, prev)
        d = entry.contract_digest
        if entry.kind == "declare" and d is not None:
            if d in declared:
                raise LedgerError(f"duplicate declare: {d}")
            declared[d] = entry
        elif entry.kind == "look" and d is not None:
            if d not in declared:
                raise LedgerError(f"look before declare: {d}")
            looked.add((d, entry.payload["run_id"]))
        elif entry.kind == "result" and d is not None:
            if (d, entry.payload["run_id"]) not in looked:
                raise LedgerError(f"result before look: {d}")
        entries.append(entry)
        prev = entry.hash
    return tuple(entries), declared, looked


def parse_ledger(data: bytes) -> tuple[Entry, ...]:
    _req(data, bytes, "data")
    return _parse_bytes(data)[0]


def read_ledger(path: Path) -> tuple[Entry, ...]:
    _req(path, Path, "path")
    if not path.exists() and not path.is_symlink():
        return ()
    if path.is_dir():
        raise LedgerError(f"ledger path is a directory: {path}")
    return parse_ledger(path.read_bytes())


def _open_fd(path: Path, *, create: bool) -> int:
    if path.is_symlink():
        raise LedgerError(f"ledger path must not be a symbolic link: {path}")
    flags = os.O_RDWR | os.O_NOFOLLOW | (os.O_CREAT if create else 0)
    try:
        return os.open(path, flags, 0o666)
    except FileNotFoundError as exc:
        raise LedgerError("ledger does not exist; required prior entry is missing") from exc
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.EISDIR):
            raise LedgerError(f"invalid ledger path: {path}") from exc
        raise


_State = tuple[tuple[Entry, ...], dict[str, Entry], set[tuple[str, str]]]


def _resolve_append(
    state: _State, kind: str, digest: str | None, payload: dict[str, Any], ts: str
) -> tuple[Entry, bool]:
    entries, declared, looked = state
    if kind == "declare" and digest is not None and digest in declared:
        return declared[digest], False
    if kind == "look" and digest not in declared:
        raise LedgerError(f"contract {digest} is not declared in ledger")
    if kind == "result" and (digest, payload["run_id"]) not in looked:
        raise LedgerError(f"no look for contract {digest} and run {payload['run_id']}")
    prev = entries[-1].hash if entries else GENESIS
    body: dict[str, Any] = dict(
        seq=len(entries), ts=ts, kind=kind, contract_digest=digest, payload=payload, prev=prev
    )
    body["hash"] = sha256_hex(canonical_json(body))
    return Entry.model_validate(body), True


def _append(
    ws: Workspace, create: bool, kind: str, digest: str | None, payload: dict[str, Any], at: object
) -> Entry:
    _req(ws, Workspace, "workspace")
    ts = _fmt_at(at)
    fd = _open_fd(ws.ledger_path, create=create)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            raw = b"".join(iter(lambda: os.read(fd, 65536), b""))
            entry, write_new = _resolve_append(_parse_bytes(raw), kind, digest, payload, ts)
            if write_new:
                data = (entry.line() + "\n").encode("utf-8")
                os.lseek(fd, 0, os.SEEK_END)
                view, written = memoryview(data), 0
                while written < len(data):
                    count = os.write(fd, view[written:])
                    if count <= 0:
                        raise OSError("short write to ledger file")
                    written += count
                os.fsync(fd)
            return entry
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def declare(workspace: Workspace, contract: Contract, *, at: datetime) -> Entry:
    _req(contract, Contract, "contract")
    payload = {"contract": contract.model_dump(mode="json")}
    return _append(workspace, True, "declare", contract.digest(), payload, at)


def record_look(
    workspace: Workspace,
    contract: Contract,
    predictions: PredictionSet,
    truth: TruthSet | None,
    *,
    at: datetime,
) -> Entry:
    _req(contract, Contract, "contract")
    _req(predictions, PredictionSet, "predictions")
    if truth is not None:
        _req(truth, TruthSet, "truth")
    payload: dict[str, Any] = {
        "run_id": predictions.run_id,
        "clusters": sorted(set(predictions.table.column("cluster_id").to_pylist())),
        "predictions_digest": predictions.digest(),
        "truth_digest": truth.digest() if truth is not None else None,
    }
    return _append(workspace, False, "look", contract.digest(), payload, at)


def record_result(workspace: Workspace, claim: Claim, *, at: datetime) -> Entry:
    _req(claim, Claim, "claim")
    _req_hex64(claim.contract_digest, "claim.contract_digest")
    _req_text(claim.run_id, "claim.run_id")
    cd = claim_digest(claim)
    payload = {"run_id": claim.run_id, "verdict": claim.verdict.value, "claim_digest": cd}
    return _append(workspace, False, "result", claim.contract_digest, payload, at)


def record_prior(
    workspace: Workspace, namespace: str, clusters: Sequence[str], where: str, *, at: datetime
) -> Entry:
    if not isinstance(namespace, str) or _NS_RE.fullmatch(namespace) is None:
        raise ValueError(f"invalid namespace: {namespace!r}")
    if not isinstance(clusters, list | tuple) or not clusters:
        raise ValueError("clusters must be a non-empty list or tuple of non-empty texts")
    for item in clusters:
        _req_text(item, "cluster id")
    _req_text(where, "where")
    payload = {"namespace": namespace, "clusters": sorted(set(clusters)), "where": where}
    return _append(workspace, True, "prior", None, payload, at)


def claim_digest(claim: Claim) -> str:
    _req(claim, Claim, "claim")
    return sha256_hex(canonical_json(claim.model_dump(mode="json")))


def _req_entries(entries: Sequence[Entry]) -> tuple[Entry, ...]:
    if not isinstance(entries, Sequence) or isinstance(entries, str | bytes | bytearray):
        raise ValueError("entries must be a sequence of Entry")
    return tuple(_req(item, Entry, "entry") for item in entries)


def contains_head(entries: Sequence[Entry], head: str) -> bool:
    checked = _req_entries(entries)
    _req_hex64(head, "head")
    return head == GENESIS or any(entry.hash == head for entry in checked)


def _find_look(
    entries: tuple[Entry, ...], c: Contract, preds: PredictionSet, truth: TruthSet | None
) -> int | None:
    _req(c, Contract, "contract")
    _req(preds, PredictionSet, "predictions")
    if truth is not None:
        _req(truth, TruthSet, "truth")
    want = (c.digest(), preds.run_id, preds.digest(), truth.digest() if truth is not None else None)
    for i, e in enumerate(entries):
        if e.kind != "look":
            continue
        p = e.payload
        if (e.contract_digest, p["run_id"], p["predictions_digest"], p["truth_digest"]) == want:
            return i
    return None


def check_recorded(
    entries: Sequence[Entry], contract: Contract, predictions: PredictionSet, truth: TruthSet | None
) -> CheckResult:
    if _find_look(_req_entries(entries), contract, predictions, truth) is not None:
        return CheckResult(check="ledger.recorded", status=CheckStatus.PASS)
    msg = f"No matching look for contract {contract.digest()[:12]} and run {predictions.run_id}."
    return CheckResult(check="ledger.recorded", status=CheckStatus.FAIL, reason=msg)


def _declared_before(
    entries: tuple[Entry, ...], declared: dict[str, tuple[int, Contract]], c: Contract, idx: int
) -> bool:
    current, visited = c.supersedes, {c.digest()}
    while current is not None:
        if current in visited or current not in declared:
            return False
        visited.add(current)
        if any(
            e.kind == "look" and e.contract_digest == current and e.payload["truth_digest"]
            for e in entries[:idx]
        ):
            return False
        current = declared[current][1].supersedes
    return True


def exposure(
    entries: Sequence[Entry], contract: Contract, predictions: PredictionSet, truth: TruthSet | None
) -> Exposure:
    checked = _req_entries(entries)
    match_idx = _find_look(checked, contract, predictions, truth)
    if match_idx is None:
        raise LedgerError("no matching look line found in ledger")
    declared = {
        e.contract_digest: (i, Contract.model_validate_json(canonical_json(e.payload["contract"])))
        for i, e in enumerate(checked)
        if e.kind == "declare" and e.contract_digest is not None
    }
    want = contract.digest()
    if want not in declared:
        raise LedgerError(f"contract {want} is not declared in ledger")
    m, ns = checked[match_idx], contract.cluster.namespace
    m_key = (m.contract_digest, m.payload["predictions_digest"], m.payload["truth_digest"])
    seen: set[str] = set()
    for e in checked[:match_idx]:
        p = e.payload
        if e.kind == "prior" and p["namespace"] == ns:
            seen.update(p["clusters"])
        elif e.kind == "look" and p["truth_digest"] is not None:
            if e.contract_digest not in declared:
                raise LedgerError(f"contract {e.contract_digest} is not declared in ledger")
            key = (e.contract_digest, p["predictions_digest"], p["truth_digest"])
            if declared[e.contract_digest][1].cluster.namespace == ns and key != m_key:
                seen.update(p["clusters"])
    clusters_seen = tuple(sorted(set(m.payload["clusters"]) & seen))
    ok = _declared_before(checked, declared, contract, declared[want][0])
    return Exposure(declared_before_look=ok, clusters_seen_before=clusters_seen)
