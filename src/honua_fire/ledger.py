"""Append-only hash-chained workspace ledger (rule R7)."""

from __future__ import annotations

import errno
import fcntl
import json
import os
import re
from collections.abc import Collection, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from honua_fire.claims import CheckResult, CheckStatus, Claim, Exposure, Verdict
from honua_fire.contract import Contract, canonical_json, sha256_hex
from honua_fire.predictions import PredictionSet, TruthSet
from honua_fire.run import RunRecord
from honua_fire.workspace import Workspace

__all__ = [
    "GENESIS",
    "KINDS",
    "LedgerError",
    "Entry",
    "Evidence",
    "evidence_of",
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
_LOOK_KEYS = frozenset(
    "run_id clusters predictions_digest truth_digest "
    "record_digest reruns_digest policy_digest".split()
)
_PAYLOAD_KEYS = {
    "declare": frozenset({"contract"}),
    "look": _LOOK_KEYS,
    "result": frozenset({"run_id", "verdict", "claim_digest", "look"}),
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


def _req_clusters(value: object, expected: type[list[Any]] | type[tuple[Any, ...]] = list) -> None:
    if (
        not isinstance(value, expected)
        or not value
        or any(not isinstance(item, str) or not item.strip() for item in value)
    ):
        raise ValueError(f"clusters must be a non-empty {expected.__name__} of non-empty texts")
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
        if not isinstance(payload["clusters"], list):
            raise ValueError("clusters must be a list")
        Evidence.model_validate({**payload, "clusters": tuple(payload["clusters"])})
    elif kind == "result":
        _req_text(payload["run_id"], "run_id")
        if not isinstance(payload["verdict"], str) or payload["verdict"] not in _VERDICTS:
            raise ValueError(f"unknown verdict: {payload['verdict']!r}")
        _req_hex64(payload["claim_digest"], "claim_digest")
        _req_hex64(payload["look"], "look")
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


class Evidence(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)
    run_id: str
    clusters: tuple[str, ...]
    predictions_digest: str
    truth_digest: str | None
    record_digest: str
    reruns_digest: str
    policy_digest: str

    @model_validator(mode="after")
    def _validate(self) -> Evidence:
        _req_text(self.run_id, "run_id")
        _req_clusters(self.clusters, tuple)
        for name in ("predictions_digest", "record_digest", "reruns_digest", "policy_digest"):
            _req_hex64(getattr(self, name), name)
        if self.truth_digest is not None:
            _req_hex64(self.truth_digest, "truth_digest")
        return self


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
    except (json.JSONDecodeError, RecursionError, TypeError, ValidationError, ValueError) as exc:
        raise LedgerError(f"invalid ledger line {seq}: {exc}") from exc
    if entry.seq != seq or entry.prev != prev:
        raise LedgerError(f"chain mismatch at line {seq}")
    return entry


_State = tuple[tuple[Entry, ...], dict[str, Entry], dict[str, tuple[str, str]]]


def _parse_bytes(raw: bytes) -> _State:
    if not raw:
        return (), {}, {}
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise LedgerError(f"ledger is not valid UTF-8: {exc}") from exc
    if not text.endswith("\n"):
        raise LedgerError("ledger must end with a newline")
    entries: list[Entry] = []
    declared: dict[str, Entry] = {}
    looks: dict[str, tuple[str, str]] = {}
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
            looks[entry.hash] = (d, entry.payload["run_id"])
        elif entry.kind == "result" and d is not None:
            if looks.get(entry.payload["look"]) != (d, entry.payload["run_id"]):
                raise LedgerError(f"result names unknown or mismatched look: {d}")
        entries.append(entry)
        prev = entry.hash
    return tuple(entries), declared, looks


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


def _resolve_append(
    state: _State, kind: str, digest: str | None, payload: dict[str, Any], ts: str
) -> tuple[Entry, bool]:
    entries, declared, looks = state
    if kind == "declare" and digest is not None and digest in declared:
        return declared[digest], False
    if kind == "look" and digest not in declared:
        raise LedgerError(f"contract {digest} is not declared in ledger")
    if kind == "result" and looks.get(payload["look"]) != (digest, payload["run_id"]):
        raise LedgerError(
            f"no look {payload['look']} for contract {digest} and run {payload['run_id']}"
        )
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


def evidence_of(
    predictions: PredictionSet,
    truth: TruthSet | None,
    record: RunRecord,
    reruns: Sequence[tuple[RunRecord, PredictionSet]],
    licences_allowed: Collection[str],
) -> Evidence:
    _req(predictions, PredictionSet, "predictions")
    if truth is not None:
        _req(truth, TruthSet, "truth")
    _req(record, RunRecord, "record")
    if predictions.run_id != record.run_id:
        raise ValueError(f"predictions run_id {predictions.run_id!r} != {record.run_id!r}")
    if not isinstance(reruns, list | tuple):
        raise ValueError("reruns must be a list or tuple of (RunRecord, PredictionSet) pairs")
    pairs: list[list[str]] = []
    for item in reruns:
        if not (
            isinstance(item, list | tuple)
            and len(item) == 2
            and isinstance(item[0], RunRecord)
            and isinstance(item[1], PredictionSet)
        ):
            raise ValueError("each rerun must be a (RunRecord, PredictionSet) pair")
        pairs.append([item[0].digest(), item[1].digest()])
    bad_lic = isinstance(licences_allowed, str | bytes | bytearray | Mapping) or not isinstance(
        licences_allowed, Collection
    )
    if bad_lic or any(not isinstance(item, str) for item in licences_allowed):
        raise ValueError("licences_allowed must be a collection of strings")
    clusters = tuple(sorted(set(predictions.table.column("cluster_id").to_pylist())))
    return Evidence(
        run_id=record.run_id,
        clusters=clusters,
        predictions_digest=predictions.digest(),
        truth_digest=None if truth is None else truth.digest(),
        record_digest=record.digest(),
        reruns_digest=sha256_hex(canonical_json(sorted(pairs))),
        policy_digest=sha256_hex(canonical_json(sorted(licences_allowed))),
    )


def record_look(
    workspace: Workspace, contract: Contract, evidence: Evidence, *, at: datetime
) -> Entry:
    _req(contract, Contract, "contract")
    _req(evidence, Evidence, "evidence")
    payload = evidence.model_dump(mode="json")
    return _append(workspace, False, "look", contract.digest(), payload, at)


def record_result(workspace: Workspace, claim: Claim, look: Entry, *, at: datetime) -> Entry:
    _req(claim, Claim, "claim")
    _req(look, Entry, "look")
    _req_hex64(claim.contract_digest, "claim.contract_digest")
    _req_text(claim.run_id, "claim.run_id")
    cd = claim_digest(claim)
    payload = {
        "run_id": claim.run_id,
        "verdict": claim.verdict.value,
        "claim_digest": cd,
        "look": look.hash,
    }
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


def check_recorded(entries: Sequence[Entry], contract: Contract, look: Entry) -> CheckResult:
    checked = _req_entries(entries)
    _req(contract, Contract, "contract")
    _req(look, Entry, "look")
    if look.kind == "look" and look.contract_digest == contract.digest() and look in checked:
        return CheckResult(check="ledger.recorded", status=CheckStatus.PASS)
    msg = f"Look {look.hash[:12]} is not recorded for contract {contract.digest()[:12]}."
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


def _family_look(
    earlier: Sequence[Entry],
    declared: dict[str, tuple[int, Contract]],
    c: Contract,
    want: str,
    ecd: str,
    idx: int,
    pred_digest: str,
) -> bool:
    study = c.study_id
    if ecd == want or declared[ecd][1].study_id != study or declared[want][0] >= idx:
        return False
    fam = [
        d_c.inference.family_size
        for d_i, d_c in declared.values()
        if d_c.study_id == study and d_i < idx
    ]
    if len(fam) > c.inference.family_size or any(size != c.inference.family_size for size in fam):
        return False
    blind = {
        x.payload["predictions_digest"]
        for x in earlier[:idx]
        if x.kind == "look" and x.contract_digest == want and x.payload["truth_digest"] is None
    }
    return blind == {pred_digest}


def _seen_before_look(
    earlier: Sequence[Entry],
    declared: dict[str, tuple[int, Contract]],
    contract: Contract,
    mp: dict[str, Any],
) -> set[str]:
    want, ns = contract.digest(), contract.cluster.namespace
    has_truth, seen = mp["truth_digest"] is not None, set[str]()
    for idx, e in enumerate(earlier):
        p = e.payload
        if e.kind == "prior" and p["namespace"] == ns:
            seen.update(p["clusters"])
        elif e.kind == "look" and p["truth_digest"] is not None:
            ecd = e.contract_digest
            if ecd is None or ecd not in declared:
                raise LedgerError(f"contract {ecd} is not declared in ledger")
            same = ecd == want and p == mp
            family = _family_look(
                earlier, declared, contract, want, ecd, idx, mp["predictions_digest"]
            )
            if declared[ecd][1].cluster.namespace == ns and not same and not family:
                seen.update(p["clusters"])
        elif has_truth and e.kind == "look" and p["truth_digest"] is None:
            replaced = (
                e.contract_digest == want
                and p["run_id"] == mp["run_id"]
                and p["predictions_digest"] != mp["predictions_digest"]
            )
            if replaced:
                seen.update(p["clusters"])
    return seen


def exposure(entries: Sequence[Entry], contract: Contract, look: Entry) -> Exposure:
    checked = _req_entries(entries)
    _req(contract, Contract, "contract")
    _req(look, Entry, "look")
    want = contract.digest()
    if look.kind != "look" or look.contract_digest != want:
        raise LedgerError("entry is not a look of this contract")
    match_idx = next((i for i, e in enumerate(checked) if e == look), None)
    if match_idx is None:
        raise LedgerError("look entry is not among ledger entries")
    declared = {
        e.contract_digest: (i, Contract.model_validate_json(canonical_json(e.payload["contract"])))
        for i, e in enumerate(checked)
        if e.kind == "declare" and e.contract_digest is not None
    }
    if want not in declared:
        raise LedgerError(f"contract {want} is not declared in ledger")
    mp = checked[match_idx].payload
    seen = _seen_before_look(checked[:match_idx], declared, contract, mp)
    clusters_seen = tuple(sorted(set(mp["clusters"]) & seen))
    ok = _declared_before(checked, declared, contract, declared[want][0])
    return Exposure(declared_before_look=ok, clusters_seen_before=clusters_seen)
