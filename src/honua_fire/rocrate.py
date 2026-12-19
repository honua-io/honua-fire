"""RO-Crate Process Run Crate metadata writer and checker for bundles (rule R8)."""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Mapping
from typing import Any

__all__ = ["CRATE_NAME", "RO_CRATE", "PROFILE", "TOOL_URL", "crate_metadata", "check_crate"]

CRATE_NAME = "ro-crate-metadata.json"
RO_CRATE = "https://w3id.org/ro/crate/1.3"
PROFILE = "https://w3id.org/ro/wfrun/process/0.6"
TOOL_URL = "https://github.com/honua-io/honua-fire"

_CONTEXT = [f"{RO_CRATE}/context", "https://w3id.org/ro/terms/workflow-run/context"]
_REQ = ("manifest.json", "contract.json", "run_record.json", "claims.json", "ledger_excerpt.jsonl")
_INPUTS = ("contract.json", "predictions.parquet", "truth.parquet", "run_record.json")
_OUTPUTS = ("checks.json", "results.json", "claims.json", "ledger_excerpt.jsonl")
_FMT = {"json": "application/json", "parquet": "application/vnd.apache.parquet",
        "jsonl": "application/jsonl"}
_DESC = {
    "manifest.json": "Bundle manifest listing member sizes and SHA-256 digests.",
    "contract.json": "Frozen evaluation contract stating question, arms, metric, and rule.",
    "predictions.parquet": "Model predictions for each scored arm and evaluation unit.",
    "truth.parquet": "Observed truth values for the scored evaluation units.",
    "run_record.json": "Run record describing plan, inputs, code digest, and timestamps.",
    "checks.json": "Evaluation check statuses and reasons recorded for the run.",
    "results.json": "Statistical comparison computed from predictions and truth.",
    "claims.json": "Evaluation claim containing verdict, interval, stamps, wording, and limits.",
    "ledger_excerpt.jsonl": "Workspace ledger lines recording declarations, looks, and results.",
}

def _bad_const(token: str) -> Any:
    raise ValueError(f"non-JSON constant: {token!r}")

def _obj(raw: bytes, name: str) -> dict[str, Any]:
    try:
        doc = json.loads(raw.decode("utf-8"), parse_constant=_bad_const)
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"{name}: invalid JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise ValueError(f"{name}: expected JSON object")
    return doc

def _str(doc: dict[str, Any], key: str, name: str) -> str:
    if not isinstance(val := doc.get(key), str):
        raise ValueError(f"{name}: missing or non-string {key!r}")
    return val

def _end_time(raw: bytes, run_id: str, finished_at: str) -> str:
    try:
        lines = raw.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise ValueError(f"ledger_excerpt.jsonl: invalid UTF-8: {exc}") from exc
    for ln in lines:
        if ln.strip():
            e = _obj(ln.encode("utf-8"), "ledger")
            p = e.get("payload")
            if e.get("kind") == "result" and isinstance(p, dict) and p.get("run_id") == run_id:
                return _str(e, "ts", "ledger")
    return finished_at

def _file(name: str, data: bytes) -> dict[str, str]:
    out = {"@id": name, "@type": "File", "name": name, "description": _DESC[name],
           "encodingFormat": _FMT[name.rsplit(".", 1)[1]]}
    if name != "manifest.json":
        out["contentSize"], out["sha256"] = str(len(data)), hashlib.sha256(data).hexdigest()
    return out

def crate_metadata(members: Mapping[str, bytes]) -> bytes:
    """Build deterministic RO-Crate JSON-LD bytes from bundle members other than CRATE_NAME."""
    if not isinstance(members, Mapping) or CRATE_NAME in members:
        raise ValueError(f"members must be a mapping excluding {CRATE_NAME}")
    bad = any(k not in _DESC or not isinstance(v, bytes) for k, v in members.items())
    if bad or any(req not in members for req in _REQ):
        raise ValueError("members missing required bundle files or have invalid entries")
    names = [n for n in _DESC if n in members]
    man, con, rec, clm = (_obj(members[k], k) for k in _REQ[:4])
    run_id, c_dig = _str(man, "run_id", "manifest"), _str(man, "contract_digest", "manifest")
    end = _end_time(members["ledger_excerpt.jsonl"], run_id, _str(rec, "finished_at", "record"))
    run = f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_URL, f'honua-fire:{c_dig}:{run_id}')}"
    graph: list[dict[str, Any]] = [
        {"@id": CRATE_NAME, "@type": "CreativeWork", "about": {"@id": "./"},
         "conformsTo": {"@id": RO_CRATE}},
        {"@id": "./", "@type": "Dataset",
         "name": f"{_str(con, 'study_id', 'contract')}: {_str(con, 'contract_id', 'contract')}",
         "description": _str(con, "question", "contract"), "datePublished": end,
         "license": {"@id": "#licence"}, "conformsTo": {"@id": PROFILE},
         "hasPart": [{"@id": n} for n in names], "mentions": {"@id": run}},
        {"@id": "#licence", "@type": "CreativeWork", "name": "Licence not stated by the producer",
         "description": "The bundle does not state a licence for its data."},
        {"@id": PROFILE, "@type": ["CreativeWork", "Profile"], "name": "Process Run Crate",
         "version": "0.6"},
        {"@id": TOOL_URL, "@type": "SoftwareApplication", "name": "honua-fire", "url": TOOL_URL,
         "version": _str(man, "package_version", "manifest")},
        {"@id": "#producer", "@type": "Organization",
         "name": "The producer of this bundle (not identified)"},
        {"@id": run, "@type": "CreateAction", "name": f"Evaluation of run {run_id}",
         "description": f"Verdict: {_str(clm, 'verdict', 'claims')}. Contract {c_dig}.",
         "instrument": {"@id": TOOL_URL}, "agent": {"@id": "#producer"},
         "object": [{"@id": n} for n in _INPUTS if n in names],
         "result": [{"@id": n} for n in _OUTPUTS if n in names],
         "startTime": _str(rec, "started_at", "record"), "endTime": end,
         "actionStatus": "http://schema.org/CompletedActionStatus"},
        *(_file(n, members[n]) for n in names),
    ]
    out = json.dumps({"@context": _CONTEXT, "@graph": graph}, indent=1, sort_keys=True,
                     ensure_ascii=False)
    return (out + "\n").encode("utf-8")

def check_crate(members: Mapping[str, bytes]) -> tuple[str, ...]:
    """Return problems naming CRATE_NAME when crate metadata is missing, invalid, or mismatched."""
    if not isinstance(members, Mapping):
        raise ValueError("members must be a mapping")
    if CRATE_NAME not in members:
        return (f"{CRATE_NAME}: missing crate metadata member",)
    if not isinstance(raw := members[CRATE_NAME], bytes):
        raise ValueError(f"{CRATE_NAME} must be bytes")
    try:
        json.loads(raw.decode("utf-8"), parse_constant=_bad_const)
    except (UnicodeDecodeError, ValueError) as exc:
        return (f"{CRATE_NAME}: not valid JSON: {exc}",)
    try:
        exp = crate_metadata({k: v for k, v in members.items() if k != CRATE_NAME})
    except ValueError as exc:
        return (f"{CRATE_NAME}: cannot derive expected metadata: {exc}",)
    return () if raw == exp else (f"{CRATE_NAME}: metadata bytes differ from expected crate",)
