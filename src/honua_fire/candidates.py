"""Candidate research questions grounded in the register and source cards (rule R1)."""
from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Collection, Sequence
from datetime import date
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

from honua_fire.contract import canonical_json
from honua_fire.priorwork import PriorWork, check_prior_work, entry_type
from honua_fire.workspace import Workspace

__all__ = ["CANDIDATES_NAME", "CANDIDATES_SCHEMA", "BASES", "STATUSES", "Candidate",
    "CandidateSet", "CandidateFinding", "load_candidates", "check_candidates",
    "append_candidates", "read_candidates", "propose"]
CANDIDATES_NAME = "candidates.jsonl"
CANDIDATES_SCHEMA: Literal["honua.fire.candidates.v1"] = "honua.fire.candidates.v1"
BASES = ("gap", "contradiction", "narrow_scope", "other")
STATUSES = ("survivor", "replication", "dropped")
_ID_RE = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*", re.ASCII)
_ENTRY_RE = re.compile(r"[a-z0-9][a-z0-9-]{2,79}(/[a-z0-9][a-z0-9-]{2,79}){1,3}", re.ASCII)
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}", re.ASCII)
_BASIS_RULES = {"gap": ("Search Gap", 1, "basis gap needs a Search Gap"),
    "narrow_scope": ("Published Claim", 1, "basis narrow_scope needs a Published Claim"),
    "contradiction": ("Published Claim", 2, "basis contradiction needs two Published Claims")}
class _StrictModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)
class Candidate(_StrictModel):
    id: str
    question: str
    basis: str
    grew_from: tuple[str, ...]
    sources: tuple[str, ...]
    truth: str
    prior_work: PriorWork
    status: str
    rank: int | None
    referee: str = ""
    note: str = ""
    @model_validator(mode="after")
    def _validate(self) -> Self:
        gf, s, r, st, b = self.grew_from, self.sources, self.rank, self.status, self.basis
        k, sv = any(p.verdict == "known" for p in self.prior_work.parts), st == "survivor"
        if (len(self.id) > 64 or not _ID_RE.fullmatch(self.id) or not self.question.strip()
            or len(self.question) > 600 or b not in BASES or st not in STATUSES
            or len(set(gf)) != len(gf) or any(not _ENTRY_RE.fullmatch(e) for e in gf)
            or (b != "other" and not gf) or not s or len(set(s)) != len(s)
            or any(not x.strip() for x in s) or sv != (r is not None)
            or (r is not None and (isinstance(r, bool) or r < 1)) or not self.truth.strip()
            or (sv and (not self.referee.strip() or k)) or (st == "replication" and not k)
            or ((st == "dropped" or b == "other") and not self.note.strip())):
            raise ValueError(f"invalid Candidate: {self.id!r}")
        return self
class CandidateSet(_StrictModel):
    schema_version: Literal["honua.fire.candidates.v1"]
    proposed_at: str
    proposed_by: str
    candidates: tuple[Candidate, ...]
    @model_validator(mode="after")
    def _validate(self) -> Self:
        if _DATE_RE.fullmatch(self.proposed_at) is None:
            raise ValueError("proposed_at must be YYYY-MM-DD")
        date.fromisoformat(self.proposed_at)
        cs, qs = self.candidates, [c.question.strip() for c in self.candidates]
        rs = sorted(c.rank for c in cs if c.status == "survivor" and c.rank is not None)
        if (not self.proposed_by.strip() or not cs or len({c.id for c in cs}) != len(cs)
                or len(set(qs)) != len(qs) or rs != list(range(1, len(rs) + 1))):
            raise ValueError("invalid CandidateSet")
        return self
class CandidateFinding(_StrictModel):
    candidate: str
    code: str
    message: str
_CF = CandidateFinding
def load_candidates(path: Path) -> CandidateSet:
    if not isinstance(path, Path) or not isinstance(d := json.loads(path.read_text("utf-8")), dict):
        raise ValueError("path must be a Path holding a JSON object")
    return CandidateSet.model_validate_json(canonical_json(d))
def _seq_of(v: object, t: type[object]) -> bool:
    return not isinstance(v, str | bytes) and isinstance(v, Collection) and all(
        isinstance(x, t) for x in v)
def check_candidates(cs: CandidateSet, register: Path,
                     source_ids: Collection[str]) -> tuple[_CF, ...]:
    if not (isinstance(cs, CandidateSet) and isinstance(register, Path)
            and _seq_of(source_ids, str)):
        raise ValueError("invalid arguments to check_candidates")
    srcs, out = set(source_ids), []
    for c in cs.candidates:
        cid, ts = c.id, {e: entry_type(register, e) for e in c.grew_from}
        fs = [_CF(candidate=cid, code=p.code, message=p.message)
              for p in check_prior_work(c.prior_work, register)]
        fs += [_CF(candidate=cid, code="C-GREW", message=f"not a claim or gap: {e}")
               for e in c.grew_from if ts[e] not in ("Published Claim", "Search Gap")]
        if (rl := _BASIS_RULES.get(c.basis)) and sum(ts[e] == rl[0] for e in c.grew_from) < rl[1]:
            fs.append(_CF(candidate=cid, code="C-BASIS", message=rl[2]))
        fs += [_CF(candidate=cid, code="C-SOURCE", message=f"no source card: {s}")
               for s in c.sources if s not in srcs]
        out.extend(sorted(fs, key=lambda f: (f.code, f.message)))
    return tuple(out)
def append_candidates(workspace: Workspace, cs: CandidateSet, findings: Sequence[_CF]) -> None:
    if not (isinstance(workspace, Workspace) and isinstance(cs, CandidateSet)
            and isinstance(findings, Sequence) and _seq_of(findings, _CF)):
        raise ValueError("invalid arguments to append_candidates")
    fs = [f.model_dump(mode="json") for f in findings]
    with (workspace.root / CANDIDATES_NAME).open("a", encoding="utf-8") as fh:
        fh.write(canonical_json({"set": cs.model_dump(mode="json"), "findings": fs}) + "\n")
def read_candidates(workspace: Workspace) -> tuple[dict[str, Any], ...]:
    if not isinstance(workspace, Workspace):
        raise ValueError("workspace must be a Workspace")
    try:
        lines = (workspace.root / CANDIDATES_NAME).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return ()
    out: list[dict[str, Any]] = []
    for n, line in enumerate(lines, 1):
        try:
            obj = json.loads(line)
            if (not isinstance(obj, dict) or set(obj) != {"set", "findings"}
                    or not isinstance(obj["findings"], list)):
                raise ValueError("line must have exact keys 'set' and 'findings'")
            canonical_json(obj["findings"])
            CandidateSet.model_validate_json(canonical_json(obj["set"]))
            out.append(obj)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"invalid candidates on line {n}: {exc}") from exc
    return tuple(out)
def propose(workspace: Workspace, place: str, register: Path | None,
            source_ids: Collection[str]) -> tuple[dict[str, Any], tuple[_CF, ...]]:
    if not isinstance(workspace, Workspace) or not isinstance(place, str):
        raise ValueError("invalid arguments to propose")
    if register is None:
        raise ValueError("policy sets no register_dir")
    cs = load_candidates(workspace.resolve(place))
    findings = check_candidates(cs, register, source_ids)
    append_candidates(workspace, cs, findings)
    counts = Counter(c.status for c in cs.candidates)
    payload: dict[str, Any] = {
        "step": "propose", "candidates": len(cs.candidates), "survivors": counts["survivor"],
        "replications": counts["replication"], "dropped": counts["dropped"],
        "findings": [f.model_dump(mode="json") for f in findings],
    }
    return payload, findings
