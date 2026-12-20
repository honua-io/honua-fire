"""Prior-work register checks and report wording (rule R1)."""

from __future__ import annotations

import hashlib
import re
from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

__all__ = [
    "VERDICTS", "PriorPart", "SearchRecord", "PriorWork", "PriorFinding",
    "register_digest", "check_prior_work", "prior_sentences", "entry_type",
]
VERDICTS = ("known", "partly_known", "not_found")
_ENTRY_RE = re.compile(r"[a-z0-9][a-z0-9-]{2,79}(/[a-z0-9][a-z0-9-]{2,79}){1,3}", re.ASCII)
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}", re.ASCII)
_HEX64_RE = re.compile(r"[0-9a-f]{64}", re.ASCII)
_EXCL = frozenset({"index.md", "log.md"})

class _StrictModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)
class PriorPart(_StrictModel):
    part: str
    verdict: str
    entries: tuple[str, ...] = ()
    note: str = ""
    @model_validator(mode="after")
    def _validate(self) -> PriorPart:
        es = self.entries
        bad = len(set(es)) != len(es) or any(_ENTRY_RE.fullmatch(e) is None for e in es)
        need_e = self.verdict in ("known", "partly_known") and not es
        need_n = self.verdict == "partly_known" and not self.note.strip()
        non_print = not self.part.isprintable() or not self.note.isprintable()
        if (
            not self.part.strip()
            or self.verdict not in VERDICTS
            or bad
            or need_e
            or need_n
            or non_print
        ):
            raise ValueError("invalid PriorPart")
        return self
class SearchRecord(_StrictModel):
    searched_at: str
    queries: tuple[str, ...]
    searched_by: str
    @model_validator(mode="after")
    def _validate(self) -> SearchRecord:
        if _DATE_RE.fullmatch(self.searched_at) is None:
            raise ValueError("searched_at must be YYYY-MM-DD")
        date.fromisoformat(self.searched_at)
        qs = self.queries
        bad_q = not qs or any(not q.strip() for q in qs) or len(set(qs)) != len(qs)
        if bad_q or not self.searched_by.strip():
            raise ValueError("invalid SearchRecord")
        return self
class PriorWork(_StrictModel):
    register_digest: str
    register_version: int
    parts: tuple[PriorPart, ...]
    search: SearchRecord
    @model_validator(mode="after")
    def _validate(self) -> PriorWork:
        bad_v = isinstance(self.register_version, bool) or self.register_version < 1
        bad_p = not self.parts or len({p.part for p in self.parts}) != len(self.parts)
        if _HEX64_RE.fullmatch(self.register_digest) is None or bad_v or bad_p:
            raise ValueError("invalid PriorWork")
        return self
class PriorFinding(_StrictModel):
    code: str
    message: str

def _front_matter(path: Path) -> tuple[dict[object, object] | None, str]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        end = next(i for i, ln in enumerate(lines[1:], 1) if ln.strip() == "---")
        data = yaml.safe_load("\n".join(lines[1:end])) if lines[0].strip() == "---" else None
    except (OSError, UnicodeDecodeError, StopIteration, yaml.YAMLError) as exc:
        return None, f"invalid front matter in {path.name}: {exc}"
    return (data, "") if isinstance(data, dict) else (None, f"{path.name} front matter invalid")

def register_digest(register: Path) -> str:
    if not isinstance(register, Path) or not register.is_dir():
        raise ValueError(f"register is not a folder: {register!r}")
    root, pairs = register.resolve(), []
    for p in register.rglob("*.md"):
        rel = p.relative_to(register)
        if not p.is_file() or p.name in _EXCL or any(s[0] == "." for s in rel.parts):
            continue
        if not p.resolve().is_relative_to(root):
            continue
        pairs.append((rel.as_posix(), hashlib.sha256(p.read_bytes()).hexdigest()))
    return hashlib.sha256("".join(f"{r}\t{d}\n" for r, d in sorted(pairs)).encode()).hexdigest()

def entry_type(register: Path, entry: str) -> str | None:
    if not isinstance(register, Path):
        raise ValueError("register must be a Path")
    if not isinstance(entry, str) or _ENTRY_RE.fullmatch(entry) is None or not register.is_dir():
        return None
    root, target = register.resolve(), register / f"{entry}.md"
    if not target.resolve().is_relative_to(root) or not target.is_file():
        return None
    fm, _ = _front_matter(target)
    val = fm.get("type") if fm is not None else None
    return val if isinstance(val, str) else None

def _check_entries(prior: PriorWork, register: Path, root: Path) -> list[PriorFinding]:
    out: list[PriorFinding] = []
    etypes: dict[str, str | None] = {}
    for part in prior.parts:
        es = part.entries
        for entry in es:
            if entry in etypes:
                continue
            target = register / f"{entry}.md"
            reserved = f"{entry.rsplit('/', 1)[-1]}.md" in _EXCL
            if reserved or not target.resolve().is_relative_to(root) or not target.is_file():
                etypes[entry] = None
                out.append(PriorFinding(code="P-ENTRY", message=f"missing entry: {entry}"))
            else:
                etypes[entry] = entry_type(register, entry)
                if etypes[entry] == "Source":
                    out.append(PriorFinding(code="P-TYPE", message=f"Source entry: {entry}"))
        if part.verdict != "not_found" and not any(etypes.get(e) == "Published Claim" for e in es):
            out.append(PriorFinding(code="P-TYPE", message=f"no Published Claim: {part.part}"))
    return out

def check_prior_work(prior: PriorWork, register: Path) -> tuple[PriorFinding, ...]:
    if not isinstance(prior, PriorWork) or not isinstance(register, Path):
        raise ValueError("prior must be a PriorWork and register must be a Path")
    root, idx = register.resolve(), register / "index.md"
    if not register.is_dir() or not idx.is_file() or not idx.resolve().is_relative_to(root):
        return (PriorFinding(code="P-REGISTER", message=f"invalid register folder: {register}"),)
    fm, err = _front_matter(idx)
    if fm is None or "x-hf-register-version" not in fm or "x-hf-register-digest" not in fm:
        return (PriorFinding(code="P-REGISTER", message=err or "index.md missing register keys"),)
    actual, out, idx_v = register_digest(register), [], fm["x-hf-register-version"]
    if actual != prior.register_digest or actual != fm["x-hf-register-digest"]:
        out.append(PriorFinding(code="P-DIGEST", message=f"digest mismatch: {actual}"))
    if isinstance(idx_v, bool) or idx_v != prior.register_version:
        out.append(PriorFinding(code="P-VERSION", message=f"version mismatch: {idx_v!r}"))
    out.extend(_check_entries(prior, register, root))
    return tuple(sorted(out, key=lambda f: (f.code, f.message)))

def _sentence(prior: PriorWork, p: PriorPart) -> str:
    es = ", ".join(p.entries)
    if p.verdict == "known":
        return f"Prior work ({p.part}): not a new result because it is published ({es})."
    if p.verdict == "partly_known":
        return f"Prior work ({p.part}): not wholly new ({es}); remaining gap: {p.note}"
    near = f" (nearest: {es})" if es else ""
    d, v, at = prior.register_digest[:12], prior.register_version, prior.search.searched_at
    return (
        f"Prior work ({p.part}): not found in register version {v} ({d}) in the search of {at}"
        f"{near}; this is not proof that nobody has published it."
    )

def prior_sentences(prior: PriorWork | None) -> tuple[str, tuple[str, ...]]:
    if prior is None:
        return "", ()
    if not isinstance(prior, PriorWork):
        raise ValueError("prior must be a PriorWork or None")
    k = sum(1 for p in prior.parts if p.verdict == "known")
    lead = f"This replicates {k} of {len(prior.parts)} published parts." if k else ""
    return lead, tuple(_sentence(prior, p) for p in prior.parts)
