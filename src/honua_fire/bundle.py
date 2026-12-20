"""Recomputable evidence bundle creation, integrity check, and replay (rule R8)."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import re
import zipfile
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError, model_validator

import honua_fire
from honua_fire.claims import CheckResult, CheckStatus, Claim, Verdict, build_claim
from honua_fire.contract import Contract, canonical_json, sha256_hex
from honua_fire.ledger import Entry, LedgerError, claim_digest, exposure, parse_ledger
from honua_fire.predictions import (
    FormatError,
    PredictionSet,
    TruthSet,
    read_predictions,
    read_truth,
    write_predictions,
    write_truth,
)
from honua_fire.rocrate import CRATE_NAME, check_crate, crate_metadata
from honua_fire.run import RunRecord
from honua_fire.stats import Comparison, compare

__all__ = [
    "BUNDLE_SCHEMA",
    "MEMBERS",
    "MAX_MEMBER_BYTES",
    "MAX_BUNDLE_BYTES",
    "REPLAY_REL_TOL",
    "REPLAY_ABS_TOL",
    "NOT_SHOWN",
    "BundleError",
    "Level",
    "Member",
    "Manifest",
    "Receipt",
    "build_evidence",
    "write_bundle",
    "verify_bundle",
    "replay_bundle",
]

BUNDLE_SCHEMA: Literal["honua.fire.bundle.v2"] = "honua.fire.bundle.v2"
MEMBERS = (
    "ro-crate-metadata.json",
    "manifest.json",
    "contract.json",
    "predictions.parquet",
    "truth.parquet",
    "run_record.json",
    "checks.json",
    "results.json",
    "claims.json",
    "ledger_excerpt.jsonl",
)
MAX_MEMBER_BYTES = 268_435_456
MAX_BUNDLE_BYTES = 1_073_741_824
REPLAY_REL_TOL = 1e-9
REPLAY_ABS_TOL = 1e-12
NOT_SHOWN = (
    "A bundle shows that its parts agree with each other. It does not show who made it.",
    "The checks other than ledger.recorded are taken as stored. They are not run again.",
    "The predictions were not produced again from the recorded inputs.",
    "The checks, the label test and the ledger are the producer's own. "
    "No one else ran them or holds a copy.",
)

_T = TypeVar("_T")
_M = TypeVar("_M", bound=BaseModel)
_HEX64_RE = re.compile(r"[0-9a-f]{64}")
_MEMBER_SET = frozenset(MEMBERS)
_REQUIRED_MEMBERS = tuple(name for name in MEMBERS if name != "truth.parquet")
_ALLOWED_COMPRESS = frozenset({zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED})
_CHECKS_ADAPTER: TypeAdapter[tuple[CheckResult, ...]] = TypeAdapter(tuple[CheckResult, ...])
_READ_CHUNK = 65_536


class BundleError(ValueError):
    """Raised when a bundle violates bundle rules or size limits."""


class _MemberError(ValueError):
    """Internal error raised while parsing a bundle member."""


class Level(StrEnum):
    L1_INTACT = "L1_INTACT"
    L2_RECOMPUTED = "L2_RECOMPUTED"


class _StrictModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)


class Member(_StrictModel):
    sha256: str
    size: int

    @model_validator(mode="after")
    def _check_member(self) -> Member:
        if _HEX64_RE.fullmatch(self.sha256) is None:
            raise ValueError("member sha256 must be 64 lower-case hex characters")
        if self.size < 0:
            raise ValueError("member size must not be negative")
        return self


class Manifest(_StrictModel):
    schema_version: Literal["honua.fire.bundle.v2"]
    package_version: str
    ledger_head: str
    contract_digest: str
    run_id: str
    truth_included: bool
    truth_digest: str | None
    members: dict[str, Member]

    @model_validator(mode="after")
    def _check_manifest(self) -> Manifest:
        if not self.package_version.strip():
            raise ValueError("package_version must not be empty")
        if not self.run_id.strip():
            raise ValueError("run_id must not be empty")
        if _HEX64_RE.fullmatch(self.ledger_head) is None:
            raise ValueError("ledger_head must be 64 lower-case hex characters")
        if _HEX64_RE.fullmatch(self.contract_digest) is None:
            raise ValueError("contract_digest must be 64 lower-case hex characters")
        if self.truth_digest is not None and _HEX64_RE.fullmatch(self.truth_digest) is None:
            raise ValueError("truth_digest must be 64 lower-case hex characters")
        if self.truth_included and self.truth_digest is None:
            raise ValueError("truth_included cannot be true when truth_digest is None")
        if any(not key.strip() for key in self.members):
            raise ValueError("member names must not be empty")
        return self


class Receipt(_StrictModel):
    bundle_sha256: str
    level: Level | None
    problems: tuple[str, ...]
    notes: tuple[str, ...]
    contract_digest: str | None
    run_id: str | None
    ledger_head: str | None
    verdict: Verdict | None
    does_not_show: tuple[str, ...]


@dataclass(frozen=True)
class _ParsedBundle:
    contract: Contract
    run_record: RunRecord
    checks: tuple[CheckResult, ...]
    checks_doc: Any
    results_doc: Any
    claim: Claim
    claims_doc: Any
    entries: tuple[Entry, ...]
    predictions: PredictionSet
    truth: TruthSet | None


def _req(value: object, expected: type[_T], label: str) -> _T:
    if not isinstance(value, expected):
        raise ValueError(f"{label} must be a {expected.__name__}")
    return value


def _req_checks(checks: Sequence[CheckResult]) -> tuple[CheckResult, ...]:
    if not isinstance(checks, list | tuple):
        raise ValueError("checks must be a list or tuple of CheckResult")
    out: list[CheckResult] = []
    for item in checks:
        if not isinstance(item, CheckResult):
            raise ValueError(f"each check must be a CheckResult, got {type(item).__name__}")
        if item.check == "ledger.recorded":
            raise ValueError("checks must not include ledger.recorded")
        out.append(item)
    return tuple(out)


def _find_result_entry(
    entries: Sequence[Entry],
    contract_digest: str,
    run_id: str,
    verdict: Verdict,
    c_digest: str,
    *,
    look_hash: str | None = None,
) -> Entry | None:
    for entry in entries:
        if (
            entry.kind == "result"
            and entry.contract_digest == contract_digest
            and entry.payload["run_id"] == run_id
            and entry.payload["verdict"] == verdict.value
            and entry.payload["claim_digest"] == c_digest
            and (look_hash is None or entry.payload["look"] == look_hash)
        ):
            return entry
    return None


def _parquet_bytes(writer: Any, value: Any) -> bytes:
    buf = io.BytesIO()
    writer(value, buf)
    return buf.getvalue()


def _make_receipt(
    bundle_sha256: str,
    level: Level | None,
    problems: Sequence[str] = (),
    notes: Sequence[str] = (),
    manifest: Manifest | None = None,
    verdict: Verdict | None = None,
) -> Receipt:
    return Receipt(
        bundle_sha256=bundle_sha256,
        level=level,
        problems=tuple(problems),
        notes=tuple(notes),
        contract_digest=None if manifest is None else manifest.contract_digest,
        run_id=None if manifest is None else manifest.run_id,
        ledger_head=None if manifest is None else manifest.ledger_head,
        verdict=verdict,
        does_not_show=NOT_SHOWN,
    )


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise _MemberError(f"duplicate JSON key: {key!r}")
        out[key] = val
    return out


def _bad_const(token: str) -> Any:
    raise _MemberError(f"non-JSON constant: {token!r}")


def _parse_canonical_json(data: bytes, member: str) -> tuple[str, Any]:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise _MemberError(f"{member}: not valid UTF-8: {exc}") from exc
    try:
        doc = json.loads(text, object_pairs_hook=_unique_pairs, parse_constant=_bad_const)
    except (json.JSONDecodeError, RecursionError, _MemberError) as exc:
        raise _MemberError(f"{member}: invalid JSON: {exc}") from exc
    try:
        canonical = canonical_json(doc)
    except (RecursionError, TypeError, ValueError) as exc:
        raise _MemberError(f"{member}: cannot serialize as canonical JSON: {exc}") from exc
    if text != canonical:
        raise _MemberError(f"{member}: JSON is not in canonical form")
    return text, doc


def _check_zip_directory(infos: list[zipfile.ZipInfo]) -> list[str]:
    problems: list[str] = []
    seen: set[str] = set()
    total_stated = 0
    for info in infos:
        name = info.filename
        if name in seen:
            problems.append(f"{name}: duplicate member in zip")
        else:
            seen.add(name)
        if name not in _MEMBER_SET:
            problems.append(f"{name}: unexpected member in zip")
        if info.flag_bits & 0x1:
            problems.append(f"{name}: member is encrypted")
        if info.compress_type not in _ALLOWED_COMPRESS:
            problems.append(f"{name}: unsupported compression method {info.compress_type}")
        if info.compress_type == zipfile.ZIP_STORED and info.compress_size != info.file_size:
            problems.append(f"{name}: stored compress_size differs from stated size")
        if info.file_size < 0 or info.file_size > MAX_MEMBER_BYTES:
            problems.append(f"{name}: stated size {info.file_size} exceeds MAX_MEMBER_BYTES")
        else:
            total_stated += info.file_size
            if total_stated > MAX_BUNDLE_BYTES:
                problems.append(f"{name}: combined stated sizes exceed MAX_BUNDLE_BYTES")
    for required in _REQUIRED_MEMBERS:
        if required not in seen:
            problems.append(f"{required}: missing required member")
    return problems


def _read_bounded_member(
    zf: zipfile.ZipFile, info: zipfile.ZipInfo
) -> tuple[bytes | None, str | None]:
    stated = info.file_size
    probe = copy.copy(info)
    probe.file_size = stated + 1
    try:
        with zf.open(probe, "r") as stream:
            chunks: list[bytes] = []
            remaining = stated
            while remaining > 0:
                chunk = stream.read(min(remaining, _READ_CHUNK))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            data = b"".join(chunks)
            extra = stream.read(1) if len(data) == stated else b""
    except (
        zipfile.BadZipFile,
        zlib.error,
        EOFError,
        RuntimeError,
        NotImplementedError,
        OSError,
        ValueError,
    ) as exc:
        return None, f"{info.filename}: failed to read member: {exc}"
    if len(data) != stated:
        return None, f"{info.filename}: yielded {len(data)} bytes, stated {stated}"
    if extra:
        return None, f"{info.filename}: yielded more bytes than stated size {stated}"
    return data, None


def _read_zip_members(raw: bytes) -> tuple[dict[str, bytes] | None, list[str]]:
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw), mode="r")
    except (zipfile.BadZipFile, OSError, ValueError, EOFError, NotImplementedError) as exc:
        return None, [f"bundle is not a valid zip archive: {exc}"]
    with zf:
        infos = zf.infolist()
        if dir_problems := _check_zip_directory(infos):
            return None, dir_problems
        members: dict[str, bytes] = {}
        read_problems: list[str] = []
        for info in infos:
            data, problem = _read_bounded_member(zf, info)
            if problem is not None:
                read_problems.append(problem)
            elif data is not None:
                members[info.filename] = data
        if read_problems:
            return None, read_problems
        return members, []


def _check_manifest_members(manifest: Manifest, member_bytes: dict[str, bytes]) -> list[str]:
    problems: list[str] = []
    other = {name: data for name, data in member_bytes.items() if name != "manifest.json"}
    for name in sorted(set(other) - set(manifest.members)):
        problems.append(f"{name}: present in bundle but missing from manifest.json")
    for name in sorted(set(manifest.members) - set(other)):
        problems.append(f"{name}: listed in manifest.json but absent from bundle")
    for name in sorted(set(manifest.members) & set(other)):
        recorded = manifest.members[name]
        raw = other[name]
        if len(raw) != recorded.size:
            problems.append(f"{name}: size {len(raw)} does not match manifest size {recorded.size}")
        digest = hashlib.sha256(raw).hexdigest()
        if digest != recorded.sha256:
            problems.append(f"{name}: sha256 does not match manifest.json")
    has_truth = "truth.parquet" in other
    if manifest.truth_included != has_truth:
        problems.append(
            f"truth.parquet: manifest.json truth_included is {manifest.truth_included} "
            f"but member presence is {has_truth}"
        )
    return problems


def _verify_internal(path: Path) -> tuple[Receipt, Manifest | None, dict[str, bytes] | None]:
    _req(path, Path, "path")
    st = path.stat()
    if st.st_size > MAX_BUNDLE_BYTES:
        raise BundleError(f"bundle size {st.st_size} exceeds MAX_BUNDLE_BYTES")
    with path.open("rb") as fh:
        raw = fh.read(MAX_BUNDLE_BYTES + 1)
    if len(raw) > MAX_BUNDLE_BYTES:
        raise BundleError("bundle size exceeds MAX_BUNDLE_BYTES")
    bundle_sha256 = hashlib.sha256(raw).hexdigest()

    member_bytes, step1_problems = _read_zip_members(raw)
    if step1_problems or member_bytes is None:
        return _make_receipt(bundle_sha256, None, problems=step1_problems), None, None

    try:
        m_text, _ = _parse_canonical_json(member_bytes["manifest.json"], "manifest.json")
        manifest = Manifest.model_validate_json(m_text)
    except (_MemberError, ValidationError) as exc:
        return _make_receipt(bundle_sha256, None, problems=[f"manifest.json: {exc}"]), None, None

    if step2_problems := _check_manifest_members(manifest, member_bytes):
        return (
            _make_receipt(bundle_sha256, None, problems=step2_problems, manifest=manifest),
            manifest,
            None,
        )
    if crate_problems := check_crate(member_bytes):
        return (
            _make_receipt(bundle_sha256, None, problems=crate_problems, manifest=manifest),
            manifest,
            None,
        )
    return _make_receipt(bundle_sha256, Level.L1_INTACT, manifest=manifest), manifest, member_bytes


def _parse_json_model(
    data: bytes, member: str, model_cls: type[_M], problems: list[str]
) -> tuple[_M | None, Any]:
    try:
        text, doc = _parse_canonical_json(data, member)
        parsed = model_cls.model_validate_json(text)
    except (_MemberError, ValidationError, ValueError) as exc:
        problems.append(f"{member}: {exc}")
        return None, None
    return parsed, doc


def _parse_checks_member(
    data: bytes, problems: list[str]
) -> tuple[tuple[CheckResult, ...] | None, Any]:
    try:
        text, doc = _parse_canonical_json(data, "checks.json")
        if not isinstance(doc, list):
            raise _MemberError("checks.json: must be a JSON list")
        parsed = _CHECKS_ADAPTER.validate_json(text)
    except (_MemberError, ValidationError, ValueError) as exc:
        problems.append(f"checks.json: {exc}")
        return None, None
    return parsed, doc


def _parse_results_member(data: bytes, problems: list[str]) -> tuple[bool, Any]:
    try:
        text, doc = _parse_canonical_json(data, "results.json")
        if doc is not None:
            Comparison.model_validate_json(text)
    except (_MemberError, ValidationError, ValueError) as exc:
        problems.append(f"results.json: {exc}")
        return False, None
    return True, doc


def _parse_parquet_members(
    member_bytes: dict[str, bytes], manifest: Manifest, problems: list[str]
) -> tuple[PredictionSet | None, TruthSet | None]:
    preds: PredictionSet | None = None
    truth: TruthSet | None = None
    try:
        preds = read_predictions(io.BytesIO(member_bytes["predictions.parquet"]))
    except (FormatError, ValueError) as exc:
        problems.append(f"predictions.parquet: {exc}")
    if "truth.parquet" in member_bytes:
        try:
            truth = read_truth(io.BytesIO(member_bytes["truth.parquet"]))
        except (FormatError, ValueError) as exc:
            problems.append(f"truth.parquet: {exc}")
        else:
            if truth.digest() != manifest.truth_digest:
                problems.append("truth.parquet: digest does not match manifest.json truth_digest")
    return preds, truth


def _parse_members(
    manifest: Manifest, member_bytes: dict[str, bytes]
) -> tuple[_ParsedBundle | None, list[str]]:
    problems: list[str] = []
    contract, _ = _parse_json_model(
        member_bytes["contract.json"], "contract.json", Contract, problems
    )
    run_record, _ = _parse_json_model(
        member_bytes["run_record.json"], "run_record.json", RunRecord, problems
    )
    checks, checks_doc = _parse_checks_member(member_bytes["checks.json"], problems)
    results_ok, results_doc = _parse_results_member(member_bytes["results.json"], problems)
    claim, claims_doc = _parse_json_model(
        member_bytes["claims.json"], "claims.json", Claim, problems
    )
    entries: tuple[Entry, ...] | None = None
    try:
        entries = parse_ledger(member_bytes["ledger_excerpt.jsonl"])
    except (LedgerError, ValueError) as exc:
        problems.append(f"ledger_excerpt.jsonl: {exc}")
    preds, truth = _parse_parquet_members(member_bytes, manifest, problems)

    if contract is not None and contract.digest() != manifest.contract_digest:
        problems.append("contract.json: digest does not match manifest.json contract_digest")
    if preds is not None and preds.run_id != manifest.run_id:
        problems.append("predictions.parquet: run_id does not match manifest.json run_id")
    if run_record is not None and run_record.run_id != manifest.run_id:
        problems.append("run_record.json: run_id does not match manifest.json run_id")
    if claim is not None and claim.run_id != manifest.run_id:
        problems.append("claims.json: run_id does not match manifest.json run_id")
    if entries is not None:
        if not entries:
            problems.append("ledger_excerpt.jsonl: ledger is empty")
        elif entries[-1].hash != manifest.ledger_head:
            problems.append("ledger_excerpt.jsonl: last entry hash does not match ledger_head")

    if (
        problems
        or contract is None
        or run_record is None
        or checks is None
        or not results_ok
        or claim is None
        or entries is None
        or preds is None
    ):
        return None, problems
    return (
        _ParsedBundle(
            contract=contract,
            run_record=run_record,
            checks=checks,
            checks_doc=checks_doc,
            results_doc=results_doc,
            claim=claim,
            claims_doc=claims_doc,
            entries=entries,
            predictions=preds,
            truth=truth,
        ),
        [],
    )


def _is_num(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, int | float)


def _diff_dicts(
    stored: dict[str, Any], expected: dict[str, Any], member: str, field: str, problems: list[str]
) -> None:
    for key in sorted(set(stored) | set(expected)):
        sub = f"{field}.{key}" if field else key
        if key not in stored:
            problems.append(f"{member}: {sub} missing in stored value")
        elif key not in expected:
            problems.append(f"{member}: {sub} unexpected in stored value")
        else:
            _diff_json(stored[key], expected[key], member, sub, problems)


def _diff_lists(
    stored: list[Any], expected: list[Any], member: str, field: str, problems: list[str]
) -> None:
    label = f"{member}: {field}" if field else member
    if len(stored) != len(expected):
        problems.append(
            f"{label} length differs: stored {len(stored)} != recomputed {len(expected)}"
        )
        return
    for idx, (s_item, e_item) in enumerate(zip(stored, expected, strict=True)):
        sub = f"{field}[{idx}]" if field else f"[{idx}]"
        _diff_json(s_item, e_item, member, sub, problems)


def _diff_json(
    stored: object, expected: object, member: str, field: str, problems: list[str]
) -> None:
    label = f"{member}: {field}" if field else member
    if _is_num(stored) and _is_num(expected):
        assert isinstance(stored, int | float) and isinstance(expected, int | float)
        if isinstance(stored, float) or isinstance(expected, float):
            if not math.isclose(stored, expected, rel_tol=REPLAY_REL_TOL, abs_tol=REPLAY_ABS_TOL):
                problems.append(f"{label} differs: stored {stored!r} != recomputed {expected!r}")
        elif stored != expected:
            problems.append(f"{label} differs: stored {stored!r} != recomputed {expected!r}")
        return
    if type(stored) is not type(expected):
        problems.append(
            f"{label} type differs: stored {type(stored).__name__} != "
            f"recomputed {type(expected).__name__}"
        )
        return
    if isinstance(stored, dict):
        assert isinstance(expected, dict)
        _diff_dicts(stored, expected, member, field, problems)
        return
    if isinstance(stored, list):
        assert isinstance(expected, list)
        _diff_lists(stored, expected, member, field, problems)
        return
    if stored != expected:
        problems.append(f"{label} differs: stored {stored!r} != recomputed {expected!r}")


def build_evidence(
    contract: Contract,
    predictions: PredictionSet,
    truth: TruthSet | None,
    checks: Sequence[CheckResult],
    entries: Sequence[Entry],
    look: Entry,
) -> tuple[Comparison | None, Claim]:
    _req(contract, Contract, "contract")
    _req(predictions, PredictionSet, "predictions")
    if truth is not None:
        _req(truth, TruthSet, "truth")
    _req(look, Entry, "look")
    checked = _req_checks(checks)
    comparison = None if truth is None else compare(contract, predictions, truth)
    exp = exposure(entries, contract, look)
    truth_digest = None if truth is None else truth.digest()
    lp = look.payload
    if (
        lp["run_id"] != predictions.run_id
        or lp["predictions_digest"] != predictions.digest()
        or lp["truth_digest"] != truth_digest
    ):
        raise BundleError(
            "look entry does not match predictions run_id, predictions_digest, or truth_digest"
        )
    recorded = CheckResult(check="ledger.recorded", status=CheckStatus.PASS)
    is_synthetic = predictions.synthetic or (truth is not None and truth.synthetic)
    claim = build_claim(
        contract,
        [*checked, recorded],
        comparison,
        exp,
        run_id=predictions.run_id,
        truth_available=truth is not None,
        synthetic=is_synthetic,
    )
    return comparison, claim


def _validate_write_args(
    path: Path,
    predictions: PredictionSet,
    run_record: RunRecord,
    include_truth: bool,
) -> None:
    _req(path, Path, "path")
    if path.suffix != ".firebundle":
        raise BundleError(f"bundle path must end in .firebundle: {path}")
    if path.exists() or path.is_symlink():
        raise BundleError(f"bundle path already exists: {path}")
    if not path.parent.is_dir():
        raise BundleError(f"bundle parent folder does not exist: {path.parent}")
    if not isinstance(include_truth, bool):
        raise ValueError("include_truth must be a boolean")
    _req(run_record, RunRecord, "run_record")
    _req(predictions, PredictionSet, "predictions")
    if run_record.run_id != predictions.run_id:
        raise BundleError(
            f"run_record.run_id {run_record.run_id!r} differs from "
            f"predictions.run_id {predictions.run_id!r}"
        )


def _build_manifest(
    payloads: dict[str, bytes],
    ledger_head: str,
    contract_digest: str,
    run_id: str,
    truth_included: bool,
    truth_digest: str | None,
) -> Manifest:
    entries = {
        name: Member(sha256=sha256_hex(payloads[name]), size=len(payloads[name]))
        for name in MEMBERS
        if name != "manifest.json" and name in payloads
    }
    return Manifest(
        schema_version=BUNDLE_SCHEMA, package_version=honua_fire.__version__,
        ledger_head=ledger_head, contract_digest=contract_digest, run_id=run_id,
        truth_included=truth_included, truth_digest=truth_digest, members=entries,
    )


def write_bundle(
    path: Path,
    *,
    contract: Contract,
    predictions: PredictionSet,
    truth: TruthSet | None,
    run_record: RunRecord,
    checks: Sequence[CheckResult],
    entries: Sequence[Entry],
    look: Entry,
    include_truth: bool = True,
) -> Manifest:
    _validate_write_args(path, predictions, run_record, include_truth)
    comparison, claim = build_evidence(contract, predictions, truth, checks, entries, look)
    if run_record.digest() != look.payload["record_digest"]:
        raise BundleError("run_record.json digest does not match look record_digest")
    c_digest, cl_digest = contract.digest(), claim_digest(claim)
    if _find_result_entry(
        entries, c_digest, predictions.run_id, claim.verdict, cl_digest, look_hash=look.hash
    ) is None:
        raise BundleError(
            "entries hold no matching result line for this contract, run, claim, and look"
        )

    truth_included = truth is not None and include_truth
    payloads: dict[str, bytes] = {
        "contract.json": contract.canonical_json().encode("utf-8"),
        "predictions.parquet": _parquet_bytes(write_predictions, predictions),
        "run_record.json": canonical_json(run_record.model_dump(mode="json")).encode("utf-8"),
        "checks.json": canonical_json(
            [item.model_dump(mode="json") for item in claim.checks]
        ).encode("utf-8"),
        "results.json": canonical_json(
            None if comparison is None else comparison.model_dump(mode="json")
        ).encode("utf-8"),
        "claims.json": canonical_json(claim.model_dump(mode="json")).encode("utf-8"),
        "ledger_excerpt.jsonl": "".join(f"{entry.line()}\n" for entry in entries).encode("utf-8"),
    }
    if truth_included and truth is not None:
        payloads["truth.parquet"] = _parquet_bytes(write_truth, truth)

    truth_digest = None if truth is None else truth.digest()
    prelim = _build_manifest(
        payloads, entries[-1].hash, c_digest, predictions.run_id, truth_included, truth_digest
    )
    payloads["manifest.json"] = canonical_json(prelim.model_dump(mode="json")).encode("utf-8")
    payloads[CRATE_NAME] = crate_metadata(payloads)
    manifest = _build_manifest(
        payloads, entries[-1].hash, c_digest, predictions.run_id, truth_included, truth_digest
    )
    payloads["manifest.json"] = canonical_json(manifest.model_dump(mode="json")).encode("utf-8")

    try:
        fh = path.open("xb")
    except FileExistsError as exc:
        raise BundleError(f"bundle path already exists: {path}") from exc
    ok = False
    try:
        with fh, zipfile.ZipFile(fh, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for name in MEMBERS:
                if name in payloads:
                    zinfo = zipfile.ZipInfo(filename=name)
                    zinfo.compress_type = zipfile.ZIP_DEFLATED
                    zf.writestr(zinfo, payloads[name])
        ok = True
    finally:
        if not ok:
            path.unlink(missing_ok=True)
    return manifest


def verify_bundle(path: Path) -> Receipt:
    return _verify_internal(path)[0]


def _replay_step5_look(parsed: _ParsedBundle, manifest: Manifest) -> tuple[Entry | None, list[str]]:
    stored_cd = claim_digest(parsed.claim)
    result_entry = _find_result_entry(
        parsed.entries, manifest.contract_digest, manifest.run_id, parsed.claim.verdict, stored_cd
    )
    if result_entry is None:
        return None, [
            "ledger_excerpt.jsonl: no result line matches stored claim contract_digest, "
            "run_id, verdict, and claim_digest"
        ]
    look_hash = result_entry.payload["look"]
    look = next((e for e in parsed.entries if e.kind == "look" and e.hash == look_hash), None)
    if look is None:
        return None, ["ledger_excerpt.jsonl: result line names a missing look entry"]
    problems: list[str] = []
    lp = look.payload
    truth_digest = manifest.truth_digest if parsed.truth is None else parsed.truth.digest()
    if lp["predictions_digest"] != parsed.predictions.digest():
        problems.append(
            "predictions.parquet: digest does not match look predictions_digest in "
            "ledger_excerpt.jsonl"
        )
    if lp["truth_digest"] != truth_digest:
        truth_member = "manifest.json" if parsed.truth is None else "truth.parquet"
        problems.append(
            f"{truth_member}: digest does not match look truth_digest in ledger_excerpt.jsonl"
        )
    if lp["record_digest"] != parsed.run_record.digest():
        problems.append(
            "run_record.json: digest does not match look record_digest in ledger_excerpt.jsonl"
        )
    return (None, problems) if problems else (look, [])


def replay_bundle(path: Path) -> Receipt:
    receipt, manifest, member_bytes = _verify_internal(path)
    if receipt.problems or manifest is None or member_bytes is None:
        return receipt
    bundle_sha256 = receipt.bundle_sha256

    parsed, step3_problems = _parse_members(manifest, member_bytes)
    if step3_problems or parsed is None:
        return _make_receipt(
            bundle_sha256, Level.L1_INTACT, problems=step3_problems, manifest=manifest
        )

    look, step5_problems = _replay_step5_look(parsed, manifest)
    if step5_problems or look is None:
        return _make_receipt(
            bundle_sha256,
            Level.L1_INTACT,
            problems=step5_problems,
            manifest=manifest,
            verdict=parsed.claim.verdict,
        )

    if manifest.truth_digest is not None and parsed.truth is None:
        note = "truth.parquet is absent from the bundle; results and claim cannot be recomputed."
        return _make_receipt(
            bundle_sha256,
            Level.L1_INTACT,
            notes=[note],
            manifest=manifest,
            verdict=parsed.claim.verdict,
        )

    non_ledger_checks = tuple(c for c in parsed.checks if c.check != "ledger.recorded")
    try:
        recomp_comp, recomp_claim = build_evidence(
            parsed.contract,
            parsed.predictions,
            parsed.truth,
            non_ledger_checks,
            parsed.entries,
            look,
        )
    except ValueError as exc:
        step5_problems.append(f"recomputation failed: {exc}")
    else:
        recomp_results = None if recomp_comp is None else recomp_comp.model_dump(mode="json")
        recomp_checks = [c.model_dump(mode="json") for c in recomp_claim.checks]
        _diff_json(parsed.results_doc, recomp_results, "results.json", "", step5_problems)
        _diff_json(
            parsed.claims_doc,
            recomp_claim.model_dump(mode="json"),
            "claims.json",
            "",
            step5_problems,
        )
        _diff_json(parsed.checks_doc, recomp_checks, "checks.json", "", step5_problems)

    level = Level.L1_INTACT if step5_problems else Level.L2_RECOMPUTED
    return _make_receipt(
        bundle_sha256,
        level,
        problems=step5_problems,
        manifest=manifest,
        verdict=parsed.claim.verdict,
    )
