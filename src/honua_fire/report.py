"""Report generation from claim records and prose number checking (rule R13)."""

from __future__ import annotations

import io
import math
import re
import zipfile
import zlib
from collections.abc import Iterator, Sequence

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from honua_fire.bundle import MAX_MEMBER_BYTES, Level, Receipt
from honua_fire.claims import Claim, format_number
from honua_fire.contract import sha256_hex

__all__ = [
    "IGNORED_AFTER",
    "Finding",
    "bundle_claim",
    "render_report",
    "check_numbers",
]

IGNORED_AFTER = ("figure", "rule", "section", "stage", "step", "table", "version")

_IGNORED_AFTER_SET = frozenset(IGNORED_AFTER)
_DATE_RE = re.compile(
    r"(?<![\w.])\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+\-]\d{2}:\d{2})?)?(?!\w)"
)
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9.])[+\-−]?"
    r"(?:(?:\d{1,3}(?:,\d{3})+|\d{1,3}(?:_\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
    r"(?:[eE][+\-]?\d+)?(?:\s?%|x)?(?!\.\d)"
)
_CLOSING_EMPH_RE = re.compile(r"_{1,2}(?![A-Za-z0-9])")
_ALNUM_TAIL_RE = re.compile(r"[A-Za-z]{0,3}[0-9_]")
_UNIT_WORD_RE = re.compile(r"(?:percent|points?|pct)", re.IGNORECASE)
_HYPHEN_HOUR_RE = re.compile(r"-h(?![A-Za-z0-9])")
_LIC_RE = re.compile(r"(?<![A-Za-z])(?:apache|by|sa|nc|nd|l?gpl|agpl|mpl|epl|cecill|bsd)-$", re.I)
_WHITESPACE_RE = re.compile(r"\s+")
_DIGITS_ONLY_RE = re.compile(r"\d+")
_LIST_OR_HEADING_BEFORE_RE = re.compile(r"\s*(?:#+\s+)?")
_LIST_OR_HEADING_AFTER_RE = re.compile(r"[.)](?:\s|\Z)")
_WORD_BEFORE_RE = re.compile(r"(?<![A-Za-z])([A-Za-z]+)\s+$")
_ROUNDING_SLACK = 1e-9


class Finding(BaseModel):
    """One prose number not backed by any supplied claim."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)

    line: int
    text: str

    @model_validator(mode="after")
    def _validate(self) -> Finding:
        if self.line < 1:
            raise ValueError("line must be counted from 1")
        if not self.text or _WHITESPACE_RE.search(self.text) is not None:
            raise ValueError("text must be non-empty without white space")
        return self


def bundle_claim(data: bytes, receipt: Receipt) -> Claim:
    """Extract the Claim stored in bundle bytes after checking them against the receipt."""
    if not isinstance(data, bytes):
        raise ValueError("data must be bytes")
    if not isinstance(receipt, Receipt):
        raise ValueError("receipt must be a Receipt")
    if receipt.problems:
        raise ValueError("cannot read claim from a receipt with problems")
    if receipt.level is None:
        raise ValueError("cannot read claim from a receipt with no level")
    if sha256_hex(data) != receipt.bundle_sha256:
        raise ValueError("bundle bytes sha256 does not match receipt.bundle_sha256")
    try:
        with zipfile.ZipFile(io.BytesIO(data), mode="r") as zf:
            info = zf.getinfo("claims.json")
            if info.file_size > MAX_MEMBER_BYTES:
                raise ValueError("claims.json exceeds MAX_MEMBER_BYTES")
            with zf.open(info, "r") as stream:
                raw = stream.read(MAX_MEMBER_BYTES + 1)
    except (zipfile.BadZipFile, KeyError, zlib.error, EOFError, RuntimeError, OSError) as exc:
        raise ValueError(f"cannot read claims.json from bundle bytes: {exc}") from exc
    if len(raw) > MAX_MEMBER_BYTES:
        raise ValueError("claims.json exceeds MAX_MEMBER_BYTES")
    try:
        return Claim.model_validate_json(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValidationError) as exc:
        raise ValueError(f"invalid claims.json in bundle bytes: {exc}") from exc


def _validate_render_args(claim: object, receipt: object) -> tuple[Claim, Receipt]:
    if not isinstance(claim, Claim):
        raise ValueError("claim must be a Claim")
    if not isinstance(receipt, Receipt):
        raise ValueError("receipt must be a Receipt")
    if receipt.problems:
        raise ValueError("cannot render report for a receipt with problems")
    if receipt.level is None:
        raise ValueError("cannot render report for a receipt with no level")
    if receipt.ledger_head is None:
        raise ValueError("cannot render report for a receipt with no ledger_head")
    if receipt.contract_digest != claim.contract_digest:
        raise ValueError("receipt contract_digest differs from claim contract_digest")
    if receipt.run_id != claim.run_id:
        raise ValueError("receipt run_id differs from claim run_id")
    if receipt.verdict != claim.verdict:
        raise ValueError("receipt verdict differs from claim verdict")
    return claim, receipt


def render_report(claim: Claim, receipt: Receipt) -> str:
    """Render deterministic Markdown report prose solely from a claim and its receipt."""
    claim, receipt = _validate_render_args(claim, receipt)
    assert receipt.level is not None and receipt.ledger_head is not None

    lines = [
        f"# {claim.study_id}: {claim.contract_id}",
        "",
        f"Question: {claim.question}",
        "",
        f"Verdict: {claim.verdict.value}",
        "",
        claim.wording,
    ]
    summary: list[str] = []
    if claim.wins is not None and claim.losses is not None and claim.ties is not None:
        summary.append(f"Clusters: {claim.wins} wins, {claim.losses} losses, {claim.ties} ties.")
    if claim.worst_cluster is not None and claim.worst_difference is not None:
        summary.append(
            f"Worst cluster: {claim.worst_cluster} ({format_number(claim.worst_difference)})."
        )
    if claim.leave_one_out_low is not None and claim.leave_one_out_high is not None:
        lo = format_number(claim.leave_one_out_low)
        hi = format_number(claim.leave_one_out_high)
        summary.append(f"Effect with each cluster left out: [{lo}, {hi}].")
    if claim.sign_flip_p is not None and claim.sign_flip_exact is not None:
        kind = "exact" if claim.sign_flip_exact else "Monte Carlo"
        summary.append(f"Two-sided sign-flip p-value ({kind}): {claim.sign_flip_p:.4g}.")
    if summary:
        lines.append("")
        lines.extend(summary)
    lines.extend(["", "## Checks", ""])
    for item in claim.checks:
        if item.reason:
            lines.append(f"- {item.check}: {item.status.value}: {item.reason}")
        else:
            lines.append(f"- {item.check}: {item.status.value}")

    lines.extend(
        [
            "",
            "## Evidence",
            "",
            f"- Evidence level: {receipt.level.value}",
            f"- Run ID: {claim.run_id}",
            f"- Contract digest: {claim.contract_digest}",
            f"- Bundle digest: {receipt.bundle_sha256}",
            f"- Ledger head: {receipt.ledger_head}",
        ]
    )
    if receipt.level == Level.L1_INTACT:
        lines.append("- The results in this bundle were not recomputed.")

    if receipt.notes:
        lines.extend(["", "## Notes", ""])
        lines.extend(f"- {note}" for note in receipt.notes)

    lines.extend(["", "## What this does not show", ""])
    lines.extend(f"- {entry}" for entry in claim.does_not_show)
    lines.extend(f"- {entry}" for entry in receipt.does_not_show)
    return "\n".join(lines) + "\n"


def _strip_dates(line: str) -> str:
    return _DATE_RE.sub(lambda match: " " * len(match.group(0)), line)


def _normalize_token(raw: str) -> str:
    return _WHITESPACE_RE.sub("", raw).replace("\u2212", "-")


def _keep_token(line: str, match: re.Match[str]) -> str | None:
    token = _normalize_token(match.group(0))
    before, after = line[: match.start()], line[match.end() :]
    if before.endswith("_") and (s := before.rstrip("_")) and s[-1].isalnum():
        return None
    has_dot = "." in token
    if not has_dot and len(before) >= 2 and before[-1] == "-" and before[-2].isalpha():
        return None
    if _LIC_RE.search(before) if has_dot else _HYPHEN_HOUR_RE.match(after):
        return None
    if _CLOSING_EMPH_RE.match(after) is None and _ALNUM_TAIL_RE.match(after) is not None:
        return None
    if re.match(r"[A-Za-z]{4}", after) and not has_dot and not _UNIT_WORD_RE.match(after):
        return None
    return token


def _extract_tokens(text: str) -> Iterator[str]:
    for line in text.split("\n"):
        cleaned = _strip_dates(line)
        for match in _NUMBER_RE.finditer(cleaned):
            if (tok := _keep_token(cleaned, match)) is not None:
                yield tok


def _claim_backed_texts(claims: Sequence[Claim]) -> set[str]:
    backed: set[str] = set()
    for claim in claims:
        fields = [
            claim.question,
            claim.wording,
            claim.units,
            claim.candidate,
            claim.baseline,
            claim.contract_id,
            claim.study_id,
            claim.run_id,
            *claim.reasons,
            *claim.does_not_show,
            *(check.reason for check in claim.checks),
        ]
        if claim.worst_cluster is not None:
            fields.append(claim.worst_cluster)
        for field in fields:
            backed.update(_extract_tokens(field))
    return backed


def _claim_values(claims: Sequence[Claim]) -> tuple[float, ...]:
    values: list[float] = []
    for claim in claims:
        raw_vals = (
            claim.effect,
            claim.interval_low,
            claim.interval_high,
            claim.bar,
            claim.level,
            1.0 - claim.level,
            claim.worst_difference,
            claim.leave_one_out_low,
            claim.leave_one_out_high,
            claim.sign_flip_p,
            claim.n_clusters,
            claim.min_clusters,
            claim.wins,
            claim.losses,
            claim.ties,
        )
        values.extend(float(val) for val in raw_vals if val is not None)
    return tuple(values)


def _is_not_a_result(cleaned_line: str, match: re.Match[str], token: str) -> bool:
    if _DIGITS_ONLY_RE.fullmatch(token) is None:
        return False
    before = cleaned_line[: match.start()]
    after = cleaned_line[match.end() :]
    if (
        _LIST_OR_HEADING_BEFORE_RE.fullmatch(before) is not None
        and _LIST_OR_HEADING_AFTER_RE.match(after) is not None
    ):
        return True
    word_match = _WORD_BEFORE_RE.search(before)
    return word_match is not None and word_match.group(1).lower() in _IGNORED_AFTER_SET


def _half_unit(cleaned: str) -> float | None:
    mantissa, sep, exp_part = cleaned.lower().partition("e")
    _, _, frac = mantissa.partition(".")
    decimals = len(frac)
    if sep:
        if len(exp_part.lstrip("+-0")) > 10:
            return 0.0 if exp_part.startswith("-") else None
        exponent = int(exp_part)
    else:
        exponent = 0
    exp_diff = exponent - decimals
    if exp_diff > 308:
        return None
    half = 0.5 * (10.0**exp_diff)
    return half if math.isfinite(half) else None


def _backed_by_value(token: str, values: tuple[float, ...]) -> bool:
    if not values:
        return False
    is_percent = token.endswith("%")
    has_sign = token.startswith(("+", "-"))
    cleaned = token.replace(",", "").replace("_", "")
    if cleaned.endswith(("%", "x")):
        cleaned = cleaned[:-1]
    printed = float(cleaned)
    if not math.isfinite(printed):
        return False
    half = _half_unit(cleaned)
    if half is None:
        return False
    bound = half * (1.0 + _ROUNDING_SLACK)
    for val in values:
        targets = (val, 100.0 * val) if is_percent else (val,)
        for target in targets:
            gap = abs(printed - target) if has_sign else abs(abs(printed) - abs(target))
            if gap <= bound:
                return True
    return False


def check_numbers(text: str, claims: Sequence[Claim]) -> tuple[Finding, ...]:
    """Lint prose numbers against claims; reports numbers not backed or passed over."""
    if not isinstance(text, str):
        raise ValueError("text must be a str")
    if not isinstance(claims, list | tuple):
        raise ValueError("claims must be a list or tuple of Claim")
    for item in claims:
        if not isinstance(item, Claim):
            raise ValueError(f"each claim must be a Claim, got {type(item).__name__}")

    backed_texts = _claim_backed_texts(claims)
    values = _claim_values(claims)
    findings: list[Finding] = []
    for line_no, raw_line in enumerate(text.split("\n"), start=1):
        cleaned = _strip_dates(raw_line)
        for match in _NUMBER_RE.finditer(cleaned):
            if (token := _keep_token(cleaned, match)) is None:
                continue
            if token in backed_texts:
                continue
            if _is_not_a_result(cleaned, match, token):
                continue
            if _backed_by_value(token, values):
                continue
            findings.append(Finding(line=line_no, text=token))
    return tuple(findings)
