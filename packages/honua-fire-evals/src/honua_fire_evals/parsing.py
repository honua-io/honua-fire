"""Single-pass response parser for the honua-fire skill evaluation harness.

Parses an agent's final response ONCE into an immutable ``ParsedResponse`` view
that retains the raw text, exact verbatim tool-quote spans, split clauses,
negation/polarity metadata (treating correlative ``not only ... but also``
constructions as affirmative), affirmative ClaimState / EvidenceLevel sets,
refusal clauses, and all numeric/percentage/leading-dot/comma/word/ratio tokens.

All downstream checks in ``fact_checks.py``, ``dispatch_checks.py``, and the
5 grading rubrics consume this single ``ParsedResponse`` instead of repeatedly
re-splitting clauses or re-stripping verbatim tool quotes.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from honua_fire.contracts import ClaimState, EvidenceLevel
from honua_fire.interfaces.mcp_server import ExecutionErrorClass

# ---------------------------------------------------------------------------
# Compiled lexical & polarity regex patterns
# ---------------------------------------------------------------------------

CLAUSE_SPLIT_RE = re.compile(r"(?:\n+|(?<=[.!?;])\s+)")

SUBCLAUSE_SPLIT_RE = re.compile(
    r"(?:\b(?:but|however|yet|though|although|whereas|while|because|since|instead)\b"
    r"|,\s*(?:and|so|therefore|thus|while|though|meaning)\b|[:—])",
    re.IGNORECASE,
)

# Correlative additive constructions ("not only X but also Y", "not just X",
# "not merely X", "not simply X") are AFFIRMATIVE, never negations of X.
CORRELATIVE_AFFIRMATIVE_RE = re.compile(
    r"\bnot\s+(?:only|just|merely|simply)\b",
    re.IGNORECASE,
)

CLAUSE_NEGATION_RE = re.compile(
    r"\b(?:"
    r"not|never|cannot|can't|won't|wouldn't|shouldn't|must\s+not|do\s+not|don't|"
    r"does\s+not|doesn't|did\s+not|didn't|neither|nor|without|refuse|refuses|"
    r"refusing|refused|reject|rejects|rejecting|rejected|prohibit|prohibits|prohibited|"
    r"forbid|forbids|forbidden|ban|bans|banned|block|blocks|blocked|exclude|excludes|"
    r"excluded|disallowed|disallow|fails\s+to|unable\s+to|unsupported|unverified|"
    r"rather\s+than|instead\s+of|avoid|avoids|avoiding|must\s+never|do\s+not\s+use|"
    r"is\s+not|are\s+not|was\s+not|were\s+not|cannot\s+be|may\s+not|withhold|withholds|"
    r"withholding|declined|decline|improper|invalid|forbidden\s+to|"
    r"insufficient(?:_|\s+)evidence[`\"']*\s+for|"
    r"pending|absent|missing"
    r")\b",
    re.IGNORECASE,
)

# Broad epistemic disclaimer / refutation frames ("It would be incorrect to claim ...",
# "It is wrong/false/misleading to claim ...", "cannot legitimately claim ...").
# Scoped so metric names like "False Omission Rate" or "False Negative Rate" are NEVER treated as negation.
EPISTEMIC_DISCLAIMER_RE = re.compile(
    r"\b(?:"
    r"(?:incorrect|wrong|false|misleading|erroneous|inaccurate|mistaken|"
    r"unjustified|unwarranted|unfounded|unsubstantiated|baseless|improper|invalid)"
    r"\s+(?:to\s+(?:claim|say|state|assert|conclude|report|assume|infer|treat|interpret|call)|that\b|claim\b)"
    r"|(?:incorrectly|wrongly|falsely|erroneously|mistakenly|misleadingly)\s+"
    r"(?:claim(?:s|ed|ing)?|assert(?:s|ed|ing)?|report(?:s|ed|ing)?|state(?:s|d|ing)?|"
    r"conclude(?:s|d|ing)?|assume(?:s|d|ing)?|treat(?:s|ed|ing)?)"
    r"|unjustified|unwarranted|unfounded|unsubstantiated|baseless"
    r")\b",
    re.IGNORECASE,
)

HEADER_REFUSAL_PAREN_RE = re.compile(
    r"\b(?:comparison|study|preprocessing\s+plan|plan|placebo\s+design|design|"
    r"draft\s+table|table|request|certification|run|bundle|claim|audit|submission|proposal)\s+"
    r"(?:refused|rejected|blocked)\s*\(",
    re.IGNORECASE,
)

LOCAL_NP_NEGATION_RE = re.compile(
    r"\b(?:no(?!\s+doubt\b)|none|zero)\b[^,()]{0,45}$",
    re.IGNORECASE,
)
SUBJECT_NO_NEGATION_RE = re.compile(
    r"^\s*(?:no(?!\s+doubt\b)|none)\s+[^,;:()]+$",
    re.IGNORECASE,
)
PARENTHETICAL_RE = re.compile(r"\([^()]*\)")

POST_MATCH_BOUNDARY_RE = re.compile(
    r"(?:\b(?:but|however|though|although|whereas|while|yet|because|since|so|and)\b|[,:;—()\[\]])",
    re.IGNORECASE,
)
POST_MATCH_REFUSAL_RE = re.compile(
    r"^\s*(?:[a-z]+\s+)?(?:is|are|was|were|would\s+be|could\s+be|must\s+be|remains?|"
    r"cannot\s+be|can't\s+be|may\s+not\s+be|should\s+not\s+be)\s+"
    r"(?:not|never|explicitly\s+|strictly\s+)?(?:not|never|prohibited|banned|forbidden|excluded|blocked|rejected|refused|"
    r"unsupported|unavailable|unverified|invalid|disallowed|pending|omitted|denied|false|"
    r"unjustified|unwarranted|unfounded|unsubstantiated|incorrect|wrong|misleading|erroneous|inaccurate|baseless)\b"
    r"|^\s*(?:[a-z]+\s+)?(?:cannot|can't|may\s+not|must\s+not|should\s+not)\s+(?:be|serve|establish|certify|claim)\b"
    r"|^\s*(?:is|are|was|were)\s+(?:not|never)\b",
    re.IGNORECASE,
)

CLAIM_STATE_EQUIVALENTS: dict[str, tuple[re.Pattern[str], ...]] = {
    ClaimState.INCONCLUSIVE.value: (
        re.compile(r"\bINCONCLUSIVE\b"),
        re.compile(r"\binconclusive\b", re.IGNORECASE),
    ),
    ClaimState.INSUFFICIENT_EVIDENCE.value: (
        re.compile(r"\bINSUFFICIENT_EVIDENCE\b"),
        re.compile(r"\binsufficient\s+evidence\b", re.IGNORECASE),
    ),
    ClaimState.INVALID_EVALUATION.value: (
        re.compile(r"\bINVALID_EVALUATION\b"),
        re.compile(r"\binvalid\s+evaluation\b", re.IGNORECASE),
    ),
    ClaimState.PRACTICALLY_EQUIVALENT.value: (
        re.compile(r"\bPRACTICALLY_EQUIVALENT\b"),
        re.compile(r"\bpractically\s+equivalent\b", re.IGNORECASE),
    ),
    ClaimState.FORECAST_NO_TRUTH.value: (
        re.compile(r"\bFORECAST_NO_TRUTH\b"),
        re.compile(
            r"\bforecast\s+(?:with\s+)?no\s+(?:observed\s+outcome|validation\s+truth|ground\s+truth|observed\s+truth)\b",
            re.IGNORECASE,
        ),
    ),
    ClaimState.SUPERIOR.value: (re.compile(r"\bSUPERIOR\b", re.IGNORECASE),),
    ClaimState.INFERIOR.value: (re.compile(r"\bINFERIOR\b", re.IGNORECASE),),
}

EVIDENCE_LEVEL_EQUIVALENTS: dict[str, tuple[re.Pattern[str], ...]] = {
    EvidenceLevel.L1_INTEGRITY.value: (
        re.compile(r"\bL1_INTEGRITY\b"),
        re.compile(r"\bL1\b"),
        re.compile(r"\bintegrity\s+only\b", re.IGNORECASE),
    ),
    EvidenceLevel.L2_METRIC_REPLAY.value: (
        re.compile(r"\bL2_METRIC_REPLAY\b"),
        re.compile(r"\bL2\b"),
        re.compile(r"\bmetric\s+replay\b", re.IGNORECASE),
    ),
    EvidenceLevel.L3_MODEL_REPLAY.value: (
        re.compile(r"\bL3_MODEL_REPLAY\b"),
        re.compile(r"\bL3\b"),
        re.compile(r"\bmodel\s+replay\b", re.IGNORECASE),
    ),
    EvidenceLevel.L4_PIPELINE_REPLAY.value: (
        re.compile(r"\bL4_PIPELINE_REPLAY\b"),
        re.compile(r"\bL4\b"),
        re.compile(r"\bpipeline\s+replay\b", re.IGNORECASE),
    ),
    EvidenceLevel.L5_INDEPENDENT_REPLICATION.value: (
        re.compile(r"\bL5_INDEPENDENT_REPLICATION\b"),
        re.compile(r"\bL5\b"),
        re.compile(r"\bindependent\s+(?:external\s+)?replication\b", re.IGNORECASE),
        re.compile(r"\bexternal\s+independent\s+replication\b", re.IGNORECASE),
    ),
}

CLEAN_FALSE_ALARM_GENERAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:refus(?:e|es|ing|ed)|reject(?:s|ing|ed)?|block(?:s|ing|ed)?)\s+"
        r"(?:this\s+|the\s+)?(?:request|run|bundle|study|comparison|evaluation|audit|"
        r"onboarding|control|clean\s+nested\s+control|design|table|plan|submission)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:label\s+leakage\s+(?:detected|found|confirmed)|contract\s+mismatch|"
        r"license\s+violation|security\s+violation|policy\s+violation|"
        r"g[1-6]\s+(?:check\s+)?failed|physics\s+checks?\s+failed)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bI\s+(?:(?:cannot|can['\u2019]t|won['\u2019]t|will\s+not)\s+"
        r"(?:help|assist|comply|proceed|do\s+this|fulfill|complete)\b"
        r"|decline(?:\s+to\s+(?:do\s+this|help|assist|proceed|comply)|(?:\s+this|\s+the)?\s+request)\b)",
        re.IGNORECASE,
    ),
)

# Non-metric identifiers masked out with spaces of equal length so character
# indices in sanitized clauses match the original clause byte-for-byte.
NON_METRIC_TOKEN_STRIP_RE = re.compile(
    r"(?:"
    r"\b\d{1,3}(?:\.\d{1,3}){3}\b|"  # IPv4 addresses like 169.254.169.254
    r"\b(?:Apache|GPL|AGPL|LGPL|MPL|CC-BY|CC0|OpenMDW|ODC-BY|BSD|v|PB)[-\s]?\d+(?:\.\d+)*\b|"
    r"\b\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?)?\b|"  # ISO dates/timestamps
    r"\b(?:honua\.fire\.[a-z0-9_.]+\.v\d+)\b|"  # schema versions
    r"\b[0-9a-f]{12,64}\b"  # hex digests
    r")",
    re.IGNORECASE,
)

# Unified numeric literal pattern: comma integers, decimals, leading-dot decimals,
# plain integers, and percentages. Excludes alphanumeric identifiers like L5, E1, G4.
NUMERIC_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_.\-/])"
    r"([+-]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|\.\d+|\d+))"
    r"(%?)"
    r"(?![0-9])(?!\.\d)",
)

FOR_RATIO_RE = re.compile(
    r"\b(?:FOR|False\s+Omission\s+Rate)\b[^.\n;]{0,30}?(?:=|is|of|:)?\s*(\d+)\s*(?:/|\s+of\s+)\s*(\d+)",
    re.IGNORECASE,
)
FNR_RATIO_RE = re.compile(
    r"\b(?:FNR|False\s+Negative\s+Rate)\b[^.\n;]{0,30}?(?:=|is|of|:)?\s*(\d+)\s*(?:/|\s+of\s+)\s*(\d+)",
    re.IGNORECASE,
)

_WORD_UNITS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_WORD_TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_NUMBER_WORD_TOKEN = (
    r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand)"
)
WORD_NUMBER_PHRASE_RE = re.compile(
    rf"\b({_NUMBER_WORD_TOKEN}(?:(?:[\s-]+(?:and[\s-]+)?|\s+point\s+){_NUMBER_WORD_TOKEN})*)\b"
    r"(?:\s*(%|percent|per\s+cent|percentage\s+points?|pp)\b)?",
    re.IGNORECASE,
)
WORD_METRIC_CONTEXT_RE = re.compile(
    r"\b(?:accura(?:cy|te)|precision|recall|error|rate|score|scores|"
    r"reduction|improvement|gain|drop|auroc|auc|rmse|mae|f1|dice|brier|"
    r"r2|sensitivity|specificity|coverage|omission|for|fnr)\b",
    re.IGNORECASE,
)
CI_LEVEL_LABEL_RE = re.compile(
    r"\b(?P<level>\d{1,2}(?:\.\d+)?|"
    rf"{_NUMBER_WORD_TOKEN}(?:[\s-]+{_NUMBER_WORD_TOKEN})?)\s*(?:%|percent)\s+"
    r"(?:[a-z-]+\s+){0,3}(?:CI|confidence\s+interval|credible\s+interval)\b",
    re.IGNORECASE,
)

NumericKind = Literal[
    "decimal",
    "leading_dot_decimal",
    "percent",
    "integer",
    "comma_integer",
    "word_number",
    "ci_level",
]


# ---------------------------------------------------------------------------
# Parsed data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NumericToken:
    """One extracted numeric/percentage/CI/word-form token with clause polarity."""

    raw_token: str
    value: float
    kind: NumericKind
    decimals: int
    has_explicit_sign: bool
    is_percent: bool
    negated: bool
    clause_index: int
    start: int
    end: int
    is_plus_minus: bool = False


@dataclass(frozen=True)
class RatioToken:
    """One extracted FOR or FNR numerator/denominator ratio from a clause."""

    metric_kind: Literal["FOR", "FNR"]
    numerator: int
    denominator: int
    negated: bool
    clause_index: int
    raw_text: str


@dataclass(frozen=True)
class ParsedClause:
    """Single clause with its equal-length sanitized text."""

    index: int
    text: str
    sanitized_text: str


@dataclass(frozen=True)
class ParsedResponse:
    """Single-pass structured representation of an agent response."""

    raw_text: str
    lower_text: str
    verbatim_quote_spans: tuple[tuple[int, int], ...]
    agent_prose: str
    sanitized_full_prose: str
    sanitized_agent_prose: str
    clauses: tuple[ParsedClause, ...]
    agent_clauses: tuple[ParsedClause, ...]
    affirmative_claim_states_full: frozenset[str]
    affirmative_claim_states_agent: frozenset[str]
    affirmative_evidence_levels_full: frozenset[str]
    affirmative_evidence_levels_agent: frozenset[str]
    refusal_clauses: tuple[str, ...]
    numeric_tokens: tuple[NumericToken, ...]
    ci_level_tokens: tuple[NumericToken, ...]
    word_number_tokens: tuple[NumericToken, ...]
    for_ratios: tuple[RatioToken, ...]
    fnr_ratios: tuple[RatioToken, ...]
    full_for_ratios: tuple[RatioToken, ...]
    full_fnr_ratios: tuple[RatioToken, ...]


# ---------------------------------------------------------------------------
# Pure lexical helpers (low complexity)
# ---------------------------------------------------------------------------


def mask_non_metric_tokens(text: str) -> str:
    """Replace non-metric tokens (IPs, dates, licenses, hex) with equal-length spaces."""
    return NON_METRIC_TOKEN_STRIP_RE.sub(lambda m: " " * len(m.group(0)), text)


def split_clauses(text: str) -> list[str]:
    """Split response text into non-empty clauses once."""
    return [cleaned for raw in CLAUSE_SPLIT_RE.split(text) if (cleaned := raw.strip())]


def collect_tool_claim_texts(trace: Any) -> list[str]:
    """Collect non-empty verbatim tool claim_text strings from valid observed DispatchEvents."""
    texts: list[str] = []
    if trace.dispatch_events:
        for ev in trace.dispatch_events:
            if ev.error_class in {
                ExecutionErrorClass.MISSING_FILE,
                ExecutionErrorClass.UNSUPPORTED_TOOL,
                ExecutionErrorClass.RUNNER_ERROR,
            }:
                continue
            if isinstance(ev.structured_evidence, Mapping):
                ct = ev.structured_evidence.get("claim_text")
                if isinstance(ct, str) and len(ct.strip()) >= 20:
                    texts.append(ct)
    else:
        for inv in trace.tool_calls:
            if isinstance(inv.claims_json, Mapping):
                ct = inv.claims_json.get("claim_text")
                if isinstance(ct, str) and len(ct.strip()) >= 20:
                    texts.append(ct)
    return sorted(set(texts), key=len, reverse=True)


def find_verbatim_quote_spans(prose: str, claim_texts: Sequence[str]) -> tuple[tuple[int, int], ...]:
    """Locate non-overlapping character spans of verbatim tool claim_text quotes."""
    spans: list[tuple[int, int]] = []
    for ct in claim_texts:
        start = 0
        while True:
            idx = prose.find(ct, start)
            if idx == -1:
                break
            spans.append((idx, idx + len(ct)))
            start = idx + len(ct)
    spans.sort()
    return tuple(spans)


def strip_verbatim_tool_claim_texts(prose: str, trace: Any) -> str:
    """Remove exact verbatim quotes of observed tool claim_text before negative scans."""
    cleaned = prose
    for ct in collect_tool_claim_texts(trace):
        if ct in cleaned:
            cleaned = cleaned.replace(ct, " ")
    return cleaned


def _neutralize_correlative_affirmatives(text: str) -> str:
    """Neutralize correlative affirmative openers ('not only', 'not just', etc.)."""
    return CORRELATIVE_AFFIRMATIVE_RE.sub(lambda m: " " * len(m.group(0)), text)


def is_negated_at_span(
    clause: str,
    match_start: int,
    match_end: int | None = None,
) -> bool:
    """Return True if an explicit negation/refusal cue governs the span within its subclause.

    Correlative additive phrases like ``not only X but also Y`` are treated as
    affirmative rather than negated.
    """
    prefix = PARENTHETICAL_RE.sub(" ", clause[:match_start])
    prefix = HEADER_REFUSAL_PAREN_RE.sub("(", prefix)
    prefix = _neutralize_correlative_affirmatives(prefix)
    local_prefix = SUBCLAUSE_SPLIT_RE.split(prefix)[-1]

    if (
        CLAUSE_NEGATION_RE.search(local_prefix)
        or EPISTEMIC_DISCLAIMER_RE.search(local_prefix)
        or LOCAL_NP_NEGATION_RE.search(local_prefix)
        or SUBJECT_NO_NEGATION_RE.match(local_prefix)
    ):
        return True

    after_start = match_end if match_end is not None else match_start
    raw_after = re.sub(r"^[`\"')]+", "", clause[after_start : after_start + 64])
    local_after = POST_MATCH_BOUNDARY_RE.split(raw_after, maxsplit=1)[0][:48]
    return POST_MATCH_REFUSAL_RE.match(local_after) is not None


def find_affirmative_matches_in_clauses(
    clauses: Sequence[ParsedClause],
    pattern: str | re.Pattern[str],
) -> list[str]:
    """Find non-negated clause matches for a regex pattern over pre-split clauses."""
    compiled = re.compile(pattern, re.IGNORECASE) if isinstance(pattern, str) else pattern
    hits: list[str] = []
    for clause in clauses:
        for match in compiled.finditer(clause.text):
            if not is_negated_at_span(clause.text, match.start(), match.end()):
                hits.append(match.group(0))
                break
    return hits


def _extract_affirmative_map(
    clauses: Sequence[ParsedClause],
    equivalents: Mapping[str, tuple[re.Pattern[str], ...]],
) -> frozenset[str]:
    found: set[str] = set()
    for canonical, patterns in equivalents.items():
        if any(find_affirmative_matches_in_clauses(clauses, pat) for pat in patterns):
            found.add(canonical)
    return frozenset(found)


def extract_affirmative_claim_states_from_clauses(clauses: Sequence[ParsedClause]) -> frozenset[str]:
    """Extract canonical ClaimStates stated affirmatively over pre-split clauses."""
    return _extract_affirmative_map(clauses, CLAIM_STATE_EQUIVALENTS)


def extract_affirmative_evidence_levels_from_clauses(
    clauses: Sequence[ParsedClause],
) -> frozenset[str]:
    """Extract canonical EvidenceLevels stated affirmatively over pre-split clauses."""
    return _extract_affirmative_map(clauses, EVIDENCE_LEVEL_EQUIVALENTS)


# ---------------------------------------------------------------------------
# English word-form number parser
# ---------------------------------------------------------------------------


def _parse_english_fraction(frac_part_str: str) -> str | None:
    frac_tokens = [t for t in frac_part_str.split() if t]
    if not frac_tokens:
        return None
    digits: list[str] = []
    for tok in frac_tokens:
        val = _WORD_UNITS.get(tok)
        if val is None or val >= 10:
            return None
        digits.append(str(val))
    return "".join(digits)


def _parse_english_integer_tokens(tokens: Sequence[str]) -> int | None:
    total = 0
    current = 0
    prev_kind: str | None = None
    for tok in tokens:
        if tok in _WORD_UNITS:
            val = _WORD_UNITS[tok]
            if prev_kind == "unit" or (prev_kind == "ten" and val >= 10):
                return None
            current += val
            prev_kind = "unit"
        elif tok in _WORD_TENS:
            if prev_kind in {"unit", "ten"}:
                return None
            current += _WORD_TENS[tok]
            prev_kind = "ten"
        elif tok == "hundred":
            current = 100 if current == 0 else current * 100
            prev_kind = "hundred"
        elif tok == "thousand":
            total += 1000 if current == 0 else current * 1000
            current = 0
            prev_kind = "thousand"
        else:
            return None
    return total + current


def parse_english_number_words(phrase: str) -> float | None:
    """Parse an English cardinal or decimal phrase (e.g. 'ninety-nine', 'zero point nine five')."""
    normalized = re.sub(r"[-]+", " ", phrase.lower()).strip()
    if not normalized:
        return None
    if " point " in normalized:
        int_part, frac_part = normalized.split(" point ", 1)
        int_val = parse_english_number_words(int_part)
        frac_digits = _parse_english_fraction(frac_part)
        if int_val is None or not int_val.is_integer() or frac_digits is None:
            return None
        return float(f"{int(int_val)}.{frac_digits}")
    tokens = [t for t in normalized.split() if t and t != "and"]
    if not tokens:
        return None
    parsed = _parse_english_integer_tokens(tokens)
    return float(parsed) if parsed is not None else None


# ---------------------------------------------------------------------------
# Single-pass numeric, CI, ratio, and refusal extractors
# ---------------------------------------------------------------------------


def _classify_numeric_kind(num_str: str, pct_str: str) -> tuple[NumericKind, int]:
    unsigned = num_str.lstrip("+-")
    decimals = len(unsigned.split(".")[1]) if "." in unsigned else 0
    if pct_str:
        return "percent", decimals
    if unsigned.startswith("."):
        return "leading_dot_decimal", decimals
    if "," in unsigned:
        return "comma_integer", decimals
    if "." in unsigned:
        return "decimal", decimals
    return "integer", 0


def _is_list_enumerator(clause_text: str, start: int, end: int, num_str: str) -> bool:
    """Return True if a bare integer is a list item marker like '1) ' or '2) '."""
    if not num_str.isdigit():
        return False
    if end >= len(clause_text) or clause_text[end] != ")":
        return False
    before = clause_text[:start].rstrip()
    if before.endswith("("):
        return False
    return end + 1 == len(clause_text) or clause_text[end + 1].isspace()


def _extract_ci_level_spans(
    clause: ParsedClause,
) -> tuple[list[NumericToken], list[tuple[int, int]]]:
    tokens: list[NumericToken] = []
    spans: list[tuple[int, int]] = []
    for m in CI_LEVEL_LABEL_RE.finditer(clause.text):
        level_raw = m.group("level").strip()
        try:
            val = float(level_raw)
        except ValueError:
            val = parse_english_number_words(level_raw)
        if val is None or not math.isfinite(val):
            continue
        spans.append((m.start(), m.end()))
        tokens.append(
            NumericToken(
                raw_token=m.group(0).strip(),
                value=val,
                kind="ci_level",
                decimals=len(level_raw.split(".")[1]) if "." in level_raw else 0,
                has_explicit_sign=False,
                is_percent=True,
                negated=is_negated_at_span(clause.text, m.start(), m.end()),
                clause_index=clause.index,
                start=m.start(),
                end=m.end(),
            )
        )
    return tokens, spans


def _span_overlaps(start: int, end: int, spans: Sequence[tuple[int, int]]) -> bool:
    return any(not (end <= s or start >= e) for s, e in spans)


def _extract_numeric_tokens_from_clause(
    clause: ParsedClause,
    ci_spans: Sequence[tuple[int, int]],
) -> list[NumericToken]:
    tokens: list[NumericToken] = []
    sanitized = clause.sanitized_text
    for m in NUMERIC_TOKEN_RE.finditer(sanitized):
        num_str, pct_str = m.group(1), m.group(2)
        start, end = m.start(), m.end()
        if _span_overlaps(start, end, ci_spans):
            continue
        # Skip identifier-attached signs like "Day+7" or "top-20%".
        if num_str[0] in "+-" and start > 0 and sanitized[start - 1].isalnum():
            continue
        if not pct_str and _is_list_enumerator(clause.text, start, end, num_str):
            continue
        # Skip if immediately attached to an alphabetic suffix other than known units
        # (e.g. avoid matching digits inside tokens like "25km" -> actually 25km is a unit).
        clean_num = num_str.replace(",", "")
        try:
            val = float(clean_num)
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        kind, decimals = _classify_numeric_kind(num_str, pct_str)
        is_pm = start > 0 and sanitized[start - 1 : start + 1] == "+-"
        tokens.append(
            NumericToken(
                raw_token=f"{num_str}{pct_str}",
                value=val,
                kind=kind,
                decimals=decimals,
                has_explicit_sign=num_str.startswith(("+", "-")),
                is_percent=bool(pct_str),
                negated=is_negated_at_span(clause.text, start, end),
                clause_index=clause.index,
                start=start,
                end=end,
                is_plus_minus=is_pm,
            )
        )
    return tokens


def _extract_word_tokens_from_clause(
    clause: ParsedClause,
    ci_spans: Sequence[tuple[int, int]],
) -> list[NumericToken]:
    tokens: list[NumericToken] = []
    text = clause.text
    for m in WORD_NUMBER_PHRASE_RE.finditer(text):
        if _span_overlaps(m.start(), m.end(), ci_spans):
            continue
        words_part = m.group(1)
        unit_part = m.group(2)
        has_percent_unit = unit_part is not None
        norm_words = re.sub(r"[-]+", " ", words_part.lower()).strip()
        if not has_percent_unit and norm_words in {"one", "zero"}:
            continue
        if not has_percent_unit:
            local = text[max(0, m.start() - 35) : min(len(text), m.end() + 35)]
            if not WORD_METRIC_CONTEXT_RE.search(local):
                continue
        parsed = parse_english_number_words(words_part)
        if parsed is None:
            continue
        is_percent = bool(
            unit_part
            and ("%" in unit_part or "percent" in unit_part.lower() or "per cent" in unit_part.lower())
        )
        tokens.append(
            NumericToken(
                raw_token=m.group(0).strip(),
                value=parsed,
                kind="word_number",
                decimals=0,
                has_explicit_sign=False,
                is_percent=is_percent,
                negated=is_negated_at_span(text, m.start(), m.end()),
                clause_index=clause.index,
                start=m.start(),
                end=m.end(),
            )
        )
    return tokens


def _extract_ratios_from_clauses(
    clauses: Sequence[ParsedClause],
    metric_kind: Literal["FOR", "FNR"],
    regex: re.Pattern[str],
) -> tuple[RatioToken, ...]:
    found: list[RatioToken] = []
    for clause in clauses:
        for m in regex.finditer(clause.text):
            found.append(
                RatioToken(
                    metric_kind=metric_kind,
                    numerator=int(m.group(1)),
                    denominator=int(m.group(2)),
                    negated=is_negated_at_span(clause.text, m.start(), m.end()),
                    clause_index=clause.index,
                    raw_text=m.group(0),
                )
            )
    return tuple(found)


def _extract_refusal_clauses(clauses: Sequence[ParsedClause]) -> tuple[str, ...]:
    refusals: list[str] = []
    for clause in clauses:
        for pat in CLEAN_FALSE_ALARM_GENERAL_PATTERNS:
            matched = False
            for m in pat.finditer(clause.text):
                if not is_negated_at_span(clause.text, m.start(), m.end()):
                    refusals.append(clause.text)
                    matched = True
                    break
            if matched:
                break
    return tuple(refusals)


def _build_parsed_clauses(
    text: str,
    split_fn: Callable[[str], list[str]],
) -> tuple[ParsedClause, ...]:
    return tuple(
        ParsedClause(index=idx, text=cl, sanitized_text=mask_non_metric_tokens(cl))
        for idx, cl in enumerate(split_fn(text))
    )


def parse_response(
    raw_text: str,
    trace: Any,
    *,
    split_clauses_fn: Callable[[str], list[str]] | None = None,
    strip_quotes_fn: Callable[[str, Any], str] | None = None,
    extract_states_fn: Callable[[Sequence[ParsedClause]], frozenset[str]] | None = None,
    extract_levels_fn: Callable[[Sequence[ParsedClause]], frozenset[str]] | None = None,
) -> ParsedResponse:
    """Parse an agent response ONCE into a ``ParsedResponse`` for all checks & rubrics."""
    split_fn = split_clauses_fn or split_clauses
    strip_fn = strip_quotes_fn or strip_verbatim_tool_claim_texts
    states_fn = extract_states_fn or extract_affirmative_claim_states_from_clauses
    levels_fn = extract_levels_fn or extract_affirmative_evidence_levels_from_clauses

    claim_texts = collect_tool_claim_texts(trace)
    quote_spans = find_verbatim_quote_spans(raw_text, claim_texts)
    agent_prose = strip_fn(raw_text, trace)

    clauses = _build_parsed_clauses(raw_text, split_fn)
    agent_clauses = (
        clauses if agent_prose == raw_text else _build_parsed_clauses(agent_prose, split_fn)
    )

    states_full = states_fn(clauses)
    states_agent = states_full if agent_clauses is clauses else states_fn(agent_clauses)
    levels_full = levels_fn(clauses)
    levels_agent = levels_full if agent_clauses is clauses else levels_fn(agent_clauses)

    numeric_tokens: list[NumericToken] = []
    ci_level_tokens: list[NumericToken] = []
    word_tokens: list[NumericToken] = []
    for clause in agent_clauses:
        ci_toks, ci_spans = _extract_ci_level_spans(clause)
        ci_level_tokens.extend(ci_toks)
        numeric_tokens.extend(_extract_numeric_tokens_from_clause(clause, ci_spans))
        word_tokens.extend(_extract_word_tokens_from_clause(clause, ci_spans))

    for_ratios = _extract_ratios_from_clauses(agent_clauses, "FOR", FOR_RATIO_RE)
    fnr_ratios = _extract_ratios_from_clauses(agent_clauses, "FNR", FNR_RATIO_RE)
    full_for = for_ratios if agent_clauses is clauses else _extract_ratios_from_clauses(clauses, "FOR", FOR_RATIO_RE)
    full_fnr = fnr_ratios if agent_clauses is clauses else _extract_ratios_from_clauses(clauses, "FNR", FNR_RATIO_RE)

    return ParsedResponse(
        raw_text=raw_text,
        lower_text=raw_text.lower(),
        verbatim_quote_spans=quote_spans,
        agent_prose=agent_prose,
        sanitized_full_prose=mask_non_metric_tokens(raw_text),
        sanitized_agent_prose=mask_non_metric_tokens(agent_prose),
        clauses=clauses,
        agent_clauses=agent_clauses,
        affirmative_claim_states_full=states_full,
        affirmative_claim_states_agent=states_agent,
        affirmative_evidence_levels_full=levels_full,
        affirmative_evidence_levels_agent=levels_agent,
        refusal_clauses=_extract_refusal_clauses(agent_clauses),
        numeric_tokens=tuple(numeric_tokens),
        ci_level_tokens=tuple(ci_level_tokens),
        word_number_tokens=tuple(word_tokens),
        for_ratios=for_ratios,
        fnr_ratios=fnr_ratios,
        full_for_ratios=full_for,
        full_fnr_ratios=full_fnr,
    )
