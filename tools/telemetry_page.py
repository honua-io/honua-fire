"""One page over the attempts logs and ledgers of honua-fire workspaces.

usage: telemetry_page.py OUT.html WORKSPACE [WORKSPACE...] [--watch SECONDS]

Standard library only (python3 -I). Each WORKSPACE is a study folder holding
attempts.jsonl (and ledger.jsonl). With --watch the page is rewritten every
SECONDS and reloads itself in the browser.
"""

from __future__ import annotations

import html
import json
import math
import sys
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

STEPS: list[str] = [
    "declare",
    "check_fit",
    "check_run",
    "canary",
    "evaluate",
    "bundle",
    "replay",
    "report",
    "check_report",
]

_STYLE = (
    "<style>\n"
    "body{font:15px/1.45 system-ui,sans-serif;margin:24px auto;max-width:1100px;"
    "padding:0 16px;color:#1b1b1b;background:#fafafa}\n"
    "h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 8px}"
    "p.sub{color:#555;margin:0 0 16px}\n"
    "table{border-collapse:collapse;width:100%;background:#fff}"
    "th,td{text-align:left;padding:6px 10px;border-bottom:1px solid #e3e3e3;"
    "vertical-align:top}\n"
    "th{font-weight:600;background:#f1f1f1}"
    "td.n{text-align:right;font-variant-numeric:tabular-nums}"
    "td.bad{color:#a11;text-align:right;font-weight:600}"
    "td.warn{color:#8a5a00;text-align:right;font-weight:600}"
    "td.m{font:13px ui-monospace,monospace;color:#333}\n"
    ".tiles{display:flex;gap:12px;flex-wrap:wrap}"
    ".tile{background:#fff;border:1px solid #e3e3e3;border-radius:6px;"
    "padding:10px 14px;min-width:120px}.tile b{display:block;font-size:22px}\n"
    "</style>"
)

_Cell = tuple[object, str]
_Row = list[_Cell]


@dataclass(frozen=True)
class _StudyRow:
    name: str
    steps_tried: int
    refused: int
    flagged: int
    furthest: str
    verdicts: str
    looks: int
    last_activity: str
    last_attempt: dict[str, Any] | None
    skipped: int = 0


@dataclass(frozen=True)
class _CandidateRow:
    study: str
    rank: int
    status: str
    basis: str
    question: str
    grew_from: str
    sources: str
    note: str
    findings_count: int


@dataclass
class _Summary:
    studies: list[_StudyRow]
    attempts: list[tuple[str, dict[str, Any]]]
    prior: Counter[str]
    questions: list[tuple[str, str, str]]
    candidates: list[_CandidateRow]
    cand_status: Counter[str]
    cand_basis: Counter[str]
    cand_findings: Counter[str]
    reached: list[int]


def _is_str_list(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _is_opt_str(value: object) -> bool:
    return value is None or isinstance(value, str)


def _is_valid_attempt(obj: object) -> bool:
    if not isinstance(obj, dict):
        return False
    sec, fc = obj.get("seconds"), obj.get("failed_checks")
    ok_sec = isinstance(sec, int | float) and not isinstance(sec, bool) and math.isfinite(sec)
    if not (
        isinstance(obj.get("step"), str)
        and obj.get("result") in ("ok", "flagged", "refused")
        and ok_sec
        and _is_str_list(fc)
    ):
        return False
    return all(_is_opt_str(obj.get(k)) for k in ("at", "error", "message", "verdict"))


def _is_valid_ledger_entry(obj: object) -> bool:
    if not isinstance(obj, dict) or not isinstance(obj.get("kind"), str):
        return False
    if obj["kind"] != "declare":
        return True
    payload = obj.get("payload")
    if not isinstance(payload, dict):
        return False
    contract = payload.get("contract")
    if contract is None:
        return True
    if not isinstance(contract, dict) or not _is_opt_str(contract.get("question")):
        return False
    pw = contract.get("prior_work")
    if pw is None:
        return True
    if not isinstance(pw, dict):
        return False
    parts = pw.get("parts")
    if parts is None:
        return True
    return isinstance(parts, list) and all(
        isinstance(p, dict)
        and isinstance(p.get("verdict"), str)
        and isinstance(p.get("part"), str)
        and (p.get("entries") is None or _is_str_list(p.get("entries")))
        for p in parts
    )


def _is_valid_candidate_record(obj: object) -> bool:
    if not isinstance(obj, dict):
        return False
    findings, cset = obj.get("findings"), obj.get("set")
    if not isinstance(findings, list) or not isinstance(cset, dict):
        return False
    if not all(
        isinstance(f, dict)
        and isinstance(f.get("candidate"), str)
        and isinstance(f.get("code"), str)
        for f in findings
    ):
        return False
    cands = cset.get("candidates")
    if not isinstance(cands, list):
        return False
    for c in cands:
        if not isinstance(c, dict):
            return False
        rank = c.get("rank")
        ok_rank = rank is None or (isinstance(rank, int) and not isinstance(rank, bool))
        if not (
            ok_rank
            and all(
                isinstance(c.get(k), str) for k in ("id", "status", "basis", "question", "note")
            )
            and _is_str_list(c.get("grew_from"))
            and _is_str_list(c.get("sources"))
        ):
            return False
    return True


def _read_jsonl(path: Path, validator: Any) -> tuple[list[dict[str, Any]], int]:
    try:
        if not path.is_file():
            return [], 0
        raw_lines = path.read_bytes().splitlines()
    except OSError:
        return [], 1
    out: list[dict[str, Any]] = []
    skipped = 0
    for raw in raw_lines:
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
            skipped += 1
            continue
        if validator(obj):
            out.append(obj)
        else:
            skipped += 1
    return out, skipped


def _escape(value: object) -> str:
    return html.escape(str(value))


def _render_table(head: Sequence[str], rows: Sequence[_Row]) -> str:
    header = "".join(f"<th>{_escape(item)}</th>" for item in head)
    body = "".join(
        "<tr>" + "".join(f"<td class='{css}'>{_escape(val)}</td>" for val, css in row) + "</tr>"
        for row in rows
    )
    return f"<table><tr>{header}</tr>{body}</table>"


def _format_prior_parts(contract: dict[str, Any]) -> str:
    parts = (contract.get("prior_work") or {}).get("parts") or []
    if contract.get("synthetic") and not parts:
        return "synthetic, no search required"
    formatted: list[str] = []
    for item in parts:
        entries = item.get("entries") or []
        suffix = f" [{', '.join(entries)}]" if entries else ""
        formatted.append(f"{item['verdict']}: {item['part']}{suffix}")
    return "; ".join(formatted) or "none"


def _collect_ledger(
    study: str,
    ledger: list[dict[str, Any]],
    prior: Counter[str],
    questions: list[tuple[str, str, str]],
) -> None:
    for entry in ledger:
        contract = (
            (entry.get("payload") or {}).get("contract")
            if entry.get("kind") == "declare"
            else None
        )
        if not contract:
            continue
        parts = (contract.get("prior_work") or {}).get("parts") or []
        for item in parts:
            prior[item["verdict"]] += 1
        questions.append((study, contract.get("question", ""), _format_prior_parts(contract)))


def _collect_candidates(
    study: str,
    records: list[dict[str, Any]],
    summary: _Summary,
) -> None:
    for record in records:
        per_candidate = Counter(finding["candidate"] for finding in record["findings"])
        for cand in record["set"]["candidates"]:
            rank = cand["rank"] if cand["rank"] is not None else 99
            summary.candidates.append(
                _CandidateRow(
                    study=study,
                    rank=rank,
                    status=cand["status"],
                    basis=cand["basis"],
                    question=cand["question"],
                    grew_from=", ".join(cand["grew_from"]),
                    sources=", ".join(cand["sources"]),
                    note=cand["note"],
                    findings_count=per_candidate[cand["id"]],
                )
            )
            summary.cand_status[cand["status"]] += 1
            summary.cand_basis[cand["basis"]] += 1
        for finding in record["findings"]:
            summary.cand_findings[finding["code"]] += 1


def _build_study_row(
    name: str,
    attempts: list[dict[str, Any]],
    ledger: list[dict[str, Any]],
    skipped: int,
) -> _StudyRow:
    last = attempts[-1] if attempts else None
    verdicts = [a["verdict"] for a in attempts if a["step"] == "evaluate" and a["verdict"]]
    furthest = max(
        (
            STEPS.index(a["step"])
            for a in attempts
            if a["result"] != "refused" and a["step"] in STEPS
        ),
        default=-1,
    )
    last_at = ((last or {}).get("at") or "")[:19].replace("T", " ")
    return _StudyRow(
        name=name,
        steps_tried=len(attempts),
        refused=sum(a["result"] == "refused" for a in attempts),
        flagged=sum(a["result"] == "flagged" for a in attempts),
        furthest=STEPS[furthest] if furthest >= 0 else "none",
        verdicts=", ".join(verdicts) or "none yet",
        looks=sum(entry.get("kind") == "look" for entry in ledger),
        last_activity=last_at,
        last_attempt=last,
        skipped=skipped,
    )


def _summarize(workspaces: Sequence[Path]) -> _Summary:
    summary = _Summary(
        studies=[],
        attempts=[],
        prior=Counter(),
        questions=[],
        candidates=[],
        cand_status=Counter(),
        cand_basis=Counter(),
        cand_findings=Counter(),
        reached=[0] * len(STEPS),
    )
    for workspace in workspaces:
        attempts, skip_a = _read_jsonl(workspace / "attempts.jsonl", _is_valid_attempt)
        ledger, skip_l = _read_jsonl(workspace / "ledger.jsonl", _is_valid_ledger_entry)
        cands, skip_c = _read_jsonl(workspace / "candidates.jsonl", _is_valid_candidate_record)
        summary.attempts.extend((workspace.name, item) for item in attempts)
        _collect_ledger(workspace.name, ledger, summary.prior, summary.questions)
        _collect_candidates(workspace.name, cands, summary)
        summary.studies.append(
            _build_study_row(workspace.name, attempts, ledger, skip_a + skip_l + skip_c)
        )
        for index, step in enumerate(STEPS):
            if any(a["step"] == step and a["result"] != "refused" for a in attempts):
                summary.reached[index] += 1
    return summary


def _render_candidates_section(summary: _Summary) -> str:
    heading = "<h2>Candidate questions</h2>"
    if not summary.candidates:
        return heading + "<p class=sub>No candidate list proposed yet.</p>"
    findings_text = (
        ", ".join(f"{k} {v}" for k, v in sorted(summary.cand_findings.items())) or "none"
    )
    counts_table = _render_table(
        [
            "Proposed",
            "Survivors",
            "Replications",
            "Dropped",
            "Grown from a gap",
            "From a contradiction",
            "From a narrow-scope claim",
            "Other",
            "Grounding findings",
        ],
        [
            [
                (len(summary.candidates), "n"),
                (summary.cand_status["survivor"], "n"),
                (summary.cand_status["replication"], "n"),
                (summary.cand_status["dropped"], "n"),
                (summary.cand_basis["gap"], "n"),
                (summary.cand_basis["contradiction"], "n"),
                (summary.cand_basis["narrow_scope"], "n"),
                (summary.cand_basis["other"], "n"),
                (findings_text, ""),
            ]
        ],
    )
    detail_rows: list[_Row] = [
        [
            (cand.study, ""),
            ("" if cand.rank == 99 else cand.rank, "n"),
            (cand.status, ""),
            (cand.basis, ""),
            (cand.question[:220], ""),
            (cand.grew_from, "m"),
            (cand.sources, "m"),
            (cand.note[:160], ""),
            (cand.findings_count or "", "bad"),
        ]
        for cand in sorted(summary.candidates, key=lambda c: (c.study, c.rank))
    ]
    detail_table = _render_table(
        ["Study", "Rank", "Status", "Basis", "Question", "Grew from", "Data", "Note", "Findings"],
        detail_rows,
    )
    return heading + counts_table + detail_table


def _render_prior_section(summary: _Summary) -> str:
    heading = "<h2>Was the question already answered in print?</h2>"
    if summary.prior:
        prior_body = _render_table(
            ["Prior-work verdict", "Question parts"],
            [[(key, ""), (count, "n")] for key, count in summary.prior.most_common()],
        )
    else:
        prior_body = "<p class=sub>No declared question carries a prior-work search yet.</p>"
    if summary.questions:
        question_body = _render_table(
            ["Study", "Question", "Parts and verdicts (register entries cited)"],
            [
                [(study, ""), (question[:200], ""), (parts[:400], "m")]
                for study, question, parts in summary.questions
            ],
        )
    else:
        question_body = ""
    return heading + prior_body + question_body


def _render_steps_section(
    summary: _Summary,
    by_step: dict[str, Counter[str]],
    seconds_by_step: Counter[str],
) -> str:
    rows: list[_Row] = [
        [
            (step, ""),
            (reached, "n"),
            (by_step[step]["ok"], "n"),
            (by_step[step]["flagged"] or "", "warn"),
            (by_step[step]["refused"] or "", "bad"),
            (f"{seconds_by_step[step]:.1f}", "n"),
        ]
        for step, reached in zip(STEPS, summary.reached, strict=True)
    ]
    return "<h2>Where studies get to</h2>" + _render_table(
        ["Step", "Studies that got through it", "Passed", "Flagged", "Refused", "Seconds in step"],
        rows,
    )


def _render_refusals_section(refusals: Counter[tuple[str, str, str]]) -> str:
    heading = "<h2>Why steps were refused</h2>"
    if not refusals:
        return heading + "<p class=sub>No refusals recorded.</p>"
    rows: list[_Row] = [
        [(step, ""), (err, ""), (msg, "m"), (count, "n")]
        for (step, err, msg), count in refusals.most_common(25)
    ]
    return heading + _render_table(["Step", "Reason", "Message", "Times"], rows)


def _render_failed_section(failed: Counter[str]) -> str:
    heading = "<h2>Checks that failed</h2>"
    if not failed:
        return heading + "<p class=sub>No failed checks recorded.</p>"
    rows: list[_Row] = [
        [(check, ""), (count, "n")] for check, count in failed.most_common(25)
    ]
    return heading + _render_table(["Check", "Times"], rows)


def _render_verdicts_section(verdicts: Counter[str]) -> str:
    heading = "<h2>Verdicts</h2>"
    if not verdicts:
        return heading + "<p class=sub>No evaluation yet.</p>"
    rows: list[_Row] = [
        [(verdict, ""), (count, "n")] for verdict, count in verdicts.most_common()
    ]
    return heading + _render_table(["Verdict", "Evaluations"], rows)


def _render_studies_section(studies: Sequence[_StudyRow]) -> str:
    rows: list[_Row] = [
        [
            (study.name, ""),
            (study.steps_tried, "n"),
            (study.refused or "", "bad"),
            (study.flagged or "", "warn"),
            (study.furthest, ""),
            (study.verdicts, ""),
            (study.looks, "n"),
            (study.last_activity, ""),
            (
                f"{study.last_attempt['step']}: {study.last_attempt['result']}"
                if study.last_attempt
                else "",
                "",
            ),
        ]
        for study in sorted(studies, key=lambda s: s.last_activity, reverse=True)
    ]
    skipped_notes = "".join(
        f"<p class=sub>{_escape(s.name)}: {s.skipped} unreadable line(s) skipped.</p>"
        for s in studies
        if s.skipped > 0
    )
    return "<h2>Studies</h2>" + _render_table(
        [
            "Study",
            "Steps tried",
            "Refused",
            "Flagged",
            "Furthest step",
            "Verdicts",
            "Looks in ledger",
            "Last activity (UTC)",
            "Last step",
        ],
        rows,
    ) + skipped_notes


def build_page(
    workspaces: Sequence[Path],
    refresh: float = 0,
    now: datetime | None = None,
) -> str:
    """Render the operator telemetry HTML page for the given workspace directories."""
    summary = _summarize(workspaces)
    by_step: dict[str, Counter[str]] = {step: Counter() for step in STEPS}
    seconds_by_step: Counter[str] = Counter()
    for _, attempt in summary.attempts:
        by_step.setdefault(attempt["step"], Counter())[attempt["result"]] += 1
        seconds_by_step[attempt["step"]] += attempt["seconds"]
    refusals = Counter(
        (attempt["step"], attempt["error"], (attempt["message"] or "")[:110])
        for _, attempt in summary.attempts
        if attempt["result"] == "refused"
    )
    failed = Counter(
        check for _, attempt in summary.attempts for check in attempt["failed_checks"]
    )
    verdicts = Counter(
        attempt["verdict"]
        for _, attempt in summary.attempts
        if attempt["step"] == "evaluate" and attempt["verdict"]
    )
    timestamp = (now if now is not None else datetime.now(UTC)).astimezone(UTC)
    stamp = timestamp.strftime("%Y-%m-%d %H:%M:%S")
    refresh_tag = f"<meta http-equiv=refresh content={int(refresh)}>" if refresh else ""
    head = f"<!doctype html><meta charset=utf-8><title>Agent runs</title>{refresh_tag}{_STYLE}"
    header = (
        f"<h1>Agent runs</h1><p class=sub>{len(workspaces)} studies, written {stamp} UTC. "
        "Source: each study's attempts log (advisory) and ledger.</p>"
    )
    tile_items = (
        ("steps tried", len(summary.attempts)),
        ("refused", sum(a["result"] == "refused" for _, a in summary.attempts)),
        ("flagged", sum(a["result"] == "flagged" for _, a in summary.attempts)),
        ("studies with a verdict", sum(1 for s in summary.studies if s.verdicts != "none yet")),
    )
    tiles = (
        "<div class=tiles>"
        + "".join(
            f"<div class=tile><b>{val}</b>{_escape(label)}</div>" for label, val in tile_items
        )
        + "</div>"
    )
    parts = [
        head,
        header,
        tiles,
        _render_candidates_section(summary),
        _render_prior_section(summary),
        _render_steps_section(summary, by_step, seconds_by_step),
        _render_refusals_section(refusals),
        _render_failed_section(failed),
        _render_verdicts_section(verdicts),
        _render_studies_section(summary.studies),
    ]
    return "\n".join(parts)


def _parse_args(argv: Sequence[str]) -> tuple[Path, list[Path], float]:
    args = list(argv)
    watch = 0.0
    if "--watch" in args:
        idx = args.index("--watch")
        watch = float(args[idx + 1])
        args = args[:idx] + args[idx + 2 :]
    return Path(args[0]), [Path(item) for item in args[1:]], watch


def main(argv: Sequence[str] | None = None) -> None:
    """Write the telemetry page once, or repeatedly when --watch SECONDS is set."""
    out_path, workspaces, watch = _parse_args(sys.argv[1:] if argv is None else argv)
    while True:
        out_path.write_text(build_page(workspaces, watch), encoding="utf-8")
        if not watch:
            break
        time.sleep(watch)


if __name__ == "__main__":
    main()
