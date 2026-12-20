"""Tests for the standalone operator telemetry HTML page script (rule R12)."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[1]
TOOL_PATH = REPO / "tools" / "telemetry_page.py"
REF_PATH = REPO / "tests" / "fixtures" / "reference_telemetry_page.py"
FIXED_NOW = datetime(2026, 12, 19, 10, 30, 45, tzinfo=UTC)

SECTION_HEADINGS = [
    "<h2>Candidate questions</h2>",
    "<h2>Was the question already answered in print?</h2>",
    "<h2>Where studies get to</h2>",
    "<h2>Why steps were refused</h2>",
    "<h2>Checks that failed</h2>",
    "<h2>Verdicts</h2>",
    "<h2>Studies</h2>",
]


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    text = "\n".join(json.dumps(row) for row in rows) + "\n"
    path.write_text(text, encoding="utf-8")


def _make_workspaces(tmp_path: Path) -> tuple[Path, Path]:
    full = tmp_path / "study_full"
    full.mkdir()
    _write_jsonl(
        full / "attempts.jsonl",
        [
            {
                "step": "declare",
                "result": "ok",
                "seconds": 0.25,
                "error": None,
                "message": None,
                "failed_checks": [],
                "verdict": None,
                "at": "2026-12-19T09:00:00Z",
            },
            {
                "step": "check_fit",
                "result": "refused",
                "seconds": 0.5,
                "error": "ValueError",
                "message": "bad <plan> & input",
                "failed_checks": [],
                "verdict": None,
                "at": "2026-12-19T09:01:00Z",
            },
            {
                "step": "check_run",
                "result": "flagged",
                "seconds": 1.25,
                "error": None,
                "message": None,
                "failed_checks": ["time.asof", "fit.licence"],
                "verdict": None,
                "at": "2026-12-19T09:02:00Z",
            },
            {
                "step": "evaluate",
                "result": "ok",
                "seconds": 2.0,
                "error": None,
                "message": None,
                "failed_checks": [],
                "verdict": "INCONCLUSIVE",
                "at": "2026-12-19T09:03:00Z",
            },
        ],
    )
    _write_jsonl(
        full / "ledger.jsonl",
        [
            {
                "kind": "declare",
                "payload": {
                    "contract": {
                        "question": "Does wind < 20 & humidity matter?",
                        "synthetic": False,
                        "prior_work": {
                            "parts": [
                                {
                                    "verdict": "known",
                                    "part": "wind effect < threshold",
                                    "entries": ["e-1", "e-2"],
                                },
                                {
                                    "verdict": "not_found",
                                    "part": "humidity interaction & lag",
                                    "entries": [],
                                },
                            ]
                        },
                    }
                },
            },
            {"kind": "look", "payload": {}},
        ],
    )
    _write_jsonl(
        full / "candidates.jsonl",
        [
            {
                "set": {
                    "candidates": [
                        {
                            "id": "c1",
                            "rank": 1,
                            "status": "survivor",
                            "basis": "gap",
                            "question": "Is fuel < dry & windy worse?",
                            "grew_from": ["e-1"],
                            "sources": ["era5", "hrrr"],
                            "note": "Primary candidate",
                        },
                        {
                            "id": "c2",
                            "rank": None,
                            "status": "dropped",
                            "basis": "contradiction",
                            "question": "Unranked dropped question",
                            "grew_from": [],
                            "sources": ["gfs"],
                            "note": "Out of scope",
                        },
                    ]
                },
                "findings": [
                    {"candidate": "c1", "code": "missing_source"},
                    {"candidate": "c1", "code": "missing_source"},
                    {"candidate": "c2", "code": "duplicate_basis"},
                ],
            }
        ],
    )
    empty = tmp_path / "study_empty"
    empty.mkdir()
    return full, empty


def _fixed_datetime_class(fixed: datetime) -> type[datetime]:
    class _FixedDatetime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:
            return fixed if tz is None else fixed.astimezone(tz)

    return _FixedDatetime


def _strip_timestamp(page_html: str) -> str:
    return re.sub(
        r"written \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} UTC",
        "written <TIMESTAMP> UTC",
        page_html,
    )


def test_sections_counts_and_escaping(tmp_path: Path) -> None:
    """R12: page renders every section heading, tile and table counts, and HTML-escapes text."""
    tool = _load_module("telemetry_page_tool", TOOL_PATH)
    full, empty = _make_workspaces(tmp_path)
    html_text = tool.build_page([full, empty], refresh=0, now=FIXED_NOW)

    for heading in SECTION_HEADINGS:
        assert heading in html_text

    assert "2 studies, written 2026-12-19 10:30:45 UTC." in html_text
    assert "<div class=tile><b>4</b>steps tried</div>" in html_text
    assert "<div class=tile><b>1</b>refused</div>" in html_text
    assert "<div class=tile><b>1</b>flagged</div>" in html_text
    assert "<div class=tile><b>1</b>studies with a verdict</div>" in html_text

    # Candidate counts table and grounding findings.
    assert (
        "<td class='n'>2</td><td class='n'>1</td><td class='n'>0</td><td class='n'>1</td>"
        in html_text
    )
    assert "duplicate_basis 1, missing_source 2" in html_text
    assert "<td class='bad'>2</td>" in html_text
    assert "<td class='bad'>1</td>" in html_text

    # Escaping of '<' and '&' in candidate question, ledger question, and refusal message.
    assert "Is fuel &lt; dry &amp; windy worse?" in html_text
    assert "Does wind &lt; 20 &amp; humidity matter?" in html_text
    assert "bad &lt;plan&gt; &amp; input" in html_text
    assert "Is fuel < dry & windy worse?" not in html_text
    assert "Does wind < 20 & humidity matter?" not in html_text

    # Study table values for both populated and empty workspaces.
    assert "<td class=''>study_full</td><td class='n'>4</td>" in html_text
    assert "<td class=''>INCONCLUSIVE</td><td class='n'>1</td>" in html_text
    assert "<td class=''>study_empty</td><td class='n'>0</td>" in html_text
    assert "<td class=''>none yet</td><td class='n'>0</td>" in html_text
    assert "<td class=''>evaluate: ok</td>" in html_text


def test_empty_workspace_shows_none_yet_sentences(tmp_path: Path) -> None:
    """R12: empty workspace shows the expected empty-state sentences for every section."""
    tool = _load_module("telemetry_page_tool", TOOL_PATH)
    empty = tmp_path / "only_empty"
    empty.mkdir()
    html_text = tool.build_page([empty], refresh=0, now=FIXED_NOW)

    assert "1 studies, written 2026-12-19 10:30:45 UTC." in html_text
    assert "<p class=sub>No candidate list proposed yet.</p>" in html_text
    assert "<p class=sub>No declared question carries a prior-work search yet.</p>" in html_text
    assert "<p class=sub>No refusals recorded.</p>" in html_text
    assert "<p class=sub>No failed checks recorded.</p>" in html_text
    assert "<p class=sub>No evaluation yet.</p>" in html_text
    assert "<div class=tile><b>0</b>steps tried</div>" in html_text


def test_refresh_tag_only_with_watch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """R12: refresh meta tag is omitted normally and emitted with the requested --watch seconds."""
    tool = _load_module("telemetry_page_watch", TOOL_PATH)
    full, empty = _make_workspaces(tmp_path)
    out_plain = tmp_path / "plain.html"
    out_watch = tmp_path / "watch.html"

    tool.main([str(out_plain), str(full), str(empty)])
    assert "<meta http-equiv=refresh" not in out_plain.read_text(encoding="utf-8")

    slept: list[float] = []

    class _StopWatch(BaseException):
        pass

    def _fake_sleep(seconds: float) -> None:
        slept.append(seconds)
        raise _StopWatch

    monkeypatch.setattr(tool.time, "sleep", _fake_sleep)
    with pytest.raises(_StopWatch):
        tool.main([str(out_watch), str(full), str(empty), "--watch", "7"])

    assert slept == [7.0]
    assert "<meta http-equiv=refresh content=7>" in out_watch.read_text(encoding="utf-8")


def test_matches_reference_bytes_for_fixed_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R12: new script matches the reference copy byte for byte at the same fixed timestamp."""
    tool = _load_module("telemetry_page_cmp", TOOL_PATH)
    ref = _load_module("reference_telemetry_page_cmp", REF_PATH)
    full, empty = _make_workspaces(tmp_path)
    monkeypatch.setattr(ref, "datetime", _fixed_datetime_class(FIXED_NOW))

    for refresh in (0, 5):
        ref_html = ref.page([full, empty], refresh)
        new_html = tool.build_page([full, empty], refresh=refresh, now=FIXED_NOW)
        assert new_html.encode("utf-8") == ref_html.encode("utf-8")


def test_standalone_isolated_cli_matches_reference(tmp_path: Path) -> None:
    """R12: running tools/telemetry_page.py under python -I matches reference output bytes."""
    full, empty = _make_workspaces(tmp_path)
    ref_out = tmp_path / "ref.html"
    new_out = tmp_path / "new.html"

    ref_run = subprocess.run(
        [sys.executable, "-I", str(REF_PATH), str(ref_out), str(full), str(empty)],
        check=True,
        capture_output=True,
        text=True,
    )
    new_run = subprocess.run(
        [sys.executable, "-I", str(TOOL_PATH), str(new_out), str(full), str(empty)],
        check=True,
        capture_output=True,
        text=True,
    )

    assert ref_run.returncode == 0
    assert new_run.returncode == 0
    assert _strip_timestamp(new_out.read_text(encoding="utf-8")).encode("utf-8") == (
        _strip_timestamp(ref_out.read_text(encoding="utf-8")).encode("utf-8")
    )


def test_escapes_all_cells_skips_unreadable_lines_and_watch_survives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R12: every cell is escaped, bad lines are skipped with count, and --watch continues."""
    tool = _load_module("telemetry_page_hardening", TOOL_PATH)
    ws = tmp_path / "dirty"
    ws.mkdir()
    (ws / "attempts.jsonl").write_bytes(
        b'not json\n'
        b'\xff\xfe\n'
        b'{"step":"declare","result":"ok","seconds":"bad","failed_checks":[]}\n'
        b'{"step":"declare","result":"ok","seconds":0.1,"failed_checks":[]}\n'
    )
    (ws / "ledger.jsonl").write_text('{"kind": 123}\n[]\n', encoding="utf-8")
    (ws / "candidates.jsonl").write_text('{"bad": true}\n', encoding="utf-8")

    # Direct escaping check for non-string cell values passed to _render_table
    tbl = tool._render_table(["Col"], [[("<script>x</script>", "")]])
    assert "&lt;script&gt;x&lt;/script&gt;" in tbl
    assert "<script>" not in tbl

    page_html = tool.build_page([ws], refresh=0, now=FIXED_NOW)
    assert "dirty: 6 unreadable line(s) skipped." in page_html

    out_watch = tmp_path / "watch_dirty.html"
    calls = 0

    class _Done(BaseException):
        pass

    def _sleep(_sec: float) -> None:
        nonlocal calls
        calls += 1
        if calls >= 2:
            raise _Done

    monkeypatch.setattr(tool.time, "sleep", _sleep)
    with pytest.raises(_Done):
        tool.main([str(out_watch), str(ws), "--watch", "1"])
    assert calls == 2
    assert "6 unreadable line(s) skipped." in out_watch.read_text(encoding="utf-8")
