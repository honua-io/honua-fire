"""Tests for candidate questions, entry_type, propose, and sources (rule R1)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from honua_fire.candidates import (
    CANDIDATES_NAME,
    CANDIDATES_SCHEMA,
    Candidate,
    CandidateFinding,
    CandidateSet,
    append_candidates,
    check_candidates,
    load_candidates,
    propose,
    read_candidates,
)
from honua_fire.cli import main as cli_main
from honua_fire.contract import canonical_json
from honua_fire.priorwork import PriorPart, PriorWork, SearchRecord, entry_type, register_digest
from honua_fire.sources import load_source_cards
from honua_fire.telemetry import read_attempts
from honua_fire.workspace import open_workspace

REG = Path(__file__).parent / "standard" / "register_example"
CLAIM_ID = "fuel-moisture/model-bias/afternoon-wet-bias-example-1977"
GAP_ID = "fuel-moisture/gaps/example-2017-not-opened"
SRC_ID = "sources/example-1977"
_T1 = datetime(2026, 12, 19, 12, 0, 0, tzinfo=UTC)
_T2 = datetime(2026, 12, 19, 12, 0, 2, tzinfo=UTC)


def _pw(verdict: str = "not_found", entries: tuple[str, ...] = (), note: str = "") -> PriorWork:
    return PriorWork(
        register_digest=register_digest(REG),
        register_version=2,
        parts=(PriorPart(part="main effect", verdict=verdict, entries=entries, note=note),),
        search=SearchRecord(
            searched_at="2026-12-19",
            queries=("ten-hour fuel moisture radiation",),
            searched_by="agent:reader",
        ),
    )


def _cand(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "gap-radiation",
        "question": "Does radiation adjustment reduce afternoon fuel moisture error?",
        "basis": "gap",
        "grew_from": (GAP_ID,),
        "sources": ("hrrr",),
        "truth": "RAWS station observations",
        "prior_work": _pw(),
        "status": "survivor",
        "rank": 1,
        "referee": "agent:sceptic",
        "note": "",
    }
    base.update(overrides)
    return base


def _cset(candidates: tuple[Candidate, ...], **overrides: Any) -> CandidateSet:
    base: dict[str, Any] = {
        "schema_version": CANDIDATES_SCHEMA,
        "proposed_at": "2026-12-19",
        "proposed_by": "agent:reader",
        "candidates": candidates,
    }
    base.update(overrides)
    return CandidateSet(**base)


def _three_valid() -> CandidateSet:
    survivor = Candidate(**_cand())
    replication = Candidate(
        **_cand(
            id="rep-wet-bias",
            question="Does the uncorrected time-lag model still read wet in the afternoon?",
            basis="narrow_scope",
            grew_from=(CLAIM_ID,),
            prior_work=_pw("known", (CLAIM_ID,)),
            status="replication",
            rank=None,
            referee="",
        )
    )
    dropped = Candidate(
        **_cand(
            id="drop-other",
            question="Does wind speed alter stick equilibrium moisture indoors?",
            basis="other",
            grew_from=(),
            status="dropped",
            rank=None,
            referee="",
            note="Out of scope for wildland fire observations.",
        )
    )
    return _cset((survivor, replication, dropped))


def _write_policy(path: Path, register_dir: str | None) -> Path:
    data: dict[str, Any] = {
        "licences_allowed": ["us-public-domain", "cc0-1.0"],
        "network_hosts": [],
        "spend_cap_usd": 0.0,
    }
    if register_dir is not None:
        data["register_dir"] = register_dir
    path.write_text(canonical_json(data), encoding="utf-8")
    return path


def _make_clock(*times: datetime) -> Any:
    it = iter(times)
    return lambda: next(it)


def test_entry_type_claim_gap_source_missing_and_escape(tmp_path: Path) -> None:
    """R1: entry_type classifies claim, gap, source, missing, escape, and bad entries."""
    assert entry_type(REG, CLAIM_ID) == "Published Claim"
    assert entry_type(REG, GAP_ID) == "Search Gap"
    assert entry_type(REG, SRC_ID) == "Source"
    assert entry_type(REG, "fuel-moisture/gaps/missing-entry") is None
    assert entry_type(REG, "../../etc/passwd") is None
    assert entry_type(REG, "not-an-entry") is None
    assert entry_type(REG, 123) is None  # type: ignore[arg-type]
    outside = tmp_path / "outside.md"
    outside.write_text("---\ntype: Published Claim\n---\n", encoding="utf-8")
    reg = tmp_path / "reg"
    (reg / "topic").mkdir(parents=True)
    (reg / "topic" / "linked-out.md").symlink_to(outside)
    assert entry_type(reg, "topic/linked-out") is None
    bad_fm = reg / "topic" / "non-text-type.md"
    bad_fm.write_text("---\ntype: 42\n---\n", encoding="utf-8")
    assert entry_type(reg, "topic/non-text-type") is None
    assert entry_type(tmp_path / "absent", CLAIM_ID) is None
    with pytest.raises(ValueError):
        entry_type("not-a-path", CLAIM_ID)  # type: ignore[arg-type]


def test_candidate_bad_id_refused() -> None:
    """R1: Candidate refuses id outside lower-case hyphenated pattern."""
    with pytest.raises(ValueError):
        Candidate(**_cand(id="Bad_ID"))


def test_candidate_too_long_id_refused() -> None:
    """R1: Candidate refuses id longer than 64 characters."""
    with pytest.raises(ValueError):
        Candidate(**_cand(id="a" * 65))


def test_candidate_blank_question_refused() -> None:
    """R1: Candidate refuses blank question text."""
    with pytest.raises(ValueError):
        Candidate(**_cand(question="   "))


def test_candidate_too_long_question_refused() -> None:
    """R1: Candidate refuses question longer than 600 characters."""
    with pytest.raises(ValueError):
        Candidate(**_cand(question="q" * 601))


def test_candidate_bad_basis_refused() -> None:
    """R1: Candidate refuses basis outside BASES."""
    with pytest.raises(ValueError):
        Candidate(**_cand(basis="guess"))


def test_candidate_bad_grew_from_id_refused() -> None:
    """R1: Candidate refuses grew_from with invalid entry id."""
    with pytest.raises(ValueError):
        Candidate(**_cand(grew_from=("bad",)))


def test_candidate_repeated_grew_from_refused() -> None:
    """R1: Candidate refuses duplicate grew_from entry ids."""
    with pytest.raises(ValueError):
        Candidate(**_cand(grew_from=(GAP_ID, GAP_ID)))


def test_candidate_empty_grew_from_unless_other_refused() -> None:
    """R1: Candidate refuses empty grew_from when basis is not other."""
    with pytest.raises(ValueError):
        Candidate(**_cand(basis="gap", grew_from=()))


def test_candidate_empty_sources_refused() -> None:
    """R1: Candidate refuses empty sources tuple."""
    with pytest.raises(ValueError):
        Candidate(**_cand(sources=()))


def test_candidate_repeated_sources_refused() -> None:
    """R1: Candidate refuses repeated source card ids."""
    with pytest.raises(ValueError):
        Candidate(**_cand(sources=("hrrr", "hrrr")))


def test_candidate_blank_source_refused() -> None:
    """R1: Candidate refuses blank source card id."""
    with pytest.raises(ValueError):
        Candidate(**_cand(sources=("  ",)))


def test_candidate_blank_truth_refused() -> None:
    """R1: Candidate refuses blank truth description."""
    with pytest.raises(ValueError):
        Candidate(**_cand(truth=" "))


def test_candidate_bad_status_refused() -> None:
    """R1: Candidate refuses status outside STATUSES."""
    with pytest.raises(ValueError):
        Candidate(**_cand(status="accepted"))


def test_candidate_bool_rank_refused() -> None:
    """R1: Candidate refuses boolean rank value."""
    with pytest.raises(ValueError):
        Candidate(**_cand(rank=True))


def test_candidate_rank_below_one_refused() -> None:
    """R1: Candidate refuses rank below one."""
    with pytest.raises(ValueError):
        Candidate(**_cand(rank=0))


def test_candidate_survivor_without_rank_refused() -> None:
    """R1: Candidate refuses survivor without a rank."""
    with pytest.raises(ValueError):
        Candidate(**_cand(status="survivor", rank=None))


def test_candidate_non_survivor_with_rank_refused() -> None:
    """R1: Candidate refuses non-survivor carrying a rank."""
    with pytest.raises(ValueError):
        Candidate(**_cand(status="dropped", rank=1, note="not needed"))


def test_candidate_survivor_blank_referee_refused() -> None:
    """R1: Candidate refuses survivor with blank referee."""
    with pytest.raises(ValueError):
        Candidate(**_cand(status="survivor", referee="  "))


def test_candidate_dropped_blank_note_refused() -> None:
    """R1: Candidate refuses dropped candidate with blank note."""
    with pytest.raises(ValueError):
        Candidate(**_cand(status="dropped", rank=None, referee="", note=" "))


def test_candidate_other_basis_blank_note_refused() -> None:
    """R1: Candidate refuses basis other with blank note."""
    with pytest.raises(ValueError):
        Candidate(**_cand(basis="other", grew_from=(), note=" "))


def test_candidate_survivor_with_known_part_refused() -> None:
    """R1: Candidate refuses survivor whose prior_work contains a known part."""
    with pytest.raises(ValueError):
        Candidate(**_cand(status="survivor", prior_work=_pw("known", (CLAIM_ID,))))


def test_candidate_replication_without_known_part_refused() -> None:
    """R1: Candidate refuses replication without any known prior_work part."""
    with pytest.raises(ValueError):
        Candidate(**_cand(status="replication", rank=None, referee="", prior_work=_pw()))


def test_candidate_set_wrong_schema_refused() -> None:
    """R1: CandidateSet refuses unexpected schema version string."""
    with pytest.raises(ValueError):
        _cset((Candidate(**_cand()),), schema_version="honua.fire.candidates.v0")


def test_candidate_set_bad_date_refused() -> None:
    """R1: CandidateSet refuses impossible or malformed proposed_at date."""
    with pytest.raises(ValueError):
        _cset((Candidate(**_cand()),), proposed_at="2026-02-30")
    with pytest.raises(ValueError):
        _cset((Candidate(**_cand()),), proposed_at="20261219")


def test_candidate_set_blank_proposed_by_refused() -> None:
    """R1: CandidateSet refuses blank proposed_by field."""
    with pytest.raises(ValueError):
        _cset((Candidate(**_cand()),), proposed_by="  ")


def test_candidate_set_empty_refused() -> None:
    """R1: CandidateSet refuses empty candidates sequence."""
    with pytest.raises(ValueError):
        _cset(())


def test_candidate_set_repeated_id_refused() -> None:
    """R1: CandidateSet refuses duplicate candidate ids."""
    c1 = Candidate(**_cand(id="same", question="Question one?", rank=1))
    c2 = Candidate(**_cand(id="same", question="Question two?", rank=2))
    with pytest.raises(ValueError):
        _cset((c1, c2))


def test_candidate_set_repeated_question_after_strip_refused() -> None:
    """R1: CandidateSet refuses duplicate questions after stripping whitespace."""
    c1 = Candidate(**_cand(id="one", question="Same question?", rank=1))
    c2 = Candidate(**_cand(id="two", question="  Same question?  ", rank=2))
    with pytest.raises(ValueError):
        _cset((c1, c2))


def test_candidate_set_non_contiguous_ranks_refused() -> None:
    """R1: CandidateSet refuses survivor ranks that are not exactly 1 to N."""
    c1 = Candidate(**_cand(id="one", question="Question one?", rank=1))
    c2 = Candidate(**_cand(id="two", question="Question two?", rank=3))
    with pytest.raises(ValueError):
        _cset((c1, c2))


def test_valid_three_candidates_no_findings() -> None:
    """R1: valid survivor, replication, and dropped set passes with no findings."""
    cs = _three_valid()
    assert check_candidates(cs, REG, load_source_cards().keys()) == ()


def test_finding_prior_work_passed_through() -> None:
    """R1: check_candidates passes through prior-work finding code and message."""
    bad_pw = PriorWork(
        register_digest="0" * 64,
        register_version=2,
        parts=(PriorPart(part="main effect", verdict="not_found"),),
        search=SearchRecord(
            searched_at="2026-12-19",
            queries=("q",),
            searched_by="agent:reader",
        ),
    )
    cs = _cset((Candidate(**_cand(prior_work=bad_pw)),))
    findings = check_candidates(cs, REG, ("hrrr",))
    assert len(findings) == 1
    assert findings[0].candidate == "gap-radiation"
    assert findings[0].code == "P-DIGEST"
    assert findings[0].message.startswith("digest mismatch: ")


def test_finding_c_grew_missing_and_source() -> None:
    """R1: C-GREW fires for missing register entry and for Source entry."""
    missing = "fuel-moisture/gaps/does-not-exist"
    cs_miss = _cset((Candidate(**_cand(basis="other", grew_from=(missing,), note="try")),))
    assert check_candidates(cs_miss, REG, ("hrrr",)) == (
        CandidateFinding(
            candidate="gap-radiation", code="C-GREW", message=f"not a claim or gap: {missing}"
        ),
    )
    cs_src = _cset((Candidate(**_cand(basis="other", grew_from=(SRC_ID,), note="try")),))
    assert check_candidates(cs_src, REG, ("hrrr",)) == (
        CandidateFinding(
            candidate="gap-radiation", code="C-GREW", message=f"not a claim or gap: {SRC_ID}"
        ),
    )


def test_finding_c_basis_for_each_of_three_bases() -> None:
    """R1: C-BASIS fires for gap, narrow_scope, and contradiction when entries lack type."""
    cs_gap = _cset((Candidate(**_cand(basis="gap", grew_from=(CLAIM_ID,))),))
    assert check_candidates(cs_gap, REG, ("hrrr",)) == (
        CandidateFinding(
            candidate="gap-radiation", code="C-BASIS", message="basis gap needs a Search Gap"
        ),
    )
    cs_narrow = _cset((Candidate(**_cand(basis="narrow_scope", grew_from=(GAP_ID,))),))
    assert check_candidates(cs_narrow, REG, ("hrrr",)) == (
        CandidateFinding(
            candidate="gap-radiation",
            code="C-BASIS",
            message="basis narrow_scope needs a Published Claim",
        ),
    )
    cs_contra = _cset((Candidate(**_cand(basis="contradiction", grew_from=(CLAIM_ID,))),))
    assert check_candidates(cs_contra, REG, ("hrrr",)) == (
        CandidateFinding(
            candidate="gap-radiation",
            code="C-BASIS",
            message="basis contradiction needs two Published Claims",
        ),
    )


def test_finding_c_source_missing_card() -> None:
    """R1: C-SOURCE fires when a candidate names an unknown source card."""
    cs = _cset((Candidate(**_cand(sources=("unknown_src",))),))
    assert check_candidates(cs, REG, ("hrrr",)) == (
        CandidateFinding(
            candidate="gap-radiation", code="C-SOURCE", message="no source card: unknown_src"
        ),
    )


def test_findings_order_by_candidate_then_code_and_message() -> None:
    """R1: findings keep candidate order and sort by code then message inside each."""
    c_second = Candidate(
        **{
            **_cand(
                id="z-first",
                question="First candidate in list with multiple findings?",
                basis="gap",
                grew_from=(SRC_ID,),
                sources=("z-src", "a-src"),
                rank=1,
            ),
        }
    )
    c_first = Candidate(
        **{
            **_cand(
                id="a-second",
                question="Second candidate in list with missing source?",
                sources=("missing-src",),
                rank=2,
            ),
        }
    )
    findings = check_candidates(_cset((c_second, c_first)), REG, ("hrrr",))
    assert [(f.candidate, f.code, f.message) for f in findings] == [
        ("z-first", "C-BASIS", "basis gap needs a Search Gap"),
        ("z-first", "C-GREW", f"not a claim or gap: {SRC_ID}"),
        ("z-first", "C-SOURCE", "no source card: a-src"),
        ("z-first", "C-SOURCE", "no source card: z-src"),
        ("a-second", "C-SOURCE", "no source card: missing-src"),
    ]


def test_load_candidates_refuses_bad_json_and_non_object(tmp_path: Path) -> None:
    """R1: load_candidates refuses invalid JSON, non-object JSON, NaN, and non-Path."""
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_candidates(bad)
    arr = tmp_path / "arr.json"
    arr.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        load_candidates(arr)
    nan_file = tmp_path / "nan.json"
    nan_file.write_text('{"x": NaN}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_candidates(nan_file)
    with pytest.raises(ValueError):
        load_candidates("bad.json")  # type: ignore[arg-type]


def test_check_and_append_refuse_wrong_types(tmp_path: Path) -> None:
    """R1: check_candidates, append_candidates, and read_candidates check argument types."""
    cs = _three_valid()
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    ws = open_workspace(ws_dir)
    with pytest.raises(ValueError):
        check_candidates("bad", REG, ("hrrr",))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        check_candidates(cs, "bad", ("hrrr",))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        check_candidates(cs, REG, "hrrr")
    with pytest.raises(ValueError):
        append_candidates("bad", cs, ())  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        append_candidates(ws, "bad", ())  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        append_candidates(ws, cs, "bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        read_candidates("bad")  # type: ignore[arg-type]


def test_append_and_read_candidates_round_trip_and_bad_line(tmp_path: Path) -> None:
    """R1: append_candidates and read_candidates round-trip and refuse bad lines by number."""
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    ws = open_workspace(ws_dir)
    assert read_candidates(ws) == ()
    cs = _three_valid()
    fs = (
        CandidateFinding(candidate="gap-radiation", code="C-SOURCE", message="no source card: x"),
    )
    append_candidates(ws, cs, fs)
    rows = read_candidates(ws)
    assert len(rows) == 1
    assert rows[0] == {
        "set": cs.model_dump(mode="json"),
        "findings": [fs[0].model_dump(mode="json")],
    }
    (ws.root / CANDIDATES_NAME).write_text(
        (ws.root / CANDIDATES_NAME).read_text(encoding="utf-8") + '{"set": {}, "findings": []}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="line 2"):
        read_candidates(ws)
    (ws.root / CANDIDATES_NAME).write_text('{"only": 1}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        read_candidates(ws)


def test_cli_propose_ok_flagged_refused_and_no_register_dir(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R1: CLI propose returns 0/3/1 with matching candidates file and attempts log."""
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    ws = open_workspace(ws_dir)
    pol = _write_policy(tmp_path / "policy.json", str(REG.resolve()))
    pol_no_reg = _write_policy(tmp_path / "policy_no_reg.json", None)

    valid_file = ws_dir / "valid.json"
    valid_file.write_text(canonical_json(_three_valid().model_dump(mode="json")), encoding="utf-8")
    code = cli_main(
        ["--workspace", str(ws_dir), "--policy", str(pol), "propose", "valid.json"],
        clock=_make_clock(_T1, _T2),
    )
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out == {
        "step": "propose",
        "candidates": 3,
        "survivors": 1,
        "replications": 1,
        "dropped": 1,
        "findings": [],
    }
    assert len(read_candidates(ws)) == 1
    assert not ws.ledger_path.exists()
    attempts = read_attempts(ws)
    assert len(attempts) == 1
    assert attempts[0].step == "propose" and attempts[0].result == "ok"

    flagged_cs = _cset((Candidate(**_cand(sources=("missing_card",))),))
    flagged_file = ws_dir / "flagged.json"
    flagged_file.write_text(canonical_json(flagged_cs.model_dump(mode="json")), encoding="utf-8")
    code = cli_main(
        ["--workspace", str(ws_dir), "--policy", str(pol), "propose", "flagged.json"],
        clock=_make_clock(_T1, _T2),
    )
    assert code == 3
    out = json.loads(capsys.readouterr().out)
    assert out["step"] == "propose" and len(out["findings"]) == 1
    assert len(read_candidates(ws)) == 2
    assert not ws.ledger_path.exists()
    attempts = read_attempts(ws)
    assert len(attempts) == 2
    assert attempts[1].result == "flagged" and attempts[1].findings == 1

    bad_file = ws_dir / "bad.json"
    bad_file.write_text(
        canonical_json({**_three_valid().model_dump(mode="json"), "candidates": []}),
        encoding="utf-8",
    )
    code = cli_main(
        ["--workspace", str(ws_dir), "--policy", str(pol), "propose", "bad.json"],
        clock=_make_clock(_T1, _T2),
    )
    assert code == 1
    err = json.loads(capsys.readouterr().err)
    assert err["error"] == "ValidationError"
    assert len(read_candidates(ws)) == 2
    attempts = read_attempts(ws)
    assert len(attempts) == 3 and attempts[2].result == "refused"

    code = cli_main(
        ["--workspace", str(ws_dir), "--policy", str(pol_no_reg), "propose", "valid.json"],
        clock=_make_clock(_T1, _T2),
    )
    assert code == 1
    err = json.loads(capsys.readouterr().err)
    assert err["error"] == "ValueError" and "register_dir" in err["message"]
    assert len(read_candidates(ws)) == 2
    assert read_attempts(ws)[3].result == "refused"


def test_cli_sources_prints_sorted_packaged_cards(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R1: CLI sources prints packaged source cards sorted by id and records ok attempt."""
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    ws = open_workspace(ws_dir)
    code = cli_main(["--workspace", str(ws_dir), "sources"], clock=_make_clock(_T1, _T2))
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    cards = load_source_cards()
    expected_ids = sorted(cards)
    assert out["step"] == "sources"
    assert len(out["sources"]) == 8
    assert [c["id"] for c in out["sources"]] == expected_ids
    assert out["sources"] == [cards[k].model_dump(mode="json") for k in expected_ids]
    attempts = read_attempts(ws)
    assert len(attempts) == 1 and attempts[0].step == "sources" and attempts[0].result == "ok"


@pytest.mark.parametrize(
    "argv",
    [
        ["report", "bundle.firebundle", CANDIDATES_NAME],
        ["canary", "record.json", "truth.parquet", CANDIDATES_NAME],
        ["questions", CANDIDATES_NAME],
        ["anchor", CANDIDATES_NAME],
    ],
)
def test_cli_refuses_out_naming_candidates_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    """R1: CLI refuses OUT naming candidates.jsonl for report, canary, questions, and anchor."""
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    target = ws_dir / CANDIDATES_NAME
    target.write_text("keep\n", encoding="utf-8")
    code = cli_main(["--workspace", str(ws_dir), *argv], clock=_make_clock(_T1, _T2))
    assert code == 1
    err = json.loads(capsys.readouterr().err)
    assert err["error"] == "ValueError"
    assert target.read_text(encoding="utf-8") == "keep\n"


def test_propose_grounded_findings_and_no_register(tmp_path: Path) -> None:
    """R1: candidates.propose handles grounded sets, findings, and missing register_dir."""
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    ws = open_workspace(ws_dir)
    sources = load_source_cards().keys()

    valid_file = ws_dir / "valid.json"
    valid_file.write_text(canonical_json(_three_valid().model_dump(mode="json")), encoding="utf-8")
    payload, findings = propose(ws, "valid.json", REG, sources)
    assert findings == ()
    assert payload == {
        "step": "propose",
        "candidates": 3,
        "survivors": 1,
        "replications": 1,
        "dropped": 1,
        "findings": [],
    }
    assert len(read_candidates(ws)) == 1
    assert read_candidates(ws)[0]["findings"] == []

    flagged_cs = _cset((Candidate(**_cand(sources=("missing_card",))),))
    flagged_file = ws_dir / "flagged.json"
    flagged_file.write_text(canonical_json(flagged_cs.model_dump(mode="json")), encoding="utf-8")
    payload_f, findings_f = propose(ws, "flagged.json", REG, sources)
    assert len(findings_f) == 1
    assert findings_f[0].code == "C-SOURCE"
    assert findings_f[0].candidate == "gap-radiation"
    assert payload_f["findings"] == [findings_f[0].model_dump(mode="json")]
    assert len(read_candidates(ws)) == 2
    assert read_candidates(ws)[1]["findings"] == payload_f["findings"]

    with pytest.raises(ValueError, match="register_dir"):
        propose(ws, "valid.json", None, sources)
    assert len(read_candidates(ws)) == 2
