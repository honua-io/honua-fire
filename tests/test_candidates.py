"""Tests for candidate questions, entry_type, propose, and sources (rule R1)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from honua_fire.candidates import (
    CANDIDATES_NAME,
    CANDIDATES_SCHEMA,
    STUDIES_SCHEMA,
    Candidate,
    CandidateFinding,
    CandidateSet,
    PastStudy,
    StudyIndex,
    append_candidates,
    check_candidates,
    load_candidates,
    load_studies,
    propose,
    read_candidates,
    studies_digest,
)
from honua_fire.cli import main as cli_main
from honua_fire.contract import canonical_json
from honua_fire.policy import Policy, default_policy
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


def _write_policy(
    path: Path, register_dir: str | None, studies_file: str | None = None
) -> Path:
    data: dict[str, Any] = {
        "licences_allowed": ["us-public-domain", "cc0-1.0"],
        "network_hosts": [],
        "spend_cap_usd": 0.0,
    }
    if register_dir is not None:
        data["register_dir"] = register_dir
    if studies_file is not None:
        data["studies_file"] = studies_file
    path.write_text(canonical_json(data), encoding="utf-8")
    return path


def _study(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "past-dfmc-hourly",
        "question": "Does radiation adjustment improve hourly fuel moisture?",
        "finished": "2026-11-01",
        "outcome": "Inconclusive across the scored clusters.",
        "bundle_sha256": None,
    }
    base.update(overrides)
    return base


def _study_index(studies: tuple[PastStudy, ...] = ()) -> StudyIndex:
    return StudyIndex(schema_version=STUDIES_SCHEMA, studies=studies)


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
    """R1: CLI sources prints sorted cards with allowed flag under default and custom policy."""
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    ws = open_workspace(ws_dir)
    code = cli_main(["--workspace", str(ws_dir), "sources"], clock=_make_clock(_T1, _T2))
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    cards = load_source_cards()
    expected_ids = sorted(cards)
    allowed_default = set(default_policy().licences_allowed)
    assert out["step"] == "sources"
    assert len(out["sources"]) == 9
    assert [c["id"] for c in out["sources"]] == expected_ids
    assert out["sources"] == [
        {**cards[k].model_dump(mode="json"), "allowed": cards[k].licence in allowed_default}
        for k in expected_ids
    ]
    attempts = read_attempts(ws)
    assert len(attempts) == 1 and attempts[0].step == "sources" and attempts[0].result == "ok"

    pol_path = tmp_path / "pol_sources.json"
    pol_path.write_text(
        canonical_json({"licences_allowed": ["cc-by-4.0"], "network_hosts": [],
                        "spend_cap_usd": 0.0}),
        encoding="utf-8",
    )
    code_p = cli_main(
        ["--workspace", str(ws_dir), "--policy", str(pol_path), "sources"],
        clock=_make_clock(_T1, _T2),
    )
    assert code_p == 0
    out_p = json.loads(capsys.readouterr().out)
    assert out_p["sources"] == [
        {**cards[k].model_dump(mode="json"), "allowed": cards[k].licence == "cc-by-4.0"}
        for k in expected_ids
    ]
    assert any(c["allowed"] is True for c in out_p["sources"])
    assert any(c["allowed"] is False for c in out_p["sources"])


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


def test_policy_studies_file_default_and_refusals() -> None:
    """R1: Policy defaults studies_file to None and refuses blank or relative paths."""
    assert default_policy().studies_file is None
    for bad in ("", "   ", "studies.json", "./studies.json"):
        with pytest.raises(ValueError):
            Policy(licences_allowed=(), network_hosts=(), spend_cap_usd=0.0, studies_file=bad)
    ok = Policy(
        licences_allowed=(), network_hosts=(), spend_cap_usd=0.0,
        studies_file="/tmp/studies.json",
    )
    assert ok.studies_file == "/tmp/studies.json"


def test_past_study_and_study_index_refusals() -> None:
    """R1: PastStudy and StudyIndex enforce field grammars, dates, hex hashes, and unique ids."""
    assert PastStudy(**_study()).bundle_sha256 is None
    assert PastStudy(**_study(bundle_sha256="a" * 64)).bundle_sha256 == "a" * 64
    bad_cases = (
        {"id": "Bad_ID"},
        {"id": "a" * 65},
        {"question": "   "},
        {"question": "q" * 601},
        {"finished": "2026-02-30"},
        {"finished": "20261101"},
        {"outcome": "   "},
        {"outcome": "o" * 601},
        {"bundle_sha256": "A" * 64},
        {"bundle_sha256": "a" * 63},
        {"bundle_sha256": "g" * 64},
    )
    for overrides in bad_cases:
        with pytest.raises(ValueError):
            PastStudy(**_study(**overrides))
    with pytest.raises(ValueError):
        StudyIndex(schema_version="honua.fire.studies.v0", studies=())  # type: ignore[arg-type]
    assert _study_index(()).studies == ()
    s1 = PastStudy(**_study(id="dup-study"))
    s2 = PastStudy(**_study(id="dup-study", question="Another question?"))
    with pytest.raises(ValueError):
        _study_index((s1, s2))


def test_candidate_overlaps_differs_and_studies_digest_refusals() -> None:
    """R1: Candidate and CandidateSet refuse invalid overlaps, blank differs, and bad digests."""
    with pytest.raises(ValueError):
        Candidate(**_cand(status="survivor", overlaps=("past-dfmc-hourly",), differs="   "))
    assert Candidate(
        **_cand(status="survivor", overlaps=("past-dfmc-hourly",), differs="Uses new clusters.")
    ).overlaps == ("past-dfmc-hourly",)
    assert Candidate(
        **_cand(status="dropped", rank=None, referee="", note="Already run.",
                overlaps=("past-dfmc-hourly",), differs="")
    ).differs == ""
    with pytest.raises(ValueError):
        Candidate(**_cand(overlaps=("Bad_ID",), differs="Extra scope."))
    with pytest.raises(ValueError):
        Candidate(**_cand(overlaps=("a" * 65,), differs="Extra scope."))
    with pytest.raises(ValueError):
        Candidate(**_cand(overlaps=("same-id", "same-id"), differs="Extra scope."))
    for bad in ("", "A" * 64, "a" * 63, "z" * 64):
        with pytest.raises(ValueError):
            _cset((Candidate(**_cand()),), studies_digest=bad)
    assert _cset((Candidate(**_cand()),), studies_digest="b" * 64).studies_digest == "b" * 64


def test_studies_digest_matches_hand_computed_and_load_studies_refusals(tmp_path: Path) -> None:
    """R1: studies_digest matches manual SHA-256 of canonical JSON; load_studies checks format."""
    idx = _study_index((PastStudy(**_study(bundle_sha256="c" * 64)),))
    expected_json = canonical_json(
        {
            "schema_version": "honua.fire.studies.v1",
            "studies": [
                {
                    "id": "past-dfmc-hourly",
                    "question": "Does radiation adjustment improve hourly fuel moisture?",
                    "finished": "2026-11-01",
                    "outcome": "Inconclusive across the scored clusters.",
                    "bundle_sha256": "c" * 64,
                }
            ],
        }
    )
    expected = hashlib.sha256(expected_json.encode("utf-8")).hexdigest()
    assert studies_digest(idx) == expected
    with pytest.raises(ValueError):
        studies_digest("not-an-index")  # type: ignore[arg-type]

    good_file = tmp_path / "studies.json"
    good_file.write_text(expected_json, encoding="utf-8")
    assert load_studies(good_file) == idx
    arr_file = tmp_path / "arr.json"
    arr_file.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        load_studies(arr_file)
    nan_file = tmp_path / "nan.json"
    nan_file.write_text('{"schema_version": "honua.fire.studies.v1", "x": NaN}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_studies(nan_file)
    with pytest.raises(ValueError):
        load_studies("studies.json")  # type: ignore[arg-type]


def test_check_candidates_studies_none_matching_stale_and_overlap() -> None:
    """R1: check_candidates skips studies when None and emits C-STUDIES first and C-OVERLAP."""
    idx = _study_index((PastStudy(**_study(id="known-study")),))
    digest = studies_digest(idx)
    stale = "0" * 64

    cs_unchecked = _cset(
        (Candidate(**_cand(overlaps=("unknown-study",), differs="Different season.")),),
        studies_digest=stale,
    )
    assert check_candidates(cs_unchecked, REG, ("hrrr",), None) == ()
    assert check_candidates(cs_unchecked, REG, ("hrrr",)) == ()

    cs_ok = _cset(
        (Candidate(**_cand(overlaps=("known-study",), differs="Different season.")),),
        studies_digest=digest,
    )
    assert check_candidates(cs_ok, REG, ("hrrr",), idx) == ()

    cs_bad = _cset(
        (
            Candidate(
                **_cand(
                    id="cand-one",
                    sources=("missing-src",),
                    overlaps=("unknown-study",),
                    differs="Adds new data.",
                )
            ),
        ),
        studies_digest=stale,
    )
    findings = check_candidates(cs_bad, REG, ("hrrr",), idx)
    assert findings == (
        CandidateFinding(
            candidate="*",
            code="C-STUDIES",
            message=f"studies digest mismatch: {digest}",
        ),
        CandidateFinding(
            candidate="cand-one",
            code="C-OVERLAP",
            message="no past study: unknown-study",
        ),
        CandidateFinding(
            candidate="cand-one",
            code="C-SOURCE",
            message="no source card: missing-src",
        ),
    )
    with pytest.raises(ValueError):
        check_candidates(cs_ok, REG, ("hrrr",), "bad")  # type: ignore[arg-type]


def test_read_candidates_accepts_pre_v33_line_without_study_fields(tmp_path: Path) -> None:
    """R1: read_candidates still reads lines written before overlaps, differs, studies_digest."""
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    ws = open_workspace(ws_dir)
    dumped = _three_valid().model_dump(mode="json")
    dumped.pop("studies_digest", None)
    for cand in dumped["candidates"]:
        cand.pop("overlaps", None)
        cand.pop("differs", None)
    (ws.root / CANDIDATES_NAME).write_text(
        canonical_json({"set": dumped, "findings": []}) + "\n", encoding="utf-8"
    )
    rows = read_candidates(ws)
    assert len(rows) == 1
    assert "studies_digest" not in rows[0]["set"]
    assert "overlaps" not in rows[0]["set"]["candidates"][0]
    assert "differs" not in rows[0]["set"]["candidates"][0]


def test_cli_studies_and_propose_with_studies_index(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R1: CLI studies and propose handle absent, matching, stale, and missing studies_file."""
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    ws = open_workspace(ws_dir)
    idx = _study_index((PastStudy(**_study(id="first-study")),))
    digest = studies_digest(idx)
    studies_path = tmp_path / "studies.json"
    studies_path.write_text(canonical_json(idx.model_dump(mode="json")), encoding="utf-8")
    pol_none = _write_policy(tmp_path / "pol_none.json", str(REG.resolve()))
    pol_ok = _write_policy(tmp_path / "pol_ok.json", str(REG.resolve()), str(studies_path))
    pol_miss = _write_policy(
        tmp_path / "pol_miss.json", str(REG.resolve()), str(tmp_path / "missing.json")
    )

    assert cli_main(["--workspace", str(ws_dir), "--policy", str(pol_none), "studies"],
                    clock=_make_clock(_T1, _T2)) == 0
    assert json.loads(capsys.readouterr().out) == {"step": "studies", "digest": None, "studies": []}

    assert cli_main(["--workspace", str(ws_dir), "--policy", str(pol_ok), "studies"],
                    clock=_make_clock(_T1, _T2)) == 0
    assert json.loads(capsys.readouterr().out) == {
        "step": "studies",
        "digest": digest,
        "studies": [s.model_dump(mode="json") for s in idx.studies],
    }

    ok_cs = _cset(
        (Candidate(**_cand(overlaps=("first-study",), differs="Uses new period.")),),
        studies_digest=digest,
    )
    stale_cs = _cset(
        (Candidate(**_cand(overlaps=("first-study",), differs="Uses new period.")),),
        studies_digest="0" * 64,
    )
    (ws_dir / "ok.json").write_text(canonical_json(ok_cs.model_dump(mode="json")), "utf-8")
    (ws_dir / "stale.json").write_text(canonical_json(stale_cs.model_dump(mode="json")), "utf-8")

    assert cli_main(
        ["--workspace", str(ws_dir), "--policy", str(pol_ok), "propose", "ok.json"],
        clock=_make_clock(_T1, _T2),
    ) == 0
    assert json.loads(capsys.readouterr().out)["findings"] == []
    assert len(read_candidates(ws)) == 1

    assert cli_main(
        ["--workspace", str(ws_dir), "--policy", str(pol_ok), "propose", "stale.json"],
        clock=_make_clock(_T1, _T2),
    ) == 3
    stale_out = json.loads(capsys.readouterr().out)
    assert stale_out["findings"] == [
        {"candidate": "*", "code": "C-STUDIES", "message": f"studies digest mismatch: {digest}"}
    ]
    assert len(read_candidates(ws)) == 2
    from honua_fire.cli import _run_propose, open_session
    _, _, cli_stale_outcome = _run_propose(open_session(str(ws_dir), str(pol_ok)), "stale.json")
    assert len(cli_stale_outcome.findings) == 1
    assert cli_stale_outcome.findings[0].line == 1
    assert cli_stale_outcome.findings[0].text == "C-STUDIES:*"
    assert len(read_candidates(ws)) == 3

    assert cli_main(
        ["--workspace", str(ws_dir), "--policy", str(pol_miss), "propose", "ok.json"],
        clock=_make_clock(_T1, _T2),
    ) == 1
    assert json.loads(capsys.readouterr().err)["error"] == "FileNotFoundError"
    assert len(read_candidates(ws)) == 3

    attempts = read_attempts(ws)
    assert [(a.surface, a.step, a.result) for a in attempts] == [
        ("cli", "studies", "ok"),
        ("cli", "studies", "ok"),
        ("cli", "propose", "ok"),
        ("cli", "propose", "flagged"),
        ("cli", "propose", "refused"),
    ]
    assert attempts[3].findings == 1


def test_append_candidates_mode_and_propose_refuses_symlink(tmp_path: Path) -> None:
    """R1: candidates.jsonl is created 0o600 and propose refuses a symlinked candidates.jsonl."""
    ws_dir = tmp_path / "ws_mode"
    ws_dir.mkdir()
    ws = open_workspace(ws_dir)
    append_candidates(ws, _three_valid(), ())
    assert ((ws.root / CANDIDATES_NAME).stat().st_mode & 0o777) == 0o600

    ws_link_dir = tmp_path / "ws_link"
    ws_link_dir.mkdir()
    ws_link = open_workspace(ws_link_dir)
    outside = tmp_path / "outside_cand.jsonl"
    outside.write_text("", encoding="utf-8")
    (ws_link.root / CANDIDATES_NAME).symlink_to(outside)
    valid_file = ws_link_dir / "valid.json"
    valid_file.write_text(canonical_json(_three_valid().model_dump(mode="json")), encoding="utf-8")
    with pytest.raises(OSError):
        propose(ws_link, "valid.json", REG, load_source_cards().keys())
    assert outside.read_text(encoding="utf-8") == ""
