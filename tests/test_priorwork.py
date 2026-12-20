"""Tests for prior-work validation, register checks, declare gate, and reports."""

from __future__ import annotations

import json
import re
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml
from prior_helper import (
    EXAMPLE_CLAIM,
    EXAMPLE_GAP,
    EXAMPLE_SOURCE_1977,
    EXAMPLE_SOURCE_2017,
    REGISTER_EXAMPLE,
    REGISTER_EXAMPLE_DIGEST,
    REGISTER_EXAMPLE_VERSION,
    example_policy,
)
from pydantic import ValidationError

from honua_fire import steps
from honua_fire.bundle import Level
from honua_fire.contract import (
    SCHEMA_VERSION,
    Arms,
    Contract,
    Decision,
    Entity,
    Inference,
    Metric,
    MetricSpec,
    Rule,
    Shape,
    Split,
    SplitKind,
    Status,
    Timing,
    TimingMode,
    cluster_digest,
    load_contract,
)
from honua_fire.demo import write_demo
from honua_fire.enrolment import make_enrolment, write_enrolment
from honua_fire.policy import Policy, default_policy, load_policy
from honua_fire.predictions import make_predictions, make_truth, write_predictions, write_truth
from honua_fire.priorwork import (
    VERDICTS,
    PriorFinding,
    PriorPart,
    PriorWork,
    SearchRecord,
    check_prior_work,
    prior_sentences,
    register_digest,
)
from honua_fire.report import check_numbers
from honua_fire.run import RUN_SCHEMA, Fold, InputUse, RunPlan, RunRecord
from honua_fire.workspace import LEDGER_NAME, open_workspace

_AT_DECLARE = datetime(2026, 7, 1, 10, 0, tzinfo=UTC)
_AT_EVAL = datetime(2026, 7, 1, 12, 0, tzinfo=UTC)
_VALID = datetime(2026, 7, 1, 12, 0, tzinfo=UTC)
_ISSUED = datetime(2026, 7, 1, 0, 0, tzinfo=UTC)
_DATA_FROM = datetime(2026, 6, 30, 12, 0, tzinfo=UTC)
_DATA_TO = datetime(2026, 6, 30, 18, 0, tzinfo=UTC)
_HEX_A = "a" * 64
_HEX_B = "b" * 64


def _search(**overrides: object) -> SearchRecord:
    base: dict[str, object] = {
        "searched_at": "2026-12-18",
        "queries": ("ten-hour fuel moisture", "afternoon bias"),
        "searched_by": "tester",
    }
    base.update(overrides)
    return SearchRecord.model_validate(base)


def _prior(
    parts: tuple[PriorPart, ...] | None = None,
    *,
    digest: str = REGISTER_EXAMPLE_DIGEST,
    version: int = REGISTER_EXAMPLE_VERSION,
) -> PriorWork:
    chosen = (
        parts
        if parts is not None
        else (
            PriorPart(
                part="Uncorrected model reads wet in the afternoon",
                verdict="known",
                entries=(EXAMPLE_CLAIM,),
            ),
        )
    )
    return PriorWork(
        register_digest=digest,
        register_version=version,
        parts=chosen,
        search=_search(),
    )


def _copy_register(tmp_path: Path, name: str = "reg") -> Path:
    dst = tmp_path / name
    shutil.copytree(REGISTER_EXAMPLE, dst)
    return dst


def _snapshot(folder: Path) -> dict[str, bytes]:
    return {
        p.relative_to(folder).as_posix(): p.read_bytes()
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def _build_study(
    ws_dir: Path, *, prior: PriorWork | None, synthetic: bool = False
) -> Contract:
    ws_dir.mkdir(parents=True, exist_ok=True)
    clusters = [f"fire:c{i:02d}" for i in range(6)]
    u_ids, c_ids, truth_vals, cand_preds, base_preds = [], [], [], [], []
    for i, cid in enumerate(clusters):
        for j in range(2):
            u_ids.append(f"u:{i}_{j}")
            c_ids.append(cid)
            t = float(10 + i + j)
            truth_vals.append(t)
            cand_preds.append(t + 0.1)
            base_preds.append(t + 1.0 + 0.05 * i)
    enr = make_enrolment(
        {
            "unit_id": u_ids,
            "cluster_id": c_ids,
            "valid_at": [_VALID] * len(u_ids),
            "decide_by": [_ISSUED] * len(u_ids),
        }
    )
    contract = Contract(
        schema_version=SCHEMA_VERSION,
        prior_work=prior,
        contract_id="c-prior",
        study_id="study-prior",
        question="Does cand lower ten-hour fuel moisture MAE?",
        unit=Entity(namespace="u", description="station hour"),
        cluster=Entity(namespace="fire", description="wildfire episode"),
        arms=Arms(candidate="cand", baseline="base"),
        metric=MetricSpec(name=Metric.MAE, units="pct"),
        decision=Decision(rule=Rule.DIRECTIONAL, minimum_meaningful_effect=0.2),
        inference=Inference(alpha=0.05, family_size=1, min_clusters=6, null_shape=Shape.NORMAL),
        timing=Timing(mode=TimingMode.FORECAST),
        split=Split(
            kind=SplitKind.HOLDOUT,
            scored_clusters_digest=cluster_digest(clusters),
            enrolment_digest=enr.digest(),
        ),
        status=Status.CONFIRMATORY,
        synthetic=synthetic,
    )
    plan = RunPlan(
        model_card=None,
        model_inputs=(),
        input_sources=("gfs",),
        variables=(),
        area=None,
        lead_hours=(),
        valid_from=_VALID,
        valid_to=_VALID,
    )
    record = RunRecord(
        schema_version=RUN_SCHEMA,
        run_id="run-prior-1",
        plan=plan,
        started_at=_DATA_TO,
        finished_at=_ISSUED,
        code_version="0.1.0",
        code_digest=_HEX_A,
        weights_sha256=None,
        weights_licence=None,
        fitted=False,
        label_version=None,
        folds=(Fold(scored=tuple(clusters), fitted_on=(), labels_until=None),),
        inputs=(
            InputUse(
                source="gfs",
                data_from=_DATA_FROM,
                data_to=_DATA_TO,
                latest_offset_hours=-6.0,
                digest=_HEX_B,
            ),
        ),
        seed=1,
        device="cpu",
        synthetic=synthetic,
        cost=None,
    )
    preds = make_predictions(
        {
            "unit_id": u_ids + u_ids,
            "cluster_id": c_ids + c_ids,
            "arm": ["cand"] * len(u_ids) + ["base"] * len(u_ids),
            "valid_at": [_VALID] * (2 * len(u_ids)),
            "issued_at": [_ISSUED] * (2 * len(u_ids)),
            "prediction": cand_preds + base_preds,
        },
        units="pct",
        synthetic=synthetic,
        run_id="run-prior-1",
    )
    truth = make_truth(
        {"unit_id": u_ids, "cluster_id": c_ids, "truth": truth_vals},
        units="pct",
        synthetic=synthetic,
        label_version="lbl-v1",
    )
    (ws_dir / "contract.json").write_text(contract.canonical_json(), encoding="utf-8")
    (ws_dir / "plan.json").write_text(json.dumps(plan.model_dump(mode="json")), encoding="utf-8")
    (ws_dir / "record.json").write_text(
        json.dumps(record.model_dump(mode="json")), encoding="utf-8"
    )
    write_enrolment(enr, ws_dir / "enrolment.parquet")
    write_predictions(preds, ws_dir / "preds.parquet")
    write_truth(truth, ws_dir / "truth.parquet")
    return contract


def test_prior_part_refusals_and_strict_model() -> None:
    """R1: PriorPart refuses blank part, unknown verdict, bad or duplicate entries, missing note."""
    assert VERDICTS == ("known", "partly_known", "not_found")
    ok = PriorPart(part="effect", verdict="not_found")
    assert ok.entries == () and ok.note == ""

    with pytest.raises(ValidationError):
        ok.part = "mutated"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        PriorPart(part="effect", verdict="not_found", extra="no")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        PriorPart(part="effect", verdict="not_found", entries=[EXAMPLE_CLAIM])  # type: ignore[arg-type]

    for bad_part in ("", "   ", "\t\n"):
        with pytest.raises(ValidationError):
            PriorPart(part=bad_part, verdict="not_found")
    for bad_verdict in ("", "KNOWN", "unknown", "new"):
        with pytest.raises(ValidationError):
            PriorPart(part="effect", verdict=bad_verdict, entries=(EXAMPLE_CLAIM,))
    with pytest.raises(ValidationError):
        PriorPart(part="effect", verdict="known", entries=(EXAMPLE_CLAIM, EXAMPLE_CLAIM))

    bad_entries = (
        "../outside/entry",
        "fuel-moisture/../escape",
        "/sources/example-1977",
        "single-segment",
        "aaa/bbb/ccc/ddd/eee",
        "ab/cde",
        "a" * 81 + "/bcd",
        "Fuel/example-1977",
        "sources/example_1977",
        "-bad/example-1977",
        "sources/example-1977\n",
        "sources/example.1977",
    )
    for bad_entry in bad_entries:
        with pytest.raises(ValidationError):
            PriorPart(part="effect", verdict="not_found", entries=(bad_entry,))

    with pytest.raises(ValidationError):
        PriorPart(part="effect", verdict="known", entries=())
    with pytest.raises(ValidationError):
        PriorPart(part="effect", verdict="partly_known", entries=(), note="remaining gap")
    for blank_note in ("", "   "):
        with pytest.raises(ValidationError):
            PriorPart(
                part="effect", verdict="partly_known", entries=(EXAMPLE_CLAIM,), note=blank_note
            )
    for ctrl in ("\n", "\t", "\x00", "\x1b"):
        with pytest.raises(ValidationError):
            PriorPart(part=f"effect{ctrl}bad", verdict="not_found")
        with pytest.raises(ValidationError):
            PriorPart(
                part="effect",
                verdict="partly_known",
                entries=(EXAMPLE_CLAIM,),
                note=f"gap{ctrl}here",
            )


def test_search_record_and_prior_work_refusals() -> None:
    """R1: SearchRecord and PriorWork refuse bad dates, queries, digest, version, and parts."""
    assert SearchRecord(searched_at="2024-02-29", queries=("q1",), searched_by="a").searched_at

    bad_dates = (
        "20261218",
        "2026-12-18T00:00:00Z",
        "2026-1-5",
        "2026-02-30",
        "2025-02-29",
        "2026-13-01",
    )
    for bad_date in bad_dates:
        with pytest.raises(ValidationError):
            SearchRecord(searched_at=bad_date, queries=("q1",), searched_by="a")
    with pytest.raises(ValidationError):
        SearchRecord(searched_at="2026-12-18", queries=(), searched_by="a")
    with pytest.raises(ValidationError):
        SearchRecord(searched_at="2026-12-18", queries=("q1", "   "), searched_by="a")
    with pytest.raises(ValidationError):
        SearchRecord(searched_at="2026-12-18", queries=("q1", "q1"), searched_by="a")
    with pytest.raises(ValidationError):
        SearchRecord(searched_at="2026-12-18", queries=("q1",), searched_by="  ")
    with pytest.raises(ValidationError):
        SearchRecord(searched_at="2026-12-18", queries=("q1",), searched_by="a", extra=1)  # type: ignore[call-arg]

    part_a = PriorPart(part="same", verdict="not_found")
    part_b = PriorPart(part="same", verdict="known", entries=(EXAMPLE_CLAIM,))
    for bad_digest in ("a" * 63, "a" * 65, "A" * 64, "g" * 64, ""):
        with pytest.raises(ValidationError):
            PriorWork(
                register_digest=bad_digest, register_version=1, parts=(part_a,), search=_search()
            )
    for bad_ver in (0, -1, True, False):
        with pytest.raises(ValidationError):
            PriorWork(
                register_digest=REGISTER_EXAMPLE_DIGEST,
                register_version=bad_ver,
                parts=(part_a,),
                search=_search(),
            )
    with pytest.raises(ValidationError):
        PriorWork(
            register_digest=REGISTER_EXAMPLE_DIGEST,
            register_version=1,
            parts=(),
            search=_search(),
        )
    with pytest.raises(ValidationError):
        PriorWork(
            register_digest=REGISTER_EXAMPLE_DIGEST,
            register_version=1,
            parts=(part_a, part_b),
            search=_search(),
        )
    with pytest.raises(ValidationError):
        PriorFinding(code="P-ENTRY", message="missing", extra="no")  # type: ignore[call-arg]


def test_contract_prior_work_rule_and_digest_inclusion(tmp_path: Path) -> None:
    """R1: Contract refuses missing prior_work when non-synthetic and includes it in digest."""
    c_syn = _build_study(tmp_path / "syn", prior=None, synthetic=True)
    assert c_syn.prior_work is None

    with pytest.raises(ValidationError):
        _build_study(tmp_path / "real_missing", prior=None, synthetic=False)

    # JSON without prior_work is refused at load_contract when synthetic is false
    raw = c_syn.model_dump(mode="json")
    raw["synthetic"] = False
    bad_path = tmp_path / "bad_contract.json"
    bad_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_contract(bad_path)

    # PriorWork is part of the contract digest and diff
    c1 = _build_study(tmp_path / "r1", prior=_prior())
    c2 = c1.model_copy(update={"prior_work": _prior(version=3)})
    assert c1.digest() != c2.digest()
    assert "prior_work.register_version" in c1.diff(c2)

    # Contract v4 is refused
    raw_v4 = c1.model_dump(mode="json")
    raw_v4["schema_version"] = "honua.fire.contract.v4"
    v4_path = tmp_path / "v4.json"
    v4_path.write_text(json.dumps(raw_v4), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_contract(v4_path)


def test_policy_register_dir_validation_and_default(tmp_path: Path) -> None:
    """R11: Policy defaults register_dir to None, refuses bad paths and old 'register' key."""
    assert default_policy().register_dir is None
    for bad in ("", "   ", "relative/register", "./register"):
        with pytest.raises(ValidationError):
            Policy(licences_allowed=(), network_hosts=(), spend_cap_usd=0.0, register_dir=bad)

    pol_path = tmp_path / "policy.json"
    pol_path.write_text(
        json.dumps(
            {
                "licences_allowed": ["apache-2.0"],
                "network_hosts": [],
                "spend_cap_usd": 0.0,
                "register_dir": str(REGISTER_EXAMPLE),
            }
        ),
        encoding="utf-8",
    )
    loaded = load_policy(pol_path)
    assert loaded.register_dir == str(REGISTER_EXAMPLE)

    old_path = tmp_path / "old_policy.json"
    old_path.write_text(
        json.dumps(
            {
                "licences_allowed": ["apache-2.0"],
                "network_hosts": [],
                "spend_cap_usd": 0.0,
                "register": str(REGISTER_EXAMPLE),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_policy(old_path)


def test_register_digest_matches_example_and_tracks_entry_bytes_only(tmp_path: Path) -> None:
    """R1: register_digest matches example index.md and ignores index.md, log.md, and dotfiles."""
    index_lines = (REGISTER_EXAMPLE / "index.md").read_text(encoding="utf-8").splitlines()
    end = next(i for i, ln in enumerate(index_lines[1:], 1) if ln.strip() == "---")
    fm = yaml.safe_load("\n".join(index_lines[1:end]))
    got_digest = register_digest(REGISTER_EXAMPLE)
    assert got_digest == fm["x-hf-register-digest"] == REGISTER_EXAMPLE_DIGEST

    reg = _copy_register(tmp_path, "reg_dig")
    (reg / "index.md").write_text("# changed index\n", encoding="utf-8")
    (reg / "fuel-moisture" / "index.md").write_text("# changed nested index\n", encoding="utf-8")
    (reg / "log.md").write_text("# changed log\n", encoding="utf-8")
    (reg / ".hidden.md").write_text("hidden\n", encoding="utf-8")
    (reg / ".dotdir").mkdir()
    (reg / ".dotdir" / "ignored.md").write_text("hidden dir\n", encoding="utf-8")
    (reg / "notes.txt").write_text("not markdown\n", encoding="utf-8")
    assert register_digest(reg) == REGISTER_EXAMPLE_DIGEST

    claim_file = reg / f"{EXAMPLE_CLAIM}.md"
    claim_file.write_bytes(claim_file.read_bytes() + b" ")
    assert register_digest(reg) != REGISTER_EXAMPLE_DIGEST

    plain = tmp_path / "not_a_dir.txt"
    plain.write_text("x", encoding="utf-8")
    for bad in (tmp_path / "missing", plain):
        with pytest.raises(ValueError):
            register_digest(bad)

    # Symlink escaping the register folder is never read
    esc_reg = _copy_register(tmp_path, "reg_esc")
    outside = tmp_path / "secret.md"
    outside.write_text("secret\n", encoding="utf-8")
    (esc_reg / "sources" / "escape.md").symlink_to(outside)
    assert register_digest(esc_reg) == REGISTER_EXAMPLE_DIGEST


def test_check_prior_work_all_finding_codes_and_read_only(tmp_path: Path) -> None:
    """R1: check_prior_work returns each finding code sorted and never writes to the register."""
    before = _snapshot(REGISTER_EXAMPLE)
    ok_prior = _prior(
        (
            PriorPart(part="known part", verdict="known", entries=(EXAMPLE_CLAIM,)),
            PriorPart(
                part="partly known part",
                verdict="partly_known",
                entries=(EXAMPLE_CLAIM, EXAMPLE_GAP),
                note="Hourly satellite effect not tested.",
            ),
            PriorPart(part="not found part", verdict="not_found", entries=(EXAMPLE_GAP,)),
        )
    )
    assert check_prior_work(ok_prior, REGISTER_EXAMPLE) == ()
    assert _snapshot(REGISTER_EXAMPLE) == before

    # P-REGISTER: missing dir, file, missing index.md, missing keys -> nothing else checked
    reg_no_idx = _copy_register(tmp_path, "no_idx")
    (reg_no_idx / "index.md").unlink()
    reg_bad_fm = _copy_register(tmp_path, "bad_fm")
    (reg_bad_fm / "index.md").write_text("---\ntitle: missing keys\n---\n", encoding="utf-8")
    bad_prior = _prior(
        (PriorPart(part="p", verdict="known", entries=("missing/entry-one",)),),
        digest="0" * 64,
        version=99,
    )
    for bad_reg in (tmp_path / "absent", reg_no_idx, reg_bad_fm):
        res = check_prior_work(bad_prior, bad_reg)
        assert [f.code for f in res] == ["P-REGISTER"]

    # P-DIGEST: changed entry byte in register copy
    reg_dig = _copy_register(tmp_path, "p_dig")
    target = reg_dig / f"{EXAMPLE_CLAIM}.md"
    target.write_bytes(target.read_bytes() + b"\n")
    res_dig = check_prior_work(_prior(), reg_dig)
    assert [f.code for f in res_dig] == ["P-DIGEST"]

    # P-VERSION: changed x-hf-register-version in index.md
    reg_ver = _copy_register(tmp_path, "p_ver")
    idx_text = (reg_ver / "index.md").read_text(encoding="utf-8")
    (reg_ver / "index.md").write_text(
        idx_text.replace("x-hf-register-version: 2", "x-hf-register-version: 9"), encoding="utf-8"
    )
    res_ver = check_prior_work(_prior(), reg_ver)
    assert [f.code for f in res_ver] == ["P-VERSION"]

    # P-ENTRY: missing entry and symlink escaping the register folder
    reg_ent = _copy_register(tmp_path, "p_ent")
    outside_md = tmp_path / "outside.md"
    outside_md.write_text("---\ntype: Published Claim\n---\n", encoding="utf-8")
    (reg_ent / "sources" / "escape-link.md").symlink_to(outside_md)
    missing_part = PriorPart(
        part="not found with missing and symlink",
        verdict="not_found",
        entries=("fuel-moisture/model-bias/does-not-exist", "sources/escape-link"),
    )
    res_missing = check_prior_work(_prior((missing_part,)), reg_ent)
    assert [f.code for f in res_missing] == ["P-ENTRY", "P-ENTRY"]

    # P-ENTRY: entries ending in /index or /log are excluded even if the file exists
    reserved_part = PriorPart(
        part="reserved names",
        verdict="not_found",
        entries=("fuel-moisture/index", "sources/log"),
    )
    (reg_ent / "sources" / "log.md").write_text(
        "---\ntype: Published Claim\n---\n", encoding="utf-8"
    )
    res_reserved = check_prior_work(_prior((reserved_part,)), reg_ent)
    assert [f.code for f in res_reserved] == ["P-ENTRY", "P-ENTRY"]

    # P-TYPE: known/partly_known citing only a Search Gap, and Source entries
    res_gap = check_prior_work(
        _prior(
            (
                PriorPart(part="gap known", verdict="known", entries=(EXAMPLE_GAP,)),
                PriorPart(
                    part="gap partly",
                    verdict="partly_known",
                    entries=(EXAMPLE_GAP,),
                    note="remaining gap",
                ),
            )
        ),
        REGISTER_EXAMPLE,
    )
    assert [f.code for f in res_gap] == ["P-TYPE", "P-TYPE"]

    res_src = check_prior_work(
        _prior(
            (
                PriorPart(
                    part="cites source",
                    verdict="not_found",
                    entries=(EXAMPLE_SOURCE_1977, EXAMPLE_SOURCE_2017),
                ),
            )
        ),
        REGISTER_EXAMPLE,
    )
    assert [f.code for f in res_src] == ["P-TYPE", "P-TYPE"]
    assert list(res_src) == sorted(res_src, key=lambda f: (f.code, f.message))


def test_declare_refuses_and_leaves_ledger_untouched_then_accepts_valid(tmp_path: Path) -> None:
    """R1, R12: declare refuses missing block, missing policy register, and every finding code."""
    # 1. Non-synthetic contract without prior_work refused at load, ledger untouched
    ws_no_block = tmp_path / "ws_no_block"
    syn = _build_study(ws_no_block, prior=None, synthetic=True)
    raw = syn.model_dump(mode="json")
    raw["synthetic"] = False
    (ws_no_block / "contract.json").write_text(json.dumps(raw), encoding="utf-8")
    sess = steps.Session(workspace=open_workspace(ws_no_block), policy=example_policy())
    with pytest.raises(ValidationError):
        steps.declare(sess, "contract.json", at=_AT_DECLARE)
    assert not (ws_no_block / LEDGER_NAME).exists()

    # 2. Policy without register refused with StepError, ledger untouched
    ws_no_pol = tmp_path / "ws_no_pol"
    _build_study(ws_no_pol, prior=_prior())
    sess_no_pol = steps.Session(workspace=open_workspace(ws_no_pol), policy=default_policy())
    with pytest.raises(steps.StepError, match="register"):
        steps.declare(sess_no_pol, "contract.json", at=_AT_DECLARE)
    assert not (ws_no_pol / LEDGER_NAME).exists()

    # 3. Every finding code refuses with StepError holding code and message, ledger untouched
    reg_no_idx = _copy_register(tmp_path, "dec_no_idx")
    (reg_no_idx / "index.md").unlink()
    reg_dig = _copy_register(tmp_path, "dec_dig")
    (reg_dig / f"{EXAMPLE_CLAIM}.md").write_bytes(
        (reg_dig / f"{EXAMPLE_CLAIM}.md").read_bytes() + b"x"
    )
    reg_ver = _copy_register(tmp_path, "dec_ver")
    (reg_ver / "index.md").write_text(
        (reg_ver / "index.md")
        .read_text(encoding="utf-8")
        .replace("x-hf-register-version: 2", "x-hf-register-version: 7"),
        encoding="utf-8",
    )
    missing_entry_part = PriorPart(
        part="p", verdict="not_found", entries=("fuel-moisture/model-bias/missing-id",)
    )
    cases = (
        ("P-REGISTER", _prior(), reg_no_idx),
        ("P-DIGEST", _prior(), reg_dig),
        ("P-VERSION", _prior(), reg_ver),
        ("P-ENTRY", _prior((missing_entry_part,)), REGISTER_EXAMPLE),
        (
            "P-TYPE",
            _prior((PriorPart(part="p", verdict="known", entries=(EXAMPLE_GAP,)),)),
            REGISTER_EXAMPLE,
        ),
    )
    for code, prior, reg_path in cases:
        ws_case = tmp_path / f"ws_{code}"
        _build_study(ws_case, prior=prior)
        pol = default_policy().model_copy(update={"register_dir": str(reg_path.resolve())})
        with pytest.raises(steps.StepError) as exc_info:
            steps.declare(
                steps.Session(workspace=open_workspace(ws_case), policy=pol),
                "contract.json",
                at=_AT_DECLARE,
            )
        assert code in str(exc_info.value)
        for finding in check_prior_work(prior, reg_path):
            assert finding.code in str(exc_info.value)
            assert finding.message in str(exc_info.value)
        assert not (ws_case / LEDGER_NAME).exists()

    # 4. Valid block accepted with register outside workspace; register untouched
    ws_ok = tmp_path / "ws_ok"
    reg_ok = _copy_register(tmp_path, "dec_ok_reg")
    snap_before = _snapshot(reg_ok)
    ctr = _build_study(ws_ok, prior=_prior())
    pol_ok = default_policy().model_copy(update={"register_dir": str(reg_ok.resolve())})
    out = steps.declare(
        steps.Session(workspace=open_workspace(ws_ok), policy=pol_ok),
        "contract.json",
        at=_AT_DECLARE,
    )
    assert out.contract_digest == ctr.digest()
    assert (ws_ok / LEDGER_NAME).is_file()
    assert _snapshot(reg_ok) == snap_before


def test_full_six_step_run_with_known_and_not_found_and_synthetic_without_block(
    tmp_path: Path,
) -> None:
    """R1, R6, R12, R13: full six-step run writes prior-work wording passing check_numbers."""
    part_known = "Uncorrected model afternoon wet bias"
    part_unfound = "Hourly GOES gain over base ridge"
    prior = _prior(
        (
            PriorPart(part=part_known, verdict="known", entries=(EXAMPLE_CLAIM,)),
            PriorPart(part=part_unfound, verdict="not_found", entries=(EXAMPLE_GAP,)),
        )
    )
    assert prior_sentences(None) == ("", ())
    assert prior_sentences(prior) == prior_sentences(prior)
    w_partly, extra_partly = prior_sentences(
        _prior(
            (
                PriorPart(
                    part="Satellite diurnal gain",
                    verdict="partly_known",
                    entries=(EXAMPLE_CLAIM, EXAMPLE_GAP),
                    note="Hourly GOES not tested.",
                ),
            )
        )
    )
    assert w_partly == ""
    assert len(extra_partly) == 1
    assert "Satellite diurnal gain" in extra_partly[0]
    assert f"{EXAMPLE_CLAIM}, {EXAMPLE_GAP}" in extra_partly[0]
    assert "Hourly GOES not tested." in extra_partly[0]

    ws_dir = tmp_path / "ws_full"
    _build_study(ws_dir, prior=prior)
    sess = steps.Session(workspace=open_workspace(ws_dir), policy=example_policy())

    steps.declare(sess, "contract.json", at=_AT_DECLARE)
    steps.check_fit(sess, "contract.json", "plan.json")
    steps.check_run(
        sess, "contract.json", "record.json", "preds.parquet", enrolment="enrolment.parquet"
    )
    ev = steps.evaluate(
        sess,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        at=_AT_EVAL,
    )
    steps.bundle(
        sess,
        "contract.json",
        "record.json",
        "preds.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        out="study.firebundle",
    )
    rep = steps.replay(sess, "study.firebundle")
    assert rep.receipt is not None and rep.receipt.problems == ()
    assert rep.receipt.level == Level.L2_RECOMPUTED

    rpt = steps.report(sess, "study.firebundle", "report.md")
    assert rpt.claim is not None and ev.claim is not None
    report_text = (ws_dir / "report.md").read_text(encoding="utf-8")

    assert "replicates" in report_text
    assert "1 of 2" in report_text
    assert part_known in report_text
    assert part_unfound in report_text
    assert EXAMPLE_CLAIM in report_text
    assert EXAMPLE_GAP in report_text
    assert f"not found in register version {REGISTER_EXAMPLE_VERSION}" in report_text
    assert REGISTER_EXAMPLE_DIGEST[:12] in report_text
    assert "the search of 2026-12-18" in report_text

    # Forbidden claim words never appear in the report
    lower = report_text.lower()
    assert not re.search(r"\bnovel\b", lower)
    assert not re.search(r"\bfirst\b", lower)
    assert not re.search(r"\bdiscover\w*\b", lower)
    # Every occurrence of the word "new" is negated ("not a new" / "not wholly new")
    for match in re.finditer(r"\bnew\b", lower):
        prefix = lower[max(0, match.start() - 12) : match.start()]
        assert "not " in prefix

    assert check_numbers(report_text, (rpt.claim,)) == ()
    assert steps.check_report(sess, "report.md", ("study.firebundle",)).findings == ()

    # Synthetic contract without prior_work behaves as before (no register required)
    ws_syn = tmp_path / "ws_syn"
    ws_syn.mkdir()
    write_demo(open_workspace(ws_syn), "clean")
    sess_syn = steps.Session(workspace=open_workspace(ws_syn), policy=default_policy())
    reruns = (
        ("rerun_control.json", "rerun_control.parquet"),
        ("rerun_mirror.json", "rerun_mirror.parquet"),
        ("rerun_draw.json", "rerun_draw.parquet"),
    )
    steps.declare(sess_syn, "contract.json", at=_AT_DECLARE)
    ev_syn = steps.evaluate(
        sess_syn,
        "contract.json",
        "record.json",
        "predictions.parquet",
        enrolment="enrolment.parquet",
        truth="truth.parquet",
        reruns=reruns,
        at=_AT_DECLARE + timedelta(minutes=1),
    )
    assert ev_syn.claim is not None
    assert "replicates" not in ev_syn.claim.wording
    assert all("Prior work" not in line for line in ev_syn.claim.does_not_show)


def test_reference_study_contracts_load_under_v5() -> None:
    """R1: all three DFMC hourly reference contracts load cleanly under contract v5."""
    study_dir = Path(__file__).resolve().parents[1] / "studies" / "dfmc_hourly"
    names = (
        "contract_hourly_vs_daily.json",
        "contract_goes_vs_base.json",
        "contract_goes_vs_shuffled.json",
    )
    for name in names:
        ctr = load_contract(study_dir / name)
        assert ctr.schema_version == SCHEMA_VERSION
        assert ctr.prior_work is not None
        assert ctr.prior_work.register_version == 5
        assert len(ctr.digest()) == 64
