"""Tests for RO-Crate Process Run Crate metadata and v2 bundles (rules R8, R11)."""

from __future__ import annotations

import hashlib
import json
import uuid
import warnings
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from prior_helper import REGISTER_EXAMPLE, example_prior_work

import honua_fire
from honua_fire.bundle import (
    BUNDLE_SCHEMA,
    MEMBERS,
    Level,
    Manifest,
    build_evidence,
    replay_bundle,
    verify_bundle,
    write_bundle,
)
from honua_fire.claims import CheckResult, CheckStatus, Verdict
from honua_fire.contract import (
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
    canonical_json,
    cluster_digest,
)
from honua_fire.enrolment import make_enrolment
from honua_fire.ledger import declare, evidence_of, read_ledger, record_look, record_result
from honua_fire.policy import Policy, default_policy, load_policy
from honua_fire.predictions import make_predictions, make_truth
from honua_fire.rocrate import (
    CRATE_NAME,
    PROFILE,
    RO_CRATE,
    TOOL_URL,
    check_crate,
    crate_metadata,
)
from honua_fire.run import Fold, InputUse, RunPlan, RunRecord
from honua_fire.workspace import open_workspace

_T0 = datetime(2026, 8, 1, 12, 0, 0, tzinfo=UTC)
_CLUSTERS = ("fire:c1", "fire:c2", "fire:c3", "fire:c4", "fire:c5", "fire:c6")
_NON_LEDGER_CHECKS = (
    "fit.model",
    "fit.licence",
    "time.asof",
    "time.per_unit",
    "split.clusters_disjoint",
    "split.label_canary",
    "inputs.present",
    "population.complete",
    "design.error_rate",
)
_EXAMPLE_CRATE = (
    Path(__file__).resolve().parent / "standard" / "rocrate_example" / "ro-crate-metadata.json"
)


def _build_bundle_fixture(
    tmp_path: Path,
    *,
    subdir: str,
    with_truth: bool = True,
    include_truth: bool = True,
) -> tuple[Path, Contract, RunRecord, Manifest]:
    ws_dir = tmp_path / subdir
    ws_dir.mkdir(parents=True, exist_ok=True)
    ws = open_workspace(ws_dir)

    enrolment = make_enrolment(
        {
            "unit_id": [f"station:u{i}" for i in range(len(_CLUSTERS))],
            "cluster_id": list(_CLUSTERS),
            "valid_at": [_T0 for _ in _CLUSTERS],
            "decide_by": [_T0 for _ in _CLUSTERS],
        }
    )
    contract = Contract(
        schema_version="honua.fire.contract.v5",
        prior_work=example_prior_work(),
        contract_id="rocrate-test-contract",
        study_id="rocrate-study",
        question="Does candidate reduce error compared to baseline on held-out fires?",
        unit=Entity(namespace="station", description="Weather station"),
        cluster=Entity(namespace="fire", description="Fire episode"),
        arms=Arms(candidate="cand", baseline="base"),
        metric=MetricSpec(name=Metric.MAE, units="degC"),
        decision=Decision(rule=Rule.DIRECTIONAL, minimum_meaningful_effect=0.0),
        inference=Inference(alpha=0.05, family_size=1, min_clusters=6, null_shape=Shape.NORMAL),
        timing=Timing(mode=TimingMode.FORECAST if not with_truth else TimingMode.HINDCAST),
        split=Split(
            kind=SplitKind.HOLDOUT,
            scored_clusters_digest=cluster_digest(_CLUSTERS),
            enrolment_digest=enrolment.digest(),
        ),
        status=Status.CONFIRMATORY,
        synthetic=False,
    )

    uids: list[str] = []
    cids: list[str] = []
    arms: list[str] = []
    valids: list[datetime] = []
    vals: list[float] = []
    for i, cid in enumerate(_CLUSTERS):
        t_val = 10.0 + i * 0.5
        for arm, pred in (("cand", t_val + 0.1 + 0.02 * i), ("base", t_val + 1.1 + 0.05 * i)):
            uids.append(f"station:u{i}")
            cids.append(cid)
            arms.append(arm)
            valids.append(_T0)
            vals.append(pred)
    pred_cols: dict[str, Any] = {
        "unit_id": uids,
        "cluster_id": cids,
        "arm": arms,
        "valid_at": valids,
        "prediction": vals,
    }
    if not with_truth:
        pred_cols["issued_at"] = [_T0 - timedelta(hours=6) for _ in uids]
    preds = make_predictions(pred_cols, units="degC", synthetic=False, run_id="run-s1")
    truth = (
        None
        if not with_truth
        else make_truth(
            {
                "unit_id": [f"station:u{i}" for i in range(len(_CLUSTERS))],
                "cluster_id": list(_CLUSTERS),
                "truth": [10.0 + i * 0.5 for i in range(len(_CLUSTERS))],
            },
            units="degC",
            synthetic=False,
            label_version="lbl-v1",
        )
    )
    record = RunRecord(
        schema_version="honua.fire.run.v2",
        run_id="run-s1",
        plan=RunPlan(
            model_card=None,
            model_inputs=(),
            input_sources=("hrrr",),
            variables=(),
            area=None,
            lead_hours=(),
            valid_from=_T0,
            valid_to=_T0,
        ),
        started_at=_T0 - timedelta(minutes=10),
        finished_at=_T0 - timedelta(minutes=2),
        code_version="0.1.0",
        code_digest="a" * 64,
        weights_sha256=None,
        weights_licence=None,
        fitted=False,
        label_version=None,
        folds=(Fold(scored=_CLUSTERS, fitted_on=(), labels_until=None),),
        inputs=(
            InputUse(
                source="hrrr",
                data_from=_T0 - timedelta(hours=12),
                data_to=_T0 - timedelta(hours=6),
                latest_offset_hours=-6.0,
                digest="b" * 64,
            ),
        ),
        seed=42,
        device="cpu",
        synthetic=False,
        cost=None,
    )
    checks = tuple(CheckResult(check=c, status=CheckStatus.PASS) for c in _NON_LEDGER_CHECKS)
    declare(ws, contract, at=_T0)
    ev = evidence_of(preds, truth, record, (), ("apache-2.0", "mit"))
    look = record_look(ws, contract, ev, at=_T0 + timedelta(minutes=1))
    _, claim = build_evidence(contract, preds, truth, checks, read_ledger(ws.ledger_path), look)
    record_result(ws, claim, look, at=_T0 + timedelta(minutes=2))
    entries = read_ledger(ws.ledger_path)

    out_dir = tmp_path / f"out_{subdir}"
    out_dir.mkdir()
    bundle_path = out_dir / "study.firebundle"
    manifest = write_bundle(
        bundle_path,
        contract=contract,
        predictions=preds,
        truth=truth,
        run_record=record,
        checks=checks,
        entries=entries,
        look=look,
        include_truth=include_truth,
    )
    return bundle_path, contract, record, manifest


def _read_zip(path: Path) -> tuple[list[str], dict[str, bytes]]:
    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()
        return names, {name: zf.read(name) for name in names}


def _write_zip(path: Path, items: list[tuple[str, bytes]]) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in items:
            zinfo = zipfile.ZipInfo(filename=name)
            zinfo.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zinfo, data)
    return path


def _rewrite_manifest(
    members: dict[str, bytes], *, updates: dict[str, Any] | None = None
) -> dict[str, bytes]:
    out = dict(members)
    m_doc = json.loads(out["manifest.json"].decode("utf-8"))
    if updates:
        m_doc.update(updates)
    m_doc["members"] = {
        name: {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
        for name, data in out.items()
        if name != "manifest.json"
    }
    out["manifest.json"] = canonical_json(m_doc).encode("utf-8")
    return out


def test_crate_metadata_is_deterministic_byte_stable_and_sorted(tmp_path: Path) -> None:
    """R8: crate_metadata is deterministic, key-sorted, single-newline UTF-8, and order-free."""
    bundle_path, _, _, manifest = _build_bundle_fixture(tmp_path, subdir="det")
    names, members = _read_zip(bundle_path)
    assert names[0] == CRATE_NAME
    assert names == list(MEMBERS)

    other = {k: v for k, v in members.items() if k != CRATE_NAME}
    reversed_other = dict(reversed(list(other.items())))

    first = crate_metadata(other)
    second = crate_metadata(other)
    from_reversed = crate_metadata(reversed_other)

    assert first == second == from_reversed == members[CRATE_NAME]
    text = first.decode("utf-8")
    assert text.endswith("\n") and not text.endswith("\n\n")
    parsed = json.loads(text)
    assert text == json.dumps(parsed, indent=1, sort_keys=True, ensure_ascii=False) + "\n"

    # Manifest lists the crate member with its exact SHA-256 and byte length
    assert CRATE_NAME in manifest.members
    assert manifest.members[CRATE_NAME].sha256 == hashlib.sha256(first).hexdigest()
    assert manifest.members[CRATE_NAME].size == len(first)


@pytest.mark.parametrize(
    ("with_truth", "include_truth"),
    [(True, True), (True, False), (False, True)],
)
def test_crate_entities_properties_context_conforms_to_and_manifest_agreement(
    tmp_path: Path, with_truth: bool, include_truth: bool
) -> None:
    """R8: crate JSON-LD holds every standard entity, context, conformsTo, hash, and size."""
    label = f"wt{int(with_truth)}_it{int(include_truth)}"
    bundle_path, contract, record, manifest = _build_bundle_fixture(
        tmp_path, subdir=label, with_truth=with_truth, include_truth=include_truth
    )
    names, members = _read_zip(bundle_path)
    has_truth_file = with_truth and include_truth
    expected_non_crate = [
        m for m in MEMBERS if m != CRATE_NAME and (has_truth_file or m != "truth.parquet")
    ]
    assert names == [CRATE_NAME, *expected_non_crate]

    doc = json.loads(members[CRATE_NAME].decode("utf-8"))
    assert doc["@context"] == [
        "https://w3id.org/ro/crate/1.3/context",
        "https://w3id.org/ro/terms/workflow-run/context",
    ]
    graph = doc["@graph"]
    assert len(graph) == 7 + len(expected_non_crate)

    expected_run = "urn:uuid:" + str(
        uuid.uuid5(uuid.NAMESPACE_URL, f"honua-fire:{contract.digest()}:{record.run_id}")
    )
    rec_json = json.loads(members["run_record.json"].decode("utf-8"))
    claim_json = json.loads(members["claims.json"].decode("utf-8"))
    ledger_lines = [
        json.loads(line)
        for line in members["ledger_excerpt.jsonl"].decode("utf-8").splitlines()
        if line.strip()
    ]
    expected_end = next(
        e["ts"]
        for e in ledger_lines
        if e.get("kind") == "result" and e.get("payload", {}).get("run_id") == record.run_id
    )
    assert expected_end != rec_json["finished_at"]

    # Entity 1: Metadata descriptor
    assert graph[0] == {
        "@id": CRATE_NAME,
        "@type": "CreativeWork",
        "about": {"@id": "./"},
        "conformsTo": {"@id": RO_CRATE},
    }
    assert graph[0]["conformsTo"] == {"@id": "https://w3id.org/ro/crate/1.3"}

    # Entity 2: Root dataset
    assert graph[1] == {
        "@id": "./",
        "@type": "Dataset",
        "name": f"{contract.study_id}: {contract.contract_id}",
        "description": contract.question,
        "datePublished": expected_end,
        "license": {"@id": "#licence"},
        "conformsTo": {"@id": PROFILE},
        "hasPart": [{"@id": n} for n in expected_non_crate],
        "mentions": {"@id": expected_run},
    }
    assert graph[1]["conformsTo"] == {"@id": "https://w3id.org/ro/wfrun/process/0.6"}

    # Entity 3: Licence
    assert graph[2] == {
        "@id": "#licence",
        "@type": "CreativeWork",
        "name": "Licence not stated by the producer",
        "description": "The bundle does not state a licence for its data.",
    }

    # Entity 4: Profile
    assert graph[3] == {
        "@id": PROFILE,
        "@type": ["CreativeWork", "Profile"],
        "name": "Process Run Crate",
        "version": "0.6",
    }

    # Entity 5: SoftwareApplication
    assert graph[4] == {
        "@id": TOOL_URL,
        "@type": "SoftwareApplication",
        "name": "honua-fire",
        "url": TOOL_URL,
        "version": honua_fire.__version__,
    }

    # Entity 6: Producer
    assert graph[5] == {
        "@id": "#producer",
        "@type": "Organization",
        "name": "The producer of this bundle (not identified)",
    }

    # Entity 7: CreateAction
    expected_inputs = [
        {"@id": n}
        for n in ("contract.json", "predictions.parquet", "truth.parquet", "run_record.json")
        if n in expected_non_crate
    ]
    expected_outputs = [
        {"@id": n}
        for n in ("checks.json", "results.json", "claims.json", "ledger_excerpt.jsonl")
    ]
    assert graph[6] == {
        "@id": expected_run,
        "@type": "CreateAction",
        "name": f"Evaluation of run {record.run_id}",
        "description": f"Verdict: {claim_json['verdict']}. Contract {contract.digest()}.",
        "instrument": {"@id": TOOL_URL},
        "agent": {"@id": "#producer"},
        "object": expected_inputs,
        "result": expected_outputs,
        "startTime": rec_json["started_at"],
        "endTime": expected_end,
        "actionStatus": "http://schema.org/CompletedActionStatus",
    }

    # Entities 8+: File entities in MEMBERS order, hashes and sizes matching manifest.json
    expected_fmt = {
        "json": "application/json",
        "parquet": "application/vnd.apache.parquet",
        "jsonl": "application/jsonl",
    }
    for entity, name in zip(graph[7:], expected_non_crate, strict=True):
        assert entity["@id"] == name
        assert entity["@type"] == "File"
        assert entity["name"] == name
        assert isinstance(entity["description"], str) and entity["description"].endswith(".")
        assert entity["encodingFormat"] == expected_fmt[name.rsplit(".", 1)[1]]
        if name == "manifest.json":
            assert "contentSize" not in entity
            assert "sha256" not in entity
        else:
            assert entity["contentSize"] == str(manifest.members[name].size)
            assert entity["sha256"] == manifest.members[name].sha256
            assert entity["contentSize"] == str(len(members[name]))
            assert entity["sha256"] == hashlib.sha256(members[name]).hexdigest()

    # Replay of v2 bundle reaches L2_RECOMPUTED when truth is present or forecast has no truth
    rcpt = replay_bundle(bundle_path)
    assert rcpt.problems == ()
    if with_truth and not include_truth:
        assert rcpt.level == Level.L1_INTACT
        assert rcpt.notes
    else:
        assert rcpt.level == Level.L2_RECOMPUTED
        assert rcpt.notes == ()
        if not with_truth:
            assert rcpt.verdict == Verdict.FORECAST_NO_TRUTH


def test_crate_matches_standard_example_structure_and_uuid_rule() -> None:
    """R8: standard rocrate_example conforms to the same context, entity graph, and uuid5 rule."""
    raw_text = _EXAMPLE_CRATE.read_text(encoding="utf-8")
    assert raw_text.endswith("\n") and not raw_text.endswith("\n\n")
    ex = json.loads(raw_text)
    assert raw_text == json.dumps(ex, indent=1, sort_keys=True, ensure_ascii=False) + "\n"
    assert ex["@context"] == [
        f"{RO_CRATE}/context",
        "https://w3id.org/ro/terms/workflow-run/context",
    ]
    g = ex["@graph"]
    assert g[0]["@id"] == CRATE_NAME and g[0]["conformsTo"] == {"@id": RO_CRATE}
    root = g[1]
    assert root["@id"] == "./" and root["@type"] == "Dataset"
    assert root["conformsTo"] == {"@id": PROFILE}
    assert g[2]["@id"] == "#licence"
    assert g[3]["@id"] == PROFILE
    assert g[4]["@id"] == TOOL_URL and g[4]["@type"] == "SoftwareApplication"
    assert g[5]["@id"] == "#producer"
    action = g[6]
    assert action["@type"] == "CreateAction"
    assert root["mentions"] == {"@id": action["@id"]}
    assert root["datePublished"] == action["endTime"]
    assert action["endTime"] != action["startTime"]
    c_digest = action["description"].split("Contract ")[1].rstrip(".")
    run_id = action["name"].removeprefix("Evaluation of run ")
    expected_uuid = "urn:uuid:" + str(
        uuid.uuid5(uuid.NAMESPACE_URL, f"honua-fire:{c_digest}:{run_id}")
    )
    assert action["@id"] == expected_uuid
    part_ids = [part["@id"] for part in root["hasPart"]]
    file_entities = g[7:]
    assert [entity["@id"] for entity in file_entities] == part_ids
    assert set(part_ids) <= set(MEMBERS) - {CRATE_NAME}
    for entity in file_entities:
        assert entity["@type"] == "File"
        if entity["@id"] == "manifest.json":
            assert "sha256" not in entity and "contentSize" not in entity
        else:
            assert "sha256" in entity and "contentSize" in entity


def test_crate_metadata_end_time_from_ledger_result_line(tmp_path: Path) -> None:
    """R8: crate_metadata takes endTime and datePublished from the first result line of this run."""
    bundle_path, _, record, _ = _build_bundle_fixture(tmp_path, subdir="end_ts")
    _, members = _read_zip(bundle_path)
    other = {k: v for k, v in members.items() if k != CRATE_NAME}
    rec_json = json.loads(other["run_record.json"].decode("utf-8"))

    # Real ledger result line timestamp is used rather than run_record.finished_at
    first_doc = json.loads(crate_metadata(other).decode("utf-8"))
    expected_ts = "2026-08-01T12:02:00.000000Z"
    assert expected_ts != rec_json["finished_at"]
    assert first_doc["@graph"][1]["datePublished"] == expected_ts
    assert first_doc["@graph"][6]["endTime"] == expected_ts

    # When two result lines exist for this run, the first matching result line wins
    second_result = json.dumps(
        {
            "kind": "result",
            "ts": "2026-08-01T12:59:00.000000Z",
            "payload": {"run_id": record.run_id, "verdict": "SUPERIOR"},
        }
    )
    other["ledger_excerpt.jsonl"] = other["ledger_excerpt.jsonl"] + (second_result + "\n").encode(
        "utf-8"
    )
    doc_two = json.loads(crate_metadata(other).decode("utf-8"))
    assert doc_two["@graph"][1]["datePublished"] == expected_ts
    assert doc_two["@graph"][6]["endTime"] == expected_ts


def test_crate_metadata_end_time_falls_back_when_no_matching_result(tmp_path: Path) -> None:
    """R8: crate_metadata falls back to run_record.finished_at when no result line exists."""
    bundle_path, _, _, _ = _build_bundle_fixture(tmp_path, subdir="end_fallback")
    _, members = _read_zip(bundle_path)
    other = {k: v for k, v in members.items() if k != CRATE_NAME}
    rec_json = json.loads(other["run_record.json"].decode("utf-8"))

    # Keep only non-result ledger lines (declare and look)
    non_result_lines = [
        line
        for line in other["ledger_excerpt.jsonl"].decode("utf-8").splitlines()
        if line.strip() and json.loads(line).get("kind") != "result"
    ]
    other["ledger_excerpt.jsonl"] = ("\n".join(non_result_lines) + "\n").encode("utf-8")
    doc = json.loads(crate_metadata(other).decode("utf-8"))
    assert doc["@graph"][1]["datePublished"] == rec_json["finished_at"]
    assert doc["@graph"][6]["endTime"] == rec_json["finished_at"]

    # Empty ledger also falls back to finished_at
    other["ledger_excerpt.jsonl"] = b""
    doc_empty = json.loads(crate_metadata(other).decode("utf-8"))
    assert doc_empty["@graph"][1]["datePublished"] == rec_json["finished_at"]
    assert doc_empty["@graph"][6]["endTime"] == rec_json["finished_at"]


def test_crate_metadata_ignores_result_line_of_another_run(tmp_path: Path) -> None:
    """R8: crate_metadata ignores result lines belonging to other runs and rejects missing ts."""
    bundle_path, _, record, _ = _build_bundle_fixture(tmp_path, subdir="end_other_run")
    _, members = _read_zip(bundle_path)
    other = {k: v for k, v in members.items() if k != CRATE_NAME}
    rec_json = json.loads(other["run_record.json"].decode("utf-8"))

    other_run_line = json.dumps(
        {
            "kind": "result",
            "ts": "2026-08-01T15:00:00.000000Z",
            "payload": {"run_id": "some-other-run", "verdict": "SUPERIOR"},
        }
    )
    v26_shape_line = json.dumps(
        {
            "kind": "result",
            "run_id": record.run_id,
            "at": "2026-08-01T16:00:00.000000Z",
            "payload": None,
        }
    )

    # Only another run's result line (plus malformed v26-style line) -> falls back to finished_at
    other["ledger_excerpt.jsonl"] = (other_run_line + "\n" + v26_shape_line + "\n").encode("utf-8")
    doc_fb = json.loads(crate_metadata(other).decode("utf-8"))
    assert doc_fb["@graph"][1]["datePublished"] == rec_json["finished_at"]
    assert doc_fb["@graph"][6]["endTime"] == rec_json["finished_at"]

    # Another run's result line before this run's result line -> uses this run's ts
    own_ts = "2026-08-01T17:30:00.000000Z"
    own_run_line = json.dumps(
        {
            "kind": "result",
            "ts": own_ts,
            "payload": {"run_id": record.run_id, "verdict": "SUPERIOR"},
        }
    )
    other["ledger_excerpt.jsonl"] = (other_run_line + "\n" + own_run_line + "\n").encode("utf-8")
    doc_own = json.loads(crate_metadata(other).decode("utf-8"))
    assert doc_own["@graph"][1]["datePublished"] == own_ts
    assert doc_own["@graph"][6]["endTime"] == own_ts

    # A matching result line without a string 'ts' is refused
    missing_ts_line = json.dumps({"kind": "result", "payload": {"run_id": record.run_id}})
    other["ledger_excerpt.jsonl"] = (missing_ts_line + "\n").encode("utf-8")
    with pytest.raises(ValueError):
        crate_metadata(other)


def test_check_crate_and_verify_bundle_catch_missing_bad_json_char_flip_and_absent_member(
    tmp_path: Path,
) -> None:
    """R8: check_crate and verify_bundle return problems naming CRATE_NAME and level None."""
    bundle_path, _, _, _ = _build_bundle_fixture(tmp_path, subdir="tamper_full", include_truth=True)
    _, full_members = _read_zip(bundle_path)
    assert check_crate(full_members) == ()

    # 1. Missing crate member
    no_crate = {k: v for k, v in full_members.items() if k != CRATE_NAME}
    probs_missing = check_crate(no_crate)
    assert probs_missing and all(CRATE_NAME in p for p in probs_missing)
    p_missing = _write_zip(
        tmp_path / "missing_crate.firebundle",
        [(k, no_crate[k]) for k in MEMBERS if k in no_crate],
    )
    r_missing = verify_bundle(p_missing)
    assert r_missing.level is None
    assert any(CRATE_NAME in p for p in r_missing.problems)
    assert replay_bundle(p_missing) == r_missing

    # 2. Crate that is not JSON (manifest updated so step 2 passes and check_crate runs)
    bad_cases = (("broken", b"{not valid json"), ("utf8", b"\xff\xfe"), ("nan", b"NaN"))
    for label, bad_bytes in bad_cases:
        bad_map = _rewrite_manifest({**full_members, CRATE_NAME: bad_bytes})
        probs_bad = check_crate(bad_map)
        assert probs_bad and all(CRATE_NAME in p for p in probs_bad)
        p_bad = _write_zip(
            tmp_path / f"bad_json_{label}.firebundle",
            [(k, bad_map[k]) for k in MEMBERS],
        )
        r_bad = verify_bundle(p_bad)
        assert r_bad.level is None
        assert any(CRATE_NAME in p for p in r_bad.problems)
        assert replay_bundle(p_bad) == r_bad

    # 3. One changed character in valid JSON crate (manifest updated so check_crate runs)
    orig_crate = full_members[CRATE_NAME]
    assert b"Process Run Crate" in orig_crate
    one_char = orig_crate.replace(b"Process Run Crate", b"Process Run cratE", 1)
    assert len(one_char) == len(orig_crate)
    flipped_map = _rewrite_manifest({**full_members, CRATE_NAME: one_char})
    probs_flip = check_crate(flipped_map)
    assert probs_flip and all(CRATE_NAME in p for p in probs_flip)
    p_flip = _write_zip(
        tmp_path / "one_char_crate.firebundle",
        [(k, flipped_map[k]) for k in MEMBERS],
    )
    r_flip = verify_bundle(p_flip)
    assert r_flip.level is None
    assert any(CRATE_NAME in p for p in r_flip.problems)
    assert replay_bundle(p_flip) == r_flip

    # 4. Crate describing a member (truth.parquet) that is absent from the bundle
    absent_map = {k: v for k, v in full_members.items() if k != "truth.parquet"}
    # Keep the full crate (which still lists truth.parquet), update manifest to omit truth.parquet
    absent_map = _rewrite_manifest(absent_map, updates={"truth_included": False})
    probs_absent = check_crate(absent_map)
    assert probs_absent and all(CRATE_NAME in p for p in probs_absent)
    p_absent = _write_zip(
        tmp_path / "absent_member_crate.firebundle",
        [(k, absent_map[k]) for k in MEMBERS if k in absent_map],
    )
    r_absent = verify_bundle(p_absent)
    assert r_absent.level is None
    assert any(CRATE_NAME in p for p in r_absent.problems)
    assert replay_bundle(p_absent) == r_absent


def test_v1_bundle_is_refused(tmp_path: Path) -> None:
    """R8: schema v1 bundles (with or without a crate) and v1 Manifests are refused."""
    assert BUNDLE_SCHEMA == "honua.fire.bundle.v2"
    bundle_path, _, _, manifest = _build_bundle_fixture(tmp_path, subdir="v1_refuse")
    _, members = _read_zip(bundle_path)

    # Direct Manifest validation refuses v1
    v1_doc = {**manifest.model_dump(mode="json"), "schema_version": "honua.fire.bundle.v1"}
    with pytest.raises(ValueError):
        Manifest.model_validate_json(canonical_json(v1_doc))

    # Case A: classic v1 bundle (schema v1, no ro-crate-metadata.json)
    v1_no_crate = _rewrite_manifest(
        {k: v for k, v in members.items() if k != CRATE_NAME},
        updates={"schema_version": "honua.fire.bundle.v1"},
    )
    p_v1_a = _write_zip(
        tmp_path / "v1_no_crate.firebundle",
        [(k, v1_no_crate[k]) for k in MEMBERS if k in v1_no_crate],
    )
    r_a = verify_bundle(p_v1_a)
    assert r_a.level is None
    assert r_a.problems
    assert replay_bundle(p_v1_a) == r_a

    # Case B: v1 manifest even when ro-crate-metadata.json is present
    v1_with_crate = _rewrite_manifest(
        members, updates={"schema_version": "honua.fire.bundle.v1"}
    )
    p_v1_b = _write_zip(
        tmp_path / "v1_with_crate.firebundle",
        [(k, v1_with_crate[k]) for k in MEMBERS],
    )
    r_b = verify_bundle(p_v1_b)
    assert r_b.level is None
    assert any("manifest.json" in p for p in r_b.problems)
    assert replay_bundle(p_v1_b) == r_b


def test_crate_metadata_and_check_crate_refuse_invalid_inputs(tmp_path: Path) -> None:
    """R8: crate_metadata and check_crate raise ValueError for invalid argument kinds."""
    bundle_path, _, _, _ = _build_bundle_fixture(tmp_path, subdir="bad_args")
    _, members = _read_zip(bundle_path)
    other = {k: v for k, v in members.items() if k != CRATE_NAME}

    with pytest.raises(ValueError):
        crate_metadata("not-a-mapping")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        crate_metadata(members)  # includes CRATE_NAME
    with pytest.raises(ValueError):
        crate_metadata({**other, "unknown.json": b"{}"})
    with pytest.raises(ValueError):
        crate_metadata({**other, "manifest.json": "not-bytes"})  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        crate_metadata({k: v for k, v in other.items() if k != "manifest.json"})
    with pytest.raises(ValueError):
        crate_metadata({**other, "contract.json": b"[]"})
    with pytest.raises(ValueError):
        crate_metadata({**other, "contract.json": b"{}"})

    with pytest.raises(ValueError):
        check_crate("not-a-mapping")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        check_crate({**members, CRATE_NAME: "not-bytes"})  # type: ignore[dict-item]


def test_policy_register_dir_emits_no_warning_and_refuses_old_register_key(tmp_path: Path) -> None:
    """R11: Policy uses register_dir cleanly with no warnings and refuses 'register' in YAML."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pol = Policy(
            licences_allowed=("apache-2.0",),
            network_hosts=(),
            spend_cap_usd=0.0,
            register_dir=str(REGISTER_EXAMPLE),
        )
        assert pol.register_dir == str(REGISTER_EXAMPLE)
        assert default_policy().register_dir is None
    assert caught == []

    old_yaml = tmp_path / "old.yaml"
    old_yaml.write_text(
        f"licences_allowed:\n  - apache-2.0\nnetwork_hosts: []\nspend_cap_usd: 0.0\n"
        f"register: {REGISTER_EXAMPLE}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_policy(old_yaml)
