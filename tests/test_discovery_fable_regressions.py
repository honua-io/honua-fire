"""Adversarial regression tests closing Stage 2 B2/B3/B4 audit probes."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from honua_fire.contracts import CheckStatus, canonical_json_dumps
from honua_fire.discovery.delayed_report import (
    InteractionDecisionRule,
    build_delayed_report_demo_inputs,
    evaluate_delayed_report_actions,
    package_delayed_report_bundle,
    simulate_delayed_report_actions,
    verify_delayed_report_bundle,
)
from honua_fire.discovery.exposure import (
    CandidateIncidentSpec,
    DatasetExposureLedger,
    ExposureContaminationError,
    ExposureLedgerIntegrityError,
    ExposureRecord,
)
from honua_fire.discovery.leak_audit import (
    PipelineStageSnapshot,
    hash_feature_rows,
    run_end_to_end_leakage_audit,
)
from honua_fire.discovery.native_replay import (
    run_and_package_native_experiment,
    verify_and_replay_native_bundle,
)
from honua_fire.discovery.within_fire_adaptive import (
    build_within_fire_mixed_regime_inputs,
    default_within_fire_adaptive_spec,
)


def _rewrite_zip(
    src: Path,
    dst: Path,
    *,
    edits: dict[str, bytes] | None = None,
    manifest_edit: Any = None,
    rehash: bool = True,
) -> Path:
    with zipfile.ZipFile(src, "r") as zin:
        members = {name: zin.read(name) for name in zin.namelist()}
    members.update(edits or {})
    manifest = json.loads(members["manifest.json"].decode("utf-8"))
    if rehash:
        for name in list(manifest["files"]):
            manifest["files"][name] = hashlib.sha256(members[name]).hexdigest()
    if manifest_edit is not None:
        manifest_edit(manifest)
    members["manifest.json"] = canonical_json_dumps(manifest).encode("utf-8")
    with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name in sorted(members):
            zout.writestr(name, members[name])
    return dst


def _make_balanced_df(n_target: int = 80, target_pos: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    frames = []
    for grp in ["G0", "G1", "G2", "G3", "TARGET"]:
        n = n_target if grp == "TARGET" else 50
        x1 = rng.normal(size=n)
        x2 = rng.normal(size=n)
        p = 1.0 / (1.0 + np.exp(-(0.8 * x1 - 0.5 * x2 - 0.3)))
        y = (rng.uniform(size=n) < p).astype(int)
        if grp == "TARGET":
            y = np.array([1] * target_pos + [0] * (n - target_pos), dtype=int)
            rng.shuffle(y)
        frames.append(
            pd.DataFrame(
                {"unit_id": [f"{grp}_{i:03d}" for i in range(n)], "grp": grp, "x1": x1, "x2": x2, "y": y}
            )
        )
    return pd.concat(frames, ignore_index=True)


def _fit_snapshot(
    df: pd.DataFrame,
    feats: list[str],
    *,
    report_decisions: bool = True,
    score_bump: np.ndarray | None = None,
) -> PipelineStageSnapshot:
    tr = df["grp"] != "TARGET"
    te = df["grp"] == "TARGET"
    clf = LogisticRegression(max_iter=300)
    clf.fit(df.loc[tr, feats], df.loc[tr, "y"])
    tdf = df.loc[te].reset_index(drop=True)
    scores = clf.decision_function(tdf[feats]).astype(float)
    if score_bump is not None:
        scores = scores + score_bump
    order = np.argsort(-scores, kind="mergesort")
    top = tuple(str(tdf.loc[i, "unit_id"]) for i in order[:20])
    thr = float(scores[order[min(20, len(order)) - 1]])
    acts = tuple("inspect" if uid in set(top) else "defer" for uid in tdf["unit_id"])
    return PipelineStageSnapshot(
        heldout_unit_ids=tuple(str(u) for u in tdf["unit_id"]),
        heldout_scores=tuple(float(v) for v in scores),
        selected_top_k_ids=top if report_decisions else (),
        final_actions=acts if report_decisions else (),
        thresholds={"cut": thr} if report_decisions else {},
        training_feature_row_hashes=hash_feature_rows(df.loc[tr], unit_id_col="unit_id", feature_cols=feats),
        target_feature_row_hashes=hash_feature_rows(tdf, unit_id_col="unit_id", feature_cols=feats),
    )


def test_leak_audit_catches_balanced_mean_tiny_score_roster_filter_and_missing_decisions() -> None:
    bal_df = _make_balanced_df(n_target=80, target_pos=40)

    # 1. Balanced 50/50 held-out global label mean leak -> caught by all_ones_or_zeros.
    def _global_mean_leak(df: pd.DataFrame) -> PipelineStageSnapshot:
        d = df.copy()
        d["x1gm"] = d["x1"] * d["y"].mean()
        return _fit_snapshot(d, ["x1", "x2", "x1gm"])

    r_gm = run_end_to_end_leakage_audit(
        bal_df, _global_mean_leak, pipeline_name="gm_bal", group_col="grp", heldout_group="TARGET", label_col="y"
    )
    assert r_gm.isolated is False
    assert r_gm.status == CheckStatus.FAIL
    assert r_gm.first_leaking_stage == "training_features"
    assert any(p.perturbation == "all_ones_or_zeros" and not p.isolated for p in r_gm.perturbations)

    # 2. Tiny 5e-7 score leak -> caught by tightened default score_atol=1e-12.
    def _tiny_score_leak(df: pd.DataFrame) -> PipelineStageSnapshot:
        bump = 5e-7 * df.loc[df["grp"] == "TARGET", "y"].to_numpy(dtype=float)
        return _fit_snapshot(df, ["x1", "x2"], report_decisions=False, score_bump=bump)

    r_tiny = run_end_to_end_leakage_audit(
        bal_df, _tiny_score_leak, pipeline_name="tiny_5e7", group_col="grp", heldout_group="TARGET", label_col="y"
    )
    assert r_tiny.isolated is False
    assert r_tiny.first_leaking_stage == "model_scores"

    # 3. Held-out row filtering by label -> returns structured failure instead of raising ValueError.
    def _filter_heldout(df: pd.DataFrame) -> PipelineStageSnapshot:
        keep = ~((df["grp"] == "TARGET") & (df["y"] == 0) & (df["x2"] > 0.5))
        return _fit_snapshot(df.loc[keep].reset_index(drop=True), ["x1", "x2"])

    r_filt = run_end_to_end_leakage_audit(
        bal_df, _filter_heldout, pipeline_name="filt_ho", group_col="grp", heldout_group="TARGET", label_col="y"
    )
    assert r_filt.isolated is False
    assert r_filt.first_leaking_stage == "heldout_roster_membership"

    # 4. Scores-only snapshot: flagged in summary when optional, fails when require_decision_trace=True.
    def _clean_scores_only(df: pd.DataFrame) -> PipelineStageSnapshot:
        return _fit_snapshot(df, ["x1", "x2"], report_decisions=False)

    r_opt = run_end_to_end_leakage_audit(
        bal_df, _clean_scores_only, pipeline_name="scores_only", group_col="grp", heldout_group="TARGET", label_col="y"
    )
    assert r_opt.isolated is True
    assert r_opt.decisions_checked is False
    assert "scores-only" in r_opt.summary

    r_req = run_end_to_end_leakage_audit(
        bal_df,
        _clean_scores_only,
        pipeline_name="scores_only_strict",
        group_col="grp",
        heldout_group="TARGET",
        label_col="y",
        require_decision_trace=True,
    )
    assert r_req.isolated is False
    assert r_req.decisions_checked is False
    assert r_req.first_leaking_stage == "missing_decision_trace"


def test_exposure_ledger_case_whitespace_hash_chain_and_missing_ledger_gate(tmp_path: Path) -> None:
    ledger = DatasetExposureLedger(tmp_path / "exp.jsonl")
    first = ledger.record(
        ExposureRecord(
            study_id="s1",
            contract_digest="sha256:aaa",
            run_id="r1",
            incident_id="CALDOR_2021",
            incident_group_id="CA-ENF-024030",
            role="train",
            labels_accessed=True,
        )
    )
    before = ledger.path.read_text(encoding="utf-8")
    second = ledger.record(
        ExposureRecord(
            study_id="s1",
            contract_digest="sha256:aaa",
            run_id="r2",
            incident_id="DIXIE_2021",
            role="evaluate_dev",
            labels_accessed=True,
        )
    )
    after = ledger.path.read_text(encoding="utf-8")
    assert after.startswith(before)
    assert first.record_sha256 is not None
    assert second.prev_record_sha256 == first.record_sha256

    # Case and whitespace drift on incident_id and incident_group_id are blocked.
    for cand in (
        CandidateIncidentSpec(incident_id="caldor_2021"),
        CandidateIncidentSpec(incident_id="  CALDOR_2021  "),
        CandidateIncidentSpec(incident_id="OTHER", incident_group_id=" ca-enf-024030 "),
    ):
        with pytest.raises(ExposureContaminationError):
            ledger.assert_confirmatory_isolation([cand], proposed_study_id="confirm")

    # Tampering a line (labels_accessed true->false or incident rename) raises integrity error.
    tampered_label = DatasetExposureLedger(tmp_path / "tamper_label.jsonl")
    tampered_label.path.write_text(
        before.replace('"labels_accessed":true', '"labels_accessed":false'), encoding="utf-8"
    )
    with pytest.raises(ExposureLedgerIntegrityError, match="record_sha256 mismatch"):
        tampered_label.read_records()

    # Corrupt JSON line raises ExposureLedgerIntegrityError.
    corrupt = DatasetExposureLedger(tmp_path / "corrupt.jsonl")
    corrupt.path.write_text(before + "{not valid json\n", encoding="utf-8")
    with pytest.raises(ExposureLedgerIntegrityError, match="Corrupt exposure ledger JSON"):
        corrupt.read_records()

    # Deleted or empty ledger is blocked when require_existing_ledger=True.
    missing = DatasetExposureLedger(tmp_path / "missing.jsonl")
    rep = missing.audit_candidate_cohort(
        [CandidateIncidentSpec(incident_id="CALDOR_2021")],
        proposed_study_id="confirm",
        require_existing_ledger=True,
    )
    assert rep.ledger_exists_and_nonempty is False
    assert rep.confirmatory_eligible is False
    with pytest.raises(ExposureContaminationError, match="missing or empty"):
        missing.assert_confirmatory_isolation(
            [CandidateIncidentSpec(incident_id="CALDOR_2021")],
            proposed_study_id="confirm",
            require_existing_ledger=True,
        )


def test_delayed_report_fable_bundle_and_provenance_tamper(tmp_path: Path) -> None:
    inputs = build_delayed_report_demo_inputs(n_blocks_per_panel=6, n_sites_per_event=60)
    rule = InteractionDecisionRule(
        study_id="discovery.fable_b4.v1",
        required_primary_panels=("california_sim", "west_2020_22_sim"),
        n_bootstrap=300,
        budget_slots=40,
    )

    # 1. Simulator refuses observed_field_reports even with None simulated noise params.
    spoof_rule = rule.model_copy(
        update={
            "feedback_provenance": "observed_field_reports",
            "simulated_sensitivity": None,
            "simulated_specificity": None,
        }
    )
    with pytest.raises(ValueError, match="observed_field_reports"):
        simulate_delayed_report_actions(inputs, spoof_rule)
    with pytest.raises(ValueError, match="observed_field_reports"):
        package_delayed_report_bundle(inputs, spoof_rule, tmp_path / "spoof.zip")

    base_bundle, _ = package_delayed_report_bundle(inputs, rule, tmp_path / "base.zip")

    # 2. Manifest provenance & source_module_sha256 edits are rejected.
    r_prov = verify_delayed_report_bundle(
        _rewrite_zip(
            base_bundle,
            tmp_path / "bad_prov.zip",
            manifest_edit=lambda m: m.__setitem__("feedback_provenance", "observed_field_reports"),
            rehash=False,
        )
    )
    assert r_prov.ok is False
    assert "feedback_provenance_mismatch" in r_prov.violations

    r_src = verify_delayed_report_bundle(
        _rewrite_zip(
            base_bundle,
            tmp_path / "bad_src.zip",
            manifest_edit=lambda m: m.__setitem__("source_module_sha256", "deadbeef"),
            rehash=False,
        )
    )
    assert r_src.ok is False
    assert "source_module_sha256_mismatch" in r_src.violations

    # 3. Edited verdict.json panel numbers (with rehash) AND dropped manifest entry both fail.
    with zipfile.ZipFile(base_bundle, "r") as zf:
        vj = json.loads(zf.read("verdict.json").decode("utf-8"))
    vj["panel_results"][0]["interaction_pp"] = -50.0
    edited_bytes = canonical_json_dumps(vj).encode("utf-8")

    r_num = verify_delayed_report_bundle(
        _rewrite_zip(base_bundle, tmp_path / "bad_num.zip", edits={"verdict.json": edited_bytes})
    )
    assert r_num.ok is False
    assert "verdict_payload_mismatch" in r_num.violations

    r_drop = verify_delayed_report_bundle(
        _rewrite_zip(
            base_bundle,
            tmp_path / "drop_verdict.zip",
            edits={"verdict.json": edited_bytes},
            manifest_edit=lambda m: m["files"].pop("verdict.json"),
            rehash=False,
        )
    )
    assert r_drop.ok is False
    assert r_drop.manifest_intact is False
    assert "manifest_missing_file_entry:verdict.json" in r_drop.violations


def test_delayed_report_fable_ledger_invariants_and_native_tamper(tmp_path: Path) -> None:
    inputs = build_delayed_report_demo_inputs(n_blocks_per_panel=6, n_sites_per_event=60)
    rule = InteractionDecisionRule(
        study_id="discovery.fable_b4_ledger.v1",
        required_primary_panels=("california_sim", "west_2020_22_sim"),
        n_bootstrap=300,
        budget_slots=40,
    )
    actions = simulate_delayed_report_actions(inputs, rule)

    # 1. No-report arm consumption, batch-2 excess, +1s avail, cross-arm outcome overwrite.
    nr_bad = actions.copy()
    nr_bad.loc[nr_bad["arm"].str.endswith("_no_reports"), "reports_consumed_count"] = 5
    v_nr = evaluate_delayed_report_actions(nr_bad, rule)
    assert v_nr.verdict == "INVALID_EVALUATION"
    assert any("no_reports_arm_consumed_reports" in x for x in v_nr.violations)

    ex_bad = actions.copy()
    dl_mask = ex_bad["arm"].str.endswith("_delayed")
    ex_bad.loc[dl_mask & (ex_bad["batch_idx"] == 2), "reports_consumed_count"] = 10
    v_ex = evaluate_delayed_report_actions(ex_bad, rule)
    assert v_ex.verdict == "INVALID_EVALUATION"
    assert any("excess_reports_consumed" in x for x in v_ex.violations)

    ts_bad = actions.copy()
    ts_bad.loc[dl_mask, "report_available_utc"] = (
        pd.to_datetime(ts_bad.loc[dl_mask, "decision_utc"], utc=True) + pd.Timedelta(seconds=1)
    ).map(lambda t: t.isoformat())
    v_ts = evaluate_delayed_report_actions(ts_bad, rule)
    assert v_ts.verdict == "INVALID_EVALUATION"
    assert any("early_feedback_timestamp" in x for x in v_ts.violations)

    out_bad = actions.copy()
    out_bad.loc[out_bad["arm"] == "both_no_reports", "sealed_outcome"] = 1
    v_out = evaluate_delayed_report_actions(out_bad, rule)
    assert v_out.verdict == "INVALID_EVALUATION"
    assert any("inconsistent_sealed_outcome_across_arms" in x for x in v_out.violations)

    # 2. Small events (n_sites < n_batches) and remainder budget slots (55 / 10) work cleanly.
    small_inputs = build_delayed_report_demo_inputs(n_blocks_per_panel=6, n_sites_per_event=8)
    v_small = evaluate_delayed_report_actions(simulate_delayed_report_actions(small_inputs, rule), rule)
    assert v_small.verdict != "INVALID_EVALUATION"
    assert v_small.violations == ()

    odd_rule = rule.model_copy(update={"budget_slots": 55})
    odd_actions = simulate_delayed_report_actions(inputs, odd_rule)
    assert int(odd_actions.groupby(["event_id", "arm"]).size().min()) == 55
    assert int(odd_actions.groupby(["event_id", "arm"]).size().max()) == 55

    # 3. Native replay bundle rejects edited summary.json payload and dropped manifest files.
    n_inputs = build_within_fire_mixed_regime_inputs(n_blocks_per_panel=6)
    n_spec = default_within_fire_adaptive_spec(n_bootstrap=300)
    n_bundle, _, _ = run_and_package_native_experiment(n_spec, n_inputs, tmp_path / "native.zip")
    with zipfile.ZipFile(n_bundle, "r") as zf:
        sj = json.loads(zf.read("summary.json").decode("utf-8"))
    sj["contrasts"][0]["gain_pp"] = 99.0
    sj_bytes = canonical_json_dumps(sj).encode("utf-8")

    rn_num = verify_and_replay_native_bundle(
        _rewrite_zip(n_bundle, tmp_path / "native_bad_num.zip", edits={"summary.json": sj_bytes})
    )
    assert rn_num.ok is False
    assert "summary_payload_mismatch" in rn_num.violations

    rn_drop = verify_and_replay_native_bundle(
        _rewrite_zip(
            n_bundle,
            tmp_path / "native_drop.zip",
            manifest_edit=lambda m: m["files"].pop("summary.json"),
            rehash=False,
        )
    )
    assert rn_drop.ok is False
    assert rn_drop.manifest_intact is False
    assert "manifest_missing_file_entry:summary.json" in rn_drop.violations
