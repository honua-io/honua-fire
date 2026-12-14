"""Independent evidence checks at the producer and portable verifier boundaries."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import pytest

from honua_fire.bundles import create_firebundle, replay_firebundle, verify_firebundle
from honua_fire.claims import (
    build_claim_record,
    build_claims_document,
    decision_kwargs_from_contract,
)
from honua_fire.contracts import CheckFamily, CheckResult, CheckStatus, ClaimState, EvidenceLevel
from honua_fire.studies.e1_triage import _compare_retrospective_pair, run_e1_triage
from honua_fire.studies.e2_dfmc import (
    PROTOCOL_B_REPORT,
    _protocol_a_truth,
    _protocol_a_truth_hash,
    _protocol_b_pooled_discrepancies,
    _resolve_e2_paths,
    run_e2_dfmc,
)


def _e1_bundle(directory: Path, scenario: str) -> Path:
    # True effect and both limits are 0.0000002 below the 0.01 boundary.
    frame = pd.DataFrame({
        "fire_key": list("abcdef"), "total": 20, "loss": 8,
        "candidate_auc": 0.8099998, "baseline_auc": 0.8,
        "candidate_cap_d": 4.0, "baseline_cap_d": 3.0,
    })
    result = _compare_retrospective_pair(
        frame, cohort="forward_n38", candidate_arm="candidate", comparator_arm="baseline",
        exclusions={}, required_checks={}, n_bootstrap=100, seed=42,
    )
    contract, pb = result.contract, result.bootstrap
    assert contract.inference.n_bootstrap == pb.n_bootstrap == 100
    checks = {key: CheckStatus.PASS for key in contract.validity.required_checks}
    level = EvidenceLevel.L2_METRIC_REPLAY
    meta = dict(run_id=scenario, study_id=contract.study_id, contract_digest=contract.sha256(), evidence_level=level)

    def claim(index: int, offset: float):
        return build_claim_record(
            **meta, claim_id=f"e1.test.{index}", study_status=contract.validity.study_status,
            availability_mode=contract.time_and_geography.availability_mode,
            candidate_name="candidate", baseline_name="baseline", metric_name="mean_incident_auroc",
            metric_units="auroc", metric_direction=contract.inference.direction, alpha=contract.inference.alpha,
            required_checks=checks, oriented_effect=pb.oriented_effect + offset,
            ci_low=pb.oriented_ci_low + offset, ci_high=pb.oriented_ci_high + offset, n_independent_units=6,
            **decision_kwargs_from_contract(contract),
        )

    claims = [claim(1, 0)]
    assert claims[0].state == ClaimState.INCONCLUSIVE
    if scenario == "false_superior":
        claims.append(claim(2, 4e-7))
        assert claims[-1].state == ClaimState.SUPERIOR

    metrics = {
        "paired_bootstrap": pb.model_dump(mode="json"),
        "minimum_meaningful_effect": 0.01,
        "candidate_destroyed_found": 24.0, "comparator_destroyed_found": 18.0,
        "additional_destroyed_in_budget": 6.0, "directional_ci_low_gt_zero": True,
        "coverage_summary": "n_fires=6 | delta_auroc=+0.0100 | extra_destroyed_top20=+6.0",
    }
    rows = pd.DataFrame({
        "unit_id": frame.fire_key, "cluster_id": frame.fire_key,
        "candidate_value": frame.candidate_auc, "baseline_value": frame.baseline_auc,
        "n_structures": frame.total, "n_destroyed": frame.loss,
        "candidate_found": frame.candidate_cap_d, "baseline_found": frame.baseline_cap_d,
    })
    if scenario == "extra":
        metrics["additional_destroyed_in_budget"] = 999999.0
        metrics["coverage_summary"] = "n_fires=6 | delta_auroc=+0.0100 | extra_destroyed_top20=+999999.0"
    elif scenario == "slots":
        rows.loc[[0, 1], "candidate_found"] = [5.0, 3.0]
    elif scenario == "truth":
        rows.loc[[0, 1], "n_destroyed"] = [9, 7]
    elif scenario == "threshold":
        metrics["minimum_meaningful_effect"] = 0.0100001
    elif scenario == "draws":
        del metrics["paired_bootstrap"]["n_bootstrap"]
    elif scenario == "wins":
        metrics["paired_bootstrap"]["wins"] = 6.1
    return create_firebundle(
        directory / f"{scenario}.firebundle", run_id=scenario, contract=contract, comparison_id=contract.contract_id,
        adapter_id="tabular_archived_predictions_l2", adapter_stages=("score", "decide"),
        evidence_level=level, folds={"n": 6}, metrics=metrics,
        checks=[CheckResult(check_id=k, family=CheckFamily.G1_INPUTS, status=v) for k, v in checks.items()],
        claims_doc=build_claims_document(**meta, claims=claims), aligned_rows=rows, seeds={"bootstrap": 42},
        tolerances={"metric_atol": 0.01 if scenario == "tolerance" else 1e-6},
    )


def test_e1_budget_replay(tmp_path: Path) -> None:
    path = _e1_bundle(tmp_path, "clean")
    verification = verify_firebundle(path)
    assert verification.ok, verification.errors
    assert replay_firebundle(path, mode="archived-predictions").matched


@pytest.mark.parametrize(("scenario", "reason"), [
    ("false_superior", "recomputed=INCONCLUSIVE"),
    ("tolerance", "metric_atol"),
    ("extra", "additional_destroyed_in_budget"),
    ("slots", "impossible"),
    ("truth", "truth_hash"),
    ("threshold", "minimum_meaningful_effect"),
    ("draws", "n_bootstrap"),
    ("wins", "wins"),
])
def test_e1_edited_evidence_rejected(tmp_path: Path, scenario: str, reason: str) -> None:
    path = _e1_bundle(tmp_path, scenario)
    verification = verify_firebundle(path)
    assert not verification.ok and verification.recomputation_status == "DIVERGED"
    assert any(reason in err for err in verification.errors), verification.errors
    assert not replay_firebundle(path, mode="archived-predictions").matched


def test_e2_truth_keyed_to_station_hours() -> None:
    df = pd.DataFrame({
        "station_id": ["a", "b"], "episode_id": ["1", "2"],
        "time_utc": ["2020-01-01", "2021-01-01"], "dfmc_10h_pct": [4.0, 5.0], "dist_coast_km": 9.0,
    })
    digest = _protocol_a_truth_hash(_protocol_a_truth(df))
    assert digest == _protocol_a_truth_hash(_protocol_a_truth(df.iloc[::-1]))
    df["dfmc_10h_pct"] = [5.0, 4.0]
    assert digest != _protocol_a_truth_hash(_protocol_a_truth(df))
    with pytest.raises(ValueError, match="duplicate"):
        _protocol_a_truth(pd.concat([df, df]))
    with pytest.raises(ValueError, match="disjoint"):
        _protocol_a_truth(df.assign(station_id="a"))


@pytest.fixture
def archive() -> Path:
    path = Path(os.environ.get("FIRE_ARCHIVE", "")).expanduser()
    if not (path / "w5_decisive_tests" / "dfmc_hourly_weather" / "results.json").is_file():
        pytest.skip("Local archive unavailable")
    return path


def test_e1_rejects_diverging_structure_predictions(archive: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original = pd.read_parquet

    def reverse(*args, **kwargs):
        rows = original(*args, **kwargs)
        rows["clay_4x_plus_spectral"] = 1.0 - rows["clay_4x_plus_spectral"]
        return rows

    monkeypatch.setattr(pd, "read_parquet", reverse)
    with pytest.raises(ValueError, match="clay_4x_plus_spectral AUROC or budget diverged"):
        run_e1_triage(archive)


def test_e2_audit_required_and_source_bound(archive: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    report = run_e2_dfmc(archive, n_bootstrap=100, run_placebo_continuity_audit=False)
    check = next(c for c in report.check_results if c.check_id.startswith("g6_"))
    assert check.status == CheckStatus.NOT_RUN
    row = report.get_comparison(
        protocol="protocol_a_loeo_n15", subset="all_episodes", hrrr_product="f01", learner="hgbr",
        aggregation="equal_episode", comparison="hourly_hrrr_vs_daily_gridmet",
    )
    assert row.claim.state == ClaimState.INSUFFICIENT_EVIDENCE
    assert row.contract.inference.n_bootstrap == row.bootstrap.n_bootstrap == 100

    path = _resolve_e2_paths(archive)["loeo_preds"]
    original = pd.read_csv

    def permute(source, *args, **kwargs):
        rows = original(source, *args, **kwargs)
        if source == path:
            rows["dfmc_10h_pct"] = rows.dfmc_10h_pct.iloc[::-1].to_numpy()
        return rows

    monkeypatch.setattr(pd, "read_csv", permute)
    with pytest.raises(ValueError, match="diverged from the source"):
        run_e2_dfmc(archive)


def test_e2_pooled_discrepancies_require_matching_table_and_arm(archive: Path, tmp_path: Path) -> None:
    report = run_e2_dfmc(archive, n_bootstrap=100, run_placebo_continuity_audit=False)
    comparisons = [item for item in report.comparisons if item.protocol == "protocol_b_forward_25km_n8"]
    data = json.loads(_resolve_e2_paths(archive)["results_json"].read_text())
    source = (archive / PROTOCOL_B_REPORT).read_text()
    table = tmp_path / "report.md"
    table.write_text(source.replace("2.321 / 2.521", "2.321 / 2.504"))
    records = _protocol_b_pooled_discrepancies(table, data, comparisons)
    assert len(records) == 15
    assert "e2-protob-f00-hgbr-pooled-rmse" not in {r.discrepancy_id for r in records}

    table.write_text(source.replace("2.321 / 2.521", "2.321 / missing"))
    with pytest.raises(ValueError, match="Malformed"):
        _protocol_b_pooled_discrepancies(table, data, comparisons)

    table.write_text(source)
    block = data["by_hrrr_product"]["f00"]["protocol_b_forward_25km"]["hgbr"]
    block["subsets"]["all"]["arms"]["Hourly_HRRR_Base"]["rmse"] = 9.1234
    with pytest.raises(ValueError, match="arm and contrast disagree"):
        _protocol_b_pooled_discrepancies(table, data, comparisons)
