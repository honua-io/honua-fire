"""Tests for Stage 2 P0 scientific discovery core: feasibility, leakage, and exposure."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from honua_fire.contracts import CheckStatus
from honua_fire.discovery.exposure import (
    CandidateIncidentSpec,
    DatasetExposureLedger,
    ExposureContaminationError,
    ExposureRecord,
    haversine_distance_m,
)
from honua_fire.discovery.feasibility import (
    aggregate_topk_table_from_rows,
    audit_coverage_and_zeros,
    compute_fractional_topk_captures,
    evaluate_contrast_feasibility,
    evaluate_oracle_ceiling,
    exact_multinomial_bootstrap_bounds,
    summarize_subgroup_support,
)
from honua_fire.discovery.leak_audit import (
    PipelineStageSnapshot,
    build_mosquito_fallback_leak_fixture,
    run_end_to_end_leakage_audit,
    run_mosquito_fallback_leak_regression,
)


def test_fractional_topk_tie_splitting_and_aggregation() -> None:
    # 5 scores with a 3-way tie at the top-2 boundary: score 0.9 (y=1) is definite;
    # three items at 0.5 (two y=1, one y=0) split the 1 remaining slot -> +2/3 captures.
    scores = [0.9, 0.5, 0.5, 0.5, 0.1]
    outcomes = [1, 1, 1, 0, 1]
    got = compute_fractional_topk_captures(scores, outcomes, budget_k=2)
    assert got == pytest.approx(1.0 + 2.0 / 3.0, abs=1e-12)

    df = pd.DataFrame(
        {
            "incident": ["F1"] * 5 + ["F2"] * 4,
            "y": outcomes + [1, 0, 1, 0],
            "tree": scores + [0.9, 0.8, 0.2, 0.1],
            "clay": [0.1, 0.9, 0.8, 0.2, 0.0] + [0.2, 0.1, 0.9, 0.8],
        }
    )
    table = aggregate_topk_table_from_rows(
        df, incident_col="incident", outcome_col="y", arm_cols=["tree", "clay"], budget_k=2
    )
    assert table.loc["F1", "tree"] == pytest.approx(1.0 + 2.0 / 3.0, abs=1e-12)
    assert table.loc["F1", "clay"] == pytest.approx(2.0, abs=1e-12)
    assert table.loc["F2", "tree"] == pytest.approx(1.0, abs=1e-12)


def test_oracle_ceiling_kills_unpromising_menu_and_checks_exact_bounds() -> None:
    # 24 fires where per-fire hindsight gains sum to 44 (+1.8333/fire), matching
    # Astra's day+3 structure where exact lower 95% bound falls below +1.0/fire.
    gains = [0] * 10 + [1] * 4 + [2] * 4 + [3] * 2 + [4] * 1 + [5] * 1 + [6] * 1 + [11] * 1
    assert len(gains) == 24 and sum(gains) == 44
    base = np.full(24, 39.0)
    df = pd.DataFrame(
        {
            "tree": base,
            "clay": base + np.array(gains, dtype=float),
            "linear": base - 2.0,
        },
        index=[f"FIRE_{i:02d}" for i in range(24)],
    )
    res = evaluate_oracle_ceiling(
        df,
        horizon="day+3",
        menu_arms=("tree", "clay", "linear"),
        fixed_baseline_arm="tree",
        required_lower_bound=1.0,
        compute_exact_bootstrap=True,
        exact_scale=1,
    )
    assert res.promotable is False
    assert res.scope == "pre_experiment_feasibility_diagnostic"
    assert res.gain_per_incident == pytest.approx(44.0 / 24.0, abs=1e-9)
    assert res.exact_bootstrap_ci_low is not None
    assert res.exact_bootstrap_ci_low < 1.0
    assert res.verdict == "CEILING_BELOW_THRESHOLD"

    # A clearly high-ceiling menu clears the threshold and reports FEASIBLE_TO_TEST.
    df_high = pd.DataFrame(
        {
            "tree": np.full(12, 20.0),
            "specialist": np.full(12, 25.0),
        },
        index=[f"H_{i:02d}" for i in range(12)],
    )
    res_high = evaluate_oracle_ceiling(
        df_high,
        horizon="day+3",
        menu_arms=("tree", "specialist"),
        fixed_baseline_arm="tree",
        required_lower_bound=1.0,
        compute_exact_bootstrap=True,
        exact_scale=1,
    )
    assert res_high.verdict == "FEASIBLE_TO_TEST"
    assert res_high.exact_bootstrap_ci_low == pytest.approx(5.0, abs=1e-9)

    # Exact multinomial bootstrap matches analytical constant case and rejects bad scale.
    lo, hi = exact_multinomial_bootstrap_bounds([2.0, 2.0, 2.0, 2.0], scale=1)
    assert (lo, hi) == (2.0, 2.0)
    with pytest.raises(ValueError, match="representable at 1/1"):
        exact_multinomial_bootstrap_bounds([0.0, 0.5, 1.0], scale=1)

    # Auto-selected denominator (exact_scale=None) handles fractional tie-split menus cleanly.
    frac_df = pd.DataFrame(
        {
            "arm1": [0.5, 2.0 / 3.0, 0.5, 1.0, 1.0],
            "arm2": [1.0, 0.0, 0.5, 1.5, 2.0],
        },
        index=["A", "B", "C", "D", "E"],
    )
    res_frac = evaluate_oracle_ceiling(
        frac_df,
        horizon="day+3",
        menu_arms=("arm1", "arm2"),
        fixed_baseline_arm="arm1",
        required_lower_bound=0.1,
        compute_exact_bootstrap=True,
        exact_scale=None,
    )
    assert res_frac.exact_bootstrap_ci_low is not None
    assert res_frac.exact_bootstrap_ci_high is not None
    assert res_frac.exact_bootstrap_ci_low <= res_frac.gain_per_incident <= res_frac.exact_bootstrap_ci_high


def test_exact_multinomial_bootstrap_zero_neartie_disagreements() -> None:
    import itertools
    from collections import Counter
    from fractions import Fraction

    def _brute(vals: list[int]) -> tuple[list[tuple[int, int]], int]:
        n = len(vals)
        counts: Counter[int] = Counter()
        for combo in itertools.product(range(n), repeat=n):
            counts[sum(vals[i] for i in combo)] += 1
        return sorted(counts.items()), n**n

    def _inv(items: list[tuple[int, int]], total: int, p: Fraction) -> int:
        acc = 0
        for s_val, cnt in items:
            acc += cnt
            if Fraction(acc, total) >= p:
                return s_val
        return items[-1][0]

    for vals in ([0, 1, 3, 7], [0, 2, 2, 5, 11], [-3, 0, 1, 1, 4, 9]):
        items, total = _brute(vals)
        n = len(vals)
        acc = 0
        for _, cnt in items:
            acc += cnt
            alpha_frac = 2 * Fraction(acc, total)
            if alpha_frac >= 1:
                break
            af = float(alpha_frac)
            b_lo = float(Fraction(_inv(items, total, Fraction(af) / 2), n))
            b_hi = float(Fraction(_inv(items, total, 1 - Fraction(af) / 2), n))
            m_lo, m_hi = exact_multinomial_bootstrap_bounds(vals, alpha=af, scale=1)
            assert m_lo == pytest.approx(b_lo, abs=1e-12)
            assert m_hi == pytest.approx(b_hi, abs=1e-12)


def test_oracle_ceiling_reproduces_astra_day3_aws_metrics_if_present() -> None:
    fire_archive = os.environ.get("FIRE_ARCHIVE", "").strip()
    if not fire_archive:
        pytest.skip("FIRE_ARCHIVE not set")
    metrics_csv = (
        Path(fire_archive).resolve().parent
        / "experiments"
        / "honua_fire_80ef7e0"
        / "overnight"
        / "aws"
        / "refit1"
        / "metrics.csv"
    )
    if not metrics_csv.is_file():
        pytest.skip("Astra overnight AWS metrics.csv not present")
    df = pd.read_csv(metrics_csv)
    d3 = df[df["day"] == 3].pivot(index="incident", columns="arm", values="top100")
    res = evaluate_oracle_ceiling(
        d3,
        horizon="day+3",
        menu_arms=("tree", "linear", "context", "clay"),
        required_lower_bound=1.0,
        n_bootstrap=10_000,
        seed=20261214,
        compute_exact_bootstrap=True,
        exact_scale=1,
    )
    assert res.strongest_fixed_arm == "tree"
    assert res.fixed_total == pytest.approx(941.0, abs=1e-6)
    assert res.oracle_total == pytest.approx(985.0, abs=1e-6)
    assert res.gain_per_incident == pytest.approx(44.0 / 24.0, abs=1e-6)
    assert res.exact_bootstrap_ci_low == pytest.approx(0.875, abs=1e-6)
    assert res.verdict == "CEILING_BELOW_THRESHOLD"


def test_coverage_vs_observed_zero_and_contrast_power_audits() -> None:
    rows = pd.DataFrame(
        {
            "incident": ["F1"] * 4 + ["F2"] * 4 + ["F3"] * 4,
            "has_optical": [False] * 4 + [True] * 4 + [True, True, False, False],
            "dnbr": [np.nan] * 4 + [0.0, 0.0, 0.0, 0.0] + [0.4, 0.0, np.nan, np.nan],
        }
    )
    cov = audit_coverage_and_zeros(
        rows,
        sensor_name="sentinel2_optical",
        incident_col="incident",
        has_coverage_col="has_optical",
        value_col="dnbr",
    )
    assert cov.missing_coverage_records == 6
    assert cov.observed_zero_records == 5
    assert cov.observed_positive_records == 1
    assert cov.zero_coverage_incidents == 1
    assert cov.zero_detection_covered_incidents == 1
    assert cov.median_usable_share == pytest.approx(0.5, abs=1e-9)

    # Thin within-fire contrast (e.g. n=3 West forest/urban overlap) -> INSUFFICIENT_SUPPORT
    thin = evaluate_contrast_feasibility(
        contrast_name="west_2020_22_urban_vs_forest",
        n_paired_clusters=3,
        target_margin=2.0,
        paired_sd=10.0,
        min_required_clusters=5,
    )
    assert thin.verdict == "INSUFFICIENT_SUPPORT"

    # Noisy moderate sample -> UNDERPOWERED_CONTRAST
    under = evaluate_contrast_feasibility(
        contrast_name="noisy_subgroup",
        n_paired_clusters=8,
        target_margin=2.0,
        paired_sd=12.0,
    )
    assert under.verdict == "UNDERPOWERED_CONTRAST"
    assert under.clusters_needed_for_power is not None and under.clusters_needed_for_power > 8

    # Well-powered contrast -> FEASIBLE_TO_TEST
    powered = evaluate_contrast_feasibility(
        contrast_name="broad_california_interaction",
        n_paired_clusters=43,
        target_margin=2.0,
        paired_sd=4.0,
    )
    assert powered.verdict == "FEASIBLE_TO_TEST"
    assert powered.inference_method == "student_t_noncentral"
    assert powered.estimated_power_at_margin is not None and powered.estimated_power_at_margin > 0.8

    # Small-sample Student-t MDE (df = n - 1) is strictly more conservative than normal z-MDE.
    z_sum = float(stats.norm.ppf(0.975) + stats.norm.ppf(0.80))
    for n_small in range(6, 11):
        res_small = evaluate_contrast_feasibility(
            contrast_name=f"small_n_{n_small}",
            n_paired_clusters=n_small,
            target_margin=2.0,
            paired_sd=3.0,
            alpha=0.05,
            target_power=0.80,
        )
        normal_z_mde = z_sum * 3.0 / np.sqrt(n_small)
        normal_z_n = int(np.ceil((z_sum * 3.0 / 2.0) ** 2))
        assert res_small.inference_method == "student_t_noncentral"
        assert res_small.minimum_detectable_effect is not None
        assert res_small.minimum_detectable_effect > normal_z_mde
        assert res_small.clusters_needed_for_power is not None
        assert res_small.clusters_needed_for_power >= normal_z_n

    # Verify exact iterative clusters_needed_for_power is the minimal n clearing target_power.
    n_req = res_small.clusters_needed_for_power
    assert n_req is not None and n_req >= 2
    at_req = evaluate_contrast_feasibility(
        contrast_name="at_exact_n",
        n_paired_clusters=n_req,
        target_margin=2.0,
        paired_sd=3.0,
        min_required_clusters=2,
    )
    below_req = evaluate_contrast_feasibility(
        contrast_name="below_exact_n",
        n_paired_clusters=n_req - 1,
        target_margin=2.0,
        paired_sd=3.0,
        min_required_clusters=2,
    )
    assert at_req.estimated_power_at_margin is not None and at_req.estimated_power_at_margin >= 0.80
    assert below_req.estimated_power_at_margin is not None and below_req.estimated_power_at_margin < 0.80

    # Handle n=2 cleanly and n=1 safely without df=0 failure.
    n2 = evaluate_contrast_feasibility(
        contrast_name="minimal_n2",
        n_paired_clusters=2,
        target_margin=2.0,
        paired_sd=1.0,
        min_required_clusters=2,
    )
    assert n2.minimum_detectable_effect is not None and np.isfinite(n2.minimum_detectable_effect)
    n1 = evaluate_contrast_feasibility(
        contrast_name="minimal_n1",
        n_paired_clusters=1,
        target_margin=2.0,
        paired_sd=1.0,
        min_required_clusters=1,
    )
    assert n1.verdict == "INSUFFICIENT_SUPPORT"

    sub = summarize_subgroup_support(
        {
            "ca_urban_forest": {"shared_events": 8, "shared_blocks": 8},
            "west_urban_forest": {"shared_events": 3, "shared_blocks": 3},
        }
    )
    assert sub["ca_urban_forest"]["verdict"] == "FEASIBLE_TO_TEST"
    assert sub["west_urban_forest"]["verdict"] == "INSUFFICIENT_SUPPORT"


def test_end_to_end_leakage_audit_catches_mosquito_prefire_lofo_and_passes_clean() -> None:
    leaky = run_mosquito_fallback_leak_regression(include_cross_year_prefire_lofo=True)
    assert leaky.determinism_verified is True
    assert leaky.isolated is False
    assert leaky.status == CheckStatus.FAIL
    assert leaky.first_leaking_stage == "training_features"
    assert len(leaky.perturbations) == 3
    for pert in leaky.perturbations:
        assert pert.isolated is False
        assert pert.changed_training_feature_rows > 0
        assert pert.changed_scores > 0
    assert leaky.to_check_result().status == CheckStatus.FAIL

    clean = run_mosquito_fallback_leak_regression(include_cross_year_prefire_lofo=False)
    assert clean.determinism_verified is True
    assert clean.isolated is True
    assert clean.status == CheckStatus.PASS
    assert clean.first_leaking_stage is None
    for pert in clean.perturbations:
        assert pert.isolated is True
        assert pert.changed_training_feature_rows == 0
        assert pert.changed_scores == 0
        assert pert.replaced_in_top_k == 0
        assert pert.changed_actions == 0
    assert clean.to_check_result().status == CheckStatus.PASS


def test_end_to_end_leakage_audit_catches_nondeterminism_and_arrival_gate() -> None:
    fixture = build_mosquito_fallback_leak_fixture(n_earlier_fires=3, n_target_units=20)
    calls = {"n": 0}

    def _nondet(df: pd.DataFrame) -> PipelineStageSnapshot:
        calls["n"] += 1
        sub = df[df["incident_id"] == "MOSQUITO_2022"]
        return PipelineStageSnapshot(
            heldout_unit_ids=tuple(sub["unit_id"].astype(str)),
            heldout_scores=tuple(float(calls["n"]) for _ in range(len(sub))),
        )

    nd_rep = run_end_to_end_leakage_audit(
        fixture,
        _nondet,
        pipeline_name="nondet",
        group_col="incident_id",
        heldout_group="MOSQUITO_2022",
        label_col="y_destroyed",
    )
    assert nd_rep.determinism_verified is False
    assert nd_rep.isolated is False
    assert nd_rep.first_leaking_stage == "nondeterministic_baseline"

    def _early_label_use(df: pd.DataFrame) -> PipelineStageSnapshot:
        sub = df[df["incident_id"] == "MOSQUITO_2022"]
        return PipelineStageSnapshot(
            heldout_unit_ids=tuple(sub["unit_id"].astype(str)),
            heldout_scores=tuple(0.5 for _ in range(len(sub))),
            label_timestamps_violated=2,
        )

    ts_rep = run_end_to_end_leakage_audit(
        fixture,
        _early_label_use,
        pipeline_name="early_label_gate",
        group_col="incident_id",
        heldout_group="MOSQUITO_2022",
        label_col="y_destroyed",
        perturbations=("complement_binary",),
    )
    assert ts_rep.isolated is False
    assert ts_rep.first_leaking_stage == "arrival_time_gate"


def test_cross_contract_exposure_ledger_and_confirmatory_gate(tmp_path: Path) -> None:
    # Forbids storing exposure ledger inside the Git worktree.
    repo_root = Path(__file__).resolve().parents[1]
    if (repo_root / ".git").exists():
        with pytest.raises(ValueError, match="outside Git"):
            DatasetExposureLedger(repo_root / "bad_exposure.jsonl")

    ledger = DatasetExposureLedger(tmp_path / "exposure.jsonl")
    ledger.record_many(
        [
            ExposureRecord(
                study_id="E1_dev",
                contract_digest="aaa111",
                run_id="r1",
                incident_id="MOSQUITO_2022",
                incident_group_id="GRP_SIERRA_2022",
                role="evaluate_dev",
                labels_accessed=True,
                centroid_lat=39.0000,
                centroid_lon=-120.7000,
            ),
            ExposureRecord(
                study_id="M5_discover_only",
                contract_digest="bbb222",
                run_id="r2",
                incident_id="FEATURES_ONLY_2025",
                role="diagnose",
                labels_accessed=False,
                centroid_lat=38.5000,
                centroid_lon=-121.0000,
            ),
        ]
    )

    assert haversine_distance_m(39.0, -120.7, 39.0004, -120.7) < 100.0

    # Proposed cohort under a brand-new contract: catches direct ID, group match,
    # renamed nearby neighbor (< 100 m), features-only touch, and truly untouched site.
    candidates = [
        CandidateIncidentSpec(incident_id="MOSQUITO_2022"),
        CandidateIncidentSpec(incident_id="SISTER_FIRE", incident_group_id="GRP_SIERRA_2022"),
        CandidateIncidentSpec(
            incident_id="USGS_RENAMED_NEARBY", centroid_lat=39.0004, centroid_lon=-120.7000
        ),
        CandidateIncidentSpec(incident_id="FEATURES_ONLY_2025"),
        CandidateIncidentSpec(
            incident_id="FRESH_2026_FIRE", centroid_lat=41.5000, centroid_lon=-122.5000
        ),
    ]
    report = ledger.audit_candidate_cohort(
        candidates, proposed_study_id="confirm_2026", proximity_buffer_m=100.0
    )
    by_id = {item.incident_id: item for item in report.incidents}
    assert report.unknown_external_history is True
    assert report.confirmatory_eligible is False
    assert report.n_exposed_labels == 3
    assert report.n_seen_features_only == 1
    assert report.n_untouched_local == 1
    assert by_id["MOSQUITO_2022"].status == "EXPOSED_LABELS"
    assert by_id["SISTER_FIRE"].matches[0].match_reason == "incident_group_id"
    assert by_id["USGS_RENAMED_NEARBY"].matches[0].match_reason == "spatial_proximity"
    assert by_id["FEATURES_ONLY_2025"].status == "SEEN_FEATURES_ONLY"
    assert by_id["FRESH_2026_FIRE"].status == "UNTOUCHED_LOCAL"

    with pytest.raises(ExposureContaminationError, match="already label-exposed"):
        ledger.assert_confirmatory_isolation(
            candidates, proposed_study_id="confirm_2026", proximity_buffer_m=100.0
        )

    # Fresh untouched-only cohort passes the local gate (still noting unknown external history).
    clean_rep = ledger.assert_confirmatory_isolation(
        [candidates[-1]], proposed_study_id="confirm_2026_clean", proximity_buffer_m=100.0
    )
    assert clean_rep.confirmatory_eligible is True
    assert clean_rep.unknown_external_history is True
