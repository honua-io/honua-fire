"""Tests for the M4 Independent Blind Evaluation Harness & Protocol."""

from __future__ import annotations

import json
import re
import socket
from pathlib import Path

import pytest

from honua_fire.contracts import CheckFamily
from honua_fire.evals.blind_eval import (
    BlindCaseOutcome,
    BlindProtocolViolationError,
    ImmutableAttemptError,
    IndependentValidationStatus,
    RateWithDenominator,
    ReleaseCandidateFreeze,
    SelfCertificationError,
    default_m4_schema_example_path,
    evaluate_blind_suite,
    load_attempt_ledger,
    load_blind_manifest,
    publish_attempt,
    retire_disclosed_cases,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

WORKSTATION_PATH_PATTERNS = (
    re.compile(r"/home/[a-zA-Z0-9._-]+/"),
    re.compile(r"/Users/[a-zA-Z0-9._-]+/"),
    re.compile(r"[A-Za-z]:\\"),
)


def _sample_freeze() -> ReleaseCandidateFreeze:
    return ReleaseCandidateFreeze(
        release_version="0.1.0-rc1",
        code_digest="a1b2c3d4e5f60718293a4b5c6d7e8f90",
        frozen_at_utc="2026-12-15T00:00:00Z",
        acceptance_rules={
            "require_intended_reason": True,
            "zero_denominator_policy": "none",
            "allow_author_independent_flag": False,
        },
        author_identities=("author-lead", "honua-core-team"),
        author_organizations=("honua-io",),
    )


def test_schema_example_loads_and_has_zero_workstation_paths() -> None:
    """Verify schema_example.yaml loads cleanly and M4 protocol files contain no workstation paths."""
    manifest = load_blind_manifest(default_m4_schema_example_path())
    assert manifest.manifest_id == "m4-external-template-v1"
    assert len(manifest.active_cases()) == 6
    assert len(manifest.reserved_unseen_slot_ids) == 3

    files_to_scan = [
        default_m4_schema_example_path(),
        REPO_ROOT / "evals" / "m4_blind_protocol" / "README.md",
        REPO_ROOT / "src" / "honua_fire" / "evals" / "blind_eval.py",
    ]
    for path in files_to_scan:
        content = path.read_text(encoding="utf-8")
        for pattern in WORKSTATION_PATH_PATTERNS:
            match = pattern.search(content)
            assert match is None, (
                f"Found forbidden workstation path {match.group(0)!r} in {path.relative_to(REPO_ROOT)}"
            )


def test_detection_rate_false_positive_denominators_and_metric_only_comparison(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact family detection rates, FP rate, zero-denominators=None, and L2 head-to-head."""

    def _forbid_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("Network call attempted during offline M4 blind evaluation.")

    monkeypatch.setattr(socket, "socket", _forbid_network)

    freeze = _sample_freeze()
    manifest = load_blind_manifest(default_m4_schema_example_path())

    # 4 faults:
    # - blind_g1_s2_boa_double_offset: honua catches (intended reason), metric-only misses
    # - blind_g2_wind_unit_mph_fault: honua catches (intended reason), metric-only catches
    # - blind_g4_peer_threshold_leak: honua flags BUT wrong reason -> counts as MISSED!
    # - blind_g5_protocol_a_b_substitution: ENVIRONMENT_FAILURE -> excluded from assessed denominator!
    # 2 clean controls:
    # - blind_g1_s2_boa_clean_control: honua PASS, metric-only PASS
    # - blind_g4_nested_calibration_clean: honua FALSE POSITIVE, metric-only PASS
    outcomes = [
        BlindCaseOutcome(
            case_id="blind_g1_s2_boa_double_offset",
            assessment_status="ASSESSED",
            honua_detected_fault=True,
            honua_finding="DOUBLE_BOA_OFFSET_APPLIED",
            honua_matched_reason=True,
            metric_only_detected_fault=False,
            review_duration_seconds=12.0,
        ),
        BlindCaseOutcome(
            case_id="blind_g1_s2_boa_clean_control",
            assessment_status="ASSESSED",
            honua_detected_fault=False,
            honua_finding="CLEAN_PASS",
            honua_matched_reason=True,
            metric_only_detected_fault=False,
            review_duration_seconds=8.0,
        ),
        BlindCaseOutcome(
            case_id="blind_g2_wind_unit_mph_fault",
            assessment_status="ASSESSED",
            honua_detected_fault=True,
            honua_finding="PHYSICS_GOLDEN_VALUE_MISMATCH",
            honua_matched_reason=True,
            metric_only_detected_fault=True,
            review_duration_seconds=15.0,
        ),
        BlindCaseOutcome(
            case_id="blind_g4_peer_threshold_leak",
            assessment_status="ASSESSED",
            honua_detected_fault=True,
            honua_finding="UNRELATED_SCHEMA_WARNING",
            honua_matched_reason=False,  # Wrong reason => MUST count as missed!
            metric_only_detected_fault=False,
            review_duration_seconds=20.0,
        ),
        BlindCaseOutcome(
            case_id="blind_g4_nested_calibration_clean",
            assessment_status="ASSESSED",
            honua_detected_fault=True,  # False positive on clean control!
            honua_finding="SPURIOUS_ALERT",
            honua_matched_reason=False,
            metric_only_detected_fault=False,
            review_duration_seconds=10.0,
        ),
        BlindCaseOutcome(
            case_id="blind_g5_protocol_a_b_substitution",
            assessment_status="ENVIRONMENT_FAILURE",
            environment_error="Missing optional archive fixture in isolated runner.",
            review_duration_seconds=5.0,
        ),
    ]

    report = evaluate_blind_suite(freeze, manifest, outcomes)

    # Default status MUST remain PENDING_EXTERNAL_REVIEWER!
    assert report.independent_validation_status == IndependentValidationStatus.PENDING_EXTERNAL_REVIEWER

    # Overall fault detection: 2/3 assessed faults (G1 + G2 hit; G4 wrong-reason missed; G5 env failure excluded)
    assert report.total_cases == 6
    assert report.assessed_fault_cases == 3
    assert report.assessed_clean_cases == 2
    assert report.overall_detection_rate == RateWithDenominator.from_counts(2, 3)
    assert report.missed_faults == ("blind_g4_peer_threshold_leak",)
    assert report.environment_failures == ("blind_g5_protocol_a_b_substitution",)
    assert report.unassessable_cases == ()

    # Clean control false-positive rate: 1/2
    assert report.false_positive_rate == RateWithDenominator.from_counts(1, 2)
    assert report.false_positives == ("blind_g4_nested_calibration_clean",)

    # Per-family detection rates with exact denominators (None on 0 assessed!)
    assert report.by_fault_family[CheckFamily.G1_INPUTS.value].detection_rate == RateWithDenominator.from_counts(1, 1)
    assert report.by_fault_family[CheckFamily.G2_PHYSICS.value].detection_rate == RateWithDenominator.from_counts(1, 1)
    assert report.by_fault_family[CheckFamily.G3_AVAILABILITY.value].detection_rate.denominator == 0
    assert report.by_fault_family[CheckFamily.G3_AVAILABILITY.value].detection_rate.rate is None
    assert report.by_fault_family[CheckFamily.G4_LEAKAGE.value].detection_rate == RateWithDenominator.from_counts(0, 1)
    assert report.by_fault_family[CheckFamily.G5_COMPARISON.value].detection_rate.denominator == 0
    assert report.by_fault_family[CheckFamily.G5_COMPARISON.value].detection_rate.rate is None
    assert report.by_fault_family[CheckFamily.G6_INTERPRETATION.value].detection_rate.rate is None

    # Head-to-head comparison vs ordinary L2 metric-only reproduction on the exact same 3 assessed faults:
    comp = report.comparison_vs_metric_only
    assert comp.shared_assessed_faults == 3
    assert comp.honua_fault_detection == RateWithDenominator.from_counts(2, 3)
    assert comp.metric_only_fault_detection == RateWithDenominator.from_counts(1, 3)
    assert comp.detection_lift == pytest.approx(1 / 3, abs=1e-5)
    assert comp.caught_by_honua_only == ("blind_g1_s2_boa_double_offset",)
    assert comp.caught_by_both == ("blind_g2_wind_unit_mph_fault",)
    assert comp.caught_by_metric_only == ()
    assert comp.missed_by_both == ("blind_g4_peer_threshold_leak",)
    assert comp.honua_false_positive_rate == RateWithDenominator.from_counts(1, 2)
    assert comp.metric_only_false_positive_rate == RateWithDenominator.from_counts(0, 2)

    # Review duration math: [12, 8, 15, 20, 10, 5] -> sum=70.0, median=11.0
    assert report.total_review_duration_seconds == 70.0
    assert report.median_review_duration_seconds == 11.0

    # JSON & Markdown rendering include key disclosures.
    parsed = json.loads(report.to_json())
    assert parsed["independent_validation_status"] == "PENDING_EXTERNAL_REVIEWER"
    md = report.to_markdown()
    assert "PENDING_EXTERNAL_REVIEWER" in md
    assert "Head-to-Head vs Ordinary Metric-Only Reproduction (L2)" in md
    assert "What This Does Not Show" in md
    assert "N/A (0/0)" in md


def test_anti_self_certification_refuses_author_independent_flag() -> None:
    """Authors can NEVER flip claim_independent=True on self-authored runs; external attestation required."""
    freeze = _sample_freeze()
    base_manifest = load_blind_manifest(default_m4_schema_example_path())
    outcomes = [
        BlindCaseOutcome(
            case_id=c.case_id,
            assessment_status="ASSESSED",
            honua_detected_fault=not c.is_clean_control,
            honua_finding=c.expected_finding,
            honua_matched_reason=True,
            metric_only_detected_fault=False,
            review_duration_seconds=5.0,
        )
        for c in base_manifest.active_cases()
    ]

    # 1. Same author identity attempting claim_independent=True -> HARD REFUSAL!
    author_manifest = base_manifest.model_copy(
        update={
            "reviewer_id": "author-lead",
            "reviewer_organization": "external-org",
            "external_attestation_digest": "f" * 64,
        }
    )
    with pytest.raises(SelfCertificationError, match="self-evaluation can never be labeled independent"):
        evaluate_blind_suite(freeze, author_manifest, outcomes, claim_independent=True)

    # Without claim_independent=True, author run succeeds but stays strictly PENDING_EXTERNAL_REVIEWER.
    author_report = evaluate_blind_suite(freeze, author_manifest, outcomes, claim_independent=False)
    assert author_report.independent_validation_status == IndependentValidationStatus.PENDING_EXTERNAL_REVIEWER

    # 2. Same organization attempting claim_independent=True -> HARD REFUSAL!
    same_org_manifest = base_manifest.model_copy(
        update={
            "reviewer_id": "colleague-02",
            "reviewer_organization": "honua-io",
            "external_attestation_digest": "e" * 64,
        }
    )
    with pytest.raises(SelfCertificationError, match="overlaps release-candidate authors"):
        evaluate_blind_suite(freeze, same_org_manifest, outcomes, claim_independent=True)

    # 3. External reviewer WITHOUT attestation digest attempting claim_independent=True -> HARD REFUSAL!
    with pytest.raises(SelfCertificationError, match="No external reviewer attestation digest"):
        evaluate_blind_suite(freeze, base_manifest, outcomes, claim_independent=True)

    # 4. Disjoint external reviewer WITH external attestation digest -> EXTERNAL_EVIDENCE_LINKED.
    attested_manifest = base_manifest.model_copy(
        update={"external_attestation_digest": "9" * 64}
    )
    ext_report = evaluate_blind_suite(freeze, attested_manifest, outcomes, claim_independent=True)
    assert ext_report.independent_validation_status == IndependentValidationStatus.EXTERNAL_EVIDENCE_LINKED


def test_immutable_first_attempt_ledger_and_case_retirement(tmp_path: Path) -> None:
    """Verify immutable first-attempt publication, post-tuning logging, freeze ordering, and case retirement."""
    freeze = _sample_freeze()
    manifest = load_blind_manifest(default_m4_schema_example_path())
    outcomes = [
        BlindCaseOutcome(
            case_id=c.case_id,
            assessment_status="ASSESSED",
            honua_detected_fault=not c.is_clean_control,
            honua_finding=c.expected_finding,
            honua_matched_reason=True,
            metric_only_detected_fault=False,
            review_duration_seconds=3.0,
        )
        for c in manifest.active_cases()
    ]

    ledger_path = tmp_path / "m4_attempts.jsonl"

    # Cannot publish attempt #2 before immutable attempt #1.
    attempt2_early = evaluate_blind_suite(freeze, manifest, outcomes, attempt_number=2)
    with pytest.raises(ImmutableAttemptError, match="before publishing immutable attempt_number=1"):
        publish_attempt(attempt2_early, ledger_path)

    # Publish immutable attempt #1.
    attempt1 = evaluate_blind_suite(freeze, manifest, outcomes, attempt_number=1)
    assert attempt1.attempt_label == "first_attempt_pre_tuning"
    rec1 = publish_attempt(attempt1, ledger_path, published_at_utc="2026-12-20T01:00:00Z")
    assert rec1.is_first_attempt is True

    # Attempting to overwrite / republish attempt #1 raises ImmutableAttemptError!
    with pytest.raises(ImmutableAttemptError, match="already immutably published"):
        publish_attempt(attempt1, ledger_path, published_at_utc="2026-12-20T02:00:00Z")

    # Post-tuning follow-up publishes cleanly as attempt #2 while keeping attempt #1 intact.
    attempt2 = evaluate_blind_suite(freeze, manifest, outcomes, attempt_number=2)
    assert attempt2.attempt_label == "post_tuning_followup"
    rec2 = publish_attempt(attempt2, ledger_path, published_at_utc="2026-12-21T01:00:00Z")
    assert rec2.is_first_attempt is False

    ledger_entries = load_attempt_ledger(ledger_path)
    assert len(ledger_entries) == 2
    assert ledger_entries[0].attempt_number == 1
    assert ledger_entries[0].report_digest == rec1.report_digest
    assert ledger_entries[1].attempt_number == 2

    # Freeze must predate manifest disclosure.
    late_freeze = ReleaseCandidateFreeze(
        release_version="0.1.0-rc2",
        code_digest="1122334455667788",
        frozen_at_utc="2026-12-25T00:00:00Z",  # AFTER manifest disclosed_at_utc (2026-12-20)
        acceptance_rules={"require_intended_reason": True},
        author_identities=("author-lead",),
    )
    with pytest.raises(BlindProtocolViolationError, match="post-dates manifest disclosure"):
        evaluate_blind_suite(late_freeze, manifest, outcomes)

    # Retiring disclosed cases moves them into regression and blocks blind reuse while preserving unseen slots.
    registry = retire_disclosed_cases(manifest, additional_reserved_slots=("blind_round2_slot_04",))
    assert len(registry.retired_regression_case_ids) == 6
    assert registry.reserved_unseen_slot_ids == (
        "blind_round2_slot_01",
        "blind_round2_slot_02",
        "blind_round2_slot_03",
        "blind_round2_slot_04",
    )

    with pytest.raises(BlindProtocolViolationError, match="cannot be reused as blind cases"):
        evaluate_blind_suite(
            freeze,
            manifest,
            outcomes,
            retired_case_ids=registry.retired_regression_case_ids,
        )


def test_all_unassessable_cases_yield_none_rates() -> None:
    """When all cases are unassessable, detection/FP/lift rates are None (never 0.0)."""
    freeze = _sample_freeze()
    manifest = load_blind_manifest(default_m4_schema_example_path())
    outcomes = [
        BlindCaseOutcome(
            case_id=c.case_id,
            assessment_status="UNASSESSABLE",
            review_duration_seconds=1.0,
        )
        for c in manifest.active_cases()
    ]
    report = evaluate_blind_suite(freeze, manifest, outcomes)
    assert report.assessed_cases == 0
    assert report.overall_detection_rate.rate is None
    assert report.false_positive_rate.rate is None
    assert report.comparison_vs_metric_only.detection_lift is None
    assert len(report.unassessable_cases) == 6
