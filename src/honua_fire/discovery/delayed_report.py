"""End-to-end native replayable discovery study: delayed-report sensor-value decay.

Encodes the exact multi-panel signed interaction question directly (rather than
coercing a shrinking sensor benefit into a generic positive-margin SUPERIOR test):
- ``interaction = (both - neither | delayed_reports) - (both - neither | no_reports)``
- Explicitly specifies ``expected_sign`` ('negative' or 'positive'), separate
  ``required_primary_panels`` (never pooled), leave-one-block-out sign consistency,
  and ``standalone_sensor_min_lower_bound`` for the no-report sensor benefit.
- Strictly separates ``simulated_delayed_reports`` from ``observed_field_reports``.
- Packages frozen inputs, source module SHA-256 pins, immutable action ledger,
  paired contrasts, and verdict into a self-contained replayable bundle.
- Fresh-process verification rejects early feedback, missing batches, duplicate
  inspections, provenance spoofing, and reversed interactions.
"""

from __future__ import annotations

import hashlib
import inspect
import io
import json
import math
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from honua_fire.contracts import canonical_json_dumps, sha256_canonical
from honua_fire.discovery.native_replay import (
    read_and_verify_zip_bundle,
    run_subprocess_verifier,
    write_verified_zip_bundle,
)
from honua_fire.discovery.within_fire_adaptive import normalize_geospatial_roster
from honua_fire.metrics.typed_metrics import paired_cluster_mean_ci

InteractionSign = Literal["negative", "positive"]
FeedbackProvenance = Literal["simulated_delayed_reports", "observed_field_reports"]
InteractionVerdict = Literal[
    "INTERACTION_SUPPORTED",
    "INTERACTION_NOT_SUPPORTED",
    "INSUFFICIENT_EVIDENCE",
    "INVALID_EVALUATION",
]

REQUIRED_ARMS: tuple[str, ...] = (
    "both_delayed",
    "neither_delayed",
    "both_no_reports",
    "neither_no_reports",
)


class InteractionDecisionRule(BaseModel):
    """Executable multi-panel interaction decision rule."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    study_id: str = Field(min_length=1)
    expected_sign: InteractionSign = "negative"
    required_primary_panels: tuple[str, ...] = Field(min_length=1)
    require_all_block_deletions_same_sign: bool = True
    standalone_sensor_min_lower_bound: float = 2.0
    min_blocks_per_panel: int = Field(default=5, ge=2)
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    n_bootstrap: int = Field(default=2_000, ge=200)
    seed: int = 20261214
    n_batches: int = Field(default=10, ge=2)
    budget_slots: int = Field(default=50, ge=10)
    feedback_delay_batches: int = Field(default=1, ge=1)
    feedback_provenance: FeedbackProvenance = "simulated_delayed_reports"
    simulated_sensitivity: float | None = Field(default=0.80, ge=0.0, le=1.0)
    simulated_specificity: float | None = Field(default=0.98, ge=0.0, le=1.0)

    def sha256(self) -> str:
        return sha256_canonical(self.model_dump(mode="json"))


class PanelInteractionSummary(BaseModel):
    """Per-panel paired block-level results for the delayed-report interaction."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    panel_id: str
    n_events: int = Field(ge=0)
    n_blocks: int = Field(ge=0)
    no_report_heat_gain_pp: float
    no_report_ci_low_pp: float
    no_report_ci_high_pp: float
    delayed_report_heat_gain_pp: float
    delayed_report_ci_low_pp: float
    delayed_report_ci_high_pp: float
    interaction_pp: float
    interaction_ci_low_pp: float
    interaction_ci_high_pp: float
    leave_one_block_min_pp: float
    leave_one_block_max_pp: float
    all_block_deletions_same_sign: bool
    standalone_sensor_gate_passed: bool
    interaction_excludes_zero_in_expected_sign: bool
    panel_passed: bool


class DelayedReportStudyVerdict(BaseModel):
    """Structured verdict for a packaged or replayed delayed-report discovery study."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    study_id: str
    rule_digest: str
    feedback_provenance: FeedbackProvenance
    verdict: InteractionVerdict
    panel_results: tuple[PanelInteractionSummary, ...]
    violations: tuple[str, ...] = ()
    what_this_does_not_show: tuple[str, ...] = (
        "Simulated delayed reports are not observed field returns.",
        "This exploratory interaction does not justify an operational dispatch rule.",
    )


class DelayedReportVerificationResult(BaseModel):
    """Outcome of strict bundle integrity, invariant, and fresh-process replay checks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bundle_path: str
    ok: bool
    manifest_intact: bool
    actions_exact_match: bool
    fresh_process_replayed: bool
    verdict: InteractionVerdict
    violations: tuple[str, ...] = ()
    n_actions_verified: int = Field(ge=0)


def _deterministic_report_noise(
    event_id: str,
    site_id: str,
    true_outcome: int,
    *,
    sensitivity: float,
    specificity: float,
) -> int:
    digest = hashlib.sha256(f"{event_id}|{site_id}|sim_report".encode()).digest()
    u = int.from_bytes(digest[:8], "big") / float(1 << 64)
    if true_outcome == 1:
        return 1 if u < sensitivity else 0
    return 0 if u < specificity else 1


def _make_event_sites(
    rng: np.random.Generator,
    *,
    panel_id: str,
    block_id: str,
    event_id: str,
    n_sites: int,
    base_utc: datetime,
) -> list[dict[str, Any]]:
    cluster_x = float(rng.uniform(0.25, 0.75))
    cluster_y = float(rng.uniform(0.25, 0.75))
    xs = rng.uniform(0.0, 1.0, size=n_sites)
    ys = rng.uniform(0.0, 1.0, size=n_sites)
    dist2 = (xs - cluster_x) ** 2 + (ys - cluster_y) ** 2
    p_dest = np.clip(0.04 + 0.86 * np.exp(-dist2 / 0.045), 0.02, 0.96)
    y_dest = (rng.uniform(size=n_sites) < p_dest).astype(int)
    # Thermal heat prior reflects true spatial fire cluster with realistic noise.
    heat_prior = np.clip(
        np.exp(-dist2 / 0.06) + rng.normal(0.0, 0.14, size=n_sites),
        0.0,
        1.5,
    )
    return [
        {
            "panel_id": panel_id,
            "block_id": block_id,
            "event_id": event_id,
            "site_id": f"{event_id}_s{i:03d}",
            "x": round(float(xs[i]), 6),
            "y": round(float(ys[i]), 6),
            "heat_prior": round(float(heat_prior[i]), 6),
            "sealed_outcome": int(y_dest[i]),
            "ignition_utc": base_utc.isoformat(),
        }
        for i in range(n_sites)
    ]


def build_delayed_report_demo_inputs(
    *,
    n_blocks_per_panel: int = 12,
    n_sites_per_event: int = 100,
    seed: int = 20261214,
) -> list[dict[str, Any]]:
    """Build deterministic frozen multi-panel inputs for the delayed-report discovery study."""
    rng = np.random.default_rng(seed)
    panels = (
        ("california_sim", datetime(2024, 8, 1, tzinfo=UTC)),
        ("west_2020_22_sim", datetime(2022, 8, 1, tzinfo=UTC)),
        ("west_2015_18_sim", datetime(2017, 8, 1, tzinfo=UTC)),
    )
    rows: list[dict[str, Any]] = []
    for panel_id, start_dt in panels:
        for b_idx in range(n_blocks_per_panel):
            block_id = f"{panel_id}_blk_{b_idx:02d}"
            event_id = f"{panel_id}_evt_{b_idx:02d}"
            rows.extend(
                _make_event_sites(
                    rng,
                    panel_id=panel_id,
                    block_id=block_id,
                    event_id=event_id,
                    n_sites=n_sites_per_event,
                    base_utc=start_dt + timedelta(days=b_idx * 5),
                )
            )
    return rows


def _score_remaining_sites(
    xs: np.ndarray,
    ys: np.ndarray,
    priors: np.ndarray,
    remaining_idx: np.ndarray,
    available_reports: list[tuple[int, int]],
    *,
    use_heat: bool,
) -> np.ndarray:
    base = priors[remaining_idx] if use_heat else np.zeros(len(remaining_idx), dtype=float)
    if not available_reports:
        return base
    rep_idx = np.array([idx for idx, _ in available_reports], dtype=int)
    rep_val = np.array([val for _, val in available_reports], dtype=float)
    rx = xs[remaining_idx][:, None] - xs[rep_idx][None, :]
    ry = ys[remaining_idx][:, None] - ys[rep_idx][None, :]
    weights = np.exp(-(rx * rx + ry * ry) / 0.03)
    local_est = (weights @ rep_val + 0.15) / (weights.sum(axis=1) + 0.50)
    # Local inspection reports increasingly dominate once returned.
    return 0.12 * base + 1.80 * local_est


def _simulate_event_arm(
    event_df: pd.DataFrame,
    *,
    arm: str,
    rule: InteractionDecisionRule,
) -> list[dict[str, Any]]:
    use_heat = arm.startswith("both_")
    use_reports = arm.endswith("_delayed")
    n_sites = len(event_df)
    total_budget = min(rule.budget_slots, n_sites)
    base_per_batch, remainder = divmod(total_budget, rule.n_batches)

    xs = event_df["x"].to_numpy(dtype=float)
    ys = event_df["y"].to_numpy(dtype=float)
    priors = event_df["heat_prior"].to_numpy(dtype=float)
    outcomes = event_df["sealed_outcome"].to_numpy(dtype=int)
    site_ids = event_df["site_id"].astype(str).tolist()
    panel_id = str(event_df["panel_id"].iloc[0])
    block_id = str(event_df["block_id"].iloc[0])
    event_id = str(event_df["event_id"].iloc[0])
    base_utc = datetime.fromisoformat(str(event_df["ignition_utc"].iloc[0]))

    sens = rule.simulated_sensitivity if rule.simulated_sensitivity is not None else 0.80
    spec = rule.simulated_specificity if rule.simulated_specificity is not None else 0.98

    selected_mask = np.zeros(n_sites, dtype=bool)
    scheduled_reports: list[tuple[int, int, int]] = []  # (avail_batch, site_idx, noisy_report)
    actions: list[dict[str, Any]] = []
    slot_idx = 0

    for batch_idx in range(rule.n_batches):
        batch_quota = base_per_batch + (1 if batch_idx < remainder else 0)
        if slot_idx >= total_budget or batch_quota <= 0:
            break
        remaining = np.flatnonzero(~selected_mask)
        avail = (
            [(idx, val) for avail_b, idx, val in scheduled_reports if avail_b <= batch_idx]
            if use_reports
            else []
        )
        scores = _score_remaining_sites(xs, ys, priors, remaining, avail, use_heat=use_heat)
        take = min(batch_quota, total_budget - slot_idx, len(remaining))
        # Stable deterministic tie-break by site_id.
        order = sorted(
            range(len(remaining)),
            key=lambda i: (-round(float(scores[i]), 9), site_ids[remaining[i]]),
        )[:take]

        decision_dt = base_utc + timedelta(days=3, hours=batch_idx * 6)
        avail_batch = batch_idx + rule.feedback_delay_batches + 1
        avail_dt = base_utc + timedelta(days=3, hours=avail_batch * 6)

        for pos in order:
            site_i = int(remaining[pos])
            selected_mask[site_i] = True
            noisy = (
                _deterministic_report_noise(
                    event_id,
                    site_ids[site_i],
                    int(outcomes[site_i]),
                    sensitivity=sens,
                    specificity=spec,
                )
                if use_reports
                else -1
            )
            if use_reports:
                scheduled_reports.append((avail_batch, site_i, noisy))
            actions.append(
                {
                    "panel_id": panel_id,
                    "block_id": block_id,
                    "event_id": event_id,
                    "arm": arm,
                    "batch_idx": batch_idx,
                    "slot_idx": slot_idx,
                    "site_id": site_ids[site_i],
                    "score_at_dispatch": round(float(scores[pos]), 8),
                    "reports_consumed_count": len(avail),
                    "decision_utc": decision_dt.isoformat(),
                    "report_available_batch": avail_batch if use_reports else -1,
                    "report_available_utc": avail_dt.isoformat() if use_reports else "",
                    "observed_report": noisy,
                    "sealed_outcome": int(outcomes[site_i]),
                }
            )
            slot_idx += 1
    return actions


def simulate_delayed_report_actions(
    inputs: Sequence[dict[str, Any]],
    rule: InteractionDecisionRule,
) -> pd.DataFrame:
    """Run all four arms deterministically across every event in ``inputs``."""
    if rule.feedback_provenance == "observed_field_reports":
        raise ValueError(
            "simulate_delayed_report_actions cannot run with "
            "feedback_provenance='observed_field_reports': the simulator only generates "
            "'simulated_delayed_reports'."
        )
    df = normalize_geospatial_roster(pd.DataFrame(inputs))
    all_actions: list[dict[str, Any]] = []
    for (_, _, _), ev_df in df.groupby(["panel_id", "block_id", "event_id"], sort=True):
        ev_sorted = ev_df.sort_values("site_id").reset_index(drop=True)
        for arm in REQUIRED_ARMS:
            all_actions.extend(_simulate_event_arm(ev_sorted, arm=arm, rule=rule))
    return pd.DataFrame(all_actions)


def _range_matches_sign(lo: float, hi: float, expected: InteractionSign) -> bool:
    return hi < 0.0 if expected == "negative" else lo > 0.0


def _evaluate_panel(
    panel_id: str,
    panel_actions: pd.DataFrame,
    rule: InteractionDecisionRule,
) -> PanelInteractionSummary:
    ev_prec = (
        panel_actions.groupby(["block_id", "event_id", "arm"], sort=True)["sealed_outcome"]
        .mean()
        .unstack("arm")
        * 100.0
    )
    blk = ev_prec.groupby(level="block_id", sort=True).mean()
    no_rep_diff = (blk["both_no_reports"] - blk["neither_no_reports"]).to_numpy(dtype=float)
    del_diff = (blk["both_delayed"] - blk["neither_delayed"]).to_numpy(dtype=float)
    inter = del_diff - no_rep_diff

    nr_ci = paired_cluster_mean_ci(
        no_rep_diff, n_bootstrap=rule.n_bootstrap, seed=rule.seed, alpha=rule.alpha
    )
    dl_ci = paired_cluster_mean_ci(
        del_diff, n_bootstrap=rule.n_bootstrap, seed=rule.seed, alpha=rule.alpha
    )
    in_ci = paired_cluster_mean_ci(
        inter, n_bootstrap=rule.n_bootstrap, seed=rule.seed, alpha=rule.alpha
    )
    loo_ok = _range_matches_sign(in_ci.loo_min, in_ci.loo_max, rule.expected_sign)
    standalone_ok = nr_ci.ci_low > math.nextafter(
        rule.standalone_sensor_min_lower_bound, math.inf
    )
    sign_ok = _range_matches_sign(in_ci.ci_low, in_ci.ci_high, rule.expected_sign)
    enough_blocks = len(blk) >= rule.min_blocks_per_panel
    passed = (
        enough_blocks
        and sign_ok
        and standalone_ok
        and (loo_ok or not rule.require_all_block_deletions_same_sign)
    )
    return PanelInteractionSummary(
        panel_id=panel_id,
        n_events=len(ev_prec),
        n_blocks=len(blk),
        no_report_heat_gain_pp=round(nr_ci.mean, 4),
        no_report_ci_low_pp=round(nr_ci.ci_low, 4),
        no_report_ci_high_pp=round(nr_ci.ci_high, 4),
        delayed_report_heat_gain_pp=round(dl_ci.mean, 4),
        delayed_report_ci_low_pp=round(dl_ci.ci_low, 4),
        delayed_report_ci_high_pp=round(dl_ci.ci_high, 4),
        interaction_pp=round(in_ci.mean, 4),
        interaction_ci_low_pp=round(in_ci.ci_low, 4),
        interaction_ci_high_pp=round(in_ci.ci_high, 4),
        leave_one_block_min_pp=round(in_ci.loo_min, 4),
        leave_one_block_max_pp=round(in_ci.loo_max, 4),
        all_block_deletions_same_sign=loo_ok,
        standalone_sensor_gate_passed=standalone_ok,
        interaction_excludes_zero_in_expected_sign=sign_ok,
        panel_passed=passed,
    )


def _validate_event_ledger_group(
    panel_id: str,
    event_id: str,
    grp: pd.DataFrame,
    rule: InteractionDecisionRule,
    violations: list[str],
) -> None:
    present_arms = set(grp["arm"].unique())
    if present_arms != set(REQUIRED_ARMS):
        violations.append(f"missing_arms:{panel_id}:{event_id}")
        return
    if (grp.groupby("site_id", sort=False)["sealed_outcome"].nunique() > 1).any():
        violations.append(f"inconsistent_sealed_outcome_across_arms:{panel_id}:{event_id}")
    if grp.groupby("arm", sort=False).size().nunique() > 1:
        violations.append(f"unmatched_arm_budget:{panel_id}:{event_id}")
    for arm, arm_df in grp.groupby("arm", sort=True):
        batches = sorted(int(b) for b in arm_df["batch_idx"].unique())
        expected_batches = min(rule.n_batches, len(arm_df))
        if batches != list(range(expected_batches)):
            violations.append(f"missing_batches:{panel_id}:{event_id}:{arm}")
        if arm.endswith("_no_reports"):
            if (arm_df["reports_consumed_count"].astype(int) != 0).any():
                violations.append(f"no_reports_arm_consumed_reports:{panel_id}:{event_id}:{arm}")
        elif arm.endswith("_delayed"):
            _check_delayed_feedback_timing(arm_df, rule, panel_id, event_id, arm, violations)


def validate_action_ledger(
    actions: pd.DataFrame,
    rule: InteractionDecisionRule,
) -> list[str]:
    """Check strict observation-ledger invariants: provenance, batches, duplicates, and delay."""
    violations: list[str] = []
    if (
        rule.feedback_provenance == "observed_field_reports"
        and (rule.simulated_sensitivity is not None or rule.simulated_specificity is not None)
    ):
        violations.append(
            "provenance_spoof:observed_field_reports_cannot_declare_simulated_noise_parameters"
        )
    if actions.empty:
        return [*violations, "empty_action_ledger"]

    if actions.duplicated(subset=["panel_id", "event_id", "arm", "site_id"]).any():
        violations.append("duplicate_site_inspection_detected")

    for (panel_id, event_id), grp in actions.groupby(["panel_id", "event_id"], sort=True):
        _validate_event_ledger_group(str(panel_id), str(event_id), grp, rule, violations)
    return violations


def _check_delayed_feedback_timing(
    arm_df: pd.DataFrame,
    rule: InteractionDecisionRule,
    panel_id: str,
    event_id: str,
    arm: str,
    violations: list[str],
) -> None:
    batch_col = arm_df["batch_idx"].astype(int)
    avail_batch_col = arm_df["report_available_batch"].astype(int)
    consumed_col = arm_df["reports_consumed_count"].astype(int)
    min_required = batch_col + rule.feedback_delay_batches + 1
    if (avail_batch_col < min_required).any():
        violations.append(f"early_feedback_batch:{panel_id}:{event_id}:{arm}")
    early_mask = batch_col <= rule.feedback_delay_batches
    if (consumed_col.loc[early_mask] > 0).any():
        violations.append(f"early_feedback_consumed:{panel_id}:{event_id}:{arm}")
    if (consumed_col < 0).any():
        violations.append(f"negative_reports_consumed:{panel_id}:{event_id}:{arm}")
    for b_idx in sorted(int(b) for b in batch_col.unique()):
        max_avail = int(((batch_col < b_idx) & (avail_batch_col <= b_idx)).sum())
        if (consumed_col.loc[batch_col == b_idx] > max_avail).any():
            violations.append(f"excess_reports_consumed:{panel_id}:{event_id}:{arm}")
            break
    dec_ts = pd.to_datetime(arm_df["decision_utc"], utc=True)
    avail_ts = pd.to_datetime(arm_df["report_available_utc"], utc=True)
    if _has_early_availability_timestamp(batch_col, avail_batch_col, dec_ts, avail_ts):
        violations.append(f"early_feedback_timestamp:{panel_id}:{event_id}:{arm}")


def _has_early_availability_timestamp(
    batch_col: pd.Series,
    avail_batch_col: pd.Series,
    dec_ts: pd.Series,
    avail_ts: pd.Series,
) -> bool:
    if (avail_ts <= dec_ts).any():
        return True
    batch_dec_max = dec_ts.groupby(batch_col).max().to_dict()
    for avail_b, ts in zip(avail_batch_col.tolist(), avail_ts.tolist(), strict=True):
        prior_dec = batch_dec_max.get(avail_b - 1)
        if prior_dec is not None and ts <= prior_dec:
            return True
    return False


def evaluate_delayed_report_actions(
    actions: pd.DataFrame,
    rule: InteractionDecisionRule,
) -> DelayedReportStudyVerdict:
    """Validate observation ledger invariants and evaluate the multi-panel interaction rule."""
    violations = validate_action_ledger(actions, rule)
    if violations:
        return DelayedReportStudyVerdict(
            study_id=rule.study_id,
            rule_digest=rule.sha256(),
            feedback_provenance=rule.feedback_provenance,
            verdict="INVALID_EVALUATION",
            panel_results=(),
            violations=tuple(violations),
        )

    summaries: list[PanelInteractionSummary] = []
    by_panel: dict[str, PanelInteractionSummary] = {}
    for panel_id, p_df in actions.groupby("panel_id", sort=True):
        summary = _evaluate_panel(str(panel_id), p_df, rule)
        summaries.append(summary)
        by_panel[str(panel_id)] = summary

    missing_panels = [p for p in rule.required_primary_panels if p not in by_panel]
    if missing_panels:
        return DelayedReportStudyVerdict(
            study_id=rule.study_id,
            rule_digest=rule.sha256(),
            feedback_provenance=rule.feedback_provenance,
            verdict="INSUFFICIENT_EVIDENCE",
            panel_results=tuple(summaries),
            violations=tuple(f"missing_primary_panel:{p}" for p in missing_panels),
        )

    primary = [by_panel[p] for p in rule.required_primary_panels]
    if any(p.n_blocks < rule.min_blocks_per_panel for p in primary):
        verdict: InteractionVerdict = "INSUFFICIENT_EVIDENCE"
    elif all(p.panel_passed for p in primary):
        verdict = "INTERACTION_SUPPORTED"
    else:
        verdict = "INTERACTION_NOT_SUPPORTED"

    return DelayedReportStudyVerdict(
        study_id=rule.study_id,
        rule_digest=rule.sha256(),
        feedback_provenance=rule.feedback_provenance,
        verdict=verdict,
        panel_results=tuple(summaries),
    )


def _source_module_sha256() -> str:
    src_path = Path(inspect.getsourcefile(InteractionDecisionRule) or __file__).resolve()
    return hashlib.sha256(src_path.read_bytes()).hexdigest()


def package_delayed_report_bundle(
    inputs: Sequence[dict[str, Any]],
    rule: InteractionDecisionRule,
    out_path: Path | str,
) -> tuple[Path, DelayedReportStudyVerdict]:
    """Run and package a self-contained replayable delayed-report discovery bundle (.zip)."""
    actions = simulate_delayed_report_actions(inputs, rule)
    verdict = evaluate_delayed_report_actions(actions, rule)
    members: dict[str, bytes] = {
        "rule.json": canonical_json_dumps(rule.model_dump(mode="json")).encode("utf-8"),
        "inputs.json": canonical_json_dumps(list(inputs)).encode("utf-8"),
        "actions.csv": actions.to_csv(index=False).encode("utf-8"),
        "verdict.json": canonical_json_dumps(verdict.model_dump(mode="json")).encode("utf-8"),
    }
    manifest_extra = {
        "schema_version": "honua.fire.discovery_bundle.v1",
        "study_id": rule.study_id,
        "rule_digest": rule.sha256(),
        "feedback_provenance": rule.feedback_provenance,
        "source_module_sha256": _source_module_sha256(),
    }
    dest = write_verified_zip_bundle(out_path, members, manifest_extra)
    return dest, verdict


def verify_delayed_report_bundle(
    bundle_path: Path | str,
    *,
    fresh_process: bool = False,
) -> DelayedReportVerificationResult:
    """Verify SHA-256 integrity, observation invariants, and exact replay from frozen inputs."""
    path = Path(bundle_path).resolve()
    if fresh_process:
        return _verify_in_fresh_process(path)
    return _verify_in_current_process(path, fresh_process_flag=False)


def _verify_in_fresh_process(bundle_path: Path) -> DelayedReportVerificationResult:
    proc = run_subprocess_verifier(
        "honua_fire.discovery.delayed_report",
        "_verify_in_current_process",
        bundle_path,
    )
    if proc.returncode != 0:
        return DelayedReportVerificationResult(
            bundle_path=str(bundle_path),
            ok=False,
            manifest_intact=False,
            actions_exact_match=False,
            fresh_process_replayed=True,
            verdict="INVALID_EVALUATION",
            violations=(f"fresh_process_error:{proc.stderr.strip()[:240]}",),
            n_actions_verified=0,
        )
    return DelayedReportVerificationResult.model_validate_json(proc.stdout.strip())


def _check_bundle_manifest_metadata(
    manifest: dict[str, Any],
    rule: InteractionDecisionRule,
    violations: list[str],
) -> None:
    if manifest.get("rule_digest") != rule.sha256():
        violations.append("rule_digest_mismatch")
    if manifest.get("feedback_provenance") != rule.feedback_provenance:
        violations.append("feedback_provenance_mismatch")
    if manifest.get("source_module_sha256") != _source_module_sha256():
        violations.append("source_module_sha256_mismatch")


def _verify_in_current_process(
    bundle_path: Path | str,
    *,
    fresh_process_flag: bool,
) -> DelayedReportVerificationResult:
    path = Path(bundle_path).resolve()
    manifest, members, violations = read_and_verify_zip_bundle(
        path,
        required_files=("rule.json", "inputs.json", "actions.csv", "verdict.json"),
    )
    rule = InteractionDecisionRule.model_validate(json.loads(members["rule.json"].decode("utf-8")))
    inputs = json.loads(members["inputs.json"].decode("utf-8"))
    stored_actions = pd.read_csv(io.BytesIO(members["actions.csv"]), keep_default_na=False)
    stored_verdict = DelayedReportStudyVerdict.model_validate(
        json.loads(members["verdict.json"].decode("utf-8"))
    )

    manifest_intact = not violations
    _check_bundle_manifest_metadata(manifest, rule, violations)
    violations.extend(validate_action_ledger(stored_actions, rule))

    if rule.feedback_provenance == "observed_field_reports":
        violations.append("provenance_spoof:simulated_bundle_cannot_claim_observed_field_reports")
        actions_exact = False
    else:
        replayed_actions = simulate_delayed_report_actions(inputs, rule)
        actions_exact = stored_actions.to_csv(index=False) == replayed_actions.to_csv(index=False)
        if not actions_exact:
            violations.append("replayed_actions_diverged_from_stored_ledger")

    recomputed_verdict = evaluate_delayed_report_actions(stored_actions, rule)
    if recomputed_verdict.verdict != stored_verdict.verdict:
        violations.append(
            f"verdict_mismatch:stored={stored_verdict.verdict}:recomputed={recomputed_verdict.verdict}"
        )
    elif recomputed_verdict.model_dump(mode="json") != stored_verdict.model_dump(mode="json"):
        violations.append("verdict_payload_mismatch")

    final_verdict: InteractionVerdict = (
        "INVALID_EVALUATION" if violations else recomputed_verdict.verdict
    )
    return DelayedReportVerificationResult(
        bundle_path=str(path),
        ok=(len(violations) == 0),
        manifest_intact=manifest_intact,
        actions_exact_match=actions_exact,
        fresh_process_replayed=fresh_process_flag,
        verdict=final_verdict,
        violations=tuple(violations),
        n_actions_verified=len(stored_actions),
    )
