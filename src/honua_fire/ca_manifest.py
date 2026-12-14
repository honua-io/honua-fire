"""W0 California 23-row planned-arm reconciliation manifest and archive-backed .firebundle packagers.

Strictly enforces W0 evidence discipline:
- One row per planned California arm (23 rows across E1-E6).
- Archive-backed .firebundle packaging for every historical arm whose archive provenance
  supports the mapping (18 historical arms across E1-E6 when local archive is present).
- Preserves achieved EvidenceLevel strictly (L1_INTEGRITY for results-JSON-only arms ->
  INSUFFICIENT_EVIDENCE; L2_METRIC_REPLAY for archived prediction/metric replays;
  L3_MODEL_REPLAY for E5 partial fixed-score replay and E6 Behave reference checks).
- Keeps the 5 missing-input arms (4x E1 causal_chips + E4 arm6_naip_clay) strictly
  BLOCKED_MISSING_INPUTS.
- Never substitutes synthetic demo fixtures into the historical California numerator.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from honua_fire.bundles import (
    create_firebundle,
    read_firebundle_metadata,
    verify_firebundle,
)
from honua_fire.claims import (
    DiscrepancyRecord,
    build_claim_record,
    build_claims_document,
    decision_kwargs_from_contract,
)
from honua_fire.contracts import (
    AvailabilityMode,
    CheckFamily,
    CheckResult,
    CheckSeverity,
    CheckStatus,
    ClaimState,
    DecisionContract,
    EvaluationContract,
    EvidenceLevel,
    InferenceContract,
    MetricDirection,
    PopulationContract,
    StudyStatus,
    TimeAndGeographyContract,
    ValidityContract,
    sha256_canonical,
)
from honua_fire.inventory import assert_no_workstation_paths, sha256_file
from honua_fire.metrics.typed_metrics import (
    compute_triage_metrics,
    paired_cluster_bootstrap_equal,
)
from honua_fire.reports import (
    _index_inventory_artifacts,
    _md_cell,
    _peek_bundle_comparison_id,
    _validate_historical_bundle,
    compute_inventory_digest,
)

CaliforniaArmStatus = Literal[
    "EVALUATED_HISTORICAL",
    "BLOCKED_MISSING_INPUTS",
    "UNRESOLVED_GAP",
]


class CaliforniaArmManifestRow(BaseModel):
    """Single row of the 23-row California planned-arm reconciliation manifest."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    study_id: str
    comparison_id: str
    protocol: str
    cutoff: str
    candidate: str
    comparator: str
    availability_mode: str
    inventory_ceiling: str
    achieved_evidence_level: str | None = None
    producer_executed_level: str | None = None
    verifier_reproduced_level: str | None = None
    verified_stages: tuple[str, ...] = ()
    status: CaliforniaArmStatus
    claim_state: str
    claim_id: str | None = None
    contract_digest: str | None = None
    bundle_name: str | None = None
    bundle_sha256: str | None = None
    replay_scope: str
    is_synthetic_demo: bool = False
    input_provenance: tuple[str, ...] = ()
    input_sha256: dict[str, str] = Field(default_factory=dict)
    blocking_reason: str = ""
    reconciliation_notes: str = ""


class CaliforniaReconciliationManifest(BaseModel):
    """23-row California planned-arm reconciliation manifest (strictly excluding synthetic demos)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "honua.fire.ca_manifest.v1"
    suite: str = "california"
    generated_utc: str
    inventory_digest: str
    planned_arm_count: int
    evaluated_historical_count: int
    blocked_missing_inputs_count: int
    unresolved_gap_count: int
    synthetic_demo_excluded_count: int = 0
    rows: tuple[CaliforniaArmManifestRow, ...]

    def to_markdown(self) -> str:
        """Render the 23-row reconciliation manifest as deterministic Markdown."""
        eval_rows = [r for r in self.rows if r.status == "EVALUATED_HISTORICAL"]
        prod_l3_rows = [
            r
            for r in eval_rows
            if (r.producer_executed_level or r.achieved_evidence_level) == EvidenceLevel.L3_MODEL_REPLAY.value
        ]
        prod_l3_partial = sum(1 for r in prod_l3_rows if r.replay_scope.startswith("partial_"))
        prod_l3_full = len(prod_l3_rows) - prod_l3_partial
        prod_l2_count = sum(
            1
            for r in eval_rows
            if (r.producer_executed_level or r.achieved_evidence_level) == EvidenceLevel.L2_METRIC_REPLAY.value
        )
        prod_l1_count = sum(
            1
            for r in eval_rows
            if (r.producer_executed_level or r.achieved_evidence_level) == EvidenceLevel.L1_INTEGRITY.value
        )
        ver_l3_count = sum(
            1
            for r in eval_rows
            if (r.verifier_reproduced_level or r.achieved_evidence_level) == EvidenceLevel.L3_MODEL_REPLAY.value
        )
        ver_l2_count = sum(
            1
            for r in eval_rows
            if (r.verifier_reproduced_level or r.achieved_evidence_level) == EvidenceLevel.L2_METRIC_REPLAY.value
        )
        ver_l1_count = sum(
            1
            for r in eval_rows
            if (r.verifier_reproduced_level or r.achieved_evidence_level) == EvidenceLevel.L1_INTEGRITY.value
        )
        lines: list[str] = [
            f"# California Planned-Arm Reconciliation Manifest ({self.suite})",
            "",
            f"- Frozen inventory digest: `{self.inventory_digest[:16]}`",
            f"- Planned arms: **{self.planned_arm_count}**",
            f"- Evaluated historical arms: **{self.evaluated_historical_count}/{self.planned_arm_count}**",
            (
                f"- Producer-executed depth (declared by bundle producer): **L3_MODEL_REPLAY: {len(prod_l3_rows)}** "
                f"({prod_l3_full} deterministic/full, {prod_l3_partial} partial over fixed upstream scores) · "
                f"**L2_METRIC_REPLAY: {prod_l2_count}** (archived prediction/metric replay) · "
                f"**L1_INTEGRITY: {prod_l1_count}** (results-JSON historical summaries only — not reruns, all INSUFFICIENT_EVIDENCE)"
            ),
            (
                f"- Verifier-reproduced depth (`verify_firebundle` only; model replay not executed here): "
                f"**L3_MODEL_REPLAY: {ver_l3_count}** · "
                f"**L2_METRIC_REPLAY: {ver_l2_count}** (aligned metric/CI/triage recomputation) · "
                f"**L1_INTEGRITY: {ver_l1_count}** (digest & claim-rule check only)"
            ),
            f"- Blocked (missing archive inputs): **{self.blocked_missing_inputs_count}**",
            f"- Unresolved gaps: **{self.unresolved_gap_count}**",
            f"- Synthetic demo fixtures excluded from historical numerator: **{self.synthetic_demo_excluded_count}**",
            "",
            "| Study | Comparison ID | Candidate | Comparator | Protocol | Cutoff | Producer / Verifier Level | Status | Claim State | Bundle | Blocking / Gap Reason |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for row in self.rows:
            p_lvl = row.producer_executed_level or row.achieved_evidence_level
            v_lvl = row.verifier_reproduced_level or row.achieved_evidence_level
            if p_lvl or v_lvl:
                prod_tag = f"`{p_lvl}`" if p_lvl else "—"
                if p_lvl and row.replay_scope.startswith("partial_"):
                    scope_tag = row.replay_scope.removeprefix("partial_")
                    prod_tag = f"`{p_lvl}` (partial: `{scope_tag}`)"
                ver_tag = f"`{v_lvl}`" if v_lvl else "—"
                level_cell = f"producer {prod_tag} / verifier {ver_tag}" if p_lvl != v_lvl else ver_tag
            else:
                level_cell = "—"
            lines.append(
                f"| {_md_cell(row.study_id)} | `{_md_cell(row.comparison_id)}` | `{_md_cell(row.candidate)}` "
                f"| `{_md_cell(row.comparator)}` | `{_md_cell(row.protocol)}` | `{_md_cell(row.cutoff)}` "
                f"| {_md_cell(level_cell)} | `{_md_cell(row.status)}` | `{_md_cell(row.claim_state)}` "
                f"| {f'`{_md_cell(row.bundle_name)}`' if row.bundle_name else '—'} "
                f"| {_md_cell(row.blocking_reason or '—')} |"
            )
        lines.append("")
        return "\n".join(lines)


def _inventory_planned_map(inventory: dict[str, Any]) -> dict[str, tuple[str, dict[str, Any]]]:
    out: dict[str, tuple[str, dict[str, Any]]] = {}
    for sid, study in inventory.get("studies", {}).items():
        for comp in study.get("protocols_and_comparisons", []):
            out[str(comp["comparison_id"])] = (str(sid), comp)
    return out


def _collect_archive_hashes(archive_root: Path, rel_paths: tuple[str, ...]) -> dict[str, str]:
    digests: dict[str, str] = {}
    for rel in rel_paths:
        fp = archive_root / rel
        if fp.is_file():
            digests[rel] = sha256_file(fp)
    return digests


def _required_checks_map(checks: list[CheckResult]) -> dict[str, CheckStatus]:
    return {
        ch.check_id: ch.status
        for ch in checks
        if ch.severity == CheckSeverity.REQUIRED
    }


def _study_missing_reasons_by_arm(inventory: dict[str, Any]) -> dict[str, str]:
    reasons: dict[str, list[str]] = {}
    for study in inventory.get("studies", {}).values():
        for m in study.get("missing_inputs", []):
            desc = f"{m.get('artifact_id', 'missing_input')}: {m.get('impact', '').strip()}"
            for arm_id in m.get("blocking_arms", []):
                reasons.setdefault(str(arm_id), []).append(desc)
    return {k: "; ".join(v) for k, v in reasons.items()}


HISTORICAL_PARITY_SHIFT_TOL: float = 1e-4


def _historical_parity_discrepancy(
    *,
    discrepancy_id: str,
    claim_id: str,
    historical_source: str,
    metric_label: str,
    hist_mean: float,
    hist_ci_low: float,
    hist_ci_high: float,
    recomp_mean: float,
    recomp_ci_low: float,
    recomp_ci_high: float,
    n_bootstrap: int | None = None,
    seed: int | None = None,
    tol: float = HISTORICAL_PARITY_SHIFT_TOL,
) -> DiscrepancyRecord | None:
    """Emit an open DiscrepancyRecord whenever recomputed point estimate or 95% CI shifts by > tol."""
    d_mean = abs(float(recomp_mean) - float(hist_mean))
    d_lo = abs(float(recomp_ci_low) - float(hist_ci_low))
    d_hi = abs(float(recomp_ci_high) - float(hist_ci_high))
    if max(d_mean, d_lo, d_hi) <= tol:
        return None
    point_shifted = d_mean > tol
    seed_str = str(seed) if seed is not None else "unknown"
    draws_str = str(n_bootstrap) if n_bootstrap is not None else "unknown"
    boot_meta = f"honua-fire rerun settings: seed={seed_str}, n_bootstrap={draws_str}"
    return DiscrepancyRecord(
        discrepancy_id=discrepancy_id,
        claim_id=claim_id,
        historical_reference=(
            f"{metric_label} {hist_mean:+.4f}, 95% CI [{hist_ci_low:+.4f}, {hist_ci_high:+.4f}] "
            f"({historical_source})"
        ),
        recomputed_value=(
            f"{metric_label} {recomp_mean:+.4f}, 95% CI [{recomp_ci_low:+.4f}, {recomp_ci_high:+.4f}] "
            f"(|d_mean|={d_mean:.4f}, |d_ci_lo|={d_lo:.4f}, |d_ci_hi|={d_hi:.4f})"
        ),
        first_divergent_stage=(
            "point_estimate_recomputation" if point_shifted else "paired_cluster_bootstrap_ci"
        ),
        status="open",
        notes=(
            f"Recomputed point estimate diverged by >{tol:g} from archived report ({boot_meta}); "
            "unexplained — requires controlled rerun with recorded historical settings."
            if point_shifted
            else (
                f"Point estimate matches archived report within {tol:g}, but 95% CI endpoint shift "
                f"exceeds {tol:g} ({boot_meta}; historical bootstrap settings unverified); "
                "unexplained — requires controlled rerun with recorded historical bootstrap settings."
            )
        ),
    )


def _extract_e1_historical_retro_contrast(
    results_json: dict[str, Any],
    *,
    cohort_name: str,
    cand_arm: str,
    comp_arm: str,
) -> tuple[float, float, float] | None:
    arch_key = (
        "forward_in_time_n38"
        if cohort_name == "forward_n38"
        else ("forward_in_time_2021_2025_n24" if cohort_name == "forward_2021_2025_n24" else None)
    )
    if arch_key is None:
        return None
    epc = results_json.get("extra_paired_contrasts", {}).get(arch_key, {})
    pc = (
        results_json.get("retrospective", {})
        .get("retrospective_39fire", {})
        .get(arch_key, {})
        .get("paired_contrasts", {})
    )
    fwd_key = f"{cand_arm}_vs_{comp_arm}"
    rev_key = f"{comp_arm}_vs_{cand_arm}"
    entry = epc.get(fwd_key) or pc.get(fwd_key)
    sign = 1.0
    if entry is None and rev_key in pc:
        entry = pc[rev_key]
        sign = -1.0
    if not isinstance(entry, dict) or "incident_auc" not in entry:
        return None
    ia = entry["incident_auc"]
    mean = sign * float(ia["mean"])
    lo = sign * float(ia["ci95_lo"]) if sign > 0 else sign * float(ia["ci95_hi"])
    hi = sign * float(ia["ci95_hi"]) if sign > 0 else sign * float(ia["ci95_lo"])
    return mean, lo, hi


def _extract_e1_historical_causal_contrast(
    causal_json: dict[str, Any],
    *,
    day: int,
    cand_arm: str,
    comp_arm: str,
) -> tuple[float, float, float] | None:
    blk = (
        causal_json.get("by_cutoff", {})
        .get(f"day{day}", {})
        .get("forward_n38_excl_county", {})
        .get("paired_contrasts", {})
    )
    entry = blk.get(f"{cand_arm}_vs_{comp_arm}")
    if not isinstance(entry, dict) or "incident_auc" not in entry:
        return None
    ia = entry["incident_auc"]
    return float(ia["mean"]), float(ia["ci95_lo"]), float(ia["ci95_hi"])


def _extract_e2_historical_proto_a_contrast(
    results_json: dict[str, Any],
    *,
    comp_kind: str,
) -> tuple[float, float, float] | None:
    key_map = {
        "hourly_hrrr_vs_daily_gridmet": "Hourly_HRRR_Base_vs_Daily_Base",
        "hrrr_plus_goes_vs_hrrr_base": "Hourly_HRRR_GOES_vs_Hourly_HRRR_Base",
    }
    ckey = key_map.get(comp_kind)
    if not ckey:
        return None
    entry = (
        results_json.get("by_hrrr_product", {})
        .get("f01", {})
        .get("protocol_a_loeo", {})
        .get("hgbr", {})
        .get("contrasts", {})
        .get(ckey, {})
        .get("all", {})
    )
    if not isinstance(entry, dict) or "delta_rmse_equal_cluster" not in entry:
        return None
    ci = entry.get("ci95_delta_rmse_equal_cluster")
    if not isinstance(ci, list) or len(ci) != 2:
        return None
    return float(entry["delta_rmse_equal_cluster"]), float(ci[0]), float(ci[1])


def _extract_e4_historical_arm4_vs_arm1(note_text: str) -> tuple[float, float, float] | None:
    """Parse Arm 4 vs Arm 1 delta AUROC and 95% CI from p3_prefire_gap/prefire_vulnerability_note.md."""
    for line in note_text.splitlines():
        if "| **Arm 4** |" not in line:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 4:
            continue
        # Column 3 is "Δ vs. Arm 1 [95% CI] (W/L)", e.g. "+0.0053 [−0.0670, +0.0970] (4/4)"
        delta_cell = cells[3].replace("−", "-")
        m = re.search(
            r"([+-]?\d+\.\d+)\s*\[\s*([+-]?\d+\.\d+)\s*,\s*([+-]?\d+\.\d+)\s*\]",
            delta_cell,
        )
        if m:
            return float(m.group(1)), float(m.group(2)), float(m.group(3))
    return None


# ---------------------------------------------------------------------------
# E1 packager (8 historical L2 bundles; 4 causal_chips arms remain blocked)
# ---------------------------------------------------------------------------


def _package_e1_retro_arm(
    *,
    archive_root: Path,
    out_dir: Path,
    report: Any,
    planned_comp: dict[str, Any],
    comp_id: str,
    cohort_name: str,
    cand_arm: str,
    comp_arm: str,
    frame: pd.DataFrame,
    rel_inputs: tuple[str, ...],
    checks: list[CheckResult],
    req_map: dict[str, CheckStatus],
    e1_hist_results: dict[str, Any],
    inventory_digest: str,
    ts: str,
) -> dict[str, Any]:
    """Package a single E1 retrospective clear-scene arm into an L2 .firebundle."""
    from honua_fire.studies.e1_triage import E1_RETROSPECTIVE_MME_BASIS

    comp_res = report.get_comparator(
        cohort=cohort_name,
        regime="retrospective_clear_scene",
        candidate_arm=cand_arm,
        comparator_arm=comp_arm,
    )
    contract = comp_res.contract.model_copy(
        update={
            "study_id": "E1",
            "decision": comp_res.contract.decision.model_copy(
                update={
                    "comparator_id": str(planned_comp["comparator"]),
                    "candidate_id": cand_arm,
                }
            ),
            "inference": comp_res.contract.inference.model_copy(
                update={"alpha": 0.05, "n_bootstrap": 2000}
            ),
        }
    )
    aligned = pd.DataFrame(
        {
            "unit_id": frame["fire_key"].astype(str),
            "cluster_id": frame["fire_key"].astype(str),
            "candidate_value": frame[f"{cand_arm}_auc"].to_numpy(dtype=np.float64),
            "baseline_value": frame[f"{comp_arm}_auc"].to_numpy(dtype=np.float64),
        }
    )
    pb = comp_res.bootstrap
    assert pb is not None
    run_id = f"e1-hist-{comp_id.lower().replace('.', '-')}"
    mme = float(contract.decision.minimum_meaningful_effect)
    extra_lims: list[str] = [
        "Retrospective clear-scene imagery has unknown operational acquisition timing; do not interpret as causal operational lead-time performance.",
    ]
    if mme > 0.0:
        extra_lims.append(
            f"Minimum meaningful effect threshold of +{mme:.4f} AUROC is a {E1_RETROSPECTIVE_MME_BASIS}."
        )
    if (
        pb.oriented_ci_low is not None
        and pb.oriented_effect is not None
        and pb.oriented_ci_low > 0.0
        and mme > 0.0
        and pb.oriented_ci_low <= mme
    ):
        extra_lims.append(
            f"Directional positivity observed (95% CI lower bound {pb.oriented_ci_low:+.4f} > 0, "
            f"point estimate {pb.oriented_effect:+.4f} AUROC), but the interval does not clear the "
            f"retrospective sensitivity threshold of +{mme:.4f} AUROC ({E1_RETROSPECTIVE_MME_BASIS})."
        )
    claim = build_claim_record(
        claim_id=comp_res.claim.claim_id,
        run_id=run_id,
        study_id="E1",
        contract_digest=contract.sha256(),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        study_status=StudyStatus.EXPLORATORY,
        availability_mode=contract.time_and_geography.availability_mode,
        candidate_name=cand_arm,
        baseline_name=comp_arm,
        metric_name="mean_incident_auroc",
        metric_units="auroc",
        metric_direction=contract.inference.direction,
        alpha=contract.inference.alpha,
        required_checks=req_map,
        has_observed_truth=True,
        oriented_effect=pb.oriented_effect,
        ci_low=pb.oriented_ci_low,
        ci_high=pb.oriented_ci_high,
        n_independent_units=pb.n_valid_clusters,
        extra_limitations=tuple(extra_lims),
        **decision_kwargs_from_contract(contract),
    )
    retro_discrepancies: list[DiscrepancyRecord] = []
    hist_vals = _extract_e1_historical_retro_contrast(
        e1_hist_results,
        cohort_name=cohort_name,
        cand_arm=cand_arm,
        comp_arm=comp_arm,
    )
    if (
        hist_vals is not None
        and pb.oriented_effect is not None
        and pb.oriented_ci_low is not None
        and pb.oriented_ci_high is not None
    ):
        disc = _historical_parity_discrepancy(
            discrepancy_id=f"{comp_id.lower().replace('.', '-')}-hist-parity",
            claim_id=claim.claim_id,
            historical_source="w5_decisive_tests/damage_39fire_forward/results.json & damage_39fire_forward_report.md",
            metric_label="paired mean AUROC diff",
            hist_mean=hist_vals[0],
            hist_ci_low=hist_vals[1],
            hist_ci_high=hist_vals[2],
            recomp_mean=pb.oriented_effect,
            recomp_ci_low=pb.oriented_ci_low,
            recomp_ci_high=pb.oriented_ci_high,
            n_bootstrap=pb.n_bootstrap,
            seed=pb.seed,
        )
        if disc is not None:
            retro_discrepancies.append(disc)
    claims_doc = build_claims_document(
        run_id=run_id,
        study_id="E1",
        contract_digest=contract.sha256(),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        claims=[claim],
        discrepancies=retro_discrepancies,
    )
    bundle_path = out_dir / f"{comp_id.lower().replace('.', '_')}.firebundle"
    missing_arts: dict[str, str] = {
        "clay_v1_5_weights_and_raw_s2": "Clay v1.5 weights and raw Sentinel-2 rasters omitted; L4 replay unavailable."
    }
    if comp_arm == "legacy_320m_clay":
        missing_arts["legacy_320m_clay_vectors"] = (
            "Legacy 320 m Clay feature vectors omitted; capped at L2_METRIC_REPLAY over archived predictions."
        )
    create_firebundle(
        bundle_path,
        contract=contract,
        run_id=run_id,
        comparison_id=comp_id,
        adapter_id="tabular_archived_predictions_l2",
        adapter_stages=("score", "decide"),
        omitted_stages=("fit", "calibrate", "predict"),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        folds={
            "cohort": cohort_name,
            "protocol": str(planned_comp["protocol"]),
            "n_fires": int(comp_res.n_fires),
            "excluded_from_forward": dict(report.reconciliation.excluded_from_forward),
        },
        metrics={
            "paired_bootstrap": pb.model_dump(mode="json"),
            "candidate_mean_auroc": comp_res.candidate_mean_auroc,
            "comparator_mean_auroc": comp_res.comparator_mean_auroc,
            "mean_paired_auroc_diff": comp_res.mean_paired_auroc_diff,
            "additional_destroyed_in_budget": comp_res.additional_destroyed_in_budget,
            "candidate_destroyed_found": comp_res.candidate_destroyed_found,
            "comparator_destroyed_found": comp_res.comparator_destroyed_found,
            "wins": comp_res.wins,
            "losses": comp_res.losses,
            "ties": comp_res.ties,
            "minimum_meaningful_effect": mme,
            "minimum_meaningful_effect_basis": E1_RETROSPECTIVE_MME_BASIS if mme > 0.0 else "directional_zero",
            "directional_ci_low_gt_zero": bool(
                pb.oriented_ci_low is not None and pb.oriented_ci_low > 0.0
            ),
            "coverage_summary": (
                f"n_fires={comp_res.n_fires} | delta_auroc={comp_res.mean_paired_auroc_diff:+.4f} "
                f"| extra_destroyed_top20={comp_res.additional_destroyed_in_budget:+.1f}"
            ),
        },
        checks=checks,
        claims_doc=claims_doc,
        aligned_rows=aligned,
        seeds={"bootstrap": contract.inference.seed},
        input_digests=_collect_archive_hashes(archive_root, rel_inputs),
        missing_artifacts=missing_arts,
        is_synthetic_demo=False,
        inventory_digest=inventory_digest,
        replay_scope="archived_predictions_l2_metric_replay",
        created_utc=ts,
    )
    return {
        "study_id": "E1",
        "comparison_id": comp_id,
        "bundle": bundle_path.name,
        "bundle_path": bundle_path,
        "evidence_level": EvidenceLevel.L2_METRIC_REPLAY.value,
        "claim_state": claim.state.value,
        "contract_digest": contract.sha256(),
    }


def _package_e1_causal_arm(
    *,
    archive_root: Path,
    out_dir: Path,
    report: Any,
    planned_comp: dict[str, Any],
    day: int,
    checks: list[CheckResult],
    req_map: dict[str, CheckStatus],
    e1_causal_hist_results: dict[str, Any],
    inventory_digest: str,
    ts: str,
) -> dict[str, Any]:
    """Package a single E1 causal Day +N tabular arm into an L2 .firebundle."""
    comp_id = f"E1.causal.day{day}.clay4x_vs_spectral_linear"
    comp_res = report.get_comparator(
        cohort="forward_n38",
        regime=f"causal_day_{day}",
        candidate_arm="clay_4x_plus_spectral_py",
        comparator_arm="spectral_linear_py",
    )
    day_rel = f"w5_decisive_tests/damage_39fire_forward/data/causal39_forward_day{day}.csv"
    day_df = pd.read_csv(archive_root / day_rel)
    sub = day_df[day_df["year"].astype(int) > 2018].copy()
    sub = sub.assign(
        fire_key=sub["case"].astype(str) + " (" + sub["year"].astype(str) + ") [" + sub["group"].astype(str) + "]"
    ).sort_values("fire_key").reset_index(drop=True)

    contract = comp_res.contract.model_copy(
        update={
            "study_id": "E1",
            "decision": comp_res.contract.decision.model_copy(
                update={
                    "comparator_id": str(planned_comp["comparator"]),
                    "candidate_id": "clay_4x_plus_spectral_py",
                }
            ),
            "inference": comp_res.contract.inference.model_copy(
                update={"alpha": 0.05, "n_bootstrap": 2000}
            ),
        }
    )
    aligned = pd.DataFrame(
        {
            "unit_id": sub["fire_key"].astype(str),
            "cluster_id": sub["fire_key"].astype(str),
            "candidate_value": sub["auc_clay_4x_plus_spectral_py"].to_numpy(dtype=np.float64),
            "baseline_value": sub["auc_spectral_linear_py"].to_numpy(dtype=np.float64),
        }
    )
    pb = comp_res.bootstrap
    assert pb is not None
    run_id = f"e1-hist-causal-day{day}-clay4x-vs-spectral-linear"
    claim = build_claim_record(
        claim_id=comp_res.claim.claim_id,
        run_id=run_id,
        study_id="E1",
        contract_digest=contract.sha256(),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        study_status=StudyStatus.EXPLORATORY,
        availability_mode=contract.time_and_geography.availability_mode,
        candidate_name="clay_4x_plus_spectral_py",
        baseline_name="spectral_linear_py",
        metric_name=f"causal_day{day}_mean_incident_auroc",
        metric_units="auroc",
        metric_direction=contract.inference.direction,
        alpha=contract.inference.alpha,
        required_checks=req_map,
        has_observed_truth=True,
        oriented_effect=pb.oriented_effect,
        ci_low=pb.oriented_ci_low,
        ci_high=pb.oriented_ci_high,
        n_independent_units=pb.n_valid_clusters,
        extra_limitations=(
            f"Operational causal Day +{day} fixed-count Top-100 ranking kept strictly separate from retrospective top-20% arms.",
        ),
        **decision_kwargs_from_contract(contract),
    )
    causal_discrepancies: list[DiscrepancyRecord] = []
    hist_causal = _extract_e1_historical_causal_contrast(
        e1_causal_hist_results,
        day=day,
        cand_arm="clay_4x_plus_spectral_py",
        comp_arm="spectral_linear_py",
    )
    if (
        hist_causal is not None
        and pb.oriented_effect is not None
        and pb.oriented_ci_low is not None
        and pb.oriented_ci_high is not None
    ):
        disc = _historical_parity_discrepancy(
            discrepancy_id=f"{comp_id.lower().replace('.', '-')}-hist-parity",
            claim_id=claim.claim_id,
            historical_source="w5_decisive_tests/damage_39fire_forward/data/causal39_forward_results.json & damage_39fire_forward_report.md",
            metric_label=f"causal Day +{day} paired mean AUROC diff",
            hist_mean=hist_causal[0],
            hist_ci_low=hist_causal[1],
            hist_ci_high=hist_causal[2],
            recomp_mean=pb.oriented_effect,
            recomp_ci_low=pb.oriented_ci_low,
            recomp_ci_high=pb.oriented_ci_high,
            n_bootstrap=pb.n_bootstrap,
            seed=pb.seed,
        )
        if disc is not None:
            causal_discrepancies.append(disc)
    claims_doc = build_claims_document(
        run_id=run_id,
        study_id="E1",
        contract_digest=contract.sha256(),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        claims=[claim],
        discrepancies=causal_discrepancies,
    )
    rel_inputs = (
        day_rel,
        "w5_decisive_tests/damage_39fire_forward/data/causal39_forward_results.json",
        "w4_causal39_and_prithvi/data/part1b_causal39_predictions.parquet",
    )
    bundle_path = out_dir / f"e1_causal_day{day}_clay4x_vs_spectral_linear.firebundle"
    create_firebundle(
        bundle_path,
        contract=contract,
        run_id=run_id,
        comparison_id=comp_id,
        adapter_id="tabular_archived_predictions_l2",
        adapter_stages=("score", "decide"),
        omitted_stages=("fit", "calibrate", "predict"),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        folds={
            "cohort": "forward_n38",
            "protocol": str(planned_comp["protocol"]),
            "cutoff": f"day+{day}",
            "n_fires": int(comp_res.n_fires),
        },
        metrics={
            "paired_bootstrap": pb.model_dump(mode="json"),
            "candidate_mean_auroc": comp_res.candidate_mean_auroc,
            "comparator_mean_auroc": comp_res.comparator_mean_auroc,
            "mean_paired_auroc_diff": comp_res.mean_paired_auroc_diff,
            "additional_destroyed_in_budget_top100": comp_res.additional_destroyed_in_budget,
            "wins": comp_res.wins,
            "losses": comp_res.losses,
            "ties": comp_res.ties,
            "coverage_summary": (
                f"day+{day} | n_fires={comp_res.n_fires} | delta_auroc={comp_res.mean_paired_auroc_diff:+.4f} "
                f"| extra_destroyed_top100={comp_res.additional_destroyed_in_budget:+.1f}"
            ),
        },
        checks=checks,
        claims_doc=claims_doc,
        aligned_rows=aligned,
        seeds={"bootstrap": contract.inference.seed},
        input_digests=_collect_archive_hashes(archive_root, rel_inputs),
        missing_artifacts={
            "clay_v1_5_weights_and_raw_s2": "Clay v1.5 weights and raw Sentinel-2 rasters omitted; archived causal metrics replayed at L2."
        },
        is_synthetic_demo=False,
        inventory_digest=inventory_digest,
        replay_scope="archived_predictions_l2_metric_replay",
        created_utc=ts,
    )
    return {
        "study_id": "E1",
        "comparison_id": comp_id,
        "bundle": bundle_path.name,
        "bundle_path": bundle_path,
        "evidence_level": EvidenceLevel.L2_METRIC_REPLAY.value,
        "claim_state": claim.state.value,
        "contract_digest": contract.sha256(),
    }


def package_e1_bundles(
    archive_root: Path,
    out_dir: Path,
    *,
    inventory: dict[str, Any],
    inventory_digest: str,
    e1_report: Any | None = None,
    created_utc: str | None = None,
) -> list[dict[str, Any]]:
    """Package the 8 archive-backed E1 historical arms into verified L2 .firebundles."""
    from honua_fire.studies.e1_triage import run_e1_triage

    report = e1_report if e1_report is not None else run_e1_triage(archive_root)
    planned = _inventory_planned_map(inventory)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = created_utc or datetime.now(UTC).isoformat()

    w5_dir = archive_root / "w5_decisive_tests" / "damage_39fire_forward"
    w5_data = w5_dir / "data"
    pf38 = pd.read_csv(w5_data / "per_fire_forward_n38.csv").sort_values("fire_key").reset_index(drop=True)
    pf24 = pf38[pf38["year"].astype(int) >= 2021].sort_values("fire_key").reset_index(drop=True)
    e1_hist_results = (
        json.loads((w5_dir / "results.json").read_text(encoding="utf-8"))
        if (w5_dir / "results.json").is_file()
        else {}
    )
    e1_causal_hist_results = (
        json.loads((w5_data / "causal39_forward_results.json").read_text(encoding="utf-8"))
        if (w5_data / "causal39_forward_results.json").is_file()
        else {}
    )

    base_inputs = (
        "w5_decisive_tests/damage_39fire_forward/data/per_fire_forward_n38.csv",
        "w5_decisive_tests/damage_39fire_forward/data/predictions_forward_n38.parquet",
        "w5_decisive_tests/damage_39fire_forward/results.json",
    )
    legacy_inputs = (
        *base_inputs[:2],
        "w5_decisive_tests/damage_39fire_forward/data/s3_legacy_prior_scores.parquet",
        base_inputs[2],
    )
    retro_specs: tuple[tuple[str, str, str, str, pd.DataFrame, tuple[str, ...]], ...] = (
        ("E1.retro.n38.clay4x_vs_legacy320m", "forward_n38", "clay_4x_plus_spectral", "legacy_320m_clay", pf38, legacy_inputs),
        ("E1.retro.n38.clay4x_vs_legacy_terrain", "forward_n38", "clay_4x_plus_spectral", "legacy_terrain_no_clay", pf38, legacy_inputs),
        ("E1.retro.n38.clay4x_vs_hgbc7", "forward_n38", "clay_4x_plus_spectral", "hgbc_boa_7band", pf38, base_inputs),
        ("E1.retro.n24_2021_2025.clay4x_vs_hgbc7", "forward_2021_2025_n24", "clay_4x_plus_spectral", "hgbc_boa_7band", pf24, base_inputs),
    )

    checks = list(report.check_results)
    req_map = _required_checks_map(checks)
    emitted = [
        _package_e1_retro_arm(
            archive_root=archive_root,
            out_dir=out_dir,
            report=report,
            planned_comp=planned[comp_id][1],
            comp_id=comp_id,
            cohort_name=cohort_name,
            cand_arm=cand_arm,
            comp_arm=comp_arm,
            frame=frame,
            rel_inputs=rel_inputs,
            checks=checks,
            req_map=req_map,
            e1_hist_results=e1_hist_results,
            inventory_digest=inventory_digest,
            ts=ts,
        )
        for comp_id, cohort_name, cand_arm, comp_arm, frame, rel_inputs in retro_specs
    ]
    emitted.extend(
        _package_e1_causal_arm(
            archive_root=archive_root,
            out_dir=out_dir,
            report=report,
            planned_comp=planned[f"E1.causal.day{day}.clay4x_vs_spectral_linear"][1],
            day=day,
            checks=checks,
            req_map=req_map,
            e1_causal_hist_results=e1_causal_hist_results,
            inventory_digest=inventory_digest,
            ts=ts,
        )
        for day in (3, 7, 14, 30)
    )
    return emitted


# ---------------------------------------------------------------------------
# E2 packager (2 Protocol A L2 bundles + 2 Protocol B L1 bundles)
# ---------------------------------------------------------------------------


def package_e2_bundles(
    archive_root: Path,
    out_dir: Path,
    *,
    inventory: dict[str, Any],
    inventory_digest: str,
    e2_report: Any | None = None,
    created_utc: str | None = None,
) -> list[dict[str, Any]]:
    """Package the 4 archive-backed E2 arms (2 Protocol A at L2, 2 Protocol B at L1)."""
    from honua_fire.studies.e2_dfmc import _rmse, run_e2_dfmc

    report = e2_report if e2_report is not None else run_e2_dfmc(archive_root)
    planned = _inventory_planned_map(inventory)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = created_utc or datetime.now(UTC).isoformat()

    loeo_rel = "w5_decisive_tests/dfmc_hourly_weather/data/loeo_predictions_hourly_hrrr.csv.gz"
    results_rel = "w5_decisive_tests/dfmc_hourly_weather/results.json"
    dataset_rel = "w2_coastal_thermal/data/dataset.csv.gz"
    goes_rel = "w2_coastal_thermal/data/goes_hourly_grid.csv.gz"
    audit_rel = "w2_coastal_thermal/data/collection_audit.json"

    loeo_df = pd.read_csv(archive_root / loeo_rel)
    e2_hist_results = (
        json.loads((archive_root / results_rel).read_text(encoding="utf-8"))
        if (archive_root / results_rel).is_file()
        else {}
    )
    ep_ids = sorted(loeo_df["episode_id"].astype(str).unique().tolist())
    y_all = loeo_df["dfmc_10h_pct"].to_numpy(dtype=np.float64)
    ep_arr = loeo_df["episode_id"].astype(str).to_numpy()

    checks = list(report.check_results)
    req_map = _required_checks_map(checks)
    emitted: list[dict[str, Any]] = []

    def _sub_variants(protocol_key: str, comp_kind: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for item in report.comparisons:
            if item.protocol == protocol_key and item.comparison == comp_kind:
                key = f"{item.subset}.{item.hrrr_product}.{item.learner}.{item.aggregation}"
                out[key] = {
                    "candidate_rmse": item.candidate_rmse,
                    "baseline_rmse": item.baseline_rmse,
                    "delta_rmse": item.delta_rmse,
                    "ci95_low": item.ci95_low,
                    "ci95_high": item.ci95_high,
                    "claim_state": item.claim.state.value,
                    "evidence_level": item.evidence_level.value,
                }
        return out

    def _placebo_variants(protocol_key: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for item in report.placebo_comparisons:
            if item.protocol == protocol_key:
                key = f"{item.subset}.{item.hrrr_product}.{item.learner}.{item.aggregation}"
                out[key] = {
                    "candidate_rmse": item.candidate_rmse,
                    "baseline_rmse": item.baseline_rmse,
                    "delta_rmse": item.delta_rmse,
                    "ci95_low": item.ci95_low,
                    "ci95_high": item.ci95_high,
                    "claim_state": item.claim.state.value,
                }
        return out

    # Protocol A (L2_METRIC_REPLAY over 15-episode LOEO predictions)
    proto_a_specs = (
        (
            "E2.protoA.loeo15.hrrr_vs_gridmet",
            "hourly_hrrr_vs_daily_gridmet",
            "hrrr_f01_hgbr_base",
            "daily_hgbr_base",
            "hourly_hrrr_f01_hgbr",
            "daily_gridmet_1d_lag_hgbr",
        ),
        (
            "E2.protoA.loeo15.hrrr_goes_vs_hrrr",
            "hrrr_plus_goes_vs_hrrr_base",
            "hrrr_f01_hgbr_goes",
            "hrrr_f01_hgbr_base",
            "hourly_hrrr_f01_plus_goes_hgbr",
            "hourly_hrrr_f01_base_hgbr",
        ),
    )

    for comp_id, comp_kind, cand_col, base_col, cand_name, base_name in proto_a_specs:
        planned_comp = planned[comp_id][1]
        comp_res = report.get_comparison(
            protocol="protocol_a_loeo_n15",
            subset="all_episodes",
            hrrr_product="f01",
            learner="hgbr",
            aggregation="equal_episode",
            comparison=comp_kind,
        )
        contract = comp_res.contract.model_copy(
            update={
                "study_id": "E2",
                "decision": comp_res.contract.decision.model_copy(
                    update={
                        "comparator_id": str(planned_comp["comparator"]),
                        "candidate_id": cand_name,
                        "comparator_aliases": (base_name,),
                    }
                ),
                "inference": comp_res.contract.inference.model_copy(
                    update={"alpha": 0.05, "n_bootstrap": 1000}
                ),
            }
        )
        p_cand = loeo_df[cand_col].to_numpy(dtype=np.float64)
        p_base = loeo_df[base_col].to_numpy(dtype=np.float64)
        cand_vals = [_rmse(y_all[ep_arr == e], p_cand[ep_arr == e]) for e in ep_ids]
        base_vals = [_rmse(y_all[ep_arr == e], p_base[ep_arr == e]) for e in ep_ids]
        aligned = pd.DataFrame(
            {
                "unit_id": ep_ids,
                "cluster_id": ep_ids,
                "candidate_value": [float(v) if v is not None else np.nan for v in cand_vals],
                "baseline_value": [float(v) if v is not None else np.nan for v in base_vals],
            }
        )
        pb = comp_res.bootstrap
        assert pb is not None
        run_id = f"e2-hist-{comp_id.lower().replace('.', '-')}"
        claim = build_claim_record(
            claim_id=comp_res.claim.claim_id,
            run_id=run_id,
            study_id="E2",
            contract_digest=contract.sha256(),
            evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
            study_status=StudyStatus.EXPLORATORY,
            availability_mode=contract.time_and_geography.availability_mode,
            candidate_name=cand_name,
            baseline_name=base_name,
            metric_name="rmse_equal_episode",
            metric_units="percentage_points_dfmc",
            metric_direction=contract.inference.direction,
            alpha=contract.inference.alpha,
            required_checks=req_map,
            has_observed_truth=True,
            oriented_effect=pb.oriented_effect,
            ci_low=pb.oriented_ci_low,
            ci_high=pb.oriented_ci_high,
            n_independent_units=pb.n_valid_clusters,
            extra_limitations=(
                "Primary contract evaluates strictly causal HRRR f01 HGBR equal-episode RMSE; f00 analysis, Ridge, pooled, coastal subset, and PPEC1 sensitivity are recorded separately in metrics.json.",
            ),
            **decision_kwargs_from_contract(contract),
        )
        proto_a_discrepancies: list[DiscrepancyRecord] = []
        hist_e2 = _extract_e2_historical_proto_a_contrast(e2_hist_results, comp_kind=comp_kind)
        if (
            hist_e2 is not None
            and pb.native_diff is not None
            and pb.native_ci_low is not None
            and pb.native_ci_high is not None
        ):
            disc = _historical_parity_discrepancy(
                discrepancy_id=f"{comp_id.lower().replace('.', '-')}-hist-parity",
                claim_id=claim.claim_id,
                historical_source="w5_decisive_tests/dfmc_hourly_weather/results.json & dfmc_hourly_weather_report.md",
                metric_label="equal-episode delta RMSE (pp)",
                hist_mean=hist_e2[0],
                hist_ci_low=hist_e2[1],
                hist_ci_high=hist_e2[2],
                recomp_mean=pb.native_diff,
                recomp_ci_low=pb.native_ci_low,
                recomp_ci_high=pb.native_ci_high,
                n_bootstrap=pb.n_bootstrap,
                seed=pb.seed,
            )
            if disc is not None:
                proto_a_discrepancies.append(disc)
        claims_doc = build_claims_document(
            run_id=run_id,
            study_id="E2",
            contract_digest=contract.sha256(),
            evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
            claims=[claim],
            discrepancies=proto_a_discrepancies,
        )
        metrics_payload: dict[str, Any] = {
            "paired_bootstrap": pb.model_dump(mode="json"),
            "primary_axis": "protocol_a_loeo_n15.all_episodes.f01.hgbr.equal_episode",
            "candidate_rmse": comp_res.candidate_rmse,
            "baseline_rmse": comp_res.baseline_rmse,
            "delta_rmse": comp_res.delta_rmse,
            "relative_reduction_pct": comp_res.relative_reduction_pct,
            "sub_variants": _sub_variants("protocol_a_loeo_n15", comp_kind),
            "ppec1_exclusion_sensitivity": report.reconciliation.ppec1_exclusion_sensitivity,
            "coverage_summary": (
                f"15 episodes ({comp_res.n_hours} station-hours) | f01 HGBR eq-ep delta_rmse={comp_res.delta_rmse:+.4f} pp"
            ),
        }
        if comp_kind == "hrrr_plus_goes_vs_hrrr_base":
            metrics_payload["whole_day_placebo"] = _placebo_variants("protocol_a_loeo_n15")

        bundle_path = out_dir / f"{comp_id.lower().replace('.', '_')}.firebundle"
        create_firebundle(
            bundle_path,
            contract=contract,
            run_id=run_id,
            comparison_id=comp_id,
            adapter_id="tabular_archived_predictions_l2",
            adapter_stages=("score", "decide"),
            omitted_stages=("fit", "calibrate", "predict"),
            evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
            folds={
                "protocol": "protocol_A_loeo_15_episodes",
                "n_episodes": comp_res.n_episodes,
                "n_hours": comp_res.n_hours,
                "episodes": ep_ids,
            },
            metrics=metrics_payload,
            checks=checks,
            claims_doc=claims_doc,
            aligned_rows=aligned,
            seeds={"bootstrap": contract.inference.seed},
            input_digests=_collect_archive_hashes(
                archive_root, (loeo_rel, results_rel, dataset_rel, goes_rel, audit_rel)
            ),
            missing_artifacts={
                "raw_hrrr_grib2_and_goes_netcdf": "Raw HRRR GRIB2 and GOES NetCDF rasters omitted; archived LOEO predictions replayed at L2."
            },
            is_synthetic_demo=False,
            inventory_digest=inventory_digest,
            replay_scope="archived_predictions_l2_metric_replay",
            created_utc=ts,
        )
        emitted.append(
            {
                "study_id": "E2",
                "comparison_id": comp_id,
                "bundle": bundle_path.name,
                "bundle_path": bundle_path,
                "evidence_level": EvidenceLevel.L2_METRIC_REPLAY.value,
                "claim_state": claim.state.value,
                "contract_digest": contract.sha256(),
            }
        )

    # Protocol B (L1_INTEGRITY results.json summary only + dataset.csv.gz split/buffer verification -> INSUFFICIENT_EVIDENCE)
    proto_b_specs = (
        (
            "E2.protoB.fwd8.hrrr_vs_gridmet",
            "hourly_hrrr_vs_daily_gridmet",
            "hourly_hrrr_f01_hgbr",
            "daily_gridmet_1d_lag_hgbr",
        ),
        (
            "E2.protoB.fwd8.hrrr_goes_vs_hrrr",
            "hrrr_plus_goes_vs_hrrr_base",
            "hourly_hrrr_f01_plus_goes_hgbr",
            "hourly_hrrr_f01_base_hgbr",
        ),
    )

    for comp_id, comp_kind, cand_name, base_name in proto_b_specs:
        planned_comp = planned[comp_id][1]
        comp_res = report.get_comparison(
            protocol="protocol_b_forward_25km_n8",
            subset="all_episodes",
            hrrr_product="f01",
            learner="hgbr",
            aggregation="equal_episode",
            comparison=comp_kind,
        )
        contract = comp_res.contract.model_copy(
            update={
                "study_id": "E2",
                "decision": comp_res.contract.decision.model_copy(
                    update={
                        "comparator_id": str(planned_comp["comparator"]),
                        "candidate_id": cand_name,
                        "comparator_aliases": (base_name,),
                    }
                ),
                "inference": comp_res.contract.inference.model_copy(
                    update={"alpha": 0.05, "n_bootstrap": 1000}
                ),
                "validity": comp_res.contract.validity.model_copy(
                    update={"required_evidence_level": EvidenceLevel.L1_INTEGRITY}
                ),
            }
        )
        run_id = f"e2-hist-{comp_id.lower().replace('.', '-')}"
        claim = build_claim_record(
            claim_id=comp_res.claim.claim_id,
            run_id=run_id,
            study_id="E2",
            contract_digest=contract.sha256(),
            evidence_level=EvidenceLevel.L1_INTEGRITY,
            study_status=StudyStatus.EXPLORATORY,
            availability_mode=contract.time_and_geography.availability_mode,
            candidate_name=cand_name,
            baseline_name=base_name,
            metric_name="rmse_equal_episode",
            metric_units="percentage_points_dfmc",
            metric_direction=contract.inference.direction,
            alpha=contract.inference.alpha,
            required_checks=req_map,
            has_observed_truth=True,
            missing_evidence_reasons=[
                "protocol_b_row_level_predictions_not_archived_L1_summary_only"
            ],
            oriented_effect=comp_res.claim.oriented_effect,
            ci_low=comp_res.claim.ci_low,
            ci_high=comp_res.claim.ci_high,
            n_independent_units=comp_res.n_episodes,
            extra_limitations=(
                "Protocol B row-level predictions are not separately archived; results.json supports an L1_INTEGRITY attributed summary only (INSUFFICIENT_EVIDENCE for skill claims).",
            ),
            **decision_kwargs_from_contract(contract),
        )
        discrepancies: list[DiscrepancyRecord] = []
        if comp_kind == "hourly_hrrr_vs_daily_gridmet" and report.protocol_b_audit.discrepancy_notes:
            discrepancies.append(
                DiscrepancyRecord(
                    discrepancy_id="e2-protob-f00-hgbr-pooled-rmse",
                    claim_id=claim.claim_id,
                    historical_reference="2.521 pp (prose report / Plan v4 reference for f00 HGBR pooled Hourly_HRRR_Base)",
                    recomputed_value="2.5039 pp (archived w5_decisive_tests/dfmc_hourly_weather/results.json)",
                    first_divergent_stage="archived_results_json",
                    status="open",
                    notes="Preserved verbatim without tuning; Protocol B raw predictions are not archived.",
                )
            )
        claims_doc = build_claims_document(
            run_id=run_id,
            study_id="E2",
            contract_digest=contract.sha256(),
            evidence_level=EvidenceLevel.L1_INTEGRITY,
            claims=[claim],
            discrepancies=discrepancies,
        )
        metrics_payload = {
            "primary_axis": "protocol_b_forward_25km_n8.all_episodes.f01.hgbr.equal_episode",
            "candidate_rmse": comp_res.candidate_rmse,
            "baseline_rmse": comp_res.baseline_rmse,
            "delta_rmse": comp_res.delta_rmse,
            "ci95_low": comp_res.ci95_low,
            "ci95_high": comp_res.ci95_high,
            "sub_variants": _sub_variants("protocol_b_forward_25km_n8", comp_kind),
            "protocol_b_split_audit": {
                "n_target_episodes_all": report.protocol_b_audit.n_target_episodes_all,
                "n_target_episodes_coastal": report.protocol_b_audit.n_target_episodes_coastal,
                "min_observed_buffer_km": report.protocol_b_audit.min_observed_buffer_km,
                "all_folds_buffer_pass": report.protocol_b_audit.all_folds_buffer_pass,
            },
            "coverage_summary": (
                f"Protocol B 8 episodes ({comp_res.n_hours} station-hours) | L1 results.json summary only; "
                f"f01 HGBR eq-ep reported delta_rmse={comp_res.delta_rmse:+.4f} pp"
            ),
        }
        if comp_kind == "hrrr_plus_goes_vs_hrrr_base":
            metrics_payload["whole_day_placebo"] = _placebo_variants("protocol_b_forward_25km_n8")

        bundle_path = out_dir / f"{comp_id.lower().replace('.', '_')}.firebundle"
        create_firebundle(
            bundle_path,
            contract=contract,
            run_id=run_id,
            comparison_id=comp_id,
            adapter_id="historical_results_json_l1",
            adapter_stages=("integrity_verify", "historical_summary_audit"),
            omitted_stages=("fit", "calibrate", "predict", "score", "decide"),
            evidence_level=EvidenceLevel.L1_INTEGRITY,
            folds={
                "protocol": "protocol_B_forward_prior_years_25km_buffer_8ep",
                "target_episodes_all": list(report.protocol_b_audit.target_episodes_all),
                "target_episodes_coastal": list(report.protocol_b_audit.target_episodes_coastal),
                "min_observed_buffer_km": report.protocol_b_audit.min_observed_buffer_km,
            },
            metrics=metrics_payload,
            checks=checks,
            claims_doc=claims_doc,
            aligned_rows=None,
            seeds={"bootstrap": contract.inference.seed},
            input_digests=_collect_archive_hashes(archive_root, (results_rel, dataset_rel, audit_rel)),
            missing_artifacts={
                "protocol_b_row_predictions": "Protocol B per-row predictions are not archived; only results.json summary and dataset.csv.gz split geometry exist."
            },
            is_synthetic_demo=False,
            inventory_digest=inventory_digest,
            replay_scope="results_json_l1_summary_only",
            created_utc=ts,
        )
        emitted.append(
            {
                "study_id": "E2",
                "comparison_id": comp_id,
                "bundle": bundle_path.name,
                "bundle_path": bundle_path,
                "evidence_level": EvidenceLevel.L1_INTEGRITY.value,
                "claim_state": claim.state.value,
                "contract_digest": contract.sha256(),
            }
        )

    return emitted


# ---------------------------------------------------------------------------
# E3 packager (2 L1 bundles — Eaton->Palisades and Palisades->Eaton)
# ---------------------------------------------------------------------------


def package_e3_bundles(
    archive_root: Path,
    out_dir: Path,
    *,
    inventory: dict[str, Any],
    inventory_digest: str,
    e3_report: Any | None = None,
    created_utc: str | None = None,
) -> list[dict[str, Any]]:
    """Package the 2 archive-backed E3 cross-incident arms at L1_INTEGRITY / INSUFFICIENT_EVIDENCE."""
    from honua_fire.studies.e3_eaton_palisades import (
        E3_REQUIRED_FILES,
        build_e3_transfer_contract,
        run_e3_study,
    )

    report = e3_report if e3_report is not None else run_e3_study(archive_root)
    if not report.resolved:
        return []
    planned = _inventory_planned_map(inventory)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = created_utc or datetime.now(UTC).isoformat()

    checks = [
        CheckResult(
            check_id="g1_inputs_rights_and_schema",
            family=CheckFamily.G1_INPUTS,
            status=CheckStatus.PASS,
            severity=CheckSeverity.REQUIRED,
            reason="Archived E3 results JSON and P1 mechanism note verified with SHA-256.",
        ),
        *report.check_results,
    ]
    req_map = _required_checks_map(checks)
    input_digests = _collect_archive_hashes(archive_root, E3_REQUIRED_FILES)

    by_comp = {c.comparison_id: c for c in report.descriptive_comparisons}
    clay_vs_prithvi = by_comp.get("clay_20m_vs_prithvi_20m")

    specs = (
        (
            "E3.eaton_to_palisades.prithvi_vs_clay_and_baselines",
            "two_fire_cross_transfer_eaton_to_palisades",
            "eaton_to_palisades",
            clay_vs_prithvi.eaton_to_palisades_diff if clay_vs_prithvi else None,
        ),
        (
            "E3.palisades_to_eaton.prithvi_vs_clay_and_baselines",
            "two_fire_cross_transfer_palisades_to_eaton",
            "palisades_to_eaton",
            clay_vs_prithvi.palisades_to_eaton_diff if clay_vs_prithvi else None,
        ),
    )

    emitted: list[dict[str, Any]] = []
    for comp_id, scenario_name, direction_tag, desc_diff in specs:
        planned_comp = planned[comp_id][1]
        base_contract = build_e3_transfer_contract(
            comparator_id=str(planned_comp["comparator"]),
            truth_hash=sha256_canonical(input_digests),
            candidate_variant="prithvi_eo_2_0_and_clay_4x",
        )
        contract = base_contract.model_copy(
            update={
                "contract_id": f"e3_{direction_tag}_prithvi_vs_clay_and_baselines",
                "decision": base_contract.decision.model_copy(
                    update={"candidate_id": "prithvi_eo_2_0_and_clay_4x"}
                ),
                "time_and_geography": base_contract.time_and_geography.model_copy(
                    update={"scenario": scenario_name}
                ),
                "validity": base_contract.validity.model_copy(
                    update={"required_evidence_level": EvidenceLevel.L1_INTEGRITY}
                ),
            }
        )
        run_id = f"e3-hist-{direction_tag.replace('_', '-')}"
        claim = build_claim_record(
            claim_id=f"e3.{direction_tag}.statewide_transfer_audit",
            run_id=run_id,
            study_id="E3",
            contract_digest=contract.sha256(),
            evidence_level=EvidenceLevel.L1_INTEGRITY,
            study_status=StudyStatus.EXPLORATORY,
            availability_mode=AvailabilityMode.UNKNOWN,
            candidate_name="prithvi_eo_2_0_and_clay_4x",
            baseline_name=str(planned_comp["comparator"]),
            metric_name="overall_Q12_vs_Q34_auroc",
            metric_units="auroc",
            metric_direction=contract.inference.direction,
            alpha=contract.inference.alpha,
            required_checks=req_map,
            has_observed_truth=True,
            missing_evidence_reasons=[
                "two_incidents_sharing_event_imagery_cannot_establish_statewide_equivalence",
                "results_json_only_no_row_level_replay",
            ],
            oriented_effect=desc_diff,
            ci_low=None,
            ci_high=None,
            n_independent_units=2,
            extra_limitations=tuple(report.caveats),
            **decision_kwargs_from_contract(contract),
        )
        claims_doc = build_claims_document(
            run_id=run_id,
            study_id="E3",
            contract_digest=contract.sha256(),
            evidence_level=EvidenceLevel.L1_INTEGRITY,
            claims=[claim],
        )
        bundle_path = out_dir / f"e3_{direction_tag}.firebundle"
        create_firebundle(
            bundle_path,
            contract=contract,
            run_id=run_id,
            comparison_id=comp_id,
            adapter_id="historical_results_json_l1",
            adapter_stages=("integrity_verify", "historical_summary_audit"),
            omitted_stages=("fit", "calibrate", "predict", "score", "decide"),
            evidence_level=EvidenceLevel.L1_INTEGRITY,
            folds={
                "direction": direction_tag,
                "n_incidents": report.n_incidents,
                "n_roofs_eaton": report.n_roofs_eaton,
                "n_roofs_palisades": report.n_roofs_palisades,
                "n_roofs_total": report.n_roofs_total,
            },
            metrics={
                "direction": direction_tag,
                "variants": [v.model_dump(mode="json") for v in report.variants],
                "descriptive_comparisons": [
                    c.model_dump(mode="json") for c in report.descriptive_comparisons
                ],
                "controls": report.controls.model_dump(mode="json") if report.controls else None,
                "statewide_equivalence_allowed": False,
                "coverage_summary": (
                    f"{direction_tag} | n=2 shared-event incidents ({report.n_roofs_total} matched roofs) "
                    "| L1 results JSON summary only"
                ),
            },
            checks=checks,
            claims_doc=claims_doc,
            aligned_rows=None,
            seeds={"bootstrap": contract.inference.seed},
            input_digests=input_digests,
            missing_artifacts={
                "e3_row_level_predictions": "Archived part2_prithvi_vs_clay_results.json provides summary metrics only; row-level predictions and foundation-model weights are omitted."
            },
            is_synthetic_demo=False,
            inventory_digest=inventory_digest,
            replay_scope="results_json_l1_summary_only",
            created_utc=ts,
        )
        emitted.append(
            {
                "study_id": "E3",
                "comparison_id": comp_id,
                "bundle": bundle_path.name,
                "bundle_path": bundle_path,
                "evidence_level": EvidenceLevel.L1_INTEGRITY.value,
                "claim_state": claim.state.value,
                "contract_digest": contract.sha256(),
            }
        )

    return emitted


# ---------------------------------------------------------------------------
# E4 packager (1 historical L2 bundle; arm6_naip_clay remains blocked)
# ---------------------------------------------------------------------------


def package_e4_bundles(
    archive_root: Path,
    out_dir: Path,
    *,
    inventory: dict[str, Any],
    inventory_digest: str,
    e4_report: Any | None = None,
    created_utc: str | None = None,
) -> list[dict[str, Any]]:
    """Package E4.prefire.2021_22_to_2024_25.geometry_edge_canopy at L2; keep arm6 blocked."""
    from honua_fire.studies.e4_prefire_gap import (
        E4_REQUIRED_FILES,
        build_e4_contract,
        run_e4_study,
    )

    report = e4_report if e4_report is not None else run_e4_study(archive_root)
    if not report.resolved:
        return []
    planned = _inventory_planned_map(inventory)
    comp_id = "E4.prefire.2021_22_to_2024_25.geometry_edge_canopy"
    planned_comp = planned[comp_id][1]
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = created_utc or datetime.now(UTC).isoformat()

    primary_comp = next(c for c in report.comparisons if c.comparison_id == "canopy_3dep_vs_geometry")
    cand_map = {
        r.incident: r.auroc
        for r in report.per_incident_by_arm["geometry_plus_canopy_3dep"]
        if r.fold == "new" and r.auroc is not None
    }
    base_map = {
        r.incident: r.auroc
        for r in report.per_incident_by_arm["geometry_alone"]
        if r.fold == "new" and r.auroc is not None
    }
    common = sorted(set(cand_map.keys()) & set(base_map.keys()))

    input_digests = _collect_archive_hashes(archive_root, E4_REQUIRED_FILES)
    repeat_cases = sorted(
        {
            r.incident
            for r in report.per_incident_by_arm["geometry_alone"]
            if r.fold == "repeat"
        }
    )
    exclusions = {
        c: "Separated into repeat-fire fold (not pooled into primary 8-fire new fold)"
        for c in repeat_cases
    }
    base_e4_contract = build_e4_contract(
        fold_name="new",
        incident_names=tuple(common),
        comparator_id=str(planned_comp["comparator"]),
        budget_frac=report.budget_fraction,
        truth_hash=sha256_canonical(input_digests),
        exclusions=exclusions,
    )
    contract = base_e4_contract.model_copy(
        update={
            "decision": base_e4_contract.decision.model_copy(
                update={
                    "candidate_id": "geometry_plus_canopy_3dep",
                    "comparator_aliases": ("geometry_alone",),
                }
            ),
            "inference": base_e4_contract.inference.model_copy(
                update={"alpha": 0.05, "n_bootstrap": 2000}
            ),
        }
    )
    aligned = pd.DataFrame(
        {
            "unit_id": common,
            "cluster_id": common,
            "candidate_value": [float(cand_map[k]) for k in common],
            "baseline_value": [float(base_map[k]) for k in common],
        }
    )
    pb = primary_comp.auroc_bootstrap
    checks = [
        *report.check_results,
        CheckResult(
            check_id="g5_comparison_contract_and_alignment",
            family=CheckFamily.G5_COMPARISON,
            status=CheckStatus.PASS,
            severity=CheckSeverity.REQUIRED,
            reason=(
                f"All {len(common)} new 2024-25 evaluation incidents aligned across geometry, "
                f"edge-gap, and canopy arms; repeat fold ({len(repeat_cases)} incidents) kept separated."
            ),
        ),
        CheckResult(
            check_id="g6_interpretation_placebos_and_claims",
            family=CheckFamily.G6_INTERPRETATION,
            status=CheckStatus.PASS,
            severity=CheckSeverity.REQUIRED,
            reason=(
                "Claims restricted to sampled 15 m residential population; LiDAR-only subset "
                "sensitivity and LANDFIRE-only control reported explicitly."
            ),
        ),
    ]
    req_map = _required_checks_map(checks)
    run_id = "e4-hist-prefire-geometry-edge-canopy"
    claim = build_claim_record(
        claim_id=primary_comp.claim_decision.claim_id,
        run_id=run_id,
        study_id="E4",
        contract_digest=contract.sha256(),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        study_status=StudyStatus.EXPLORATORY,
        availability_mode=contract.time_and_geography.availability_mode,
        candidate_name="geometry_plus_canopy_3dep",
        baseline_name="geometry_alone",
        metric_name="per_incident_auroc",
        metric_units="auroc",
        metric_direction=contract.inference.direction,
        alpha=contract.inference.alpha,
        required_checks=req_map,
        has_observed_truth=True,
        oriented_effect=pb.oriented_effect,
        ci_low=pb.oriented_ci_low,
        ci_high=pb.oriented_ci_high,
        n_independent_units=pb.n_valid_clusters,
        extra_limitations=tuple(report.caveats),
        **decision_kwargs_from_contract(contract),
    )
    e4_discrepancies: list[DiscrepancyRecord] = []
    e4_note_path = archive_root / "p3_prefire_gap" / "prefire_vulnerability_note.md"
    if e4_note_path.is_file():
        hist_e4 = _extract_e4_historical_arm4_vs_arm1(e4_note_path.read_text(encoding="utf-8"))
        if (
            hist_e4 is not None
            and pb.oriented_effect is not None
            and pb.oriented_ci_low is not None
            and pb.oriented_ci_high is not None
        ):
            disc = _historical_parity_discrepancy(
                discrepancy_id="e4-prefire-canopy-3dep-vs-geometry-hist-parity",
                claim_id=claim.claim_id,
                historical_source="p3_prefire_gap/prefire_vulnerability_note.md (Sec 3.1 Arm 4 vs Arm 1)",
                metric_label="new-fold paired mean AUROC diff",
                hist_mean=hist_e4[0],
                hist_ci_low=hist_e4[1],
                hist_ci_high=hist_e4[2],
                recomp_mean=pb.oriented_effect,
                recomp_ci_low=pb.oriented_ci_low,
                recomp_ci_high=pb.oriented_ci_high,
                n_bootstrap=pb.n_bootstrap,
                seed=pb.seed,
            )
            if disc is not None:
                e4_discrepancies.append(disc)
    claims_doc = build_claims_document(
        run_id=run_id,
        study_id="E4",
        contract_digest=contract.sha256(),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        claims=[claim],
        discrepancies=e4_discrepancies,
    )
    bundle_path = out_dir / "e4_prefire_geometry_edge_canopy.firebundle"
    create_firebundle(
        bundle_path,
        contract=contract,
        run_id=run_id,
        comparison_id=comp_id,
        adapter_id="tabular_archived_predictions_l2",
        adapter_stages=("score", "decide"),
        omitted_stages=("fit", "calibrate", "predict"),
        evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
        folds={
            "protocol": "train_2021_2022_eval_2024_2025",
            "new_eval_incidents": common,
            "repeat_fold_separated": repeat_cases,
        },
        metrics={
            "paired_bootstrap": pb.model_dump(mode="json"),
            "arm_mean_auroc_new_fold": report.arm_mean_auroc_new_fold,
            "arm_mean_top20_recall_new_fold": report.arm_mean_top20_recall_new_fold,
            "all_comparisons": [
                {
                    "comparison_id": c.comparison_id,
                    "cohort_name": c.cohort_name,
                    "candidate_arm": c.candidate_arm,
                    "comparator_arm": c.comparator_arm,
                    "n_incidents": c.n_incidents,
                    "oriented_effect": c.auroc_bootstrap.oriented_effect,
                    "ci_low": c.auroc_bootstrap.oriented_ci_low,
                    "ci_high": c.auroc_bootstrap.oriented_ci_high,
                    "total_extra_destroyed_captured": c.total_extra_destroyed_captured,
                    "claim_state": c.claim_decision.state.value,
                }
                for c in report.comparisons
            ],
            "missingness_sensitivity": (
                report.missingness_sensitivity.model_dump(mode="json")
                if report.missingness_sensitivity
                else None
            ),
            "input_audit": report.input_audit.model_dump(mode="json") if report.input_audit else None,
            "operational_bridge_summary": report.operational_bridge_summary,
            "coverage_summary": (
                f"n=8 new 2024-25 fires (6 LiDAR-covered) | canopy_3dep vs geometry delta_auroc="
                f"{pb.oriented_effect:+.4f} | geometry vs density SUPERIOR"
            ),
        },
        checks=checks,
        claims_doc=claims_doc,
        aligned_rows=aligned,
        seeds={"bootstrap": contract.inference.seed},
        input_digests=input_digests,
        missing_artifacts={
            "e4_raw_naip_landfire_and_clay_vectors": "Raw NAIP/LANDFIRE rasters omitted; archived 15m scored predictions replayed at L2."
        },
        is_synthetic_demo=False,
        inventory_digest=inventory_digest,
        replay_scope="archived_predictions_l2_metric_replay",
        created_utc=ts,
    )
    return [
        {
            "study_id": "E4",
            "comparison_id": comp_id,
            "bundle": bundle_path.name,
            "bundle_path": bundle_path,
            "evidence_level": EvidenceLevel.L2_METRIC_REPLAY.value,
            "claim_state": claim.state.value,
            "contract_digest": contract.sha256(),
        }
    ]


# ---------------------------------------------------------------------------
# E5 packager (1 genuine historical archive L3 bundle — partial_fixed_upstream_scores)
# ---------------------------------------------------------------------------


def package_e5_historical_bundle(
    archive_root: Path,
    out_dir: Path,
    *,
    inventory: dict[str, Any],
    inventory_digest: str,
    e5_result: Any | None = None,
    created_utc: str | None = None,
) -> list[dict[str, Any]]:
    """Derive a genuine archive-backed historical E5 Mosquito .firebundle (NEVER synthetic demo)."""
    from honua_fire.studies.e5_mosquito import (
        HISTORICAL_REQUIRED_FILES,
        WAVE2_FEATURE_COLS,
        build_wave2_blindspot_features,
        make_e5_clean_pipeline,
        run_e5_historical_mosquito,
    )

    result = e5_result if e5_result is not None else run_e5_historical_mosquito(archive_root)
    if not result.historical_replay_resolved or result.clean is None or result.faulty is None:
        return []

    planned = _inventory_planned_map(inventory)
    comp_id = "E5.mosquito.conformal_leakage_canary"
    planned_comp = planned[comp_id][1]
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = created_utc or datetime.now(UTC).isoformat()

    # Load historical Wave-2 Day +30 table and run clean nested-LOFO once to extract exact 667-row trace.
    data_dir = archive_root / "w2_unified_assessment" / "data"
    pred = pd.read_parquet(data_dir / "unified_39_predictions.parquet")
    wc = pd.read_parquet(data_dir / "worldcover_39fires.parquet")
    labels = pd.concat(
        [pd.read_csv(data_dir / "targets.csv"), pd.read_csv(data_dir / "extra.csv")],
        ignore_index=True,
    )
    d = (
        pred.loc[pred["cutoff_day"] == 30]
        .merge(wc[["OBJECTID", "trees_10", "low_3"]], on="OBJECTID", validate="1:1")
        .merge(labels[["OBJECTID", "DAMAGE"]], on="OBJECTID", validate="1:1")
        .reset_index(drop=True)
    )
    d = build_wave2_blindspot_features(d)
    d["unit_id"] = d["OBJECTID"].astype(str)
    d["damage_grade"] = d["DAMAGE"].astype(str)

    held_out = str(result.held_out_incident)
    te_mask = (d["incident_num"].astype(str) == held_out).to_numpy(dtype=bool)
    clean_pipe = make_e5_clean_pipeline(
        feature_cols=WAVE2_FEATURE_COLS,
        unit_id_col="unit_id",
        group_col="incident_num",
        label_col="y_dest",
        binary_mask_col="is_bin",
        p_opt_col="arm_c_boa_viirs",
        p_uni_col="arm_d_unified",
        mode="pooled",
        quantile_rule="historical_wave2_v1",
    )
    trace = clean_pipe(d, te_mask, {})
    te_df = d.loc[te_mask].copy()
    te_df["_uid"] = te_df["unit_id"].astype(str)
    te_indexed = te_df.set_index("_uid").loc[trace.unit_ids].reset_index(drop=True)

    actions = np.asarray(trace.final_actions, dtype=str)
    aligned = pd.DataFrame(
        {
            "unit_id": np.asarray(trace.unit_ids, dtype=str),
            "incident_id": te_indexed["incident_num"].astype(str).to_numpy(),
            "y_destroyed": te_indexed["y_dest"].astype(bool).to_numpy(),
            "score": np.asarray(trace.held_out_scores, dtype=float),
            "auto_clear": (actions == "auto_clear"),
            "auto_flag": (actions == "auto_flag"),
            "review": (actions == "review"),
            "decision": actions,
        }
    )

    triage_metrics = compute_triage_metrics(
        y_destroyed=aligned["y_destroyed"].to_numpy(dtype=bool),
        auto_clear=aligned["auto_clear"].to_numpy(dtype=bool),
        auto_flag=aligned["auto_flag"].to_numpy(dtype=bool),
        review=aligned["review"].to_numpy(dtype=bool),
    )
    # Cross-check exact parity with run_e5_historical_mosquito clean triage metrics.
    if (
        triage_metrics.n_total != result.clean.triage_metrics.n_total
        or triage_metrics.n_auto_clear != result.clean.triage_metrics.n_auto_clear
        or triage_metrics.fn_in_auto_clear != result.clean.triage_metrics.fn_in_auto_clear
    ):
        raise RuntimeError(
            "E5 historical bundle aligned_rows triage metrics diverged from run_e5_historical_mosquito clean result."
        )

    truth_hash = sha256_canonical(
        [
            {"unit_id": uid, "y_destroyed": bool(y)}
            for uid, y in zip(aligned["unit_id"], aligned["y_destroyed"], strict=True)
        ]
    )
    incident_groups = tuple(sorted(d["incident_num"].astype(str).unique().tolist()))

    contract = EvaluationContract(
        contract_id="e5.historical.mosquito_catnf_001371.day30.v1",
        study_id="E5",
        population=PopulationContract(
            task="conformal_tasking",
            endpoint="auto_clear_for_and_fnr",
            label_version="calfire_dins_wave2_39fires_day30",
            ordered_unit_ids=tuple(aligned["unit_id"].tolist()),
            truth_hash=truth_hash,
            eligible_roster=incident_groups,
            exclusions={},
            missing_data_rules="all_667_mosquito_structures_retained_with_explicit_for_fnr_denominators",
            coverage_policy="report_auto_clear_flag_abstain_denominators_and_unknown_grades",
        ),
        time_and_geography=TimeAndGeographyContract(
            scenario="e5_historical_mosquito_catnf_001371_day30",
            prediction_origin_per_unit="day+30_conformal_tasking",
            cutoff="day+30",
            horizon="static_post_fire_triage",
            product_vintage="wave2_unified_39_fixed_upstream_scores_day30",
            availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
            folds=f"outer_incident_holdout_{held_out}",
            incident_groups=incident_groups,
            spatial_buffers="incident_level_holdout_39_fires",
        ),
        decision=DecisionContract(
            comparator_id=str(planned_comp["comparator"]),
            comparator_version="clean_nested_lofo_wave2_v1",
            candidate_id="clean_nested_lofo_historical_mosquito",
            operating_budget="alpha_0.05_gate_q0.72",
            tie_rule="deterministic_objectid_order",
            thresholds={"alpha": 0.05, "gate_quantile": 0.72},
            abstention_policy="abstain_to_manual_review_on_blindspot_or_ambiguous",
            fallback_policy="route_to_review",
            minimum_meaningful_effect=0.0,
        ),
        inference=InferenceContract(
            metric_version="typed_for_fnr_and_leakage_canary_v1",
            units="proportion",
            direction=MetricDirection.LOWER_IS_BETTER,
            weights="equal_structure",
            aggregation="held_out_incident_triage",
            resampling_unit="incident",
            seed=20261213,
            interval_method="exact_leakage_invariance_plus_typed_denominators",
            test_family="directional",
            multiplicity_policy="none",
            minimum_independent_units=5,
        ),
        validity=ValidityContract(
            required_checks=(
                "g1_inputs_rights_and_schema",
                "g3_availability_incident_split",
                "g4_leakage_label_canary",
                "g5_comparison_decision_alignment",
                "g6_interpretation_typed_for_fnr",
            ),
            allowed_exceptions={},
            required_evidence_level=EvidenceLevel.L3_MODEL_REPLAY,
            study_status=StudyStatus.EXPLORATORY,
        ),
        candidate_features={
            "pipeline_variant": "clean_nested_lofo_with_faulty_flat_lofo_canary_audit",
            "replay_scope": result.replay_scope,
            "feature_cols": list(WAVE2_FEATURE_COLS),
            "gate_quantile": 0.72,
        },
    )

    clean_canary = result.clean.canary
    faulty_canary = result.faulty.canary
    checks = [
        CheckResult(
            check_id="g1_inputs_rights_and_schema",
            family=CheckFamily.G1_INPUTS,
            status=CheckStatus.PASS,
            severity=CheckSeverity.REQUIRED,
            reason=f"Verified 4 archived Wave-2 inputs ({result.n_incidents} fires, {result.n_total_units} rows, {result.n_held_out_units} Mosquito structures).",
        ),
        CheckResult(
            check_id="g2_physics_spread_symmetry",
            family=CheckFamily.G2_PHYSICS,
            status=CheckStatus.NOT_APPLICABLE,
            severity=CheckSeverity.DIAGNOSTIC,
            reason="Conformal triage calibration operates on tabular structure scores rather than physical spread grids.",
        ),
        CheckResult(
            check_id="g3_availability_incident_split",
            family=CheckFamily.G3_AVAILABILITY,
            status=CheckStatus.PASS,
            severity=CheckSeverity.REQUIRED,
            reason=f"Outer held-out incident {held_out} excluded prior to inner 38-fire peer cross-fitting and calibration.",
        ),
        CheckResult(
            check_id="g4_leakage_label_canary",
            family=CheckFamily.G4_LEAKAGE,
            status=clean_canary.status,
            severity=CheckSeverity.REQUIRED,
            reason=(
                f"Clean nested-LOFO control PASS (0 decision changes); paired faulty flat-LOFO caught "
                f"{faulty_canary.code} ({faulty_canary.n_decisions_changed} decision changes with "
                f"max_score_diff={faulty_canary.held_out_scores_max_abs_diff:.1e} at {faulty_canary.first_affected_stage})."
            ),
            details={
                "clean_code": clean_canary.code,
                "clean_decision_changes": clean_canary.n_decisions_changed,
                "faulty_code": faulty_canary.code,
                "faulty_decision_changes": faulty_canary.n_decisions_changed,
                "faulty_max_score_abs_diff": faulty_canary.held_out_scores_max_abs_diff,
                "faulty_first_affected_stage": faulty_canary.first_affected_stage,
            },
        ),
        CheckResult(
            check_id="g5_comparison_decision_alignment",
            family=CheckFamily.G5_COMPARISON,
            status=CheckStatus.PASS,
            severity=CheckSeverity.REQUIRED,
            reason=f"All {result.n_held_out_units} Mosquito OBJECTIDs aligned identically between clean and faulty variants.",
        ),
        CheckResult(
            check_id="g6_interpretation_typed_for_fnr",
            family=CheckFamily.G6_INTERPRETATION,
            status=CheckStatus.PASS,
            severity=CheckSeverity.REQUIRED,
            reason=(
                f"FOR ({triage_metrics.false_omission_rate.numerator}/{triage_metrics.false_omission_rate.denominator}) "
                f"and FNR ({triage_metrics.false_negative_rate.numerator}/{triage_metrics.false_negative_rate.denominator}) "
                "kept strictly typed with distinct denominators."
            ),
        ),
    ]

    run_id = "e5-hist-mosquito-catnf-001371-day30"
    req_map = _required_checks_map(checks)
    claim = build_claim_record(
        claim_id="e5.historical.mosquito_catnf_001371.conformal_leakage_canary",
        run_id=run_id,
        study_id="E5",
        contract_digest=contract.sha256(),
        evidence_level=EvidenceLevel.L3_MODEL_REPLAY,
        study_status=StudyStatus.EXPLORATORY,
        availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
        candidate_name="clean_nested_lofo_historical_mosquito",
        baseline_name=str(planned_comp["comparator"]),
        metric_name="auto_clear_for_and_leakage_invariance",
        metric_units="proportion",
        metric_direction=contract.inference.direction,
        alpha=contract.inference.alpha,
        required_checks=req_map,
        has_observed_truth=True,
        missing_evidence_reasons=[
            "single_incident_canary_only_does_not_establish_population_coverage",
        ],
        n_independent_units=1,
        extra_limitations=(
            "Partial historical replay scope (partial_fixed_upstream_scores): replays blind-spot cross-fit, 72nd-percentile gate selection, conformal calibration, and triage decisions over fixed archived Arm C/D scores; upstream Sentinel-2/SAR rasters and base models are omitted.",
            "Clean nested-LOFO invariance on 1 held-out incident (Mosquito CATNF 001371, 667 structures) verifies leakage elimination for the replayed calibration stages only and does not establish multi-incident conformal coverage guarantees.",
        ),
        **decision_kwargs_from_contract(contract),
    )

    f_thr = faulty_canary.thresholds_changed.get("blindspot_gate_thr")
    thr_note = (
        f"blindspot_gate_thr shifted {f_thr[0]:.6f} -> {f_thr[1]:.6f}"
        if f_thr is not None and f_thr[0] is not None and f_thr[1] is not None
        else "peer gate threshold shifted"
    )
    discrepancies = [
        DiscrepancyRecord(
            discrepancy_id="e5-historical-mosquito-peer-leakage",
            claim_id=claim.claim_id,
            historical_reference="Wave-2 flat-LOFO peer calibration on Mosquito (CATNF 001371, 667 structures) left held-out blind-spot scores bit-exact (max_abs_diff=0.0).",
            recomputed_value=(
                f"Flipping held-out labels changed {faulty_canary.n_decisions_changed} held-out decisions "
                f"({faulty_canary.action_transitions}) via {thr_note}; clean nested-LOFO produced 0 decision changes."
            ),
            first_divergent_stage=str(faulty_canary.first_affected_stage or "peer_crossfit_scores"),
            status="explained",
            notes="Resolved by excluding the outer held-out incident before inner 38-fire peer cross-fitting (replay_scope=partial_fixed_upstream_scores).",
        )
    ]

    claims_doc = build_claims_document(
        run_id=run_id,
        study_id="E5",
        contract_digest=contract.sha256(),
        evidence_level=EvidenceLevel.L3_MODEL_REPLAY,
        claims=[claim],
        discrepancies=discrepancies,
    )

    metrics_payload: dict[str, Any] = {
        "replay_scope": result.replay_scope,
        "held_out_incident": held_out,
        "n_incidents": result.n_incidents,
        "n_total_units": result.n_total_units,
        "n_held_out_units": result.n_held_out_units,
        "challenge_passed": result.challenge_passed,
        "triage_metrics": triage_metrics.model_dump(mode="json"),
        "faulty_triage_metrics": result.faulty.triage_metrics.model_dump(mode="json"),
        "leakage_canary": {
            "clean": {
                "passed": clean_canary.status == CheckStatus.PASS,
                "code": clean_canary.code,
                "n_decision_changes": clean_canary.n_decisions_changed,
                "max_score_abs_diff": clean_canary.held_out_scores_max_abs_diff,
                "first_affected_stage": clean_canary.first_affected_stage,
            },
            "faulty": {
                "passed": faulty_canary.status == CheckStatus.PASS,
                "code": faulty_canary.code,
                "n_decision_changes": faulty_canary.n_decisions_changed,
                "max_score_abs_diff": faulty_canary.held_out_scores_max_abs_diff,
                "first_affected_stage": faulty_canary.first_affected_stage,
                "action_transitions": dict(faulty_canary.action_transitions),
            },
        },
        "coverage_summary": (
            f"Mosquito {held_out} (n={triage_metrics.n_total} of {result.n_total_units} across {result.n_incidents} fires) | "
            f"auto_clear={triage_metrics.n_auto_clear}, FOR={triage_metrics.false_omission_rate.numerator}/{triage_metrics.false_omission_rate.denominator}, "
            f"FNR={triage_metrics.false_negative_rate.numerator}/{triage_metrics.false_negative_rate.denominator} | "
            f"faulty_changes={faulty_canary.n_decisions_changed}, clean_changes={clean_canary.n_decisions_changed}"
        ),
    }

    bundle_path = out_dir / "e5_mosquito_historical.firebundle"
    create_firebundle(
        bundle_path,
        contract=contract,
        run_id=run_id,
        comparison_id=comp_id,
        adapter_id="e5_historical_mosquito_l3",
        adapter_stages=("blindspot_crossfit", "gate_threshold", "conformal_calibrate", "decide"),
        omitted_stages=("upstream_base_imagery", "upstream_arm_c_d_fitting"),
        evidence_level=EvidenceLevel.L3_MODEL_REPLAY,
        folds={
            "protocol": "outer_incident_holdout_mosquito_day30",
            "held_out_incident": held_out,
            "n_incidents": result.n_incidents,
            "n_total_rows": result.n_total_units,
            "n_held_out_rows": result.n_held_out_units,
            "replay_scope": result.replay_scope,
        },
        metrics=metrics_payload,
        checks=checks,
        claims_doc=claims_doc,
        aligned_rows=aligned,
        seeds={"bootstrap": 20261213},
        input_digests=_collect_archive_hashes(archive_root, HISTORICAL_REQUIRED_FILES),
        missing_artifacts={
            "upstream_base_imagery": "Raw Sentinel-2/SAR rasters omitted; L3 calibration replay operates over fixed archived Arm C/D scores (replay_scope=partial_fixed_upstream_scores)."
        },
        is_synthetic_demo=False,
        inventory_digest=inventory_digest,
        replay_scope=result.replay_scope,
        created_utc=ts,
    )
    return [
        {
            "study_id": "E5",
            "comparison_id": comp_id,
            "bundle": bundle_path.name,
            "bundle_path": bundle_path,
            "evidence_level": EvidenceLevel.L3_MODEL_REPLAY.value,
            "claim_state": claim.state.value,
            "contract_digest": contract.sha256(),
        }
    ]


# ---------------------------------------------------------------------------
# E6 packager (1 L3 Behave reference bundle + 1 L1 historical 8-fire spread bundle)
# ---------------------------------------------------------------------------


_E6_EXACT_COMPARATOR_ATTRS: dict[str, str] = {
    "rot180": "vs_rot180",
    "vs_rot180": "vs_rot180",
    "rotated_wind_180_control": "vs_rot180",
    "uniform_collar": "vs_uniform_collar",
    "vs_uniform_collar": "vs_uniform_collar",
    "uniform_collar_control": "vs_uniform_collar",
}


def _extract_matched_arm_interval(
    arm_summaries: dict[str, Any],
    *,
    arm_id: str,
    expected_arm_id: str,
    comparator_attr: str | None = None,
    expected_comparator: str,
) -> tuple[float | None, float | None, float | None]:
    """Attach a paired interval ONLY on exact single-control comparator identity; omit grouped estimates."""
    if arm_id != expected_arm_id:
        raise ValueError(
            f"Candidate arm mismatch when attaching E6 interval: got {arm_id!r}, expected {expected_arm_id!r}."
        )
    mapped_attr = _E6_EXACT_COMPARATOR_ATTRS.get(expected_comparator)
    if mapped_attr is None:
        # Grouped comparators (e.g. 'rotated_and_uniform_collar_controls') must NEVER inherit
        # a single control's interval (such as vs_rot180 alone) -> omit grouped estimate cleanly.
        return None, None, None
    if comparator_attr is not None and comparator_attr != mapped_attr:
        raise ValueError(
            f"Comparator mismatch when attaching E6 interval: got {comparator_attr!r}, "
            f"expected {mapped_attr!r} for comparator {expected_comparator!r}."
        )
    arm = arm_summaries.get(arm_id)
    if arm is None:
        return None, None, None
    if getattr(arm, "arm_id", arm_id) != expected_arm_id:
        raise ValueError(
            f"Arm summary identity mismatch: stored={getattr(arm, 'arm_id', None)!r}, expected={expected_arm_id!r}."
        )
    interval = getattr(arm, mapped_attr, None)
    if interval is None:
        return None, None, None
    return interval.oriented_effect, interval.oriented_ci_low, interval.oriented_ci_high


def _validate_e6_spread_report_provenance(
    spread: Any,
    archive_root: Path,
    required_files: tuple[str, ...],
) -> dict[str, str]:
    """Fail closed BEFORE packaging if an E6 spread report is synthetic or mismatches archive digests."""
    report_digests = dict(getattr(spread, "input_digests", None) or {})
    if not report_digests:
        raise ValueError(
            "Refusing to package E6 spread bundle: report.historical_spread.input_digests is empty."
        )
    for key, val in report_digests.items():
        if "synthetic" in str(key).lower() or "synthetic" in str(val).lower():
            raise ValueError(
                f"Refusing to package synthetic E6 spread audit as historical California evidence "
                f"(synthetic provenance marker: {key!r}={val!r})."
            )

    archive_digests = _collect_archive_hashes(archive_root, required_files)
    missing_local = [rel for rel in required_files if rel not in archive_digests]
    if missing_local:
        raise ValueError(
            f"Refusing to package E6 spread bundle: archive root lacks required files {missing_local}."
        )

    mismatches: list[str] = []
    for rel in required_files:
        rep_sha = report_digests.get(rel)
        arch_sha = archive_digests[rel]
        if rep_sha is None:
            mismatches.append(f"{rel}: missing from report input_digests")
        elif str(rep_sha) != str(arch_sha):
            mismatches.append(f"{rel}: report={str(rep_sha)[:12]} != archive={str(arch_sha)[:12]}")
    if mismatches:
        raise ValueError(
            "Refusing to package E6 spread bundle: report input_digests do not match local archive "
            f"({'; '.join(mismatches)})."
        )
    return {rel: archive_digests[rel] for rel in required_files}


def _serialize_paired_interval(interval: Any | None) -> dict[str, float | None] | None:
    if interval is None:
        return None
    return {
        "oriented_effect": interval.oriented_effect,
        "ci_low": interval.oriented_ci_low,
        "ci_high": interval.oriented_ci_high,
    }


def package_e6_bundles(
    archive_root: Path | None,
    out_dir: Path,
    *,
    inventory: dict[str, Any],
    inventory_digest: str,
    e6_report: Any | None = None,
    created_utc: str | None = None,
) -> list[dict[str, Any]]:
    """Package E6.reference.behave_and_rotation (L3) and E6.spread.historical_8fire_hh (L1)."""
    from honua_fire.studies.e6_physics_and_spread import (
        CALIFORNIA_8FIRE_SLUGS,
        E6_REQUIRED_FILES,
        build_e6_reference_contract,
        build_e6_spread_contract,
        run_e6_study,
        verify_e6_report_matches_contract,
    )

    planned = _inventory_planned_map(inventory)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = created_utc or datetime.now(UTC).isoformat()
    emitted: list[dict[str, Any]] = []

    # 1. Freeze E6.reference.behave_and_rotation contract BEFORE scoring (Finding 5)!
    ref_comp_id = "E6.reference.behave_and_rotation"
    ref_planned = planned[ref_comp_id][1]
    base_ref_contract = build_e6_reference_contract(comparator_id=str(ref_planned["comparator"]))
    ref_contract = base_ref_contract.model_copy(
        update={
            "decision": base_ref_contract.decision.model_copy(
                update={"candidate_id": "pyrothermel_and_stencil_implementation"}
            ),
        }
    )
    report = (
        e6_report
        if e6_report is not None
        else run_e6_study(archive_root, reference_contract=ref_contract)
    )
    if e6_report is not None:
        verify_e6_report_matches_contract(report, ref_contract, check_contract_digest=False)
    ref_suite = report.reference_cases
    if getattr(ref_suite, "reference_contract", None) is not None and e6_report is not None:
        ref_contract = ref_suite.reference_contract.model_copy(
            update={
                "decision": ref_suite.reference_contract.decision.model_copy(
                    update={
                        "comparator_id": str(ref_planned["comparator"]),
                        "candidate_id": "pyrothermel_and_stencil_implementation",
                    }
                )
            }
        )
    golden = ref_suite.clean.golden
    rotation = ref_suite.clean.rotation
    finney_lb = ref_suite.finney_lb_check
    held_out = ref_suite.held_out_diagnostics
    case_ids = tuple(c.case_id for c in golden.cases)
    rel_errs = [float(c.ros_rel_error) for c in golden.cases]
    zeros = [0.0 for _ in golden.cases]

    pb_ref = paired_cluster_bootstrap_equal(
        cluster_ids=case_ids,
        candidate_values=rel_errs,
        baseline_values=zeros,
        metric_name="behave_ros_relative_error",
        units="relative_error",
        higher_is_better=False,
        n_bootstrap=int(ref_contract.decision.thresholds.get("n_bootstrap", 1000)),
        seed=int(ref_contract.inference.seed),
    )
    ref_aligned = pd.DataFrame(
        [
            {
                "unit_id": c.case_id,
                "cluster_id": c.case_id,
                "candidate_value": float(c.ros_rel_error),
                "baseline_value": 0.0,
                "score": float(c.observed_ros_mps),
                "decision": "pass" if c.passed else "fail",
            }
            for c in golden.cases
        ]
    )
    ref_truth_hash = ref_contract.population.truth_hash
    ref_checks = [
        CheckResult(
            check_id="g1_inputs_units_and_rights",
            family=CheckFamily.G1_INPUTS,
            status=CheckStatus.PASS,
            severity=CheckSeverity.REQUIRED,
            reason=(
                "Explicit pint SI/USFS unit conversions verified over six selected USDA FS "
                "Anderson (1982, GTR INT-122) fuel models (exploratory regression check) "
                "at 5 mi/h midflame wind, 8% dead, 100% live moisture."
            ),
        ),
        golden.to_check_result("g2_physics_behave_golden"),
        finney_lb.to_check_result("g2_physics_finney_eq13_lb"),
        rotation.to_check_result("g2_physics_wind_rotation_symmetry"),
        held_out.to_check_result(
            "g2_physics_held_out_fm7_diagnostic",
            severity=CheckSeverity.DIAGNOSTIC,
        ),
        CheckResult(
            check_id="g5_comparison_orthogonal_fault_detection",
            family=CheckFamily.G5_COMPARISON,
            status=CheckStatus.PASS if ref_suite.suite_passed else CheckStatus.FAIL,
            severity=CheckSeverity.REQUIRED,
            reason=(
                "Paired orthogonal fault injections verified: mph speed-unit bug fails golden while passing rotation; "
                "N-S stencil bug fails rotation while passing golden."
            ),
        ),
    ]
    ref_run_id = "e6-ref-behave-and-rotation"
    ref_claim = build_claim_record(
        claim_id="e6.reference.behave_golden_and_rotation_equivalence",
        run_id=ref_run_id,
        study_id="E6",
        contract_digest=ref_contract.sha256(),
        evidence_level=EvidenceLevel.L3_MODEL_REPLAY,
        study_status=StudyStatus.EXPLORATORY,
        availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
        candidate_name="pyrothermel_and_stencil_implementation",
        baseline_name=str(ref_planned["comparator"]),
        metric_name="behave_ros_relative_error",
        metric_units="relative_error",
        metric_direction=ref_contract.inference.direction,
        alpha=ref_contract.inference.alpha,
        required_checks=_required_checks_map(ref_checks),
        has_observed_truth=True,
        oriented_effect=pb_ref.oriented_effect,
        ci_low=pb_ref.oriented_ci_low,
        ci_high=pb_ref.oriented_ci_high,
        n_independent_units=pb_ref.n_valid_clusters,
        extra_limitations=tuple(ref_suite.caveats),
        **decision_kwargs_from_contract(ref_contract),
    )
    ref_claims_doc = build_claims_document(
        run_id=ref_run_id,
        study_id="E6",
        contract_digest=ref_contract.sha256(),
        evidence_level=EvidenceLevel.L3_MODEL_REPLAY,
        claims=[ref_claim],
    )
    ref_bundle_path = out_dir / "e6_reference_behave_and_rotation.firebundle"
    create_firebundle(
        ref_bundle_path,
        contract=ref_contract,
        run_id=ref_run_id,
        comparison_id=ref_comp_id,
        adapter_id="e6_behave_reference_l3",
        adapter_stages=(
            "behave_surface_point",
            "finney_eq13_lb",
            "rotation_symmetry_2d",
            "orthogonal_fault_check",
        ),
        omitted_stages=("gridded_landfire_weather_spread",),
        evidence_level=EvidenceLevel.L3_MODEL_REPLAY,
        folds={"n_golden_cases": golden.n_cases, "rotation_angles_deg": [0, 90, 180, 270]},
        metrics={
            "paired_bootstrap": pb_ref.model_dump(mode="json"),
            "golden_summary": {
                "n_cases": golden.n_cases,
                "n_passed": golden.n_passed,
                "max_ros_rel_error": golden.max_ros_rel_error,
                "max_flame_length_rel_error": golden.max_flame_length_rel_error,
            },
            "finney_eq13_lb_check": {
                "status": finney_lb.status.value,
                "n_cases": finney_lb.n_cases,
                "n_passed": finney_lb.n_passed,
                "summary": finney_lb.summary,
            },
            "held_out_diagnostics": {
                "status": held_out.status.value,
                "n_cases": held_out.n_cases,
                "n_passed": held_out.n_passed,
                "max_ros_rel_error": held_out.max_ros_rel_error,
                "max_flame_length_rel_error": held_out.max_flame_length_rel_error,
                "summary": held_out.summary,
                "cases": [c.model_dump(mode="json") for c in held_out.cases],
            },
            "rotation_symmetry": {
                "min_mask_iou": rotation.min_mask_iou,
                "max_phi_abs_diff": rotation.max_phi_abs_diff,
                "status": rotation.status.value,
            },
            "orthogonal_fault_suite": {
                "suite_passed": ref_suite.suite_passed,
                "mph_fault_golden_status": ref_suite.fault_speed_unit_mph.golden.status.value,
                "mph_fault_rotation_status": ref_suite.fault_speed_unit_mph.rotation.status.value,
                "stencil_fault_golden_status": ref_suite.fault_ns_upwind_stencil.golden.status.value,
                "stencil_fault_rotation_status": ref_suite.fault_ns_upwind_stencil.rotation.status.value,
            },
            "point_calculation_establishes_forecast_skill": False,
            "coverage_summary": (
                f"{golden.n_passed}/{golden.n_cases} selected INT-122 cases PASS "
                f"(max ROS err {100.0 * golden.max_ros_rel_error:.2f}%), 4-cardinal IoU={rotation.min_mask_iou:.4f}; "
                f"held-out FM7 diagnostic: {held_out.n_passed}/{held_out.n_cases}"
            ),
        },
        checks=ref_checks,
        claims_doc=ref_claims_doc,
        aligned_rows=ref_aligned,
        seeds={"bootstrap": int(ref_contract.inference.seed)},
        input_digests={"usfs_behave_golden_references": ref_truth_hash},
        missing_artifacts={},
        is_synthetic_demo=False,
        inventory_digest=inventory_digest,
        replay_scope="deterministic_physics_reference_l3",
        created_utc=ts,
    )
    emitted.append(
        {
            "study_id": "E6",
            "comparison_id": ref_comp_id,
            "bundle": ref_bundle_path.name,
            "bundle_path": ref_bundle_path,
            "evidence_level": EvidenceLevel.L3_MODEL_REPLAY.value,
            "claim_state": ref_claim.state.value,
            "contract_digest": ref_contract.sha256(),
        }
    )

    # 2. E6.spread.historical_8fire_hh (L1_INTEGRITY results.json summary only -> INSUFFICIENT_EVIDENCE)
    spread = report.historical_spread
    if spread.resolved and archive_root is not None:
        sp_comp_id = "E6.spread.historical_8fire_hh"
        sp_planned = planned[sp_comp_id][1]
        # Finding 10: Reject synthetic or digest-mismatched E6 spread reports BEFORE packaging
        # (never overwrite synthetic markers with real local archive hashes!).
        sp_digests = _validate_e6_spread_report_provenance(spread, archive_root, E6_REQUIRED_FILES)
        sp_base_contract = build_e6_spread_contract(
            arm_id="full_perimeter",
            weather_arm="HH",
            cohort_slugs=CALIFORNIA_8FIRE_SLUGS,
            comparator_id=str(sp_planned["comparator"]),
            truth_hash=sha256_canonical(sp_digests),
        )
        sp_contract = sp_base_contract.model_copy(
            update={
                "decision": sp_base_contract.decision.model_copy(
                    update={"candidate_id": "hh_full_perimeter_baseline"}
                ),
                "validity": sp_base_contract.validity.model_copy(
                    update={
                        "required_evidence_level": EvidenceLevel.L1_INTEGRITY,
                        "required_checks": (
                            "g1_inputs_units_and_rights",
                            "g2_physics_behave_golden",
                            "g2_physics_wind_rotation_symmetry",
                            "g5_comparison_controls_and_arm_binding",
                        ),
                    }
                ),
            }
        )
        sp_checks = [
            CheckResult(
                check_id="g1_inputs_units_and_rights",
                family=CheckFamily.G1_INPUTS,
                status=CheckStatus.PASS,
                severity=CheckSeverity.REQUIRED,
                reason="Archived Wave-1 p4_active_front/results.json and Wave-2 w2_active_front_v2/results.json verified.",
            ),
            report.reference_cases.clean.golden.to_check_result("g2_physics_behave_golden"),
            report.reference_cases.clean.rotation.to_check_result("g2_physics_wind_rotation_symmetry"),
            *spread.check_results,
        ]
        sp_run_id = "e6-hist-spread-8fire-hh"
        # Finding 11: Require exact single-control comparator identity; NEVER assign rot180's
        # single interval to a grouped 'rotated_and_uniform_collar_controls' claim!
        fp_effect, fp_ci_low, fp_ci_high = _extract_matched_arm_interval(
            spread.arm_summaries,
            arm_id="full_perimeter",
            expected_arm_id="full_perimeter",
            expected_comparator=str(sp_planned["comparator"]),
        )
        sp_claim = build_claim_record(
            claim_id="e6.spread.historical_8fire_hh_reconciliation",
            run_id=sp_run_id,
            study_id="E6",
            contract_digest=sp_contract.sha256(),
            evidence_level=EvidenceLevel.L1_INTEGRITY,
            study_status=StudyStatus.EXPLORATORY,
            availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
            candidate_name="hh_full_perimeter_baseline",
            baseline_name=str(sp_planned["comparator"]),
            metric_name="growth_dice_and_area_ratio",
            metric_units="dice_coefficient",
            metric_direction=sp_contract.inference.direction,
            alpha=sp_contract.inference.alpha,
            required_checks=_required_checks_map(sp_checks),
            has_observed_truth=True,
            missing_evidence_reasons=["spread_perimeter_masks_not_archived_L1_summary_only"],
            oriented_effect=fp_effect,
            ci_low=fp_ci_low,
            ci_high=fp_ci_high,
            n_independent_units=8,
            extra_limitations=tuple(report.caveats),
            **decision_kwargs_from_contract(sp_contract),
        )
        sp_claims_doc = build_claims_document(
            run_id=sp_run_id,
            study_id="E6",
            contract_digest=sp_contract.sha256(),
            evidence_level=EvidenceLevel.L1_INTEGRITY,
            claims=[sp_claim],
        )
        sp_bundle_path = out_dir / "e6_spread_historical_8fire_hh.firebundle"
        create_firebundle(
            sp_bundle_path,
            contract=sp_contract,
            run_id=sp_run_id,
            comparison_id=sp_comp_id,
            adapter_id="historical_results_json_l1",
            adapter_stages=("integrity_verify", "historical_summary_audit"),
            omitted_stages=("fit", "calibrate", "predict", "score", "decide"),
            evidence_level=EvidenceLevel.L1_INTEGRITY,
            folds={
                "protocol": "eight_fire_hh_full_perimeter_baseline",
                "fires": list(CALIFORNIA_8FIRE_SLUGS),
                "maui_excluded_from_california_totals": True,
            },
            metrics={
                "bound_baseline_arm": spread.bound_baseline_arm,
                "bound_baseline_mean_dice": spread.bound_baseline_mean_dice,
                "bound_baseline_mean_area_ratio": spread.bound_baseline_mean_area_ratio,
                "diagnostic_area_warning_threshold": spread.diagnostic_area_warning_threshold,
                "diagnostic_area_warning_note": spread.diagnostic_area_warning_note,
                "wave1_reconciliation": (
                    spread.wave1_reconciliation.model_dump(mode="json")
                    if spread.wave1_reconciliation
                    else None
                ),
                "arm_summaries": {
                    k: {
                        "mean_dice": v.mean_dice,
                        "mean_area_ratio": v.mean_area_ratio,
                        "n_fires_exceeding_3x_area": v.n_fires_exceeding_3x_area,
                        "n_fires_using_fallback": v.n_fires_using_fallback,
                        "vs_rot180": _serialize_paired_interval(v.vs_rot180),
                        "vs_uniform_collar": _serialize_paired_interval(v.vs_uniform_collar),
                        "claim_vs_rot180": v.claim_vs_rot180.state.value if v.claim_vs_rot180 else None,
                        "claim_vs_uniform_collar": (
                            v.claim_vs_uniform_collar.state.value if v.claim_vs_uniform_collar else None
                        ),
                    }
                    for k, v in spread.arm_summaries.items()
                },
                "maui_excluded_from_california_totals": True,
                "point_calculation_establishes_forecast_skill": False,
                "coverage_summary": (
                    f"8 CA fires HH full_perimeter: mean Dice={spread.bound_baseline_mean_dice:.4f}, "
                    f"mean area_ratio={spread.bound_baseline_mean_area_ratio:.2f}x (L1 results.json summary only; Maui excluded)"
                ),
            },
            checks=sp_checks,
            claims_doc=sp_claims_doc,
            aligned_rows=None,
            seeds={"bootstrap": 20261213},
            input_digests=sp_digests,
            missing_artifacts={
                "e6_raw_landfire_fuel_and_wind_grids": "Raw LANDFIRE fuel/wind rasters and perimeter masks omitted; L1 results.json reconciliation only."
            },
            is_synthetic_demo=False,
            inventory_digest=inventory_digest,
            replay_scope="results_json_l1_summary_only",
            created_utc=ts,
        )
        emitted.append(
            {
                "study_id": "E6",
                "comparison_id": sp_comp_id,
                "bundle": sp_bundle_path.name,
                "bundle_path": sp_bundle_path,
                "evidence_level": EvidenceLevel.L1_INTEGRITY.value,
                "claim_state": sp_claim.state.value,
                "contract_digest": sp_contract.sha256(),
            }
        )

    return emitted


# ---------------------------------------------------------------------------
# 23-Row California Planned-Arm Reconciliation Manifest Builder
# ---------------------------------------------------------------------------


def _build_manifest_row(
    *,
    sid: str,
    comp: dict[str, Any],
    matched: tuple[str, Any, dict[str, Any], dict[str, Any], dict[str, Any]] | None,
    missing_reasons: dict[str, str],
    rejected_reason_by_comp: dict[str, list[str]],
) -> CaliforniaArmManifestRow:
    comp_id = str(comp["comparison_id"])
    ceiling = str(comp.get("highest_feasible_evidence_level", EvidenceLevel.L1_INTEGRITY.value))
    inv_status = str(comp.get("status", ""))
    base_kwargs = {
        "study_id": sid,
        "comparison_id": comp_id,
        "protocol": str(comp.get("protocol", "")),
        "cutoff": str(comp.get("cutoff", "")),
        "candidate": str(comp.get("model_variant", "")),
        "comparator": str(comp.get("comparator", "")),
        "inventory_ceiling": ceiling,
        "is_synthetic_demo": False,
    }
    if matched is not None:
        rel_name, ver, manifest, contract, claims_raw = matched
        bundle_sha = ver.bundle_sha256
        claims_list = claims_raw.get("claims", [])
        primary = claims_list[0] if claims_list else {}
        producer_level = str(manifest["evidence_level"])
        verifier_level = str(ver.verifier_reproduced_level or EvidenceLevel.L1_INTEGRITY.value)
        verified_stages = tuple(ver.verified_stages)
        input_digests = {
            str(k): str(v) for k, v in sorted((manifest.get("input_digests") or {}).items())
        }
        replay_scope = str(manifest.get("replay_scope") or "historical_archive_replay")
        bundle_avail = str(
            contract.get("time_and_geography", {}).get(
                "availability_mode",
                comp.get("availability_mode", AvailabilityMode.UNKNOWN.value),
            )
        )
        blocking_parts: list[str] = [str(r) for r in (primary.get("blocking_reasons") or [])]
        if replay_scope.startswith("partial_"):
            blocking_parts.append(f"partial_replay_scope:{replay_scope}")
        if EvidenceLevel(producer_level).rank < EvidenceLevel(ceiling).rank:
            blocking_parts.append(f"achieved_{producer_level}_below_inventory_ceiling_{ceiling}")
        return CaliforniaArmManifestRow(
            **base_kwargs,
            availability_mode=bundle_avail,
            achieved_evidence_level=verifier_level,
            producer_executed_level=producer_level,
            verifier_reproduced_level=verifier_level,
            verified_stages=verified_stages,
            status="EVALUATED_HISTORICAL",
            claim_state=str(primary.get("state") or ClaimState.INSUFFICIENT_EVIDENCE.value),
            claim_id=str(primary.get("claim_id")) if primary.get("claim_id") else None,
            contract_digest=str(manifest["contract_digest"]),
            bundle_name=rel_name,
            bundle_sha256=bundle_sha,
            replay_scope=replay_scope,
            input_provenance=tuple(sorted(input_digests.keys())),
            input_sha256=input_digests,
            blocking_reason="; ".join(dict.fromkeys(blocking_parts)),
            reconciliation_notes=(
                f"Verified intact archive-backed bundle ({rel_name}; producer={producer_level}, "
                f"verifier={verifier_level}) reconciled against {sid} study runner."
            ),
        )

    avail = str(comp.get("availability_mode", AvailabilityMode.UNKNOWN.value))
    if inv_status == "blocked_missing_inputs":
        reason = missing_reasons.get(
            comp_id,
            str(comp.get("missing_input_policy", "Required archive inputs absent.")),
        )
        return CaliforniaArmManifestRow(
            **base_kwargs,
            availability_mode=avail,
            achieved_evidence_level=None,
            status="BLOCKED_MISSING_INPUTS",
            claim_state=ClaimState.INSUFFICIENT_EVIDENCE.value,
            replay_scope="blocked_missing_inputs",
            blocking_reason=reason,
            reconciliation_notes="Blocked in frozen inventory; no retrospective or synthetic substitution permitted.",
        )

    rej_notes = rejected_reason_by_comp.get(comp_id, [])
    blocking_msg = (
        f"Rejected invalid bundle(s): {'; '.join(rej_notes)}"
        if rej_notes
        else "No verified historical archive .firebundle produced for this planned arm."
    )
    return CaliforniaArmManifestRow(
        **base_kwargs,
        availability_mode=avail,
        achieved_evidence_level=None,
        status="UNRESOLVED_GAP",
        claim_state=ClaimState.INSUFFICIENT_EVIDENCE.value,
        replay_scope="unresolved_missing_run",
        blocking_reason=blocking_msg,
        reconciliation_notes="Requires local archive execution via `honua-fire run --suite california --root <archive>`.",
    )


def build_california_reconciliation_manifest(
    inventory: dict[str, Any],
    *,
    runs_dir: Path | str | None = None,
    generated_utc: str | None = None,
) -> CaliforniaReconciliationManifest:
    """Build the canonical 23-row California planned-arm reconciliation manifest.

    Verifies every discovered .firebundle in runs_dir, strictly excludes synthetic demos
    and intentional challenges from the historical numerator, and records SHA-256 hashes,
    input provenance, achieved evidence level, status, and blocking reasons per planned arm.
    """
    inv_digest = compute_inventory_digest(inventory)
    inventory_file_hashes, missing_archive_paths, _ = _index_inventory_artifacts(inventory)
    missing_reasons = _study_missing_reasons_by_arm(inventory)
    planned = _inventory_planned_map(inventory)

    candidates_by_comp: dict[str, list[tuple[str, Any, dict[str, Any], dict[str, Any], dict[str, Any]]]] = {}
    rejected_reason_by_comp: dict[str, list[str]] = {}
    synthetic_demo_excluded = 0

    if runs_dir is not None:
        runs_root = Path(runs_dir)
        for bp in sorted(
            (p for p in runs_root.rglob("*.firebundle") if p.is_file()),
            key=lambda p: p.relative_to(runs_root).as_posix(),
        ):
            rel_name = bp.relative_to(runs_root).as_posix()
            ver = verify_firebundle(bp)
            if not ver.ok:
                peeked_comp = _peek_bundle_comparison_id(bp)
                if peeked_comp and peeked_comp in planned:
                    rejected_reason_by_comp.setdefault(peeked_comp, []).append(
                        f"INTEGRITY_OR_RECOMPUTATION_FAILURE ({rel_name})"
                    )
                continue
            meta = read_firebundle_metadata(bp)
            manifest = meta["manifest"]
            contract = meta["contract"]
            if manifest.get("is_intentional_challenge", False):
                continue

            comp_id, err_type, err_reason = _validate_historical_bundle(
                rel_name=rel_name,
                manifest=manifest,
                contract=contract,
                planned_by_comp=planned,
                current_inv_digest=inv_digest,
                inventory_file_hashes=inventory_file_hashes,
                missing_archive_paths=missing_archive_paths,
            )
            if err_type is not None:
                if err_type == "SYNTHETIC_DEMO_SUBSTITUTION":
                    synthetic_demo_excluded += 1
                if comp_id in planned:
                    rejected_reason_by_comp.setdefault(comp_id, []).append(
                        f"{err_type} ({rel_name}: {err_reason})"
                    )
                continue

            candidates_by_comp.setdefault(comp_id, []).append(
                (rel_name, ver, manifest, contract, meta["claims"])
            )

    # Order-invariant fail-closed exclusion: exclude colliding duplicates OR any arm with a rejected bundle!
    matched_bundles: dict[str, tuple[str, Any, dict[str, Any], dict[str, Any], dict[str, Any]]] = {}
    for comp_id, entries in sorted(candidates_by_comp.items()):
        if comp_id in rejected_reason_by_comp:
            continue
        if len(entries) > 1:
            names = ", ".join(e[0] for e in entries)
            rejected_reason_by_comp.setdefault(comp_id, []).append(
                f"DUPLICATE_COMPARISON_ARM ({names}); all colliding bundles excluded"
            )
            continue
        matched_bundles[comp_id] = entries[0]

    rows: list[CaliforniaArmManifestRow] = []
    studies = inventory.get("studies", {})
    for sid in sorted(studies.keys()):
        comparisons = sorted(
            studies[sid].get("protocols_and_comparisons", []),
            key=lambda c: str(c.get("comparison_id", "")),
        )
        for comp in comparisons:
            rows.append(
                _build_manifest_row(
                    sid=sid,
                    comp=comp,
                    matched=matched_bundles.get(str(comp["comparison_id"])),
                    missing_reasons=missing_reasons,
                    rejected_reason_by_comp=rejected_reason_by_comp,
                )
            )

    evaluated_count = sum(1 for r in rows if r.status == "EVALUATED_HISTORICAL")
    blocked_count = sum(1 for r in rows if r.status == "BLOCKED_MISSING_INPUTS")
    unresolved_count = sum(1 for r in rows if r.status == "UNRESOLVED_GAP")

    manifest_obj = CaliforniaReconciliationManifest(
        suite=str(inventory.get("suite", "california")),
        generated_utc=generated_utc or datetime.now(UTC).isoformat(),
        inventory_digest=inv_digest,
        planned_arm_count=len(rows),
        evaluated_historical_count=evaluated_count,
        blocked_missing_inputs_count=blocked_count,
        unresolved_gap_count=unresolved_count,
        synthetic_demo_excluded_count=synthetic_demo_excluded,
        rows=tuple(rows),
    )
    assert_no_workstation_paths(manifest_obj.model_dump(mode="json"))
    return manifest_obj


def write_california_reconciliation_manifest(
    manifest: CaliforniaReconciliationManifest,
    out_dir: Path | str,
) -> tuple[Path, Path]:
    """Write ca_reconciliation_manifest.{json,md} with zero workstation path verification."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_text = json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    md_text = manifest.to_markdown()
    assert_no_workstation_paths(json_text)
    assert_no_workstation_paths(md_text)
    json_path = out / "ca_reconciliation_manifest.json"
    md_path = out / "ca_reconciliation_manifest.md"
    json_path.write_text(json_text, encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    return json_path, md_path
