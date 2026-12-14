"""Self-contained HTML CheckCards and order-invariant suite summary reports (Markdown + JSON)."""

from __future__ import annotations

import html
import json
import zipfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from honua_fire.claims import ClaimRecord, ClaimsDocument, DiscrepancyRecord, format_ci_label
from honua_fire.contracts import (
    CheckResult,
    ClaimState,
    EvaluationContract,
    EvidenceLevel,
    canonical_json_dumps,
    sha256_canonical,
)
from honua_fire.security.netguard import assert_no_workstation_paths

_BADGE_COLORS: dict[ClaimState, tuple[str, str]] = {
    ClaimState.SUPERIOR: ("#0f5132", "#d1e7dd"),
    ClaimState.PRACTICALLY_EQUIVALENT: ("#055160", "#cff4fc"),
    ClaimState.INCONCLUSIVE: ("#664d03", "#fff3cd"),
    ClaimState.INFERIOR: ("#842029", "#f8d7da"),
    ClaimState.INVALID_EVALUATION: ("#842029", "#f8d7da"),
    ClaimState.INSUFFICIENT_EVIDENCE: ("#41464b", "#e2e3e5"),
    ClaimState.FORECAST_NO_TRUTH: ("#3d2c8d", "#e8e3ff"),
}

_SUITE_LIMITATIONS: tuple[str, ...] = (
    "Historical California study evaluations are exploratory and do not establish confirmatory efficacy on unseen incidents.",
    "This summary does not issue operational certification or incident-response recommendations.",
    "Synthetic demo fixtures are strictly excluded from historical California totals; any attempt to substitute one fails closed.",
    "Corrupt, duplicate, stale, comparator-mismatched, or blocked-arm bundles are excluded from scientific totals and retained in the visible error table.",
    "Intentional challenge fixtures are reported separately and never mixed into scientific totals.",
    "Bundle verification separates producer-executed depth from verifier-reproduced depth (`verify_firebundle` reproduces L1 digest/claim-rule checks or L2 aligned metric/CI/triage recomputation; full L3 model/physics replay requires explicit `replay_firebundle(mode='cached-inputs')`). Historical-report parity (Discrepancy Table) and scientific verdict are reported separately; internal bundle consistency does not prove parity with archived Wave-5 reports, authenticate authorship, or certify independent L5 replication.",
)


def _md_cell(value: object) -> str:
    """Escape literal pipes and newlines so Markdown table rows never split across columns."""
    return str(value).replace("\r\n", " ").replace("\n", " ").replace("|", r"\|")


def _format_integrity_cell(row: SuiteArmRow) -> str:
    """State precisely what the verifier actually reproduced (never overstating L3 replay)."""
    if row.outcome_status != "EVALUATED":
        return row.integrity_status
    v_lvl = row.verifier_reproduced_level or row.achieved_evidence_level
    st = row.recomputation_status
    if v_lvl == EvidenceLevel.L1_INTEGRITY.value and st in ("SUMMARY_DIGEST_ONLY", "MATCHED"):
        return f"{row.integrity_status} / VERIFIER L1 DIGEST & CLAIM-RULE ONLY (no aligned rows)"
    if v_lvl == EvidenceLevel.L2_METRIC_REPLAY.value and st == "MATCHED":
        if row.producer_executed_level == EvidenceLevel.L3_MODEL_REPLAY.value:
            stages = ", ".join(row.verified_stages) if row.verified_stages else "aligned_check"
            return f"{row.integrity_status} / VERIFIER L2 ALIGNED CHECK MATCHED (producer declared L3; stages: {stages})"
        return f"{row.integrity_status} / VERIFIER L2 ALIGNED METRIC/CI MATCHED"
    if v_lvl == EvidenceLevel.L3_MODEL_REPLAY.value and st == "MATCHED":
        return f"{row.integrity_status} / VERIFIER L3 MODEL REPLAY MATCHED"
    return f"{row.integrity_status} / {st}"


def _md_table_section(
    heading: str, headers: Sequence[str], rows: Sequence[Sequence[str]], empty_line: str
) -> list[str]:
    section = ["", f"## {heading}", ""]
    if not rows:
        return [*section, empty_line]
    return [
        *section,
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


def _format_depth_cell(row: SuiteArmRow) -> str:
    v_lvl = row.verifier_reproduced_level or row.achieved_evidence_level
    p_lvl = row.producer_executed_level
    if not v_lvl and not p_lvl:
        return f"— (ceiling `{row.inventory_ceiling}`)"
    prod_part = f"`{p_lvl}`" if p_lvl else "—"
    if p_lvl and row.replay_scope and row.replay_scope.startswith("partial_"):
        prod_part = f"`{p_lvl}` (partial: `{row.replay_scope.removeprefix('partial_')}`)"
    ver_part = f"`{v_lvl}`" if v_lvl else "—"
    if p_lvl and v_lvl and p_lvl != v_lvl:
        return f"producer {prod_part} / verifier {ver_part} (ceiling `{row.inventory_ceiling}`)"
    return f"{ver_part} (ceiling `{row.inventory_ceiling}`)"


def _fmt_rate(rate: dict[str, Any] | None) -> str:
    if not rate:
        return "n/a"
    num, den, val = rate.get("numerator"), rate.get("denominator"), rate.get("value")
    return f"undefined ({num}/{den})" if val is None else f"{val * 100:.2f}% ({num}/{den})"


def _format_checkcard_effect(primary_claim: ClaimRecord | None, alpha: float) -> str:
    if not primary_claim or primary_claim.oriented_effect is None:
        return "n/a"
    base = f"{primary_claim.oriented_effect:+.4f} {primary_claim.metric_units}"
    if primary_claim.ci_low is not None and primary_claim.ci_high is not None:
        return f"{base} ({format_ci_label(alpha)} [{primary_claim.ci_low:+.4f}, {primary_claim.ci_high:+.4f}])"
    return base


def _format_checkcard_coverage(metrics: dict[str, Any]) -> str:
    triage = metrics.get("triage_metrics") if isinstance(metrics, dict) else None
    if isinstance(triage, dict):
        return (
            f"n={triage.get('n_total')} | auto_clear={triage.get('n_auto_clear')} "
            f"| auto_flag={triage.get('n_auto_flag')} | abstain={triage.get('n_abstained')} "
            f"| FOR={_fmt_rate(triage.get('false_omission_rate'))} "
            f"| FNR={_fmt_rate(triage.get('false_negative_rate'))}"
        )
    return str(metrics.get("coverage_summary", "See metrics.json"))


def _render_checkcard_discrepancies(discrepancies: Sequence[DiscrepancyRecord]) -> str:
    if not discrepancies:
        return "<p class='muted'>No discrepancies, revisions, or withdrawals recorded for this run.</p>"
    rows = "".join(
        f"<tr><td><code>{html.escape(d.discrepancy_id)}</code></td>"
        f"<td><code>{html.escape(d.claim_id)}</code></td>"
        f"<td>{html.escape(d.historical_reference)}</td><td>{html.escape(d.recomputed_value)}</td>"
        f"<td>{html.escape(d.first_divergent_stage)}</td><td>{html.escape(d.status)}</td></tr>"
        for d in discrepancies
    )
    return (
        "<table><thead><tr><th>ID</th><th>Claim</th><th>Historical Reference</th>"
        "<th>Recomputed</th><th>First Divergent Stage</th><th>Status</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>"
    )


def render_checkcard_html(
    *,
    contract: EvaluationContract,
    claims_doc: ClaimsDocument,
    metrics: dict[str, Any],
    checks: Sequence[CheckResult],
    eval_set_look_count: int = 0,
    unknown_external_history: bool = True,
    integrity_note: str = "Verify offline via `honua-fire verify <bundle>`. Archive consistency does not authenticate authorship.",
) -> str:
    """Render a self-contained HTML5 CheckCard with zero external scripts or network assets."""
    primary_claim = claims_doc.claims[0] if claims_doc.claims else None
    primary_state = primary_claim.state if primary_claim else ClaimState.INSUFFICIENT_EVIDENCE
    fg, bg = _BADGE_COLORS[primary_state]
    effect_text = _format_checkcard_effect(primary_claim, contract.inference.alpha)
    coverage_text = _format_checkcard_coverage(metrics)
    history_note = (
        f"{eval_set_look_count} known local look(s); external unrecorded looks unknown."
        if unknown_external_history
        else f"{eval_set_look_count} known local look(s)."
    )
    claims_html = "".join(
        f"<tr><td><code>{html.escape(c.claim_id)}</code></td>"
        f"<td><span class='badge' style='color:{_BADGE_COLORS[c.state][0]};background:{_BADGE_COLORS[c.state][1]};'>{html.escape(c.state.value)}</span></td>"
        f"<td>{html.escape(c.allowed_wording)}</td></tr>"
        for c in claims_doc.claims
    )
    checks_html = "".join(
        f"<tr><td><code>{html.escape(ch.family.value)}</code></td><td><code>{html.escape(ch.check_id)}</code></td>"
        f"<td><strong>{html.escape(ch.status.value)}</strong></td><td>{html.escape(ch.severity.value)}</td>"
        f"<td>{html.escape(ch.reason or '—')}</td></tr>"
        for ch in sorted(checks, key=lambda x: (x.family.value, x.check_id))
    )
    limitations_html = "".join(f"<li>{html.escape(item)}</li>" for item in claims_doc.what_this_does_not_show)
    baseline_name = primary_claim.baseline_name if primary_claim else contract.decision.comparator_id
    candidate_name = primary_claim.candidate_name if primary_claim else "candidate"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Honua Fire CheckCard — {html.escape(contract.study_id)} ({html.escape(claims_doc.run_id)})</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #1f2328; background: #f6f8fa; margin: 0; padding: 24px; line-height: 1.45; }}
  .card {{ max-width: 980px; margin: 0 auto; background: #ffffff; border: 1px solid #d0d7de; border-radius: 8px; padding: 24px 28px; }}
  h1, h2 {{ margin-top: 0; }}
  h2 {{ font-size: 1.1rem; border-bottom: 1px solid #eaeef2; padding-bottom: 6px; margin-top: 22px; }}
  .badge {{ display: inline-block; padding: 3px 10px; border-radius: 12px; font-weight: 600; font-size: 0.85rem; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin: 16px 0; }}
  .kv {{ background: #f6f8fa; border: 1px solid #d8dee4; border-radius: 6px; padding: 10px 12px; }}
  .kv .label {{ font-size: 0.78rem; color: #57606a; text-transform: uppercase; letter-spacing: 0.03em; }}
  .kv .value {{ font-weight: 600; margin-top: 4px; word-break: break-word; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 0.9rem; }}
  th, td {{ border: 1px solid #d0d7de; padding: 7px 9px; text-align: left; vertical-align: top; }}
  th {{ background: #f6f8fa; }}
  code {{ background: #eff1f3; padding: 1px 4px; border-radius: 4px; font-size: 0.85em; }}
  .muted {{ color: #57606a; font-size: 0.9rem; }}
  .warn-box {{ background: #fff8c5; border: 1px solid #d4a72c; border-radius: 6px; padding: 12px 14px; }}
</style>
</head>
<body>
<div class="card">
  <h1>Honua Fire CheckCard — {html.escape(contract.study_id)}</h1>
  <p>
    <span class="badge" style="color:{fg};background:{bg};">{html.escape(primary_state.value)}</span>
    &nbsp;<strong>Candidate:</strong> {html.escape(candidate_name)}
    &nbsp;|&nbsp;<strong>Baseline:</strong> {html.escape(baseline_name)}
    &nbsp;|&nbsp;<strong>Status:</strong> {html.escape(contract.validity.study_status.value)}
  </p>
  <div class="grid">
    <div class="kv"><div class="label">Observed Effect &amp; Uncertainty</div><div class="value">{html.escape(effect_text)}</div></div>
    <div class="kv"><div class="label">Availability &amp; Cutoff</div><div class="value">{html.escape(contract.time_and_geography.availability_mode.value)} ({html.escape(contract.time_and_geography.cutoff)})</div></div>
    <div class="kv"><div class="label">Coverage &amp; Denominators</div><div class="value">{html.escape(coverage_text)}</div></div>
    <div class="kv"><div class="label">Evidence Level</div><div class="value">{html.escape(claims_doc.evidence_level.value)}</div></div>
    <div class="kv"><div class="label">Contract Digest</div><div class="value"><code>{html.escape(contract.sha256()[:16])}</code></div></div>
    <div class="kv"><div class="label">Evaluation Look History</div><div class="value">{html.escape(history_note)}</div></div>
  </div>
  <p class="muted">Run ID: <code>{html.escape(claims_doc.run_id)}</code> &middot; {html.escape(integrity_note)}</p>

  <h2>Traceable Claims</h2>
  <table>
    <thead><tr><th>Claim ID</th><th>State</th><th>Allowed Wording &amp; Provenance</th></tr></thead>
    <tbody>{claims_html}</tbody>
  </table>

  <h2>Checks (G1–G6)</h2>
  <table>
    <thead><tr><th>Family</th><th>Check ID</th><th>Status</th><th>Severity</th><th>Reason / Notes</th></tr></thead>
    <tbody>{checks_html}</tbody>
  </table>

  <h2>What This Does Not Show</h2>
  <div class="warn-box"><ul>{limitations_html}</ul></div>

  <h2>Discrepancy Table</h2>
  {_render_checkcard_discrepancies(claims_doc.discrepancies)}
</div>
</body>
</html>
"""


class SuiteArmRow(BaseModel):
    """Single planned comparison row in the unified suite summary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    study_id: str
    comparison_id: str
    protocol: str
    cutoff: str
    model_variant: str
    comparator: str
    inventory_ceiling: str
    outcome_status: Literal["EVALUATED", "MISSING_RUN", "BLOCKED_MISSING_INPUTS", "CORRUPT_BUNDLE"]
    integrity_status: str = "NOT_RUN"
    recomputation_status: str = "NOT_RUN"
    replay_scope: str | None = None
    is_synthetic_demo: bool = False
    blocking_reason: str = ""
    claim_id: str | None = None
    claim_state: str | None = None
    contract_digest: str | None = None
    achieved_evidence_level: str | None = None
    producer_executed_level: str | None = None
    verifier_reproduced_level: str | None = None
    verified_stages: tuple[str, ...] = ()
    run_id: str | None = None
    bundle_name: str | None = None
    allowed_wording: str | None = None


class SuiteExceptionRow(BaseModel):
    """Explicit exception row for every unresolved, blocked, L1-only, or partial-replay arm."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    study_id: str
    comparison_id: str
    exception_kind: Literal[
        "BLOCKED_MISSING_INPUTS",
        "MISSING_RUN",
        "CORRUPT_BUNDLE",
        "L1_SUMMARY_ONLY",
        "PARTIAL_REPLAY_SCOPE",
        "BELOW_INVENTORY_CEILING",
    ]
    achieved_evidence_level: str | None = None
    inventory_ceiling: str
    claim_state: str
    reason: str


class SuiteErrorRow(BaseModel):
    """Visible error row for corrupt, tampered, or inconsistent bundles excluded from totals."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bundle_name: str
    error_type: str
    reason: str


class SuiteChallengeRow(BaseModel):
    """Intentional challenge run kept strictly separate from scientific totals."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    challenge_id: str
    study_id: str
    bundle_name: str
    expected_outcome: str
    observed_state: str
    passed: bool
    run_id: str
    contract_digest: str
    evidence_level: str


def _count_depth_level(rows: Sequence[SuiteArmRow], attr: str, level: EvidenceLevel) -> int:
    return sum(1 for r in rows if (getattr(r, attr) or r.achieved_evidence_level) == level.value)


class SuiteSummaryReport(BaseModel):
    """Unified order-invariant suite summary joining frozen inventory with verified bundles."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "honua.fire.suite_summary.v1"
    suite: str
    generated_utc: str
    inventory_digest: str | None = None
    inventory_study_count: int
    planned_arm_count: int
    evaluated_arm_count: int
    missing_arm_count: int
    corrupt_or_inconsistent_count: int
    has_corrupt_or_inconsistent_bundles: bool
    scientific_rows: tuple[SuiteArmRow, ...]
    exception_rows: tuple[SuiteExceptionRow, ...] = ()
    challenge_rows: tuple[SuiteChallengeRow, ...]
    error_rows: tuple[SuiteErrorRow, ...]
    discrepancies: tuple[DiscrepancyRecord, ...]
    what_this_does_not_show: tuple[str, ...]

    def canonical_content_dict(self) -> dict[str, Any]:
        """Return order-invariant content dict excluding wall-clock timestamp."""
        data = self.model_dump(mode="json")
        data.pop("generated_utc", None)
        return data

    def to_markdown(self) -> str:
        """Render Markdown report deterministically from the same structured records."""
        blocked_count = sum(1 for r in self.scientific_rows if r.outcome_status == "BLOCKED_MISSING_INPUTS")
        missing_only_count = sum(1 for r in self.scientific_rows if r.outcome_status == "MISSING_RUN")
        eval_rows = [r for r in self.scientific_rows if r.outcome_status == "EVALUATED"]
        prod_l3_rows = [
            r for r in eval_rows
            if (r.producer_executed_level or r.achieved_evidence_level) == EvidenceLevel.L3_MODEL_REPLAY.value
        ]
        prod_l3_partial = sum(1 for r in prod_l3_rows if (r.replay_scope or "").startswith("partial_"))
        prod_l3_full = len(prod_l3_rows) - prod_l3_partial

        lines: list[str] = [
            f"# Honua Fire Suite Summary ({self.suite})",
            "",
            f"- Planned arms (from frozen inventory): **{self.planned_arm_count}** across **{self.inventory_study_count}** studies",
            f"- Evaluated historical arms (valid intact non-synthetic bundles): **{self.evaluated_arm_count}/{self.planned_arm_count}**",
            (
                f"- Producer-executed depth (declared by bundle producer): **L3_MODEL_REPLAY: {len(prod_l3_rows)}** "
                f"({prod_l3_full} deterministic/full, {prod_l3_partial} partial over fixed upstream scores) · "
                f"**L2_METRIC_REPLAY: {_count_depth_level(eval_rows, 'producer_executed_level', EvidenceLevel.L2_METRIC_REPLAY)}** (archived prediction/metric replay) · "
                f"**L1_INTEGRITY: {_count_depth_level(eval_rows, 'producer_executed_level', EvidenceLevel.L1_INTEGRITY)}** (results-JSON historical summaries only — not reruns, all INSUFFICIENT_EVIDENCE)"
            ),
            (
                f"- Verifier-reproduced depth in this summary (`verify_firebundle` only; model replay not executed here): "
                f"**L3_MODEL_REPLAY: {_count_depth_level(eval_rows, 'verifier_reproduced_level', EvidenceLevel.L3_MODEL_REPLAY)}** · "
                f"**L2_METRIC_REPLAY: {_count_depth_level(eval_rows, 'verifier_reproduced_level', EvidenceLevel.L2_METRIC_REPLAY)}** (aligned metric/CI/triage recomputation from `aligned_rows.csv`) · "
                f"**L1_INTEGRITY: {_count_depth_level(eval_rows, 'verifier_reproduced_level', EvidenceLevel.L1_INTEGRITY)}** (digest & claim-rule check only)"
            ),
            f"- Blocked (missing archive inputs): **{blocked_count}**",
            f"- Missing / unexecuted arms: **{missing_only_count}** (total non-evaluated: **{self.missing_arm_count}**)",
            f"- Corrupt, stale, mismatched, or synthetic-substitution bundles excluded from scientific totals: **{self.corrupt_or_inconsistent_count}**",
            (
                "- Bundle verification vs historical-report parity: `summarize_suite` executes offline "
                "`verify_firebundle` (not full L3 model replay) and separates producer-declared depth from "
                "verifier-reproduced depth — `L1` (`SUMMARY_DIGEST_ONLY`): manifest/summary digest integrity "
                "and claim-rule checks only (no aligned rows); `L2` (`MATCHED`): aligned metric/CI/triage "
                "recomputation from `aligned_rows.csv`. Independent L3 model/physics replay requires explicit "
                "`replay_firebundle(mode='cached-inputs')`. Parity of recomputed point estimates and interval "
                "bounds against archived Wave-5 reports (`> 1e-4` shift threshold) is audited separately in "
                "the Discrepancy Table below."
            ),
        ]
        if self.inventory_digest:
            lines.append(f"- Frozen inventory digest: `{self.inventory_digest[:16]}`")

        lines.extend(
            _md_table_section(
                "Coverage & Scientific Outcomes",
                ("Study", "Comparison ID", "Protocol", "Cutoff", "Status", "Integrity", "Replay Depth (L1-L5)", "Scientific Verdict", "Claim / Provenance"),
                [
                    (
                        _md_cell(row.study_id),
                        f"`{_md_cell(row.comparison_id)}`",
                        f"`{_md_cell(row.protocol)}`",
                        f"`{_md_cell(row.cutoff)}`",
                        _md_cell(row.outcome_status),
                        _md_cell(_format_integrity_cell(row)),
                        _md_cell(_format_depth_cell(row)),
                        _md_cell(row.claim_state or "—"),
                        _md_cell(
                            f"`{row.claim_id}` / `{row.contract_digest[:12]}` / `{row.run_id}`"
                            if row.claim_id and row.contract_digest and row.run_id
                            else "—"
                        ),
                    )
                    for row in self.scientific_rows
                ],
                "- None.",
            )
        )
        lines.extend(
            _md_table_section(
                "Exception Table (Unresolved, Blocked, L1-Only, and Partial Arms)",
                ("Study", "Comparison ID", "Exception Kind", "Achieved Depth", "Inventory Ceiling", "Scientific Verdict", "Reason"),
                [
                    (
                        _md_cell(e.study_id), f"`{_md_cell(e.comparison_id)}`", f"`{_md_cell(e.exception_kind)}`",
                        _md_cell(e.achieved_evidence_level or "—"), f"`{_md_cell(e.inventory_ceiling)}`",
                        _md_cell(e.claim_state), _md_cell(e.reason),
                    )
                    for e in self.exception_rows
                ],
                "- None.",
            )
        )
        claim_lines = [f"- **{r.comparison_id}**: {r.allowed_wording}" for r in self.scientific_rows if r.allowed_wording]
        lines.extend(["", "## Traceable Claim Statements", "", *(claim_lines or ["- No valid evaluated bundles were matched to planned arms."])])
        lines.extend(
            _md_table_section(
                "Intentional Challenge Fixtures (Separate from Scientific Totals)",
                ("Challenge ID", "Study", "Expected", "Observed", "Passed", "Provenance"),
                [
                    (
                        f"`{_md_cell(c.challenge_id)}`", _md_cell(c.study_id), f"`{_md_cell(c.expected_outcome)}`",
                        f"`{_md_cell(c.observed_state)}`", "PASS" if c.passed else "FAIL",
                        f"`{_md_cell(f'contract={c.contract_digest[:12]} level={c.evidence_level} run={c.run_id}')}`",
                    )
                    for c in self.challenge_rows
                ],
                "- None recorded.",
            )
        )
        lines.extend(
            _md_table_section(
                "Corrupt / Inconsistent Bundle Errors (Excluded from Scientific Totals)",
                ("Bundle", "Error Type", "Reason"),
                [(f"`{_md_cell(e.bundle_name)}`", f"`{_md_cell(e.error_type)}`", _md_cell(e.reason)) for e in self.error_rows],
                "- None.",
            )
        )
        lines.extend(
            _md_table_section(
                "Discrepancy Table",
                ("ID", "Claim", "Historical Reference", "Recomputed", "First Divergent Stage", "Status"),
                [
                    (
                        f"`{_md_cell(d.discrepancy_id)}`", f"`{_md_cell(d.claim_id)}`", _md_cell(d.historical_reference),
                        _md_cell(d.recomputed_value), f"`{_md_cell(d.first_divergent_stage)}`", f"`{_md_cell(d.status)}`",
                    )
                    for d in self.discrepancies
                ],
                "- No discrepancies recorded.",
            )
        )
        lines.extend(["", "## What This Does Not Show", "", *(f"- {lim}" for lim in self.what_this_does_not_show), ""])
        return "\n".join(lines)


def compute_inventory_digest(inventory: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 digest of frozen inventory content (excluding wall-clock time)."""
    return sha256_canonical(
        {
            "schema_version": inventory.get("schema_version"),
            "suite": inventory.get("suite"),
            "studies": inventory.get("studies", {}),
        }
    )


def _is_synthetic_demo_bundle(manifest: dict[str, Any], contract: dict[str, Any]) -> bool:
    """Return True if a bundle carries synthetic-demo provenance (explicit flag or legacy demo markers)."""
    if bool(manifest.get("is_synthetic_demo", False)):
        return True
    if str(manifest.get("adapter_id", "")).strip() in {"triage_mini_clean", "triage_mini_faulty"}:
        return True
    scenario = str(contract.get("time_and_geography", {}).get("scenario", "")).lower()
    label_ver = str(contract.get("population", {}).get("label_version", "")).lower()
    return "synthetic" in scenario or "synthetic" in label_ver


def _path_matches_missing_archive(rel_ref: str, missing_paths: set[str]) -> bool:
    """Return True if rel_ref equals or lies inside any missing archive file/directory path."""
    norm = str(rel_ref).strip().strip("/")
    if not norm:
        return False
    for mp in missing_paths:
        mp_norm = str(mp).strip().rstrip("/")
        if mp_norm and (norm == mp_norm or norm.startswith(f"{mp_norm}/")):
            return True
    return False


def _peek_bundle_comparison_id(bundle_path: Path) -> str | None:
    """Safely peek comparison_id from a rejected/tampered bundle's manifest.json (best effort)."""
    try:
        with zipfile.ZipFile(bundle_path, mode="r") as zf:
            if "manifest.json" not in zf.namelist() or zf.getinfo("manifest.json").file_size > 2 * 1024 * 1024:
                return None
            raw = json.loads(zf.read("manifest.json").decode("utf-8"))
            if isinstance(raw, dict) and not raw.get("is_intentional_challenge", False):
                cid = raw.get("comparison_id")
                return str(cid) if cid else None
    except Exception:
        return None
    return None


def _index_study_files(study: dict[str, Any], file_hashes: dict[str, str], missing_paths: set[str]) -> None:
    for rec in study.get("files", []) + study.get("code_references", []):
        rel = str(rec.get("relative_path", ""))
        if not rel:
            continue
        if rec.get("exists") and rec.get("sha256"):
            file_hashes[rel] = str(rec["sha256"])
        elif not rec.get("exists"):
            missing_paths.add(rel)


def _index_study_collections(study: dict[str, Any], file_hashes: dict[str, str], missing_paths: set[str]) -> None:
    for col in study.get("collections", []):
        rel_dir = str(col.get("relative_dir", ""))
        if col.get("exists") and col.get("manifest_sha256"):
            file_hashes[rel_dir] = str(col["manifest_sha256"])
            for fentry in col.get("files", []):
                if fentry.get("relative_path") and fentry.get("sha256"):
                    file_hashes[str(fentry["relative_path"])] = str(fentry["sha256"])
        elif rel_dir and not col.get("exists"):
            missing_paths.update((rel_dir, f"{rel_dir}/"))


def _index_study_missing_inputs(
    study: dict[str, Any], missing_paths: set[str], missing_reasons_by_arm: dict[str, list[str]]
) -> None:
    for mrec in study.get("missing_inputs", []):
        if expected_path := str(mrec.get("expected_relative_path", "")):
            missing_paths.add(expected_path)
        impact = str(mrec.get("impact", "")).strip()
        for arm_id in mrec.get("blocking_arms", []):
            missing_reasons_by_arm.setdefault(str(arm_id), []).append(
                f"{mrec.get('artifact_id', 'missing_input')}: {impact}"
            )


def _index_inventory_artifacts(
    inventory: dict[str, Any],
) -> tuple[dict[str, str], set[str], dict[str, list[str]]]:
    """Extract existing file SHA-256 hashes, missing artifact paths, and blocking-arm notes."""
    file_hashes: dict[str, str] = {}
    missing_paths: set[str] = set()
    missing_reasons_by_arm: dict[str, list[str]] = {}
    for study in inventory.get("studies", {}).values():
        _index_study_files(study, file_hashes, missing_paths)
        _index_study_collections(study, file_hashes, missing_paths)
        _index_study_missing_inputs(study, missing_paths, missing_reasons_by_arm)
    return file_hashes, missing_paths, missing_reasons_by_arm


def _check_bundle_arm_identity(
    comp_id: str,
    manifest: dict[str, Any],
    contract: dict[str, Any],
    planned_by_comp: dict[str, tuple[str, dict[str, Any]]],
) -> tuple[str, str] | None:
    if _is_synthetic_demo_bundle(manifest, contract):
        return (
            "SYNTHETIC_DEMO_SUBSTITUTION",
            f"Synthetic demo bundle (adapter={manifest.get('adapter_id')}, is_synthetic_demo={manifest.get('is_synthetic_demo', False)}) refused for historical arm '{comp_id or '<missing>'}'; excluded from historical totals.",
        )
    if not comp_id:
        return "INCONSISTENT_METADATA", "Missing comparison_id in manifest.json; excluded from scientific totals."
    if comp_id not in planned_by_comp:
        return "UNPLANNED_COMPARISON_ID", f"Bundle comparison_id '{comp_id}' is not present in frozen inventory.json."
    planned_study_id, comp_meta = planned_by_comp[comp_id]
    bundle_study = str(manifest.get("study_id", ""))
    if bundle_study != planned_study_id and not bundle_study.startswith(f"{planned_study_id}_"):
        return "STUDY_ID_MISMATCH", f"Bundle study_id '{bundle_study}' does not match planned study '{planned_study_id}' for '{comp_id}'."
    if str(comp_meta.get("status", "")) == "blocked_missing_inputs":
        return (
            "BLOCKED_ARM_MISSING_INPUTS",
            f"Planned arm '{comp_id}' is marked blocked_missing_inputs in frozen inventory.json; refusing bundle substitution without required inputs.",
        )
    return None


def _check_bundle_provenance(
    comp_id: str,
    manifest: dict[str, Any],
    comp_meta: dict[str, Any],
    current_inv_digest: str,
    inventory_file_hashes: dict[str, str],
    missing_archive_paths: set[str],
) -> tuple[str, str] | None:
    input_digests = manifest.get("input_digests")
    if not isinstance(input_digests, dict) or not input_digests:
        return (
            "MISSING_PROVENANCE",
            f"Historical bundle for '{comp_id}' lacks non-empty input_digests provenance; excluded from scientific totals.",
        )
    missing_refs = sorted(
        str(ref) for ref in input_digests if _path_matches_missing_archive(str(ref), missing_archive_paths)
    )
    if missing_refs:
        return "MISSING_ARCHIVE_ARTIFACT", f"Bundle references archive artifact(s) marked missing in frozen inventory: {missing_refs}."
    bundle_inv_digest = manifest.get("inventory_digest")
    if not bundle_inv_digest or str(bundle_inv_digest) != current_inv_digest:
        got = str(bundle_inv_digest)[:12] if bundle_inv_digest else "<missing>"
        return "STALE_BUNDLE", f"Bundle inventory_digest '{got}' does not match frozen inventory digest '{current_inv_digest[:12]}'."
    drifted = sorted(
        f"{rel_p} (bundle={str(sha)[:12]} vs inv={inventory_file_hashes[str(rel_p)][:12]})"
        for rel_p, sha in input_digests.items()
        if str(rel_p) in inventory_file_hashes and str(sha) != inventory_file_hashes[str(rel_p)]
    )
    if drifted:
        return "STALE_BUNDLE", f"Bundle input SHA-256 differs from frozen inventory: {'; '.join(drifted)}."
    expected_cd = comp_meta.get("expected_contract_digest")
    if expected_cd and str(manifest["contract_digest"]) != str(expected_cd):
        return (
            "STALE_BUNDLE",
            f"Bundle contract_digest '{str(manifest['contract_digest'])[:12]}' does not match frozen inventory expected_contract_digest '{str(expected_cd)[:12]}'.",
        )
    return None


def _check_bundle_contract_alignment(
    comp_id: str, manifest: dict[str, Any], contract: dict[str, Any], comp_meta: dict[str, Any]
) -> tuple[str, str] | None:
    planned_comparator = str(comp_meta.get("comparator", ""))
    bundle_comparator = str(contract.get("decision", {}).get("comparator_id", ""))
    if planned_comparator and bundle_comparator != planned_comparator:
        return (
            "COMPARATOR_MISMATCH",
            f"Bundle comparator_id '{bundle_comparator}' does not match planned inventory comparator '{planned_comparator}' for '{comp_id}'.",
        )
    ceiling_level = EvidenceLevel(
        str(comp_meta.get("highest_feasible_evidence_level", EvidenceLevel.L1_INTEGRITY.value))
    )
    achieved_level = EvidenceLevel(str(manifest["evidence_level"]))
    if achieved_level.rank > ceiling_level.rank:
        return (
            "EVIDENCE_LEVEL_INFLATION",
            f"Bundle claims {achieved_level.value} exceeding frozen inventory ceiling {ceiling_level.value} for '{comp_id}'.",
        )
    return None


def _validate_historical_bundle(
    *,
    rel_name: str,
    manifest: dict[str, Any],
    contract: dict[str, Any],
    planned_by_comp: dict[str, tuple[str, dict[str, Any]]],
    current_inv_digest: str,
    inventory_file_hashes: dict[str, str],
    missing_archive_paths: set[str],
) -> tuple[str, str | None, str | None]:
    """Validate one verified non-challenge historical bundle against frozen inventory.

    Returns ``(comp_id, error_type, reason)``. ``error_type is None`` indicates acceptance.
    """
    del rel_name
    comp_id = str(manifest.get("comparison_id") or "")
    if err := _check_bundle_arm_identity(comp_id, manifest, contract, planned_by_comp):
        return comp_id, err[0], err[1]
    _, comp_meta = planned_by_comp[comp_id]
    if err := _check_bundle_provenance(
        comp_id, manifest, comp_meta, current_inv_digest, inventory_file_hashes, missing_archive_paths
    ):
        return comp_id, err[0], err[1]
    if err := _check_bundle_contract_alignment(comp_id, manifest, contract, comp_meta):
        return comp_id, err[0], err[1]
    return comp_id, None, None


def _arm_base_fields(study_id: str, comp: dict[str, Any], ceiling_str: str) -> dict[str, Any]:
    return {
        "study_id": study_id,
        "comparison_id": str(comp["comparison_id"]),
        "protocol": str(comp.get("protocol", "")),
        "cutoff": str(comp.get("cutoff", "")),
        "model_variant": str(comp.get("model_variant", "")),
        "comparator": str(comp.get("comparator", "")),
        "inventory_ceiling": ceiling_str,
    }


def _build_evaluated_arm_and_exception(
    *,
    study_id: str,
    comp: dict[str, Any],
    ceiling_str: str,
    matched: tuple[str, Any, dict[str, Any], ClaimsDocument],
) -> tuple[SuiteArmRow, SuiteExceptionRow | None]:
    comp_id = str(comp["comparison_id"])
    rel_name, ver, manifest, claims_doc = matched
    primary = claims_doc.claims[0] if claims_doc.claims else None
    producer_str = str(manifest["evidence_level"])
    verifier_str = str(ver.verifier_reproduced_level or EvidenceLevel.L1_INTEGRITY.value)
    replay_scope = manifest.get("replay_scope")
    claim_state_str = primary.state.value if primary else ClaimState.INSUFFICIENT_EVIDENCE.value
    blocking_notes = "; ".join(primary.blocking_reasons) if primary and primary.blocking_reasons else ""

    arm_row = SuiteArmRow(
        **_arm_base_fields(study_id, comp, ceiling_str),
        outcome_status="EVALUATED",
        integrity_status=ver.integrity_status,
        recomputation_status=ver.recomputation_status,
        replay_scope=str(replay_scope) if replay_scope else None,
        is_synthetic_demo=False,
        blocking_reason=blocking_notes,
        claim_id=primary.claim_id if primary else None,
        claim_state=claim_state_str,
        contract_digest=str(manifest["contract_digest"]),
        achieved_evidence_level=verifier_str,
        producer_executed_level=producer_str,
        verifier_reproduced_level=verifier_str,
        verified_stages=tuple(ver.verified_stages),
        run_id=str(manifest["run_id"]),
        bundle_name=rel_name,
        allowed_wording=primary.allowed_wording if primary else None,
    )

    exc_spec: tuple[Literal["L1_SUMMARY_ONLY", "PARTIAL_REPLAY_SCOPE", "BELOW_INVENTORY_CEILING"], str] | None = None
    if EvidenceLevel(verifier_str) == EvidenceLevel.L1_INTEGRITY:
        exc_spec = (
            "L1_SUMMARY_ONLY",
            blocking_notes
            or "Archived results JSON only (no row-level prediction replay); capped at L1_INTEGRITY / INSUFFICIENT_EVIDENCE.",
        )
    elif replay_scope and str(replay_scope).startswith("partial_"):
        omitted = ", ".join(manifest.get("omitted_stages", [])) or "see manifest"
        exc_spec = (
            "PARTIAL_REPLAY_SCOPE",
            f"Partial replay scope ({replay_scope}; producer declared {producer_str}, "
            f"summary verifier reproduced {verifier_str}): upstream stages omitted ({omitted}). {blocking_notes}".strip(),
        )
    elif EvidenceLevel(producer_str).rank < EvidenceLevel(ceiling_str).rank:
        exc_spec = (
            "BELOW_INVENTORY_CEILING",
            f"Achieved {verifier_str} from archived predictions/metrics; full {ceiling_str} model refit from cached embeddings/features not yet executed.",
        )

    exc_row = (
        SuiteExceptionRow(
            study_id=study_id,
            comparison_id=comp_id,
            exception_kind=exc_spec[0],
            achieved_evidence_level=verifier_str,
            inventory_ceiling=ceiling_str,
            claim_state=claim_state_str,
            reason=exc_spec[1],
        )
        if exc_spec is not None
        else None
    )
    return arm_row, exc_row


def _build_unevaluated_arm_and_exception(
    *,
    study_id: str,
    comp: dict[str, Any],
    ceiling_str: str,
    rejected_comp_ids: set[str],
    missing_reasons_by_arm: dict[str, list[str]],
) -> tuple[SuiteArmRow, SuiteExceptionRow]:
    comp_id = str(comp["comparison_id"])
    if comp_id in rejected_comp_ids:
        outcome: Literal["MISSING_RUN", "BLOCKED_MISSING_INPUTS", "CORRUPT_BUNDLE"] = "CORRUPT_BUNDLE"
        integrity_st = "REJECTED"
        reason = "One or more bundles for this arm were rejected (see Error Table); excluded from scientific totals."
    elif str(comp.get("status", "")) == "blocked_missing_inputs":
        outcome, integrity_st = "BLOCKED_MISSING_INPUTS", "NOT_RUN"
        arm_missing = missing_reasons_by_arm.get(comp_id, [])
        reason = "; ".join(arm_missing) if arm_missing else str(comp.get("missing_input_policy", "Required archive inputs absent."))
    else:
        outcome, integrity_st = "MISSING_RUN", "NOT_RUN"
        reason = "No verified historical .firebundle produced for this planned arm."

    arm_row = SuiteArmRow(
        **_arm_base_fields(study_id, comp, ceiling_str),
        outcome_status=outcome,
        integrity_status=integrity_st,
        recomputation_status="NOT_RUN",
        blocking_reason=reason,
        claim_state=ClaimState.INSUFFICIENT_EVIDENCE.value,
    )
    exc_row = SuiteExceptionRow(
        study_id=study_id,
        comparison_id=comp_id,
        exception_kind=outcome,
        achieved_evidence_level=None,
        inventory_ceiling=ceiling_str,
        claim_state=ClaimState.INSUFFICIENT_EVIDENCE.value,
        reason=reason,
    )
    return arm_row, exc_row


def _build_suite_rows(
    studies: dict[str, Any],
    valid_scientific_by_comp: dict[str, tuple[str, Any, dict[str, Any], ClaimsDocument]],
    rejected_comp_ids: set[str],
    missing_reasons_by_arm: dict[str, list[str]],
) -> tuple[list[SuiteArmRow], list[SuiteExceptionRow]]:
    scientific_rows: list[SuiteArmRow] = []
    exception_rows: list[SuiteExceptionRow] = []
    for study_id in sorted(studies.keys()):
        comparisons = sorted(
            studies[study_id].get("protocols_and_comparisons", []),
            key=lambda c: str(c.get("comparison_id", "")),
        )
        for comp in comparisons:
            ceiling_str = str(comp.get("highest_feasible_evidence_level", EvidenceLevel.L1_INTEGRITY.value))
            matched = valid_scientific_by_comp.get(str(comp["comparison_id"]))
            if matched is not None:
                arm_row, exc_row = _build_evaluated_arm_and_exception(
                    study_id=study_id, comp=comp, ceiling_str=ceiling_str, matched=matched
                )
            else:
                arm_row, exc_row = _build_unevaluated_arm_and_exception(
                    study_id=study_id,
                    comp=comp,
                    ceiling_str=ceiling_str,
                    rejected_comp_ids=rejected_comp_ids,
                    missing_reasons_by_arm=missing_reasons_by_arm,
                )
            scientific_rows.append(arm_row)
            if exc_row is not None:
                exception_rows.append(exc_row)
    return scientific_rows, exception_rows


def _index_planned_comparisons(studies: dict[str, Any]) -> dict[str, tuple[str, dict[str, Any]]]:
    return {
        str(comp["comparison_id"]): (study_id, comp)
        for study_id in sorted(studies.keys())
        for comp in studies[study_id].get("protocols_and_comparisons", [])
    }


def _build_challenge_row(rel_name: str, manifest: dict[str, Any], claims_doc: ClaimsDocument) -> SuiteChallengeRow:
    primary_state = claims_doc.claims[0].state.value if claims_doc.claims else "NONE"
    expected = str(manifest.get("challenge_expected_outcome") or "")
    return SuiteChallengeRow(
        challenge_id=str(manifest.get("comparison_id") or manifest["run_id"]),
        study_id=str(manifest["study_id"]),
        bundle_name=rel_name,
        expected_outcome=expected,
        observed_state=primary_state,
        passed=(not expected or primary_state == expected),
        run_id=str(manifest["run_id"]),
        contract_digest=str(manifest["contract_digest"]),
        evidence_level=str(manifest["evidence_level"]),
    )


def _scan_suite_bundles(
    runs_root: Path,
    *,
    planned_by_comp: dict[str, tuple[str, dict[str, Any]]],
    current_inv_digest: str,
    inventory_file_hashes: dict[str, str],
    missing_archive_paths: set[str],
) -> tuple[
    dict[str, list[tuple[str, Any, dict[str, Any], dict[str, Any], ClaimsDocument]]],
    list[SuiteErrorRow],
    list[SuiteChallengeRow],
    list[DiscrepancyRecord],
    set[str],
]:
    from honua_fire.bundles import read_firebundle_metadata, verify_firebundle

    bundle_paths = sorted(
        (p for p in runs_root.rglob("*.firebundle") if p.is_file()),
        key=lambda p: p.relative_to(runs_root).as_posix(),
    )
    candidates_by_comp: dict[str, list[tuple[str, Any, dict[str, Any], dict[str, Any], ClaimsDocument]]] = {}
    error_rows: list[SuiteErrorRow] = []
    challenge_rows: list[SuiteChallengeRow] = []
    discrepancies: list[DiscrepancyRecord] = []
    rejected_comp_ids: set[str] = set()

    for bp in bundle_paths:
        rel_name = bp.relative_to(runs_root).as_posix()
        ver = verify_firebundle(bp)
        if not ver.ok:
            if (peeked := _peek_bundle_comparison_id(bp)) and peeked in planned_by_comp:
                rejected_comp_ids.add(peeked)
            error_rows.append(
                SuiteErrorRow(
                    bundle_name=rel_name,
                    error_type="INTEGRITY_FAILURE" if ver.integrity_status != "INTACT" else "RECOMPUTATION_DIVERGENCE",
                    reason="; ".join(ver.errors) or "Verification failed",
                )
            )
            continue

        meta = read_firebundle_metadata(bp)
        manifest, contract = meta["manifest"], meta["contract"]
        claims_doc = ClaimsDocument.model_validate(meta["claims"])
        if manifest.get("is_intentional_challenge", False):
            discrepancies.extend(claims_doc.discrepancies)
            challenge_rows.append(_build_challenge_row(rel_name, manifest, claims_doc))
            continue

        comp_id, err_type, err_reason = _validate_historical_bundle(
            rel_name=rel_name,
            manifest=manifest,
            contract=contract,
            planned_by_comp=planned_by_comp,
            current_inv_digest=current_inv_digest,
            inventory_file_hashes=inventory_file_hashes,
            missing_archive_paths=missing_archive_paths,
        )
        if err_type is not None:
            if comp_id in planned_by_comp:
                rejected_comp_ids.add(comp_id)
            error_rows.append(SuiteErrorRow(bundle_name=rel_name, error_type=err_type, reason=err_reason or "Validation failed"))
            continue

        candidates_by_comp.setdefault(comp_id, []).append((rel_name, ver, manifest, contract, claims_doc))

    return candidates_by_comp, error_rows, challenge_rows, discrepancies, rejected_comp_ids


def _resolve_bundle_collisions(
    candidates_by_comp: dict[str, list[tuple[str, Any, dict[str, Any], dict[str, Any], ClaimsDocument]]],
    rejected_comp_ids: set[str],
    error_rows: list[SuiteErrorRow],
    discrepancies: list[DiscrepancyRecord],
) -> dict[str, tuple[str, Any, dict[str, Any], ClaimsDocument]]:
    """Fail closed on duplicate comparison IDs or arms colliding with rejected bundles."""
    valid_by_comp: dict[str, tuple[str, Any, dict[str, Any], ClaimsDocument]] = {}
    for comp_id, entries in sorted(candidates_by_comp.items()):
        if comp_id in rejected_comp_ids:
            error_rows.extend(
                SuiteErrorRow(
                    bundle_name=rel_name,
                    error_type="COLLIDING_REJECTED_BUNDLE",
                    reason=f"Valid bundle '{rel_name}' collides with a rejected/tampered/synthetic/stale bundle for comparison_id '{comp_id}'; arm excluded fail-closed.",
                )
                for rel_name, *_ in entries
            )
            continue
        if len(entries) > 1:
            rejected_comp_ids.add(comp_id)
            names = ", ".join(e[0] for e in entries)
            error_rows.extend(
                SuiteErrorRow(
                    bundle_name=rel_name,
                    error_type="DUPLICATE_COMPARISON_ARM",
                    reason=f"Duplicate bundles detected for comparison_id '{comp_id}' ({names}); all colliding bundles excluded from scientific totals.",
                )
                for rel_name, *_ in entries
            )
            continue
        rel_name, ver, manifest, _, claims_doc = entries[0]
        valid_by_comp[comp_id] = (rel_name, ver, manifest, claims_doc)
        discrepancies.extend(claims_doc.discrepancies)
    return valid_by_comp


def _write_suite_outputs(report: SuiteSummaryReport, out_dir: Path | str) -> None:
    report_json = json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    report_md = report.to_markdown()
    assert_no_workstation_paths(report_json)
    assert_no_workstation_paths(report_md)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "suite_summary.json").write_text(report_json, encoding="utf-8")
    (out_path / "suite_summary.md").write_text(report_md, encoding="utf-8")
    (out_path / "suite_summary.sha256").write_text(
        canonical_json_dumps(report.canonical_content_dict()) + "\n", encoding="utf-8"
    )


def summarize_suite(
    runs_dir: Path | str,
    inventory_path: Path | str,
    out_dir: Path | str,
    *,
    generated_utc: str | None = None,
) -> SuiteSummaryReport:
    """Join frozen inventory.json with all discovered .firebundle files deterministically."""
    inventory = json.loads(Path(inventory_path).read_text(encoding="utf-8"))
    current_inv_digest = compute_inventory_digest(inventory)
    inventory_file_hashes, missing_archive_paths, missing_reasons_by_arm = _index_inventory_artifacts(inventory)
    studies = inventory.get("studies", {})
    planned_by_comp = _index_planned_comparisons(studies)

    candidates_by_comp, error_rows, challenge_rows, discrepancies, rejected_comp_ids = _scan_suite_bundles(
        Path(runs_dir),
        planned_by_comp=planned_by_comp,
        current_inv_digest=current_inv_digest,
        inventory_file_hashes=inventory_file_hashes,
        missing_archive_paths=missing_archive_paths,
    )
    valid_scientific_by_comp = _resolve_bundle_collisions(
        candidates_by_comp, rejected_comp_ids, error_rows, discrepancies
    )
    scientific_rows, exception_rows = _build_suite_rows(
        studies, valid_scientific_by_comp, rejected_comp_ids, missing_reasons_by_arm
    )

    sorted_errors = tuple(sorted(error_rows, key=lambda e: (e.bundle_name, e.error_type, e.reason)))
    evaluated_count = sum(1 for r in scientific_rows if r.outcome_status == "EVALUATED")
    report = SuiteSummaryReport(
        suite=str(inventory.get("suite", "california")),
        generated_utc=generated_utc or datetime.now(UTC).isoformat(),
        inventory_digest=current_inv_digest,
        inventory_study_count=len(studies),
        planned_arm_count=len(scientific_rows),
        evaluated_arm_count=evaluated_count,
        missing_arm_count=len(scientific_rows) - evaluated_count,
        corrupt_or_inconsistent_count=len(sorted_errors),
        has_corrupt_or_inconsistent_bundles=bool(sorted_errors),
        scientific_rows=tuple(scientific_rows),
        exception_rows=tuple(sorted(exception_rows, key=lambda e: (e.study_id, e.comparison_id, e.exception_kind))),
        challenge_rows=tuple(sorted(challenge_rows, key=lambda c: (c.study_id, c.challenge_id, c.bundle_name))),
        error_rows=sorted_errors,
        discrepancies=tuple(sorted(discrepancies, key=lambda d: (d.claim_id, d.discrepancy_id))),
        what_this_does_not_show=_SUITE_LIMITATIONS,
    )
    _write_suite_outputs(report, out_dir)
    return report
