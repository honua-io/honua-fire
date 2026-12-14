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
from honua_fire.inventory import assert_no_workstation_paths


def _md_cell(value: object) -> str:
    """Escape literal pipes and newlines so Markdown table rows never split across columns."""
    return str(value).replace("\r\n", " ").replace("\n", " ").replace("|", r"\|")


def _format_integrity_cell(row: SuiteArmRow) -> str:
    """State precisely what the verifier actually reproduced (never overstating L3 replay)."""
    if row.outcome_status != "EVALUATED":
        return row.integrity_status
    v_lvl = row.verifier_reproduced_level or row.achieved_evidence_level
    p_lvl = row.producer_executed_level
    st = row.recomputation_status
    stages = ", ".join(row.verified_stages) if row.verified_stages else ""
    if v_lvl == EvidenceLevel.L1_INTEGRITY.value and st in ("SUMMARY_DIGEST_ONLY", "MATCHED"):
        return f"{row.integrity_status} / VERIFIER L1 DIGEST & CLAIM-RULE ONLY (no aligned rows)"
    if v_lvl == EvidenceLevel.L2_METRIC_REPLAY.value and st == "MATCHED":
        if p_lvl == EvidenceLevel.L3_MODEL_REPLAY.value:
            return (
                f"{row.integrity_status} / VERIFIER L2 ALIGNED CHECK MATCHED "
                f"(producer declared L3; stages: {stages or 'aligned_check'})"
            )
        return f"{row.integrity_status} / VERIFIER L2 ALIGNED METRIC/CI MATCHED"
    if v_lvl == EvidenceLevel.L3_MODEL_REPLAY.value and st == "MATCHED":
        return f"{row.integrity_status} / VERIFIER L3 MODEL REPLAY MATCHED"
    return f"{row.integrity_status} / {st}"


def _render_md_table(headers: Sequence[str], rows: Sequence[Sequence[str]], empty_line: str) -> list[str]:
    if not rows:
        return [empty_line]
    out = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return out


def _format_depth_cell(row: SuiteArmRow) -> str:
    v_lvl = row.verifier_reproduced_level or row.achieved_evidence_level
    p_lvl = row.producer_executed_level
    if not v_lvl and not p_lvl:
        return f"— (ceiling `{row.inventory_ceiling}`)"
    prod_part = f"`{p_lvl}`" if p_lvl else "—"
    if p_lvl and row.replay_scope and row.replay_scope.startswith("partial_"):
        scope_tag = row.replay_scope.removeprefix("partial_")
        prod_part = f"`{p_lvl}` (partial: `{scope_tag}`)"
    ver_part = f"`{v_lvl}`" if v_lvl else "—"
    if p_lvl and v_lvl and p_lvl != v_lvl:
        return f"producer {prod_part} / verifier {ver_part} (ceiling `{row.inventory_ceiling}`)"
    return f"{ver_part} (ceiling `{row.inventory_ceiling}`)"


def _badge_color(state: ClaimState) -> tuple[str, str]:
    return {
        ClaimState.SUPERIOR: ("#0f5132", "#d1e7dd"),
        ClaimState.PRACTICALLY_EQUIVALENT: ("#055160", "#cff4fc"),
        ClaimState.INCONCLUSIVE: ("#664d03", "#fff3cd"),
        ClaimState.INFERIOR: ("#842029", "#f8d7da"),
        ClaimState.INVALID_EVALUATION: ("#842029", "#f8d7da"),
        ClaimState.INSUFFICIENT_EVIDENCE: ("#41464b", "#e2e3e5"),
        ClaimState.FORECAST_NO_TRUTH: ("#3d2c8d", "#e8e3ff"),
    }[state]


def _fmt_rate(rate: dict[str, Any] | None) -> str:
    if not rate:
        return "n/a"
    num = rate.get("numerator")
    den = rate.get("denominator")
    val = rate.get("value")
    if val is None:
        return f"undefined ({num}/{den})"
    return f"{val * 100:.2f}% ({num}/{den})"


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
    primary_claim: ClaimRecord | None = claims_doc.claims[0] if claims_doc.claims else None
    primary_state = primary_claim.state if primary_claim else ClaimState.INSUFFICIENT_EVIDENCE
    fg, bg = _badge_color(primary_state)

    effect_text = "n/a"
    if primary_claim and primary_claim.oriented_effect is not None:
        if primary_claim.ci_low is not None and primary_claim.ci_high is not None:
            ci_label = format_ci_label(contract.inference.alpha)
            effect_text = (
                f"{primary_claim.oriented_effect:+.4f} {primary_claim.metric_units} "
                f"({ci_label} [{primary_claim.ci_low:+.4f}, {primary_claim.ci_high:+.4f}])"
            )
        else:
            effect_text = f"{primary_claim.oriented_effect:+.4f} {primary_claim.metric_units}"

    triage = metrics.get("triage_metrics") if isinstance(metrics, dict) else None
    coverage_text = metrics.get("coverage_summary", "See metrics.json")
    if isinstance(triage, dict):
        coverage_text = (
            f"n={triage.get('n_total')} | auto_clear={triage.get('n_auto_clear')} "
            f"| auto_flag={triage.get('n_auto_flag')} | abstain={triage.get('n_abstained')} "
            f"| FOR={_fmt_rate(triage.get('false_omission_rate'))} "
            f"| FNR={_fmt_rate(triage.get('false_negative_rate'))}"
        )

    history_note = (
        f"{eval_set_look_count} known local look(s); external unrecorded looks unknown."
        if unknown_external_history
        else f"{eval_set_look_count} known local look(s)."
    )

    claims_html_rows = []
    for c in claims_doc.claims:
        c_fg, c_bg = _badge_color(c.state)
        claims_html_rows.append(
            "<tr>"
            f"<td><code>{html.escape(c.claim_id)}</code></td>"
            f"<td><span class='badge' style='color:{c_fg};background:{c_bg};'>{html.escape(c.state.value)}</span></td>"
            f"<td>{html.escape(c.allowed_wording)}</td>"
            "</tr>"
        )

    checks_html_rows = []
    for ch in sorted(checks, key=lambda x: (x.family.value, x.check_id)):
        checks_html_rows.append(
            "<tr>"
            f"<td><code>{html.escape(ch.family.value)}</code></td>"
            f"<td><code>{html.escape(ch.check_id)}</code></td>"
            f"<td><strong>{html.escape(ch.status.value)}</strong></td>"
            f"<td>{html.escape(ch.severity.value)}</td>"
            f"<td>{html.escape(ch.reason or '—')}</td>"
            "</tr>"
        )

    limitations_html = "".join(
        f"<li>{html.escape(item)}</li>" for item in claims_doc.what_this_does_not_show
    )

    if claims_doc.discrepancies:
        disc_rows = "".join(
            "<tr>"
            f"<td><code>{html.escape(d.discrepancy_id)}</code></td>"
            f"<td><code>{html.escape(d.claim_id)}</code></td>"
            f"<td>{html.escape(d.historical_reference)}</td>"
            f"<td>{html.escape(d.recomputed_value)}</td>"
            f"<td>{html.escape(d.first_divergent_stage)}</td>"
            f"<td>{html.escape(d.status)}</td>"
            "</tr>"
            for d in claims_doc.discrepancies
        )
        discrepancy_section = (
            "<table><thead><tr><th>ID</th><th>Claim</th><th>Historical Reference</th>"
            "<th>Recomputed</th><th>First Divergent Stage</th><th>Status</th></tr></thead>"
            f"<tbody>{disc_rows}</tbody></table>"
        )
    else:
        discrepancy_section = "<p class='muted'>No discrepancies, revisions, or withdrawals recorded for this run.</p>"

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
    <div class="kv"><div class="label">Coverage &amp; Denominators</div><div class="value">{html.escape(str(coverage_text))}</div></div>
    <div class="kv"><div class="label">Evidence Level</div><div class="value">{html.escape(claims_doc.evidence_level.value)}</div></div>
    <div class="kv"><div class="label">Contract Digest</div><div class="value"><code>{html.escape(contract.sha256()[:16])}</code></div></div>
    <div class="kv"><div class="label">Evaluation Look History</div><div class="value">{html.escape(history_note)}</div></div>
  </div>
  <p class="muted">Run ID: <code>{html.escape(claims_doc.run_id)}</code> &middot; {html.escape(integrity_note)}</p>

  <h2>Traceable Claims</h2>
  <table>
    <thead><tr><th>Claim ID</th><th>State</th><th>Allowed Wording &amp; Provenance</th></tr></thead>
    <tbody>{"".join(claims_html_rows)}</tbody>
  </table>

  <h2>Checks (G1–G6)</h2>
  <table>
    <thead><tr><th>Family</th><th>Check ID</th><th>Status</th><th>Severity</th><th>Reason / Notes</th></tr></thead>
    <tbody>{"".join(checks_html_rows)}</tbody>
  </table>

  <h2>What This Does Not Show</h2>
  <div class="warn-box"><ul>{limitations_html}</ul></div>

  <h2>Discrepancy Table</h2>
  {discrepancy_section}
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
        blocked_count = sum(
            1 for r in self.scientific_rows if r.outcome_status == "BLOCKED_MISSING_INPUTS"
        )
        missing_only_count = sum(
            1 for r in self.scientific_rows if r.outcome_status == "MISSING_RUN"
        )
        eval_rows = [r for r in self.scientific_rows if r.outcome_status == "EVALUATED"]
        prod_l3_rows = [
            r
            for r in eval_rows
            if (r.producer_executed_level or r.achieved_evidence_level) == EvidenceLevel.L3_MODEL_REPLAY.value
        ]
        prod_l3_partial = sum(1 for r in prod_l3_rows if (r.replay_scope or "").startswith("partial_"))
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
            f"# Honua Fire Suite Summary ({self.suite})",
            "",
            f"- Planned arms (from frozen inventory): **{self.planned_arm_count}** across **{self.inventory_study_count}** studies",
            f"- Evaluated historical arms (valid intact non-synthetic bundles): **{self.evaluated_arm_count}/{self.planned_arm_count}**",
            (
                f"- Producer-executed depth (declared by bundle producer): **L3_MODEL_REPLAY: {len(prod_l3_rows)}** "
                f"({prod_l3_full} deterministic/full, {prod_l3_partial} partial over fixed upstream scores) · "
                f"**L2_METRIC_REPLAY: {prod_l2_count}** (archived prediction/metric replay) · "
                f"**L1_INTEGRITY: {prod_l1_count}** (results-JSON historical summaries only — not reruns, all INSUFFICIENT_EVIDENCE)"
            ),
            (
                f"- Verifier-reproduced depth in this summary (`verify_firebundle` only; model replay not executed here): "
                f"**L3_MODEL_REPLAY: {ver_l3_count}** · "
                f"**L2_METRIC_REPLAY: {ver_l2_count}** (aligned metric/CI/triage recomputation from `aligned_rows.csv`) · "
                f"**L1_INTEGRITY: {ver_l1_count}** (digest & claim-rule check only)"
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
        lines.extend(["", "## Coverage & Scientific Outcomes", ""])
        cov_rows = [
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
        ]
        lines.extend(
            _render_md_table(
                (
                    "Study",
                    "Comparison ID",
                    "Protocol",
                    "Cutoff",
                    "Status",
                    "Integrity",
                    "Replay Depth (L1-L5)",
                    "Scientific Verdict",
                    "Claim / Provenance",
                ),
                cov_rows,
                "- None.",
            )
        )

        lines.extend(["", "## Exception Table (Unresolved, Blocked, L1-Only, and Partial Arms)", ""])
        exc_rows = [
            (
                _md_cell(exc.study_id),
                f"`{_md_cell(exc.comparison_id)}`",
                f"`{_md_cell(exc.exception_kind)}`",
                _md_cell(exc.achieved_evidence_level or "—"),
                f"`{_md_cell(exc.inventory_ceiling)}`",
                _md_cell(exc.claim_state),
                _md_cell(exc.reason),
            )
            for exc in self.exception_rows
        ]
        lines.extend(
            _render_md_table(
                ("Study", "Comparison ID", "Exception Kind", "Achieved Depth", "Inventory Ceiling", "Scientific Verdict", "Reason"),
                exc_rows,
                "- None.",
            )
        )

        lines.extend(["", "## Traceable Claim Statements", ""])
        claim_lines = [
            f"- **{row.comparison_id}**: {row.allowed_wording}"
            for row in self.scientific_rows
            if row.allowed_wording
        ]
        lines.extend(claim_lines or ["- No valid evaluated bundles were matched to planned arms."])

        lines.extend(["", "## Intentional Challenge Fixtures (Separate from Scientific Totals)", ""])
        ch_rows = [
            (
                f"`{_md_cell(ch.challenge_id)}`",
                _md_cell(ch.study_id),
                f"`{_md_cell(ch.expected_outcome)}`",
                f"`{_md_cell(ch.observed_state)}`",
                "PASS" if ch.passed else "FAIL",
                f"`{_md_cell(f'contract={ch.contract_digest[:12]} level={ch.evidence_level} run={ch.run_id}')}`",
            )
            for ch in self.challenge_rows
        ]
        lines.extend(
            _render_md_table(
                ("Challenge ID", "Study", "Expected", "Observed", "Passed", "Provenance"),
                ch_rows,
                "- None recorded.",
            )
        )

        lines.extend(["", "## Corrupt / Inconsistent Bundle Errors (Excluded from Scientific Totals)", ""])
        err_rows = [
            (f"`{_md_cell(err.bundle_name)}`", f"`{_md_cell(err.error_type)}`", _md_cell(err.reason))
            for err in self.error_rows
        ]
        lines.extend(_render_md_table(("Bundle", "Error Type", "Reason"), err_rows, "- None."))

        lines.extend(["", "## Discrepancy Table", ""])
        disc_rows = [
            (
                f"`{_md_cell(d.discrepancy_id)}`",
                f"`{_md_cell(d.claim_id)}`",
                _md_cell(d.historical_reference),
                _md_cell(d.recomputed_value),
                f"`{_md_cell(d.first_divergent_stage)}`",
                f"`{_md_cell(d.status)}`",
            )
            for d in self.discrepancies
        ]
        lines.extend(
            _render_md_table(
                ("ID", "Claim", "Historical Reference", "Recomputed", "First Divergent Stage", "Status"),
                disc_rows,
                "- No discrepancies recorded.",
            )
        )

        lines.extend(["", "## What This Does Not Show", ""])
        lines.extend(f"- {lim}" for lim in self.what_this_does_not_show)
        lines.append("")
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
    adapter_id = str(manifest.get("adapter_id", "")).strip()
    if adapter_id in {"triage_mini_clean", "triage_mini_faulty"}:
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
        if not mp_norm:
            continue
        if norm == mp_norm or norm.startswith(f"{mp_norm}/"):
            return True
    return False


def _peek_bundle_comparison_id(bundle_path: Path) -> str | None:
    """Safely peek comparison_id from a rejected/tampered bundle's manifest.json (best effort)."""
    try:
        with zipfile.ZipFile(bundle_path, mode="r") as zf:
            if "manifest.json" not in zf.namelist():
                return None
            info = zf.getinfo("manifest.json")
            if info.file_size > 2 * 1024 * 1024:
                return None
            raw = json.loads(zf.read("manifest.json").decode("utf-8"))
            if isinstance(raw, dict):
                if raw.get("is_intentional_challenge", False):
                    return None
                cid = raw.get("comparison_id")
                return str(cid) if cid else None
    except Exception:
        return None
    return None


def _index_inventory_artifacts(
    inventory: dict[str, Any],
) -> tuple[dict[str, str], set[str], dict[str, list[str]]]:
    """Extract existing file SHA-256 hashes, missing artifact paths, and blocking-arm notes."""
    file_hashes: dict[str, str] = {}
    missing_paths: set[str] = set()
    missing_reasons_by_arm: dict[str, list[str]] = {}

    for study in inventory.get("studies", {}).values():
        for rec in study.get("files", []) + study.get("code_references", []):
            rel = str(rec.get("relative_path", ""))
            if not rel:
                continue
            if rec.get("exists") and rec.get("sha256"):
                file_hashes[rel] = str(rec["sha256"])
            elif not rec.get("exists"):
                missing_paths.add(rel)
        for col in study.get("collections", []):
            rel_dir = str(col.get("relative_dir", ""))
            if col.get("exists") and col.get("manifest_sha256"):
                file_hashes[rel_dir] = str(col["manifest_sha256"])
                for fentry in col.get("files", []):
                    if fentry.get("relative_path") and fentry.get("sha256"):
                        file_hashes[str(fentry["relative_path"])] = str(fentry["sha256"])
            elif rel_dir and not col.get("exists"):
                missing_paths.add(rel_dir)
                missing_paths.add(f"{rel_dir}/")
        for mrec in study.get("missing_inputs", []):
            expected_path = str(mrec.get("expected_relative_path", ""))
            if expected_path:
                missing_paths.add(expected_path)
            impact = str(mrec.get("impact", "")).strip()
            for arm_id in mrec.get("blocking_arms", []):
                missing_reasons_by_arm.setdefault(str(arm_id), []).append(
                    f"{mrec.get('artifact_id', 'missing_input')}: {impact}"
                )

    return file_hashes, missing_paths, missing_reasons_by_arm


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
    comp_id = str(manifest.get("comparison_id") or "")
    if _is_synthetic_demo_bundle(manifest, contract):
        return (
            comp_id,
            "SYNTHETIC_DEMO_SUBSTITUTION",
            (
                f"Synthetic demo bundle (adapter={manifest.get('adapter_id')}, "
                f"is_synthetic_demo={manifest.get('is_synthetic_demo', False)}) refused "
                f"for historical arm '{comp_id or '<missing>'}'; excluded from historical totals."
            ),
        )
    if not comp_id:
        return (
            "",
            "INCONSISTENT_METADATA",
            "Missing comparison_id in manifest.json; excluded from scientific totals.",
        )
    if comp_id not in planned_by_comp:
        return (
            comp_id,
            "UNPLANNED_COMPARISON_ID",
            f"Bundle comparison_id '{comp_id}' is not present in frozen inventory.json.",
        )

    planned_study_id, comp_meta = planned_by_comp[comp_id]
    bundle_study = str(manifest.get("study_id", ""))
    if bundle_study != planned_study_id and not bundle_study.startswith(f"{planned_study_id}_"):
        return (
            comp_id,
            "STUDY_ID_MISMATCH",
            f"Bundle study_id '{bundle_study}' does not match planned study '{planned_study_id}' for '{comp_id}'.",
        )
    if str(comp_meta.get("status", "")) == "blocked_missing_inputs":
        return (
            comp_id,
            "BLOCKED_ARM_MISSING_INPUTS",
            (
                f"Planned arm '{comp_id}' is marked blocked_missing_inputs in frozen inventory.json; "
                "refusing bundle substitution without required inputs."
            ),
        )

    input_digests = manifest.get("input_digests")
    if not isinstance(input_digests, dict) or len(input_digests) == 0:
        return (
            comp_id,
            "MISSING_PROVENANCE",
            (
                f"Historical bundle for '{comp_id}' lacks non-empty input_digests provenance; "
                "excluded from scientific totals."
            ),
        )

    missing_refs = sorted(
        str(ref)
        for ref in input_digests
        if _path_matches_missing_archive(str(ref), missing_archive_paths)
    )
    if missing_refs:
        return (
            comp_id,
            "MISSING_ARCHIVE_ARTIFACT",
            f"Bundle references archive artifact(s) marked missing in frozen inventory: {missing_refs}.",
        )

    bundle_inv_digest = manifest.get("inventory_digest")
    if not bundle_inv_digest or str(bundle_inv_digest) != current_inv_digest:
        return (
            comp_id,
            "STALE_BUNDLE",
            (
                f"Bundle inventory_digest '{str(bundle_inv_digest)[:12] if bundle_inv_digest else '<missing>'}' "
                f"does not match frozen inventory digest '{current_inv_digest[:12]}'."
            ),
        )

    drifted_inputs = sorted(
        f"{rel_p} (bundle={str(sha)[:12]} vs inv={inventory_file_hashes[str(rel_p)][:12]})"
        for rel_p, sha in input_digests.items()
        if str(rel_p) in inventory_file_hashes and str(sha) != inventory_file_hashes[str(rel_p)]
    )
    if drifted_inputs:
        return (
            comp_id,
            "STALE_BUNDLE",
            f"Bundle input SHA-256 differs from frozen inventory: {'; '.join(drifted_inputs)}.",
        )

    expected_contract_digest = comp_meta.get("expected_contract_digest")
    if expected_contract_digest and str(manifest["contract_digest"]) != str(expected_contract_digest):
        return (
            comp_id,
            "STALE_BUNDLE",
            (
                f"Bundle contract_digest '{str(manifest['contract_digest'])[:12]}' does not match "
                f"frozen inventory expected_contract_digest '{str(expected_contract_digest)[:12]}'."
            ),
        )

    planned_comparator = str(comp_meta.get("comparator", ""))
    bundle_comparator = str(contract.get("decision", {}).get("comparator_id", ""))
    if planned_comparator and bundle_comparator != planned_comparator:
        return (
            comp_id,
            "COMPARATOR_MISMATCH",
            (
                f"Bundle comparator_id '{bundle_comparator}' does not match planned "
                f"inventory comparator '{planned_comparator}' for '{comp_id}'."
            ),
        )

    ceiling_level = EvidenceLevel(
        str(comp_meta.get("highest_feasible_evidence_level", EvidenceLevel.L1_INTEGRITY.value))
    )
    achieved_level = EvidenceLevel(str(manifest["evidence_level"]))
    if achieved_level.rank > ceiling_level.rank:
        return (
            comp_id,
            "EVIDENCE_LEVEL_INFLATION",
            (
                f"Bundle claims {achieved_level.value} exceeding frozen inventory ceiling "
                f"{ceiling_level.value} for '{comp_id}'."
            ),
        )
    return comp_id, None, None


def _build_evaluated_arm_and_exception(
    *,
    study_id: str,
    comp: dict[str, Any],
    ceiling_str: str,
    matched: tuple[str, Any, dict[str, Any], ClaimsDocument],
) -> tuple[SuiteArmRow, SuiteExceptionRow | None]:
    comp_id = str(comp["comparison_id"])
    ceiling_lvl = EvidenceLevel(ceiling_str)
    rel_name, ver, manifest, claims_doc = matched
    primary = claims_doc.claims[0] if claims_doc.claims else None
    producer_str = str(manifest["evidence_level"])
    producer_lvl = EvidenceLevel(producer_str)
    verifier_str = str(ver.verifier_reproduced_level or EvidenceLevel.L1_INTEGRITY.value)
    verifier_lvl = EvidenceLevel(verifier_str)
    verified_stages = tuple(ver.verified_stages)
    replay_scope = manifest.get("replay_scope")
    claim_state_str = primary.state.value if primary else ClaimState.INSUFFICIENT_EVIDENCE.value
    blocking_notes = "; ".join(primary.blocking_reasons) if primary and primary.blocking_reasons else ""

    arm_row = SuiteArmRow(
        study_id=study_id,
        comparison_id=comp_id,
        protocol=str(comp.get("protocol", "")),
        cutoff=str(comp.get("cutoff", "")),
        model_variant=str(comp.get("model_variant", "")),
        comparator=str(comp.get("comparator", "")),
        inventory_ceiling=ceiling_str,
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
        verified_stages=verified_stages,
        run_id=str(manifest["run_id"]),
        bundle_name=rel_name,
        allowed_wording=primary.allowed_wording if primary else None,
    )

    exc_row: SuiteExceptionRow | None = None
    if verifier_lvl == EvidenceLevel.L1_INTEGRITY:
        exc_row = SuiteExceptionRow(
            study_id=study_id,
            comparison_id=comp_id,
            exception_kind="L1_SUMMARY_ONLY",
            achieved_evidence_level=verifier_str,
            inventory_ceiling=ceiling_str,
            claim_state=claim_state_str,
            reason=blocking_notes
            or "Archived results JSON only (no row-level prediction replay); capped at L1_INTEGRITY / INSUFFICIENT_EVIDENCE.",
        )
    elif replay_scope and str(replay_scope).startswith("partial_"):
        exc_row = SuiteExceptionRow(
            study_id=study_id,
            comparison_id=comp_id,
            exception_kind="PARTIAL_REPLAY_SCOPE",
            achieved_evidence_level=verifier_str,
            inventory_ceiling=ceiling_str,
            claim_state=claim_state_str,
            reason=(
                f"Partial replay scope ({replay_scope}; producer declared {producer_str}, "
                f"summary verifier reproduced {verifier_str}): upstream stages omitted "
                f"({', '.join(manifest.get('omitted_stages', [])) or 'see manifest'}). "
                f"{blocking_notes}".strip()
            ),
        )
    elif producer_lvl.rank < ceiling_lvl.rank:
        exc_row = SuiteExceptionRow(
            study_id=study_id,
            comparison_id=comp_id,
            exception_kind="BELOW_INVENTORY_CEILING",
            achieved_evidence_level=verifier_str,
            inventory_ceiling=ceiling_str,
            claim_state=claim_state_str,
            reason=(
                f"Achieved {verifier_str} from archived predictions/metrics; "
                f"full {ceiling_str} model refit from cached embeddings/features not yet executed."
            ),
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
    inv_status = str(comp.get("status", ""))
    if comp_id in rejected_comp_ids:
        outcome: Literal["MISSING_RUN", "BLOCKED_MISSING_INPUTS", "CORRUPT_BUNDLE"] = "CORRUPT_BUNDLE"
        integrity_st = "REJECTED"
        exc_kind: Literal["BLOCKED_MISSING_INPUTS", "MISSING_RUN", "CORRUPT_BUNDLE"] = "CORRUPT_BUNDLE"
        reason = "One or more bundles for this arm were rejected (see Error Table); excluded from scientific totals."
    elif inv_status == "blocked_missing_inputs":
        outcome = "BLOCKED_MISSING_INPUTS"
        integrity_st = "NOT_RUN"
        exc_kind = "BLOCKED_MISSING_INPUTS"
        arm_missing = missing_reasons_by_arm.get(comp_id, [])
        reason = (
            "; ".join(arm_missing)
            if arm_missing
            else str(comp.get("missing_input_policy", "Required archive inputs absent."))
        )
    else:
        outcome = "MISSING_RUN"
        integrity_st = "NOT_RUN"
        exc_kind = "MISSING_RUN"
        reason = "No verified historical .firebundle produced for this planned arm."

    arm_row = SuiteArmRow(
        study_id=study_id,
        comparison_id=comp_id,
        protocol=str(comp.get("protocol", "")),
        cutoff=str(comp.get("cutoff", "")),
        model_variant=str(comp.get("model_variant", "")),
        comparator=str(comp.get("comparator", "")),
        inventory_ceiling=ceiling_str,
        outcome_status=outcome,
        integrity_status=integrity_st,
        recomputation_status="NOT_RUN",
        blocking_reason=reason,
        claim_state=ClaimState.INSUFFICIENT_EVIDENCE.value,
    )
    exc_row = SuiteExceptionRow(
        study_id=study_id,
        comparison_id=comp_id,
        exception_kind=exc_kind,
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
            comp_id = str(comp["comparison_id"])
            ceiling_str = str(
                comp.get("highest_feasible_evidence_level", EvidenceLevel.L1_INTEGRITY.value)
            )
            matched = valid_scientific_by_comp.get(comp_id)
            if matched is not None:
                arm_row, exc_row = _build_evaluated_arm_and_exception(
                    study_id=study_id,
                    comp=comp,
                    ceiling_str=ceiling_str,
                    matched=matched,
                )
                scientific_rows.append(arm_row)
                if exc_row is not None:
                    exception_rows.append(exc_row)
            else:
                arm_row, exc_row = _build_unevaluated_arm_and_exception(
                    study_id=study_id,
                    comp=comp,
                    ceiling_str=ceiling_str,
                    rejected_comp_ids=rejected_comp_ids,
                    missing_reasons_by_arm=missing_reasons_by_arm,
                )
                scientific_rows.append(arm_row)
                exception_rows.append(exc_row)
    return scientific_rows, exception_rows


def summarize_suite(
    runs_dir: Path | str,
    inventory_path: Path | str,
    out_dir: Path | str,
    *,
    generated_utc: str | None = None,
) -> SuiteSummaryReport:
    """Join frozen inventory.json with all discovered .firebundle files deterministically."""
    from honua_fire.bundles import read_firebundle_metadata, verify_firebundle

    inv_file = Path(inventory_path)
    inventory = json.loads(inv_file.read_text(encoding="utf-8"))
    current_inv_digest = compute_inventory_digest(inventory)
    inventory_file_hashes, missing_archive_paths, missing_reasons_by_arm = _index_inventory_artifacts(
        inventory
    )
    runs_root = Path(runs_dir)

    studies = inventory.get("studies", {})
    planned_by_comp: dict[str, tuple[str, dict[str, Any]]] = {}
    for study_id in sorted(studies.keys()):
        study = studies[study_id]
        for comp in study.get("protocols_and_comparisons", []):
            planned_by_comp[str(comp["comparison_id"])] = (study_id, comp)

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
            peeked_comp = _peek_bundle_comparison_id(bp)
            if peeked_comp and peeked_comp in planned_by_comp:
                rejected_comp_ids.add(peeked_comp)
            error_rows.append(
                SuiteErrorRow(
                    bundle_name=rel_name,
                    error_type=(
                        "INTEGRITY_FAILURE"
                        if ver.integrity_status != "INTACT"
                        else "RECOMPUTATION_DIVERGENCE"
                    ),
                    reason="; ".join(ver.errors) or "Verification failed",
                )
            )
            continue

        meta = read_firebundle_metadata(bp)
        manifest = meta["manifest"]
        contract = meta["contract"]
        claims_doc = ClaimsDocument.model_validate(meta["claims"])

        if manifest.get("is_intentional_challenge", False):
            for d in claims_doc.discrepancies:
                discrepancies.append(d)
            primary_state = claims_doc.claims[0].state.value if claims_doc.claims else "NONE"
            expected = str(manifest.get("challenge_expected_outcome") or "")
            challenge_rows.append(
                SuiteChallengeRow(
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
            )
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
            error_rows.append(
                SuiteErrorRow(
                    bundle_name=rel_name,
                    error_type=err_type,
                    reason=err_reason or "Validation failed",
                )
            )
            continue

        candidates_by_comp.setdefault(comp_id, []).append((rel_name, ver, manifest, contract, claims_doc))

    # Negative control (a) + collision exclusion: Fail closed on duplicate comparison IDs
    # or any arm that also has a colliding rejected/tampered/synthetic/stale bundle!
    valid_scientific_by_comp: dict[str, tuple[str, Any, dict[str, Any], ClaimsDocument]] = {}
    for comp_id, entries in sorted(candidates_by_comp.items()):
        if comp_id in rejected_comp_ids:
            for rel_name, _, _, _, _ in entries:
                error_rows.append(
                    SuiteErrorRow(
                        bundle_name=rel_name,
                        error_type="COLLIDING_REJECTED_BUNDLE",
                        reason=(
                            f"Valid bundle '{rel_name}' collides with a rejected/tampered/synthetic/stale "
                            f"bundle for comparison_id '{comp_id}'; arm excluded fail-closed."
                        ),
                    )
                )
            continue
        if len(entries) > 1:
            rejected_comp_ids.add(comp_id)
            names = [e[0] for e in entries]
            for rel_name, _, _, _, _ in entries:
                error_rows.append(
                    SuiteErrorRow(
                        bundle_name=rel_name,
                        error_type="DUPLICATE_COMPARISON_ARM",
                        reason=(
                            f"Duplicate bundles detected for comparison_id '{comp_id}' "
                            f"({', '.join(names)}); all colliding bundles excluded from scientific totals."
                        ),
                    )
                )
            continue
        rel_name, ver, manifest, _, claims_doc = entries[0]
        valid_scientific_by_comp[comp_id] = (rel_name, ver, manifest, claims_doc)
        for d in claims_doc.discrepancies:
            discrepancies.append(d)

    scientific_rows, exception_rows = _build_suite_rows(
        studies, valid_scientific_by_comp, rejected_comp_ids, missing_reasons_by_arm
    )

    sorted_errors = tuple(sorted(error_rows, key=lambda e: (e.bundle_name, e.error_type, e.reason)))
    sorted_exceptions = tuple(
        sorted(exception_rows, key=lambda e: (e.study_id, e.comparison_id, e.exception_kind))
    )
    sorted_challenges = tuple(sorted(challenge_rows, key=lambda c: (c.study_id, c.challenge_id, c.bundle_name)))
    sorted_discrepancies = tuple(
        sorted(discrepancies, key=lambda d: (d.claim_id, d.discrepancy_id))
    )

    evaluated_count = sum(1 for r in scientific_rows if r.outcome_status == "EVALUATED")
    missing_count = len(scientific_rows) - evaluated_count

    limitations = (
        "Historical California study evaluations are exploratory and do not establish confirmatory efficacy on unseen incidents.",
        "This summary does not issue operational certification or incident-response recommendations.",
        "Synthetic demo fixtures are strictly excluded from historical California totals; any attempt to substitute one fails closed.",
        "Corrupt, duplicate, stale, comparator-mismatched, or blocked-arm bundles are excluded from scientific totals and retained in the visible error table.",
        "Intentional challenge fixtures are reported separately and never mixed into scientific totals.",
        "Bundle verification separates producer-executed depth from verifier-reproduced depth (`verify_firebundle` reproduces L1 digest/claim-rule checks or L2 aligned metric/CI/triage recomputation; full L3 model/physics replay requires explicit `replay_firebundle(mode='cached-inputs')`). Historical-report parity (Discrepancy Table) and scientific verdict are reported separately; internal bundle consistency does not prove parity with archived Wave-5 reports, authenticate authorship, or certify independent L5 replication.",
    )

    report = SuiteSummaryReport(
        suite=str(inventory.get("suite", "california")),
        generated_utc=generated_utc or datetime.now(UTC).isoformat(),
        inventory_digest=current_inv_digest,
        inventory_study_count=len(studies),
        planned_arm_count=len(scientific_rows),
        evaluated_arm_count=evaluated_count,
        missing_arm_count=missing_count,
        corrupt_or_inconsistent_count=len(sorted_errors),
        has_corrupt_or_inconsistent_bundles=len(sorted_errors) > 0,
        scientific_rows=tuple(scientific_rows),
        exception_rows=sorted_exceptions,
        challenge_rows=sorted_challenges,
        error_rows=sorted_errors,
        discrepancies=sorted_discrepancies,
        what_this_does_not_show=limitations,
    )

    report_json = json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    report_md = report.to_markdown()
    assert_no_workstation_paths(report_json)
    assert_no_workstation_paths(report_md)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "suite_summary.json").write_text(report_json, encoding="utf-8")
    (out_path / "suite_summary.md").write_text(report_md, encoding="utf-8")
    # Also write deterministic content digest for order-invariance auditing.
    (out_path / "suite_summary.sha256").write_text(
        canonical_json_dumps(report.canonical_content_dict()) + "\n",
        encoding="utf-8",
    )
    return report
