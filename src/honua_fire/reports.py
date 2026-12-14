"""Self-contained HTML CheckCards and order-invariant suite summary reports (Markdown + JSON)."""

from __future__ import annotations

import html
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from honua_fire.claims import ClaimRecord, ClaimsDocument, DiscrepancyRecord
from honua_fire.contracts import (
    CheckResult,
    ClaimState,
    EvaluationContract,
    EvidenceLevel,
    canonical_json_dumps,
)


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
            effect_text = (
                f"{primary_claim.oriented_effect:+.4f} {primary_claim.metric_units} "
                f"(95% CI [{primary_claim.ci_low:+.4f}, {primary_claim.ci_high:+.4f}])"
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
    claim_id: str | None = None
    claim_state: str | None = None
    contract_digest: str | None = None
    achieved_evidence_level: str | None = None
    run_id: str | None = None
    bundle_name: str | None = None
    allowed_wording: str | None = None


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
    inventory_study_count: int
    planned_arm_count: int
    evaluated_arm_count: int
    missing_arm_count: int
    corrupt_or_inconsistent_count: int
    has_corrupt_or_inconsistent_bundles: bool
    scientific_rows: tuple[SuiteArmRow, ...]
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
        lines: list[str] = [
            f"# Honua Fire Suite Summary ({self.suite})",
            "",
            f"- Planned arms (from frozen inventory): **{self.planned_arm_count}** across **{self.inventory_study_count}** studies",
            f"- Evaluated arms (valid intact bundles): **{self.evaluated_arm_count}**",
            f"- Missing / unavailable arms: **{self.missing_arm_count}**",
            f"- Corrupt or inconsistent bundles excluded from scientific totals: **{self.corrupt_or_inconsistent_count}**",
            "",
            "## Coverage & Scientific Outcomes",
            "",
            "| Study | Comparison ID | Protocol | Cutoff | Status | Claim State | Level | Claim / Provenance |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for row in self.scientific_rows:
            prov = (
                f"`{row.claim_id}` / `{row.contract_digest[:12]}` / `{row.achieved_evidence_level}` / `{row.run_id}`"
                if row.claim_id and row.contract_digest and row.achieved_evidence_level and row.run_id
                else "—"
            )
            lines.append(
                f"| {row.study_id} | `{row.comparison_id}` | `{row.protocol}` | `{row.cutoff}` "
                f"| {row.outcome_status} | {row.claim_state or '—'} | {row.achieved_evidence_level or row.inventory_ceiling} | {prov} |"
            )

        lines.extend(["", "## Traceable Claim Statements", ""])
        any_claims = False
        for row in self.scientific_rows:
            if row.allowed_wording:
                any_claims = True
                lines.append(f"- **{row.comparison_id}**: {row.allowed_wording}")
        if not any_claims:
            lines.append("- No valid evaluated bundles were matched to planned arms.")

        lines.extend(["", "## Intentional Challenge Fixtures (Separate from Scientific Totals)", ""])
        if self.challenge_rows:
            lines.append("| Challenge ID | Study | Expected | Observed | Passed | Provenance |")
            lines.append("|---|---|---|---|---|---|")
            for ch in self.challenge_rows:
                lines.append(
                    f"| `{ch.challenge_id}` | {ch.study_id} | `{ch.expected_outcome}` | `{ch.observed_state}` "
                    f"| {'PASS' if ch.passed else 'FAIL'} | `contract={ch.contract_digest[:12]} level={ch.evidence_level} run={ch.run_id}` |"
                )
        else:
            lines.append("- None recorded.")

        lines.extend(["", "## Corrupt / Inconsistent Bundle Errors (Excluded from Scientific Totals)", ""])
        if self.error_rows:
            lines.append("| Bundle | Error Type | Reason |")
            lines.append("|---|---|---|")
            for err in self.error_rows:
                lines.append(f"| `{err.bundle_name}` | `{err.error_type}` | {err.reason} |")
        else:
            lines.append("- None.")

        lines.extend(["", "## Discrepancy Table", ""])
        if self.discrepancies:
            lines.append("| ID | Claim | Historical Reference | Recomputed | First Divergent Stage | Status |")
            lines.append("|---|---|---|---|---|---|")
            for d in self.discrepancies:
                lines.append(
                    f"| `{d.discrepancy_id}` | `{d.claim_id}` | {d.historical_reference} | {d.recomputed_value} | `{d.first_divergent_stage}` | `{d.status}` |"
                )
        else:
            lines.append("- No discrepancies recorded.")

        lines.extend(["", "## What This Does Not Show", ""])
        for lim in self.what_this_does_not_show:
            lines.append(f"- {lim}")
        lines.append("")
        return "\n".join(lines)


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
    runs_root = Path(runs_dir)

    bundle_paths = sorted(
        (p for p in runs_root.rglob("*.firebundle") if p.is_file()),
        key=lambda p: p.relative_to(runs_root).as_posix(),
    )

    valid_scientific_by_comp: dict[str, tuple[str, dict[str, Any]]] = {}
    duplicate_comp_errors: list[SuiteErrorRow] = []
    error_rows: list[SuiteErrorRow] = []
    challenge_rows: list[SuiteChallengeRow] = []
    discrepancies: list[DiscrepancyRecord] = []

    for bp in bundle_paths:
        rel_name = bp.relative_to(runs_root).as_posix()
        ver = verify_firebundle(bp)
        if not ver.ok:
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
        claims_doc = ClaimsDocument.model_validate(meta["claims"])

        for d in claims_doc.discrepancies:
            discrepancies.append(d)

        if manifest.get("is_intentional_challenge", False):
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

        comp_id = str(manifest.get("comparison_id") or "")
        if not comp_id:
            error_rows.append(
                SuiteErrorRow(
                    bundle_name=rel_name,
                    error_type="INCONSISTENT_METADATA",
                    reason="Missing comparison_id in manifest.json; excluded from scientific totals.",
                )
            )
            continue

        if comp_id in valid_scientific_by_comp:
            existing_name, _ = valid_scientific_by_comp[comp_id]
            duplicate_comp_errors.append(
                SuiteErrorRow(
                    bundle_name=rel_name,
                    error_type="DUPLICATE_COMPARISON_ARM",
                    reason=f"Duplicate bundle for comparison_id '{comp_id}' (already seen in '{existing_name}').",
                )
            )
            continue

        valid_scientific_by_comp[comp_id] = (rel_name, {"manifest": manifest, "claims_doc": claims_doc})

    error_rows.extend(duplicate_comp_errors)

    # Build deterministic coverage matrix: every planned arm in inventory appears exactly once.
    scientific_rows: list[SuiteArmRow] = []
    studies = inventory.get("studies", {})
    planned_comp_ids: set[str] = set()

    for study_id in sorted(studies.keys()):
        study = studies[study_id]
        comparisons = sorted(
            study.get("protocols_and_comparisons", []),
            key=lambda c: str(c.get("comparison_id", "")),
        )
        for comp in comparisons:
            comp_id = str(comp["comparison_id"])
            planned_comp_ids.add(comp_id)
            matched = valid_scientific_by_comp.get(comp_id)
            if matched is not None:
                rel_name, payload = matched
                manifest = payload["manifest"]
                claims_doc: ClaimsDocument = payload["claims_doc"]
                primary = claims_doc.claims[0] if claims_doc.claims else None
                scientific_rows.append(
                    SuiteArmRow(
                        study_id=study_id,
                        comparison_id=comp_id,
                        protocol=str(comp.get("protocol", "")),
                        cutoff=str(comp.get("cutoff", "")),
                        model_variant=str(comp.get("model_variant", "")),
                        comparator=str(comp.get("comparator", "")),
                        inventory_ceiling=str(
                            comp.get("highest_feasible_evidence_level", EvidenceLevel.L1_INTEGRITY.value)
                        ),
                        outcome_status="EVALUATED",
                        claim_id=primary.claim_id if primary else None,
                        claim_state=primary.state.value if primary else None,
                        contract_digest=str(manifest["contract_digest"]),
                        achieved_evidence_level=str(manifest["evidence_level"]),
                        run_id=str(manifest["run_id"]),
                        bundle_name=rel_name,
                        allowed_wording=primary.allowed_wording if primary else None,
                    )
                )
            else:
                inv_status = str(comp.get("status", ""))
                outcome: Literal["MISSING_RUN", "BLOCKED_MISSING_INPUTS"] = (
                    "BLOCKED_MISSING_INPUTS"
                    if inv_status == "blocked_missing_inputs"
                    else "MISSING_RUN"
                )
                scientific_rows.append(
                    SuiteArmRow(
                        study_id=study_id,
                        comparison_id=comp_id,
                        protocol=str(comp.get("protocol", "")),
                        cutoff=str(comp.get("cutoff", "")),
                        model_variant=str(comp.get("model_variant", "")),
                        comparator=str(comp.get("comparator", "")),
                        inventory_ceiling=str(
                            comp.get("highest_feasible_evidence_level", EvidenceLevel.L1_INTEGRITY.value)
                        ),
                        outcome_status=outcome,
                        claim_state=ClaimState.INSUFFICIENT_EVIDENCE.value,
                    )
                )

    # Flag any scientific bundles whose comparison_id is not in the frozen inventory.
    for comp_id, (rel_name, _) in sorted(valid_scientific_by_comp.items()):
        if comp_id not in planned_comp_ids:
            error_rows.append(
                SuiteErrorRow(
                    bundle_name=rel_name,
                    error_type="UNPLANNED_COMPARISON_ID",
                    reason=f"Bundle comparison_id '{comp_id}' is not present in frozen inventory.json.",
                )
            )

    sorted_errors = tuple(sorted(error_rows, key=lambda e: (e.bundle_name, e.error_type, e.reason)))
    sorted_challenges = tuple(sorted(challenge_rows, key=lambda c: (c.study_id, c.challenge_id, c.bundle_name)))
    sorted_discrepancies = tuple(
        sorted(discrepancies, key=lambda d: (d.claim_id, d.discrepancy_id))
    )

    evaluated_count = sum(1 for r in scientific_rows if r.outcome_status == "EVALUATED")
    missing_count = len(scientific_rows) - evaluated_count

    limitations = (
        "Historical California study evaluations are exploratory and do not establish confirmatory efficacy on unseen incidents.",
        "This summary does not issue operational certification or incident-response recommendations.",
        "Corrupt or inconsistent bundles are excluded from scientific totals and retained in the visible error table.",
        "Intentional challenge fixtures are reported separately and never mixed into scientific totals.",
        "An internally consistent bundle archive does not authenticate authorship or certify independent L5 replication.",
    )

    report = SuiteSummaryReport(
        suite=str(inventory.get("suite", "california")),
        generated_utc=generated_utc or datetime.now(UTC).isoformat(),
        inventory_study_count=len(studies),
        planned_arm_count=len(scientific_rows),
        evaluated_arm_count=evaluated_count,
        missing_arm_count=missing_count,
        corrupt_or_inconsistent_count=len(sorted_errors),
        has_corrupt_or_inconsistent_bundles=len(sorted_errors) > 0,
        scientific_rows=tuple(scientific_rows),
        challenge_rows=sorted_challenges,
        error_rows=sorted_errors,
        discrepancies=sorted_discrepancies,
        what_this_does_not_show=limitations,
    )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "suite_summary.json").write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (out_path / "suite_summary.md").write_text(report.to_markdown(), encoding="utf-8")
    # Also write deterministic content digest for order-invariance auditing.
    (out_path / "suite_summary.sha256").write_text(
        canonical_json_dumps(report.canonical_content_dict()) + "\n",
        encoding="utf-8",
    )
    return report
