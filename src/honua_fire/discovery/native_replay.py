"""Generic native experiment runner, packager, and fresh-process replay verifier.

Eliminates separate one-off private validation scripts by providing one reusable
contract-bound execution and replay pipeline:
- Pins frozen inputs, ``NativeExperimentSpec`` digest, and imported source SHA-256.
- Optional cross-contract exposure gating via ``DatasetExposureLedger``.
- Evaluates candidate arm against every declared comparator arm per panel using
  block-level paired bootstrap + leave-one-block-out sensitivity.
- Replays deterministically in a fresh isolated subprocess and verifies exact
  action-ledger and contrast reproduction (strictly allowlisting ``honua_fire.discovery.*``).
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import io
import json
import math
import subprocess
import sys
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from honua_fire.contracts import canonical_json_dumps, sha256_canonical
from honua_fire.discovery.exposure import CandidateIncidentSpec, DatasetExposureLedger
from honua_fire.metrics.typed_metrics import paired_cluster_mean_ci

NativeVerdict = Literal[
    "CANDIDATE_SUPPORTED",
    "INCONCLUSIVE",
    "INSUFFICIENT_EVIDENCE",
    "INVALID_EVALUATION",
]

ALLOWED_RUNNER_PREFIX = "honua_fire.discovery."


class NativeExperimentSpec(BaseModel):
    """Frozen declarative specification for a native replayable discovery experiment."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    study_id: str = Field(min_length=1)
    runner_module: str = Field(min_length=1)
    runner_callable: str = Field(min_length=1)
    candidate_arm: str = Field(min_length=1)
    comparator_arms: tuple[str, ...] = Field(min_length=1)
    required_primary_panels: tuple[str, ...] = Field(min_length=1)
    min_blocks_per_panel: int = Field(default=5, ge=2)
    target_margin_pp: float = Field(default=2.0, ge=0.0)
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    n_bootstrap: int = Field(default=2_000, ge=200)
    seed: int = 20261214
    n_batches: int = Field(default=10, ge=2)
    budget_slots: int = Field(default=50, ge=10)
    feedback_delay_batches: int = Field(default=1, ge=1)
    feedback_provenance: Literal["simulated_delayed_reports", "observed_field_reports"] = (
        "simulated_delayed_reports"
    )
    config: dict[str, Any] = Field(default_factory=dict)

    def sha256(self) -> str:
        return sha256_canonical(self.model_dump(mode="json"))


class PanelComparatorContrast(BaseModel):
    """Paired block-level contrast for candidate vs one comparator on one panel."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    panel_id: str
    comparator_arm: str
    n_events: int = Field(ge=0)
    n_blocks: int = Field(ge=0)
    candidate_mean_pp: float
    comparator_mean_pp: float
    gain_pp: float
    ci_low_pp: float
    ci_high_pp: float
    loo_min_pp: float
    loo_max_pp: float
    clears_margin: bool


class NativeExperimentSummary(BaseModel):
    """Aggregate result of a native discovery experiment across panels and comparators."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    study_id: str
    spec_digest: str
    candidate_arm: str
    feedback_provenance: str
    verdict: NativeVerdict
    contrasts: tuple[PanelComparatorContrast, ...]
    violations: tuple[str, ...] = ()
    what_this_does_not_show: tuple[str, ...] = (
        "Simulated delayed reports are not observed field returns.",
        "Exploratory benchmark lifts require prospective untouched validation before dispatch.",
    )


class NativeReplayVerification(BaseModel):
    """Result of verifying and replaying a packaged native discovery bundle."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bundle_path: str
    ok: bool
    manifest_intact: bool
    source_pin_matched: bool
    actions_exact_match: bool
    fresh_process_replayed: bool
    verdict: NativeVerdict
    violations: tuple[str, ...] = ()
    n_actions_verified: int = Field(ge=0)


def _resolve_runner(
    spec: NativeExperimentSpec,
) -> tuple[Callable[[Sequence[dict[str, Any]], NativeExperimentSpec], pd.DataFrame], str]:
    if not spec.runner_module.startswith(ALLOWED_RUNNER_PREFIX):
        raise ValueError(
            f"Refusing runner outside {ALLOWED_RUNNER_PREFIX!r}: {spec.runner_module!r}."
        )
    mod = importlib.import_module(spec.runner_module)
    fn = getattr(mod, spec.runner_callable, None)
    if not callable(fn):
        raise ValueError(f"Runner callable {spec.runner_module}:{spec.runner_callable} not found.")
    src_file = Path(inspect.getsourcefile(mod) or "").resolve()
    src_hash = hashlib.sha256(src_file.read_bytes()).hexdigest()
    return fn, src_hash


def validate_native_actions(
    actions: pd.DataFrame,
    spec: NativeExperimentSpec,
) -> list[str]:
    """Enforce action-ledger invariants across all arms, batches, duplicates, and delay."""
    violations: list[str] = []
    if actions.empty:
        return ["empty_action_ledger"]
    expected_arms = {spec.candidate_arm, *spec.comparator_arms}
    if actions.duplicated(subset=["panel_id", "event_id", "arm", "site_id"]).any():
        violations.append("duplicate_site_inspection_detected")

    for (panel_id, event_id), grp in actions.groupby(["panel_id", "event_id"], sort=True):
        if set(grp["arm"].unique()) != expected_arms:
            violations.append(f"missing_arms:{panel_id}:{event_id}")
            continue
        if (grp.groupby("site_id", sort=False)["sealed_outcome"].nunique() > 1).any():
            violations.append(f"inconsistent_sealed_outcome_across_arms:{panel_id}:{event_id}")
        arm_sizes = grp.groupby("arm", sort=False).size()
        if arm_sizes.nunique() > 1:
            violations.append(f"unmatched_arm_budget:{panel_id}:{event_id}")
        for arm, arm_df in grp.groupby("arm", sort=True):
            batches = sorted(int(b) for b in arm_df["batch_idx"].unique())
            expected_batches = min(spec.n_batches, len(arm_df))
            if batches != list(range(expected_batches)):
                violations.append(f"missing_batches:{panel_id}:{event_id}:{arm}")
            early_mask = arm_df["batch_idx"].astype(int) <= spec.feedback_delay_batches
            if (arm_df.loc[early_mask, "reports_consumed_count"].astype(int) > 0).any():
                violations.append(f"early_feedback_consumed:{panel_id}:{event_id}:{arm}")
    return violations


def evaluate_native_actions(
    actions: pd.DataFrame,
    spec: NativeExperimentSpec,
) -> NativeExperimentSummary:
    """Compute per-panel paired contrasts against all comparators and emit verdict."""
    violations = validate_native_actions(actions, spec)
    if violations:
        return NativeExperimentSummary(
            study_id=spec.study_id,
            spec_digest=spec.sha256(),
            candidate_arm=spec.candidate_arm,
            feedback_provenance=spec.feedback_provenance,
            verdict="INVALID_EVALUATION",
            contrasts=(),
            violations=tuple(violations),
        )

    contrasts: list[PanelComparatorContrast] = []
    by_panel_counts: dict[str, int] = {}
    boundary = math.nextafter(spec.target_margin_pp, math.inf) if spec.target_margin_pp else 0.0

    for panel_id, p_df in actions.groupby("panel_id", sort=True):
        ev_prec = (
            p_df.groupby(["block_id", "event_id", "arm"], sort=True)["sealed_outcome"]
            .mean()
            .unstack("arm")
            * 100.0
        )
        blk = ev_prec.groupby(level="block_id", sort=True).mean()
        by_panel_counts[str(panel_id)] = len(blk)
        cand_vals = blk[spec.candidate_arm].to_numpy(dtype=float)
        for comp in spec.comparator_arms:
            comp_vals = blk[comp].to_numpy(dtype=float)
            ci = paired_cluster_mean_ci(
                cand_vals - comp_vals,
                n_bootstrap=spec.n_bootstrap,
                seed=spec.seed,
                alpha=spec.alpha,
            )
            contrasts.append(
                PanelComparatorContrast(
                    panel_id=str(panel_id),
                    comparator_arm=comp,
                    n_events=len(ev_prec),
                    n_blocks=len(blk),
                    candidate_mean_pp=round(float(cand_vals.mean()), 4),
                    comparator_mean_pp=round(float(comp_vals.mean()), 4),
                    gain_pp=round(ci.mean, 4),
                    ci_low_pp=round(ci.ci_low, 4),
                    ci_high_pp=round(ci.ci_high, 4),
                    loo_min_pp=round(ci.loo_min, 4),
                    loo_max_pp=round(ci.loo_max, 4),
                    clears_margin=bool(ci.ci_low > boundary and ci.loo_min > 0.0),
                )
            )

    missing_panels = [p for p in spec.required_primary_panels if p not in by_panel_counts]
    if missing_panels or any(
        by_panel_counts.get(p, 0) < spec.min_blocks_per_panel
        for p in spec.required_primary_panels
    ):
        verdict: NativeVerdict = "INSUFFICIENT_EVIDENCE"
    else:
        primary_contrasts = [
            c for c in contrasts if c.panel_id in set(spec.required_primary_panels)
        ]
        verdict = (
            "CANDIDATE_SUPPORTED"
            if primary_contrasts and all(c.clears_margin for c in primary_contrasts)
            else "INCONCLUSIVE"
        )

    return NativeExperimentSummary(
        study_id=spec.study_id,
        spec_digest=spec.sha256(),
        candidate_arm=spec.candidate_arm,
        feedback_provenance=spec.feedback_provenance,
        verdict=verdict,
        contrasts=tuple(contrasts),
        violations=tuple(f"missing_primary_panel:{p}" for p in missing_panels),
    )


def write_verified_zip_bundle(
    dest: Path | str,
    members: dict[str, bytes],
    manifest_extra: dict[str, Any],
) -> Path:
    """Write a deterministic zip bundle with a SHA-256 manifest over all members."""
    dest_path = Path(dest)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    file_hashes = {
        name: hashlib.sha256(data).hexdigest() for name, data in sorted(members.items())
    }
    manifest = {**manifest_extra, "files": file_hashes}
    all_members = {
        **members,
        "manifest.json": canonical_json_dumps(manifest).encode("utf-8"),
    }
    with zipfile.ZipFile(dest_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(all_members):
            zf.writestr(name, all_members[name])
    return dest_path


def read_and_verify_zip_bundle(
    bundle_path: Path | str,
    *,
    required_files: Sequence[str] = (),
) -> tuple[dict[str, Any], dict[str, bytes], list[str]]:
    """Read a zip bundle, require declared members, and verify every manifest SHA-256 entry."""
    path = Path(bundle_path).resolve()
    violations: list[str] = []
    with zipfile.ZipFile(path, mode="r") as zf:
        members = {name: zf.read(name) for name in zf.namelist()}
    manifest = json.loads(members["manifest.json"].decode("utf-8"))
    file_hashes = manifest.get("files", {})
    for req in required_files:
        if req not in file_hashes:
            violations.append(f"manifest_missing_file_entry:{req}")
        if req not in members:
            violations.append(f"missing_file:{req}")
    for name, expected in sorted(file_hashes.items()):
        data = members.get(name)
        if data is None:
            violations.append(f"missing_file:{name}")
        elif hashlib.sha256(data).hexdigest() != expected:
            violations.append(f"sha256_mismatch:{name}")
    return manifest, members, violations


def run_subprocess_verifier(
    module_path: str,
    fn_name: str,
    bundle_path: Path | str,
) -> subprocess.CompletedProcess[str]:
    """Run an allowlisted discovery verifier callable in an isolated Python subprocess."""
    if not module_path.startswith(ALLOWED_RUNNER_PREFIX):
        raise ValueError(
            f"Refusing verifier outside {ALLOWED_RUNNER_PREFIX!r}: {module_path!r}."
        )
    if not fn_name.isidentifier():
        raise ValueError(f"Invalid verifier callable name: {fn_name!r}.")
    code = (
        "import importlib, sys; "
        f"fn = getattr(importlib.import_module({module_path!r}), {fn_name!r}); "
        "res = fn(sys.argv[1], fresh_process_flag=True); "
        "print(res.model_dump_json())"
    )
    return subprocess.run(
        [sys.executable, "-B", "-c", code, str(Path(bundle_path).resolve())],
        capture_output=True,
        text=True,
        check=False,
    )


def run_and_package_native_experiment(
    spec: NativeExperimentSpec,
    inputs: Sequence[dict[str, Any]],
    out_bundle: Path | str,
    *,
    exposure_ledger: DatasetExposureLedger | None = None,
    require_untouched: bool = False,
) -> tuple[Path, NativeExperimentSummary, pd.DataFrame]:
    """Run a registered native discovery experiment and package a replayable bundle."""
    if exposure_ledger is not None and require_untouched:
        event_ids = sorted({str(row["event_id"]) for row in inputs})
        candidates = [CandidateIncidentSpec(incident_id=eid) for eid in event_ids]
        exposure_ledger.assert_confirmatory_isolation(candidates, proposed_study_id=spec.study_id)

    runner_fn, src_hash = _resolve_runner(spec)
    actions = runner_fn(inputs, spec)
    summary = evaluate_native_actions(actions, spec)

    members: dict[str, bytes] = {
        "spec.json": canonical_json_dumps(spec.model_dump(mode="json")).encode("utf-8"),
        "inputs.json": canonical_json_dumps(list(inputs)).encode("utf-8"),
        "actions.csv": actions.to_csv(index=False).encode("utf-8"),
        "summary.json": canonical_json_dumps(summary.model_dump(mode="json")).encode("utf-8"),
    }
    manifest_extra = {
        "schema_version": "honua.fire.native_discovery_bundle.v1",
        "study_id": spec.study_id,
        "spec_digest": spec.sha256(),
        "runner_module": spec.runner_module,
        "runner_callable": spec.runner_callable,
        "source_module_sha256": src_hash,
    }
    dest = write_verified_zip_bundle(out_bundle, members, manifest_extra)
    return dest, summary, actions


def verify_and_replay_native_bundle(
    bundle_path: Path | str,
    *,
    fresh_process: bool = False,
) -> NativeReplayVerification:
    """Verify integrity, source pins, and exact replay for a native discovery bundle."""
    path = Path(bundle_path).resolve()
    if fresh_process:
        return _replay_in_fresh_process(path)
    return _replay_in_current_process(path, fresh_process_flag=False)


def _replay_in_fresh_process(bundle_path: Path) -> NativeReplayVerification:
    proc = run_subprocess_verifier(
        "honua_fire.discovery.native_replay",
        "_replay_in_current_process",
        bundle_path,
    )
    if proc.returncode != 0:
        return NativeReplayVerification(
            bundle_path=str(bundle_path),
            ok=False,
            manifest_intact=False,
            source_pin_matched=False,
            actions_exact_match=False,
            fresh_process_replayed=True,
            verdict="INVALID_EVALUATION",
            violations=(f"fresh_process_error:{proc.stderr.strip()[:240]}",),
            n_actions_verified=0,
        )
    return NativeReplayVerification.model_validate_json(proc.stdout.strip())


def _replay_in_current_process(
    bundle_path: Path | str,
    *,
    fresh_process_flag: bool,
) -> NativeReplayVerification:
    path = Path(bundle_path).resolve()
    manifest, members, violations = read_and_verify_zip_bundle(
        path,
        required_files=("spec.json", "inputs.json", "actions.csv", "summary.json"),
    )
    spec = NativeExperimentSpec.model_validate(json.loads(members["spec.json"].decode("utf-8")))
    inputs = json.loads(members["inputs.json"].decode("utf-8"))
    stored_actions = pd.read_csv(io.BytesIO(members["actions.csv"]), keep_default_na=False)
    stored_summary = NativeExperimentSummary.model_validate(
        json.loads(members["summary.json"].decode("utf-8"))
    )

    manifest_intact = not violations
    if manifest.get("spec_digest") != spec.sha256():
        violations.append("spec_digest_mismatch")

    runner_fn, live_src_hash = _resolve_runner(spec)
    source_pin_matched = manifest.get("source_module_sha256") == live_src_hash
    if not source_pin_matched:
        violations.append("source_module_sha256_mismatch")

    violations.extend(validate_native_actions(stored_actions, spec))
    replayed_actions = runner_fn(inputs, spec)
    actions_exact = stored_actions.to_csv(index=False) == replayed_actions.to_csv(index=False)
    if not actions_exact:
        violations.append("replayed_actions_diverged")

    recomputed = evaluate_native_actions(stored_actions, spec)
    if recomputed.verdict != stored_summary.verdict:
        violations.append(
            f"verdict_mismatch:stored={stored_summary.verdict}:recomputed={recomputed.verdict}"
        )
    elif recomputed.model_dump(mode="json") != stored_summary.model_dump(mode="json"):
        violations.append("summary_payload_mismatch")

    return NativeReplayVerification(
        bundle_path=str(path),
        ok=(len(violations) == 0),
        manifest_intact=manifest_intact,
        source_pin_matched=source_pin_matched,
        actions_exact_match=actions_exact,
        fresh_process_replayed=fresh_process_flag,
        verdict="INVALID_EVALUATION" if violations else recomputed.verdict,
        violations=tuple(violations),
        n_actions_verified=len(stored_actions),
    )
