"""Lint tests validating honua-fire Agent Skills frontmatter, hygiene, and Plan v4 alignment."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from honua_fire.contracts import (
    AvailabilityMode,
    CheckStatus,
    ClaimState,
    EvidenceLevel,
)
from honua_fire.governance import BLOCKED_PACKAGES

REPO_ROOT = Path(__file__).resolve().parents[1]
SKILLS_DIR = REPO_ROOT / "skills"

EXPECTED_SKILLS: tuple[str, ...] = (
    "honua-fire-audit",
    "honua-fire-discover",
    "honua-fire-author-study",
)

PLAN_V4_AUDIT_CLI_COMMANDS: tuple[str, ...] = (
    "honua-fire inventory",
    "honua-fire challenge",
    "honua-fire run",
    "honua-fire verify",
    "honua-fire replay",
    "honua-fire compare",
    "honua-fire summarize-suite",
)

WORKSTATION_PATH_RE = re.compile(
    r"(/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+|[A-Za-z]:\\Users\\|/mnt/c/|/var/folders/)",
    re.IGNORECASE,
)

AWS_ACCOUNT_ID_RE = re.compile(r"\b\d{12}\b")

PROPRIETARY_VENDOR_RE = re.compile(
    r"\b(maxar|planet\s*labs|nearmap|esri|arcgis|vexcel|eagleview|blacksky|capella|iceye|spire)\b",
    re.IGNORECASE,
)

PROHIBITION_CONTEXT_RE = re.compile(
    r"\b(exclude|excluding|prohibit|prohibited|forbid|forbidden|never|ban|banned|reject|commercial-restricted|do not)\b",
    re.IGNORECASE,
)

INSTALL_OR_RECOMMEND_RE = re.compile(
    r"\b(pip\s+install|uv\s+add|uv\s+pip\s+install|import\s+pyretechnics|recommended|use\s+pyretechnics)\b",
    re.IGNORECASE,
)


def _all_skill_files() -> list[Path]:
    return sorted(p for p in SKILLS_DIR.rglob("*") if p.is_file())


def _parse_frontmatter(skill_md: Path) -> tuple[dict[str, object], str]:
    text = skill_md.read_text(encoding="utf-8")
    assert text.startswith("---\n"), f"{skill_md} must start with YAML frontmatter"
    end = text.find("\n---\n", 4)
    assert end != -1, f"{skill_md} missing closing YAML frontmatter delimiter"
    raw_fm = text[4:end]
    parsed = yaml.safe_load(raw_fm)
    assert isinstance(parsed, dict), f"{skill_md} frontmatter must parse as a YAML mapping"
    body = text[end + 5 :]
    return parsed, body


def test_expected_skill_files_exist() -> None:
    assert (SKILLS_DIR / "README.md").is_file(), "skills/README.md must exist"
    for skill_name in EXPECTED_SKILLS:
        skill_dir = SKILLS_DIR / skill_name
        assert (skill_dir / "SKILL.md").is_file(), f"Missing SKILL.md for {skill_name}"
        assert (skill_dir / "agents" / "openai.yaml").is_file(), (
            f"Missing agents/openai.yaml for {skill_name}"
        )


def test_skill_frontmatter_and_openai_manifests() -> None:
    for skill_name in EXPECTED_SKILLS:
        skill_md = SKILLS_DIR / skill_name / "SKILL.md"
        fm, body = _parse_frontmatter(skill_md)

        assert fm.get("name") == skill_name, f"Frontmatter name mismatch in {skill_md}"
        description = fm.get("description")
        assert isinstance(description, str) and description.startswith("Use when "), (
            f"{skill_md} description must start with 'Use when '"
        )
        assert len(description) >= 40, f"{skill_md} description is too brief"

        # Required top-level sections
        assert re.search(r"^#\s+\S+", body, re.MULTILINE), f"{skill_md} missing H1 title"
        assert "## 1." in body, f"{skill_md} missing numbered workflow section '## 1.'"
        assert "## Anti-patterns" in body, f"{skill_md} missing '## Anti-patterns' section"
        anti_idx = body.index("## Anti-patterns")
        anti_bullets = re.findall(r"^- ", body[anti_idx:], re.MULTILINE)
        assert len(anti_bullets) >= 5, (
            f"{skill_md} Anti-patterns section should contain at least 5 concrete bullets"
        )

        # OpenAI/Codex manifest
        manifest_path = SKILLS_DIR / skill_name / "agents" / "openai.yaml"
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        assert isinstance(manifest, dict) and isinstance(manifest.get("interface"), dict)
        iface = manifest["interface"]
        for key in ("display_name", "short_description", "default_prompt"):
            assert isinstance(iface.get(key), str) and iface[key].strip(), (
                f"{manifest_path} missing interface.{key}"
            )


def test_skills_readme_covers_all_runtimes_and_skills() -> None:
    readme = (SKILLS_DIR / "README.md").read_text(encoding="utf-8")
    assert "Apache-2.0" in readme
    for skill_name in EXPECTED_SKILLS:
        assert skill_name in readme, f"skills/README.md missing skill {skill_name}"
    for runtime in ("Antigravity", "Claude Code", "Codex", "NVIDIA NeMo Agent Toolkit"):
        assert runtime in readme, f"skills/README.md missing registration guide for {runtime}"
    assert "tests/test_skills_lint.py" in readme


def test_zero_workstation_paths_and_zero_aws_account_ids() -> None:
    files = _all_skill_files()
    assert len(files) >= 7
    for path in files:
        content = path.read_text(encoding="utf-8")
        path_match = WORKSTATION_PATH_RE.search(content)
        assert path_match is None, f"Workstation path {path_match.group(0)!r} found in {path}"
        acct_match = AWS_ACCOUNT_ID_RE.search(content)
        assert acct_match is None, f"12-digit AWS account-like ID {acct_match.group(0)!r} in {path}"


def test_zero_proprietary_vendors_and_no_blocked_library_recommendations() -> None:
    for path in _all_skill_files():
        content = path.read_text(encoding="utf-8")
        vendor_match = PROPRIETARY_VENDOR_RE.search(content)
        assert vendor_match is None, (
            f"Proprietary vendor term {vendor_match.group(0)!r} found in {path}"
        )

        for lineno, line in enumerate(content.splitlines(), start=1):
            lowered = line.lower()
            for pkg in BLOCKED_PACKAGES:
                if pkg in lowered:
                    assert INSTALL_OR_RECOMMEND_RE.search(line) is None, (
                        f"Blocked package {pkg!r} recommended/installed at {path}:{lineno}"
                    )
                    assert PROHIBITION_CONTEXT_RE.search(line) is not None, (
                        f"Blocked package {pkg!r} mentioned without explicit prohibition "
                        f"at {path}:{lineno}: {line!r}"
                    )


def test_audit_skill_aligns_with_plan_v4_cli_levels_and_claim_states() -> None:
    audit_text = (SKILLS_DIR / "honua-fire-audit" / "SKILL.md").read_text(encoding="utf-8")

    # Exact Plan v4 CLI workflow commands
    for cmd in PLAN_V4_AUDIT_CLI_COMMANDS:
        assert cmd in audit_text, f"honua-fire-audit missing Plan v4 CLI command: {cmd}"

    # Exact L1-L5 short labels and EvidenceLevel enum names
    for short_level in ("L1", "L2", "L3", "L4", "L5"):
        assert short_level in audit_text, f"honua-fire-audit missing level {short_level}"
    for level in EvidenceLevel:
        assert level.value in audit_text, f"honua-fire-audit missing EvidenceLevel {level.value}"

    # Exact ClaimState enum names
    for state in ClaimState:
        assert state.value in audit_text, f"honua-fire-audit missing ClaimState {state.value}"

    # Exact CheckStatus enum names
    for status in CheckStatus:
        assert status.value in audit_text, f"honua-fire-audit missing CheckStatus {status.value}"

    # Exact AvailabilityMode values
    for mode in AvailabilityMode:
        assert mode.value in audit_text, f"honua-fire-audit missing AvailabilityMode {mode.value}"

    # Core audit guardrails
    for token in (
        "claims.json",
        "INTACT",
        "LABEL_LEAKAGE_DETECTED",
        "EvaluationContract",
        "FOR",
        "FNR",
        "What this does not show",
    ):
        assert token in audit_text, f"honua-fire-audit missing required guardrail token: {token}"


def test_discover_skill_aligns_with_plan_v4_regional_and_forecast_guardrails() -> None:
    discover_text = (SKILLS_DIR / "honua-fire-discover" / "SKILL.md").read_text(encoding="utf-8")

    for required in (
        "honua-fire discover",
        "GeoJSON",
        "GeoParquet",
        "Paradise",
        "Lahaina",
        "Maui",
        "HRRR",
        "GFS",
        "LANDFIRE",
        "Experimental scenario — no observed outcome",
        ClaimState.FORECAST_NO_TRUTH.value,
        ClaimState.INSUFFICIENT_EVIDENCE.value,
        "/vsi*",
    ):
        assert required in discover_text, (
            f"honua-fire-discover missing required requirement: {required}"
        )

    for mode in AvailabilityMode:
        assert mode.value in discover_text, (
            f"honua-fire-discover missing AvailabilityMode {mode.value}"
        )


def test_author_study_skill_aligns_with_plan_v4_onboarding_guardrails() -> None:
    author_text = (SKILLS_DIR / "honua-fire-author-study" / "SKILL.md").read_text(encoding="utf-8")

    for required in (
        "EvaluationContract",
        "PERMISSIVE_OPEN_LICENSES",
        "assert_open_license",
        "assert_software_licenses",
        "pyretechnics",
        "pyrothermel",
        "`fit`",
        "`calibrate`",
        "`predict`",
        "`decide`",
        "clean control",
        "LABEL_LEAKAGE_DETECTED",
        "pickle",
        "SSRF",
        "safe_extract_zip",
        "/vsi*",
    ):
        assert required in author_text, (
            f"honua-fire-author-study missing required onboarding requirement: {required}"
        )


def test_skills_encode_all_twelve_concrete_research_pitfalls() -> None:
    combined = "\n".join(
        (SKILLS_DIR / name / "SKILL.md").read_text(encoding="utf-8") for name in EXPECTED_SKILLS
    )
    required_pitfall_markers: dict[str, tuple[str, ...]] = {
        "1_mosquito_calibration_leakage": ("Mosquito", "auto_clear", "LABEL_LEAKAGE_DETECTED"),
        "2_weak_unmatched_comparators": ("GridMET", "HRRR", "1 km blurred deterministic"),
        "3_future_year_and_single_fire_fold": (
            "source_year",
            "Camp-2018",
            "min_prior_incidents",
        ),
        "4_statistical_wording_and_n2": ("INCONCLUSIVE", "Eaton", "Palisades"),
        "5_subgroup_interaction_contradiction": ("interaction test", "5/12"),
        "6_prose_drift_and_codenames": ("Arm D", "Attack F", "External Adversarial Review"),
        "7_physics_unit_stencil_and_area": ("mph", "m/s", "LANDFIRE CH / 10", "8.69x"),
        "8_radiometry_netcdf_and_sensors": (
            "earthsearch:boa_offset_applied",
            "GDAL_NETCDF_BOTTOMUP=NO",
            "PPEC1",
            "BVRC1",
            "MBUC1",
        ),
        "9_broken_placebos": ("whole-day trajectory-preserving", "hourly-fallback", "180 deg"),
        "10_metric_and_denominator_swaps": ("FOR", "FNR", "equal-episode", "None"),
        "11_missing_inputs_license_and_badges": ("data/causal_chips/", "pyretechnics", "VL-*"),
        "12_self_certification_and_cohort_reuse": (
            "ALL PASS",
            "L5_INDEPENDENT_REPLICATION",
            "39-fire",
        ),
    }

    for pitfall_id, markers in required_pitfall_markers.items():
        for marker in markers:
            assert marker in combined, (
                f"Skills missing anti-pitfall guardrail {pitfall_id} marker {marker!r}"
            )
