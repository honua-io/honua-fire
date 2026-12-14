"""Tests for M0 core contracts, governance, security netguard, and offline E1-E6 inventory."""

from __future__ import annotations

import json
import os
import socket
import stat
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from click.testing import CliRunner
from pydantic import ValidationError

from honua_fire.cli import main as cli_main
from honua_fire.contracts import (
    ApplicabilityEntry,
    ApplicabilityMatrix,
    AvailabilityMode,
    CheckFamily,
    CheckResult,
    CheckSeverity,
    CheckStatus,
    ClaimState,
    ContractMismatchError,
    DecisionContract,
    EvaluationContract,
    EvidenceLevel,
    InferenceContract,
    MetricDirection,
    PopulationContract,
    StudyStatus,
    TimeAndGeographyContract,
    ValidityContract,
    default_applicability_matrix,
)
from honua_fire.governance import (
    PERMISSIVE_OPEN_LICENSES,
    LicenseViolationError,
    TemporalCutoffError,
    assert_open_license,
    assert_software_licenses,
    assert_temporal_cutoff,
    audit_nodata_target_leakage,
    audit_software_licenses,
    audit_stuck_sensors,
    inspect_bundled_wheel_components,
)
from honua_fire.inventory import (
    assert_no_workstation_paths,
    build_california_inventory,
    resolve_archive_root,
    write_inventory,
)
from honua_fire.security.netguard import (
    NetworkPolicyError,
    UnsafeArchiveError,
    UnsafeSerializationError,
    _NoRedirectHandler,
    assert_no_vsi_path,
    assert_safe_data_file,
    load_safe_yaml,
    safe_extract_zip,
    safe_https_get,
    validate_url,
)

_FIRE_ARCHIVE_ENV = os.environ.get("FIRE_ARCHIVE", "").strip()
REAL_ARCHIVE_ROOT = Path(_FIRE_ARCHIVE_ENV) if _FIRE_ARCHIVE_ENV else None


def _sample_contract(
    *,
    comparator_id: str = "legacy_320m_clay",
    cutoff: str = "retrospective_clear_scene",
    candidate_features: dict[str, object] | None = None,
) -> EvaluationContract:
    return EvaluationContract(
        contract_id="e1.retro.n38.v1",
        study_id="E1",
        population=PopulationContract(
            task="damage_triage",
            endpoint="destroyed_binary",
            label_version="dins_2025_v1",
            ordered_unit_ids=("id_1", "id_2", "id_3"),
            truth_hash="abc123",
            eligible_roster=("Camp", "Dixie", "Mosquito"),
            exclusions={"2018_camp_as_target": "no_prior_year_training"},
            missing_data_rules="retain_unscored_in_denominator",
            coverage_policy="report_explicit_coverage",
        ),
        time_and_geography=TimeAndGeographyContract(
            scenario="california_39fire_forward",
            prediction_origin_per_unit="post_fire_clear_scene",
            cutoff=cutoff,
            horizon="static_post_fire",
            product_vintage="s2_l2a_boa_v2",
            availability_mode=AvailabilityMode.UNKNOWN,
            folds="forward_prior_years_n38",
            incident_groups=("Camp", "Dixie", "Mosquito"),
            spatial_buffers="none",
        ),
        decision=DecisionContract(
            comparator_id=comparator_id,
            comparator_version="s3_prior_v1",
            operating_budget="top_20_percent",
            tie_rule="deterministic_id_order",
            thresholds={"top_fraction": 0.2},
            abstention_policy="none",
            fallback_policy="missing_image_score_zero",
            minimum_meaningful_effect=0.0,
        ),
        inference=InferenceContract(
            metric_version="auroc_and_destroyed_top20_v1",
            units="auroc_points",
            direction=MetricDirection.HIGHER_IS_BETTER,
            weights="equal_fire",
            aggregation="per_fire_mean",
            resampling_unit="fire",
            seed=42,
            interval_method="paired_cluster_bootstrap",
            test_family="directional",
            multiplicity_policy="none",
            minimum_independent_units=5,
        ),
        validity=ValidityContract(
            required_checks=("g1_inputs_rights_and_schema", "g3_availability_chronology_and_cutoff"),
            allowed_exceptions={},
            required_evidence_level=EvidenceLevel.L2_METRIC_REPLAY,
            study_status=StudyStatus.EXPLORATORY,
        ),
        candidate_features=candidate_features,
    )


# ---------------------------------------------------------------------------
# 1. Contracts & ApplicabilityMatrix
# ---------------------------------------------------------------------------


def test_evaluation_contract_immutability_and_canonical_digest() -> None:
    c1 = _sample_contract(candidate_features={"model": "clay_4x", "dim": 1024})
    c2 = _sample_contract(candidate_features={"model": "hgbc_7band", "dim": 21})

    # Immutable: mutation raises ValidationError.
    with pytest.raises(ValidationError):
        c1.study_id = "E2"  # type: ignore[misc]

    # Shared comparison digest excludes candidate_features.
    assert c1.sha256() == c2.sha256()
    assert c1.candidate_features_sha256() != c2.candidate_features_sha256()
    c1.assert_comparable(c2)

    # Different comparator or cutoff must refuse comparison with field-level diff.
    c3 = _sample_contract(comparator_id="hgbc_boa_7band", cutoff="day+7")
    assert c1.sha256() != c3.sha256()
    with pytest.raises(ContractMismatchError) as exc_info:
        c1.assert_comparable(c3)
    assert "decision.comparator_id" in exc_info.value.differences
    assert "time_and_geography.cutoff" in exc_info.value.differences


def test_enums_and_evidence_level_ordering() -> None:
    levels = [
        EvidenceLevel.L1_INTEGRITY,
        EvidenceLevel.L2_METRIC_REPLAY,
        EvidenceLevel.L3_MODEL_REPLAY,
        EvidenceLevel.L4_PIPELINE_REPLAY,
        EvidenceLevel.L5_INDEPENDENT_REPLICATION,
    ]
    assert [lvl.rank for lvl in levels] == [1, 2, 3, 4, 5]
    assert EvidenceLevel.L3_MODEL_REPLAY.meets(EvidenceLevel.L2_METRIC_REPLAY)
    assert not EvidenceLevel.L2_METRIC_REPLAY.meets(EvidenceLevel.L3_MODEL_REPLAY)
    assert {s.value for s in CheckStatus} == {"PASS", "FAIL", "NOT_RUN", "NOT_APPLICABLE"}
    assert {s.value for s in ClaimState} == {
        "INVALID_EVALUATION",
        "FORECAST_NO_TRUTH",
        "INSUFFICIENT_EVIDENCE",
        "PRACTICALLY_EQUIVALENT",
        "SUPERIOR",
        "INFERIOR",
        "INCONCLUSIVE",
    }
    assert {m.value for m in AvailabilityMode} == {
        "archive_verified",
        "modelled_latency",
        "unknown",
    }


def test_applicability_matrix_blocks_missing_required_but_not_nonapplicable_physics() -> None:
    matrix = default_applicability_matrix("damage_triage")
    # Omitting reason on NOT_RUN / NOT_APPLICABLE raises ValidationError.
    with pytest.raises(ValidationError):
        CheckResult(
            check_id="g1_inputs_rights_and_schema",
            family=CheckFamily.G1_INPUTS,
            status=CheckStatus.NOT_RUN,
            reason="",
        )

    # All required checks PASS; physics check is NOT_APPLICABLE -> must PASS.
    passing_results = [
        CheckResult(check_id=cid, family=CheckFamily.G1_INPUTS, status=CheckStatus.PASS)
        for cid in sorted(matrix.required_check_ids())
    ] + [
        CheckResult(
            check_id="g2_physics_rothermel_and_grid",
            family=CheckFamily.G2_PHYSICS,
            status=CheckStatus.NOT_APPLICABLE,
            reason="Tabular damage triage has no physical spread solver.",
        )
    ]
    eval_ok = matrix.evaluate(passing_results)
    assert eval_ok.passed is True
    assert "g2_physics_rothermel_and_grid" in eval_ok.not_applicable_checks

    # Missing a required check blocks.
    eval_missing = matrix.evaluate(passing_results[1:])
    assert eval_missing.passed is False
    assert len(eval_missing.missing_required) == 1

    # Advisory WARNING failure does not block required pass.
    custom_matrix = ApplicabilityMatrix(
        task="custom",
        entries=(
            ApplicabilityEntry(
                check_id="req_1", family=CheckFamily.G1_INPUTS, applicable=True, required=True
            ),
            ApplicabilityEntry(
                check_id="warn_1", family=CheckFamily.G6_INTERPRETATION, applicable=True, required=False
            ),
        ),
    )
    res = custom_matrix.evaluate(
        [
            CheckResult(check_id="req_1", family=CheckFamily.G1_INPUTS, status=CheckStatus.PASS),
            CheckResult(
                check_id="warn_1",
                family=CheckFamily.G6_INTERPRETATION,
                status=CheckStatus.FAIL,
                severity=CheckSeverity.WARNING,
                reason="Diagnostic 3x area warning",
            ),
        ]
    )
    assert res.passed is True
    assert len(res.warnings) == 1


# ---------------------------------------------------------------------------
# 2. Governance: Licenses, Temporal Cutoffs, Stuck Sensors, NoData Leakage
# ---------------------------------------------------------------------------


def test_permissive_open_license_allowlist_and_rejections() -> None:
    for lic in (
        "Apache-2.0",
        "MIT",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "ISC",
        "CC0-1.0",
        "CC-BY-4.0",
        "OpenMDW-1.1",
        "MPL-2.0",
        "ODC-BY-1.0",
        "US Public Domain",
        "Apache-2.0 OR GPL-3.0",  # Dual-licensed with permissive OR branch
        "MIT AND BSD-3-Clause",
    ):
        assert assert_open_license(lic, asset_name="ok_asset")

    assert {"Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause", "ISC", "CC0-1.0", "OpenMDW-1.1", "MPL-2.0", "ODC-BY-1.0", "US-Public-Domain"}.issubset(
        PERMISSIVE_OPEN_LICENSES
    )

    for bad in (
        "CC-BY-NC-4.0",
        "CC-BY-SA-4.0",
        "CC-BY-ND-4.0",
        "CC-BY-NC-SA-4.0",
        "GPL-3.0",
        "AGPL-3.0-only",
        "LGPL-2.1",
        "noncommercial",
        "Commercial",
        "Proprietary",
        "Custom License",
        "Unknown",
        "",
        None,
        "MIT AND GPL-3.0",
    ):
        with pytest.raises(LicenseViolationError):
            assert_open_license(bad, asset_name="bad_asset")


def test_assert_software_licenses_passes_venv_and_blocks_pyretechnics_and_gpl() -> None:
    audited = assert_software_licenses()
    names = {row["package"].lower() for row in audited}
    assert "honua-fire" in names
    assert "pyretechnics" not in names

    with pytest.raises(LicenseViolationError, match="pyretechnics"):
        assert_software_licenses([("pyretechnics", "MIT")])

    with pytest.raises(LicenseViolationError, match="GPL-3.0"):
        assert_software_licenses([("forbidden-copyleft", "GPL-3.0")])

    with pytest.raises(LicenseViolationError):
        assert_software_licenses([("mystery-pkg", None)])


def test_software_license_audit_separates_package_metadata_from_bundled_wheel_components(
    tmp_path: Path,
) -> None:
    """Finding 9: permissive wheel metadata (BSD-3-Clause) must not hide LGPL bundled components."""
    from email.message import Message
    from importlib.metadata import distribution as get_distribution

    class _MockPackagePath:
        def __init__(self, rel: str, disk_path: Path) -> None:
            self._rel = rel
            self._disk_path = disk_path

        def __str__(self) -> str:
            return self._rel

        def locate(self) -> Path:
            return self._disk_path

    class _MockDistribution:
        def __init__(self, name: str, metadata: Message, files: list[_MockPackagePath]) -> None:
            self.name = name
            self.metadata = metadata
            self.files = files

    # 1. Mock wheel: permissive BSD-3-Clause metadata + bundled LGPL-2.1-or-later shared library.
    bad_root = tmp_path / "mock_lgpl_wheel"
    lic_file = bad_root / "mockpkg-1.0.dist-info" / "LICENSE.txt"
    so_file = bad_root / "mockpkg.libs" / "libquadmath-mock.so.0.0.0"
    lic_file.parent.mkdir(parents=True)
    so_file.parent.mkdir(parents=True)
    lic_file.write_text(
        "MockPkg is BSD-3-Clause.\n\n"
        "----\n"
        "Name: libquadmath\n"
        "Files: mockpkg.libs/libquadmath*.so\n"
        "License: LGPL-2.1-or-later\n",
        encoding="utf-8",
    )
    so_file.write_bytes(b"\x7fELFmock")

    bad_meta = Message()
    bad_meta["Name"] = "mockpkg"
    bad_meta["License-Expression"] = "BSD-3-Clause"
    bad_dist = _MockDistribution(
        "mockpkg",
        bad_meta,
        [
            _MockPackagePath("mockpkg-1.0.dist-info/LICENSE.txt", lic_file),
            _MockPackagePath("mockpkg.libs/libquadmath-mock.so.0.0.0", so_file),
        ],
    )

    rows = assert_software_licenses([bad_dist])
    assert len(rows) == 1
    row = rows[0]
    assert row["package"] == "mockpkg"
    assert row["license"] == "BSD-3-Clause"
    assert row["metadata_ok"] is True
    assert row["bundled_components_checked"] is True
    assert row["bundled_components_ok"] is False
    assert row["compliance_scope"] == "metadata_permissive_bundled_component_findings"
    assert row["bundled_shared_libraries"] == ["mockpkg.libs/libquadmath-mock.so.0.0.0"]
    assert len(row["bundled_component_findings"]) == 1
    finding = row["bundled_component_findings"][0]
    assert finding["component"] == "libquadmath"
    assert finding["license"] == "LGPL-2.1-or-later"
    assert finding["matched_files"] == ["mockpkg.libs/libquadmath-mock.so.0.0.0"]
    assert finding["permissive"] is False

    # Strict bundled component enforcement must fail closed on the LGPL component.
    with pytest.raises(LicenseViolationError, match="LGPL-2.1-or-later"):
        assert_software_licenses([bad_dist], strict_bundled_components=True)

    summary = audit_software_licenses([bad_dist])
    assert summary["metadata_ok"] is True
    assert summary["bundled_components_ok"] is False
    assert summary["packages_with_bundled_findings"] == ["mockpkg"]

    # 2. Matched clean mock wheel: permissive BSD-3-Clause metadata + permissive MIT bundled notice.
    clean_root = tmp_path / "mock_clean_wheel"
    clean_lic = clean_root / "cleanpkg-1.0.dist-info" / "LICENSE.txt"
    clean_lic.parent.mkdir(parents=True)
    clean_lic.write_text(
        "CleanPkg is BSD-3-Clause.\n\n"
        "----\n"
        "Name: helperlib\n"
        "Files: cleanpkg.libs/libhelper*.so\n"
        "License: MIT\n",
        encoding="utf-8",
    )
    clean_meta = Message()
    clean_meta["Name"] = "cleanpkg"
    clean_meta["License-Expression"] = "BSD-3-Clause"
    clean_dist = _MockDistribution(
        "cleanpkg",
        clean_meta,
        [_MockPackagePath("cleanpkg-1.0.dist-info/LICENSE.txt", clean_lic)],
    )
    clean_rows = assert_software_licenses([clean_dist], strict_bundled_components=True)
    assert clean_rows[0]["metadata_ok"] is True
    assert clean_rows[0]["bundled_components_ok"] is True
    assert clean_rows[0]["bundled_component_findings"] == []
    assert clean_rows[0]["compliance_scope"] == "metadata_and_bundled_components_permissive"

    # 3. Real installed SciPy wheel must transparently surface libquadmath LGPL-2.1-or-later.
    scipy_dist = get_distribution("scipy")
    scipy_bundled = inspect_bundled_wheel_components(scipy_dist)
    assert scipy_bundled["bundled_components_checked"] is True
    assert scipy_bundled["bundled_components_ok"] is False
    assert any(
        f["component"] == "libquadmath" and "LGPL-2.1" in f["license"]
        for f in scipy_bundled["bundled_component_findings"]
    )


def test_strict_bundled_component_audit_fails_closed_on_missing_or_incomplete_inventory(
    tmp_path: Path,
) -> None:
    """Astra Finding 9: missing file inventory or incomplete notices must be UNKNOWN and fail strict mode."""
    from email.message import Message
    from types import SimpleNamespace

    class _MockPackagePath:
        def __init__(self, rel: str, disk_path: Path) -> None:
            self._rel = rel
            self._disk_path = disk_path

        def __str__(self) -> str:
            return self._rel

        def locate(self) -> Path:
            return self._disk_path

    # (a) Metadata-only MIT distribution with files=None and no notice.
    meta_only = SimpleNamespace(
        metadata={"Name": "example", "License-Expression": "MIT"},
        files=None,
    )
    inspected = inspect_bundled_wheel_components(meta_only)
    assert inspected["bundled_components_checked"] is False
    assert inspected["bundled_components_ok"] is None
    assert inspected["inventory_missing_reason"] == "missing_file_inventory"

    rows = assert_software_licenses([meta_only])
    assert len(rows) == 1
    assert rows[0]["metadata_ok"] is True
    assert rows[0]["bundled_components_checked"] is False
    assert rows[0]["bundled_components_ok"] is None
    assert rows[0]["compliance_scope"] == "metadata_only_component_inventory_missing"

    summary = audit_software_licenses([meta_only])
    assert summary["metadata_ok"] is True
    assert summary["bundled_components_ok"] is False
    assert summary["packages_missing_component_inventory"] == ["example"]

    with pytest.raises(LicenseViolationError, match="missing_file_inventory"):
        assert_software_licenses([meta_only], strict_bundled_components=True)

    # (b1) Empty file inventory (files=[]) also fails strict mode.
    empty_files_dist = SimpleNamespace(
        metadata={"Name": "empty-files", "License-Expression": "MIT"},
        files=[],
    )
    empty_row = assert_software_licenses([empty_files_dist])[0]
    assert empty_row["bundled_components_checked"] is False
    assert empty_row["bundled_components_ok"] is None
    assert empty_row["compliance_scope"] == "metadata_only_component_inventory_missing"
    with pytest.raises(LicenseViolationError, match="missing_file_inventory"):
        assert_software_licenses([empty_files_dist], strict_bundled_components=True)

    # (b2) Incomplete notice: bundled shared library not covered by any license notice stanza.
    inc_root = tmp_path / "incomplete_notice"
    inc_lic = inc_root / "incpkg-1.0.dist-info" / "LICENSE.txt"
    inc_so = inc_root / "incpkg.libs" / "libmystery-1234.so.1"
    inc_lic.parent.mkdir(parents=True)
    inc_so.parent.mkdir(parents=True)
    inc_lic.write_text("IncPkg is released under the MIT license.\n", encoding="utf-8")
    inc_so.write_bytes(b"\x7fELFmystery")
    inc_meta = Message()
    inc_meta["Name"] = "incpkg"
    inc_meta["License-Expression"] = "MIT"
    inc_dist = SimpleNamespace(
        name="incpkg",
        metadata=inc_meta,
        files=[
            _MockPackagePath("incpkg-1.0.dist-info/LICENSE.txt", inc_lic),
            _MockPackagePath("incpkg.libs/libmystery-1234.so.1", inc_so),
        ],
    )
    inc_row = assert_software_licenses([inc_dist])[0]
    assert inc_row["bundled_components_checked"] is False
    assert inc_row["bundled_components_ok"] is None
    assert inc_row["compliance_scope"] == "metadata_only_component_inventory_missing"
    assert inc_row["unattributed_shared_libraries"] == ["incpkg.libs/libmystery-1234.so.1"]
    with pytest.raises(LicenseViolationError, match="unattributed_bundled_shared_libraries"):
        assert_software_licenses([inc_dist], strict_bundled_components=True)

    # (b3) Unreadable notice file listed in dist.files also fails strict mode.
    missing_lic_dist = SimpleNamespace(
        name="unreadablepkg",
        metadata=inc_meta,
        files=[
            _MockPackagePath("unreadablepkg-1.0.dist-info/LICENSE.txt", tmp_path / "does_not_exist.txt"),
        ],
    )
    with pytest.raises(LicenseViolationError, match="unreadable_notice_files"):
        assert_software_licenses([missing_lic_dist], strict_bundled_components=True)

    # (b4) Complete notice covering bundled shared library with permissive license passes strict mode.
    ok_root = tmp_path / "complete_notice"
    ok_lic = ok_root / "okpkg-1.0.dist-info" / "LICENSE.txt"
    ok_so = ok_root / "okpkg.libs" / "libhelper-1.so"
    ok_lic.parent.mkdir(parents=True)
    ok_so.parent.mkdir(parents=True)
    ok_lic.write_text(
        "OkPkg is BSD-3-Clause.\n\n"
        "----\n"
        "Name: helperlib\n"
        "Files: okpkg.libs/libhelper*.so\n"
        "License: MIT\n",
        encoding="utf-8",
    )
    ok_so.write_bytes(b"\x7fELFok")
    ok_meta = Message()
    ok_meta["Name"] = "okpkg"
    ok_meta["License-Expression"] = "BSD-3-Clause"
    ok_dist = SimpleNamespace(
        name="okpkg",
        metadata=ok_meta,
        files=[
            _MockPackagePath("okpkg-1.0.dist-info/LICENSE.txt", ok_lic),
            _MockPackagePath("okpkg.libs/libhelper-1.so", ok_so),
        ],
    )
    ok_rows = assert_software_licenses([ok_dist], strict_bundled_components=True)
    assert ok_rows[0]["bundled_components_checked"] is True
    assert ok_rows[0]["bundled_components_ok"] is True
    assert ok_rows[0]["compliance_scope"] == "metadata_and_bundled_components_permissive"

    # (c) Permissive package metadata + LGPL bundled component matched by basename pattern (GEOS style).
    geos_root = tmp_path / "mock_geos_wheel"
    geos_lic = geos_root / "geopkg-1.0.dist-info" / "licenses" / "LICENSE_GEOS"
    geos_so = geos_root / "geopkg.libs" / "libgeos-deadbeef.so.3.14.1"
    geos_lic.parent.mkdir(parents=True)
    geos_so.parent.mkdir(parents=True)
    geos_lic.write_text(
        "Name: Geometry Engine Open Source (GEOS)\n"
        "Files: libgeos-*.so.*, libgeos_c-*.so.*\n"
        "License: LGPLv2.1\n",
        encoding="utf-8",
    )
    geos_so.write_bytes(b"\x7fELFgeos")
    geos_meta = Message()
    geos_meta["Name"] = "geopkg"
    geos_meta["License-Expression"] = "BSD-3-Clause"
    geos_dist = SimpleNamespace(
        name="geopkg",
        metadata=geos_meta,
        files=[
            _MockPackagePath("geopkg-1.0.dist-info/licenses/LICENSE_GEOS", geos_lic),
            _MockPackagePath("geopkg.libs/libgeos-deadbeef.so.3.14.1", geos_so),
        ],
    )
    geos_row = assert_software_licenses([geos_dist])[0]
    assert geos_row["bundled_components_checked"] is True
    assert geos_row["bundled_components_ok"] is False
    assert geos_row["bundled_component_findings"][0]["matched_files"] == [
        "geopkg.libs/libgeos-deadbeef.so.3.14.1"
    ]
    with pytest.raises(LicenseViolationError, match="LGPLv2.1"):
        assert_software_licenses([geos_dist], strict_bundled_components=True)


def test_pyproject_and_uv_lock_exclude_unused_firebench_extra() -> None:
    """Unused optional firebench extra (which pulled geopandas/shapely/LGPL GEOS) must remain removed."""
    import tomllib

    repo_root = Path(__file__).resolve().parents[1]
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    extras = pyproject.get("project", {}).get("optional-dependencies", {})
    assert "firebench" not in extras

    lock = tomllib.loads((repo_root / "uv.lock").read_text(encoding="utf-8"))
    locked_names = {str(pkg["name"]).lower() for pkg in lock.get("package", [])}
    assert not ({"firebench", "geopandas", "shapely"} & locked_names)


def test_temporal_cutoff_rules_for_observations_and_forecasts() -> None:
    # Timely observation passes.
    res_obs = assert_temporal_cutoff(
        "2025-01-10T12:00:00Z",
        "2025-01-10T12:00:00Z",
        availability_time="2025-01-10T11:55:00Z",
        source_name="raws_obs",
    )
    assert res_obs["passed"] is True

    # Future observation fails.
    with pytest.raises(TemporalCutoffError):
        assert_temporal_cutoff("2025-01-10T13:00:00Z", "2025-01-10T12:00:00Z")

    # Timely forecast valid AFTER cutoff passes when issued & available before cutoff.
    res_fcst = assert_temporal_cutoff(
        "2025-01-10T13:00:00Z",
        "2025-01-10T12:00:00Z",
        is_forecast=True,
        issue_time="2025-01-10T11:00:00Z",
        availability_time="2025-01-10T11:45:00Z",
        source_name="hrrr_f01",
    )
    assert res_fcst["passed"] is True

    # Forecast with delayed availability or late issue_time fails.
    with pytest.raises(TemporalCutoffError):
        assert_temporal_cutoff(
            "2025-01-10T13:00:00Z",
            "2025-01-10T12:00:00Z",
            is_forecast=True,
            issue_time="2025-01-10T11:00:00Z",
            availability_time="2025-01-10T12:15:00Z",
        )
    with pytest.raises(TemporalCutoffError):
        assert_temporal_cutoff(
            "2025-01-10T13:00:00Z",
            "2025-01-10T12:00:00Z",
            is_forecast=True,
            issue_time=None,
        )
    # Naive timestamp rejected.
    with pytest.raises(TemporalCutoffError):
        assert_temporal_cutoff("2025-01-10T11:00:00", "2025-01-10T12:00:00Z")
    # Unknown availability mode blocked when operational claim required.
    with pytest.raises(TemporalCutoffError):
        assert_temporal_cutoff(
            "2025-01-10T11:00:00Z",
            "2025-01-10T12:00:00Z",
            availability_mode=AvailabilityMode.UNKNOWN,
            require_operational=True,
        )


def test_audit_stuck_sensors_and_nodata_target_leakage() -> None:
    times = pd.date_range("2024-07-01", periods=40, freq="h", tz="UTC")
    df_sensors = pd.DataFrame(
        {
            "station_id": ["GOOD1"] * 40 + ["PPEC1"] * 40 + ["BVRC1"] * 40,
            "timestamp": list(times) * 3,
            "dfmc": (
                list(np.linspace(6.0, 12.0, 40))
                + [0.0] * 40  # Stuck zero
                + ([8.0] * 20 + [85.0] + [8.2] * 19)  # Implausible spike
            ),
        }
    )
    sensor_audit = audit_stuck_sensors(df_sensors)
    assert sensor_audit["passed"] is False
    assert "PPEC1" in sensor_audit["stuck_stations"]
    assert "BVRC1" in sensor_audit["spike_stations"]
    assert "GOOD1" not in sensor_audit["flagged_stations"]

    rng = np.random.default_rng(7)
    n = 200
    y = np.array([0] * 100 + [1] * 100)
    clean_feat = rng.normal(size=n)
    clean_feat[rng.choice(n, size=10, replace=False)] = np.nan
    leaking_feat = rng.normal(size=n)
    leaking_feat[y == 1] = np.where(rng.random(100) < 0.60, -9999.0, leaking_feat[y == 1])

    nodata_audit = audit_nodata_target_leakage(
        pd.DataFrame({"clean": clean_feat, "leaky": leaking_feat, "destroyed": y}),
        feature_cols=["clean", "leaky"],
        target_col="destroyed",
        nodata_values=[-9999.0],
    )
    assert nodata_audit["passed"] is False
    assert nodata_audit["leaking_features"] == ["leaky"]


# ---------------------------------------------------------------------------
# 3. Security: Netguard, Zip Extraction, No-Pickle
# ---------------------------------------------------------------------------


def test_netguard_url_vsi_ssrf_imds_and_redirect_blocking() -> None:
    ok_url = "https://earth-search.aws.element84.com/v1/search"
    assert validate_url(ok_url) == ok_url

    for bad_url in (
        "http://earth-search.aws.element84.com/v1/search",
        "s3://noaa-hrrr-bdp-pds/file.grib2",
        "file:///etc/passwd",
        "/vsicurl/https://earth-search.aws.element84.com/x.tif",
        "/vsis3/bucket/key.tif",
        "https://169.254.169.254/latest/meta-data/",
        "https://127.0.0.1/admin",
        "https://10.0.0.5/internal",
        "https://192.168.1.10/secret",
        "https://localhost/test",
        "https://metadata.google.internal/computeMetadata/v1/",
        "https://user:pass@earth-search.aws.element84.com/v1/search",
        "https://evil.example.com/payload",
    ):
        with pytest.raises(NetworkPolicyError):
            validate_url(bad_url)

    with pytest.raises(NetworkPolicyError):
        assert_no_vsi_path("/vsizip/bundle.zip/file.tif")

    # Offline mode blocks safe_https_get immediately.
    with pytest.raises(NetworkPolicyError, match="offline"):
        safe_https_get(ok_url, offline=True)

    # Redirect handler strictly blocks redirects.
    handler = _NoRedirectHandler()
    with pytest.raises(NetworkPolicyError, match="redirect"):
        handler.redirect_request(None, None, 302, "Found", {}, "https://other.example/x")


def test_safe_extract_zip_and_no_pickle_guards(tmp_path: Path) -> None:
    # 1. Valid archive extracts cleanly.
    valid_zip = tmp_path / "valid.zip"
    with zipfile.ZipFile(valid_zip, "w") as zf:
        zf.writestr("manifest.json", '{"ok": true}')
    out_ok = tmp_path / "out_ok"
    extracted = safe_extract_zip(valid_zip, out_ok)
    assert len(extracted) == 1
    assert json.loads(extracted[0].read_text(encoding="utf-8")) == {"ok": True}

    # 2. Path traversal rejected.
    trav_zip = tmp_path / "traversal.zip"
    with zipfile.ZipFile(trav_zip, "w") as zf:
        zf.writestr("../escape.txt", "boom")
    with pytest.raises(UnsafeArchiveError, match="traversal"):
        safe_extract_zip(trav_zip, tmp_path / "out_trav")

    # 3. Symlink entry rejected.
    sym_zip = tmp_path / "symlink.zip"
    with zipfile.ZipFile(sym_zip, "w") as zf:
        info = zipfile.ZipInfo("link.txt")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, "/etc/passwd")
    with pytest.raises(UnsafeArchiveError, match="symlink"):
        safe_extract_zip(sym_zip, tmp_path / "out_sym")

    # 4. Duplicate entry rejected.
    dup_zip = tmp_path / "dup.zip"
    with zipfile.ZipFile(dup_zip, "w") as zf:
        zf.writestr("a.json", "{}")
        with pytest.warns(UserWarning, match="Duplicate name"):
            zf.writestr("a.json", '{"tampered": true}')
    with pytest.raises(UnsafeArchiveError, match="duplicate"):
        safe_extract_zip(dup_zip, tmp_path / "out_dup")

    # 5. Expansion ratio > 50x (zip bomb) rejected.
    bomb_zip = tmp_path / "bomb.zip"
    with zipfile.ZipFile(bomb_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("zeros.txt", "0" * 500_000)
    with pytest.raises(UnsafeArchiveError, match="expansion ratio"):
        safe_extract_zip(bomb_zip, tmp_path / "out_bomb", max_expansion_ratio=50.0)

    # 6. Max total bytes cap enforced.
    big_zip = tmp_path / "big.zip"
    with zipfile.ZipFile(big_zip, "w") as zf:
        zf.writestr("data.txt", "x" * 2048)
    with pytest.raises(UnsafeArchiveError, match="exceeds limit"):
        safe_extract_zip(big_zip, tmp_path / "out_big", max_total_bytes=1024)

    # 7. Pickle file inside archive rejected.
    pkl_zip = tmp_path / "pkl.zip"
    with zipfile.ZipFile(pkl_zip, "w") as zf:
        zf.writestr("model.pkl", b"\x80\x04\x95\x05\x00\x00\x00\x00\x00\x00\x00K\x01.")
    with pytest.raises(UnsafeSerializationError):
        safe_extract_zip(pkl_zip, tmp_path / "out_pkl")

    # 8. Standalone pickle extension / magic bytes & unsafe YAML rejected.
    disguised = tmp_path / "disguised.dat"
    disguised.write_bytes(b"\x80\x04\x95\x03\x00\x00\x00\x00\x00\x00\x00N.")
    with pytest.raises(UnsafeSerializationError):
        assert_safe_data_file(disguised)

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("evil: !!python/object/apply:os.system ['echo hi']\n", encoding="utf-8")
    with pytest.raises(yaml.YAMLError):
        load_safe_yaml(bad_yaml)


# ---------------------------------------------------------------------------
# 4. Offline E1-E6 Inventory & CLI
# ---------------------------------------------------------------------------


def test_inventory_offline_synthetic_root_and_env_var(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Enforce strictly zero network calls during inventory.
    def _no_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("Network call attempted during offline inventory!")

    monkeypatch.setattr(socket, "create_connection", _no_network)

    fake_root = tmp_path / "research_v2"
    fake_root.mkdir()
    monkeypatch.setenv("FIRE_ARCHIVE", str(fake_root))
    assert resolve_archive_root(None) == fake_root.resolve()

    manifest = build_california_inventory(fake_root)
    assert set(manifest["studies"].keys()) == {"E1", "E2", "E3", "E4", "E5", "E6"}
    assert manifest["offline_mode"] is True
    assert manifest["network_calls_made"] == 0

    # E1 must explicitly flag absent causal_chips/ and omitted Clay vectors.
    e1_missing_ids = {m["artifact_id"] for m in manifest["studies"]["E1"]["missing_inputs"]}
    assert "e1_causal_chips_dir" in e1_missing_ids
    assert "e1_legacy_320m_clay_vectors" in e1_missing_ids
    assert "e1_clay_v1_5_weights_and_raw_s2" in e1_missing_ids

    # Workstation path leak guard catches absolute paths.
    with pytest.raises(ValueError, match="Workstation path"):
        assert_no_workstation_paths({"path": "/home/user/secret.parquet"})

    out_file = tmp_path / "out" / "inventory.json"
    write_inventory(manifest, out_file)
    assert out_file.is_file()
    assert str(tmp_path) not in out_file.read_text(encoding="utf-8")


def test_repo_inventory_json_has_all_studies_and_no_workstation_paths() -> None:
    repo_inv = Path(__file__).resolve().parents[1] / "runs" / "inventory.json"
    assert repo_inv.is_file()
    repo_text = repo_inv.read_text(encoding="utf-8")
    assert "/home/" not in repo_text
    assert "/Users/" not in repo_text
    inv = json.loads(repo_text)
    assert set(inv["studies"].keys()) == {"E1", "E2", "E3", "E4", "E5", "E6"}
    assert inv["summary"]["total_files_existing"] == inv["summary"]["total_files_scanned"]
    e1_missing = {m["artifact_id"] for m in inv["studies"]["E1"]["missing_inputs"]}
    assert "e1_causal_chips_dir" in e1_missing
    assert "e1_legacy_320m_clay_vectors" in e1_missing


@pytest.mark.skipif(
    REAL_ARCHIVE_ROOT is None or not REAL_ARCHIVE_ROOT.is_dir(),
    reason="FIRE_ARCHIVE env var not set to an existing local archive directory",
)
def test_inventory_against_real_archive_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert REAL_ARCHIVE_ROOT is not None
    def _no_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("Network call attempted during real archive inventory!")

    monkeypatch.setattr(socket, "create_connection", _no_network)

    out_path = tmp_path / "inventory.json"
    runner = CliRunner()
    result = runner.invoke(
        cli_main,
        [
            "inventory",
            "--root",
            str(REAL_ARCHIVE_ROOT),
            "--suite",
            "california",
            "--out",
            str(out_path),
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    cli_summary = json.loads(result.output)
    assert cli_summary["status"] == "ok"
    assert cli_summary["study_count"] == 6

    raw_text = out_path.read_text(encoding="utf-8")
    assert "/home/" not in raw_text
    assert str(REAL_ARCHIVE_ROOT) not in raw_text

    inv = json.loads(raw_text)
    assert set(inv["studies"].keys()) == {"E1", "E2", "E3", "E4", "E5", "E6"}
    assert inv["summary"]["total_files_existing"] == inv["summary"]["total_files_scanned"]

    # Verify E1 explicitly reports absent causal_chips/ and omitted legacy Clay vectors.
    e1 = inv["studies"]["E1"]
    e1_missing = {m["artifact_id"] for m in e1["missing_inputs"]}
    assert "e1_causal_chips_dir" in e1_missing
    assert "e1_legacy_320m_clay_vectors" in e1_missing
    causal_col = next(
        c for c in e1["collections"] if c["relative_dir"].endswith("data/causal_chips")
    )
    assert causal_col["exists"] is False
    assert causal_col["file_count"] == 0

    # Verify E5 includes parent ../fire_v2_task_check.py with SHA-256.
    e5_refs = {r["relative_path"]: r for r in inv["studies"]["E5"]["code_references"]}
    assert "../fire_v2_task_check.py" in e5_refs
    assert e5_refs["../fire_v2_task_check.py"]["exists"] is True
    assert len(e5_refs["../fire_v2_task_check.py"]["sha256"]) == 64
