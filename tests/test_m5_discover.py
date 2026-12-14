"""Tests for M5 regional data discovery (Paradise CA vs Lahaina Maui, overlays, netguard)."""

from __future__ import annotations

import json
import socket
import struct
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from honua_fire.catalog import (
    EXPERIMENTAL_SCENARIO_BANNER,
    LAHAINA_MAUI_BBOX,
    PARADISE_CA_BBOX,
    OfflineCatalogSnapshot,
    OverlaySecurityError,
    SnapshotResourceObservation,
    compare_regions,
    discover_aoi,
    get_approved_catalog_hosts,
    get_builtin_snapshots,
    get_snapshot_by_id,
    load_registry,
    validate_live_probe_url,
    validate_local_overlay,
)
from honua_fire.contracts import AvailabilityMode, ClaimState, EvidenceLevel
from honua_fire.governance import LicenseViolationError, TemporalCutoffError, assert_open_license
from honua_fire.security.netguard import NetworkPolicyError, UnsafeSerializationError


@pytest.fixture(autouse=True)
def _forbid_real_network_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guarantee zero real network calls occur anywhere in M5 tests."""

    def _blocked_connect(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Real network socket access is strictly forbidden in pytest!")

    monkeypatch.setattr(socket.socket, "connect", _blocked_connect)
    monkeypatch.setattr(socket, "create_connection", _blocked_connect)


def _wkb_point(lon: float, lat: float) -> bytes:
    return struct.pack("<BIdd", 1, 1, lon, lat)


def _wkb_polygon(ring: list[tuple[float, float]]) -> bytes:
    header = struct.pack("<BIII", 1, 3, 1, len(ring))
    body = b"".join(struct.pack("<dd", lon, lat) for lon, lat in ring)
    return header + body


def _write_geoparquet(
    path: Path,
    *,
    wkb_geoms: list[bytes],
    crs: Any = None,
    bbox: list[float] | None = None,
    include_geo_meta: bool = True,
) -> Path:
    col_spec: dict[str, Any] = {
        "encoding": "WKB",
        "geometry_types": ["Polygon", "Point"],
    }
    if crs is not None:
        col_spec["crs"] = crs
    if bbox is not None:
        col_spec["bbox"] = bbox

    fields = [
        pa.field("feature_id", pa.string()),
        pa.field("geometry", pa.binary()),
    ]
    metadata: dict[bytes, bytes] | None = None
    if include_geo_meta:
        geo_meta = {
            "version": "1.0.0",
            "primary_column": "geometry",
            "columns": {"geometry": col_spec},
        }
        metadata = {b"geo": json.dumps(geo_meta).encode("utf-8")}
    schema = pa.schema(fields, metadata=metadata)
    table = pa.table(
        {
            "feature_id": [f"f_{i}" for i in range(len(wkb_geoms))],
            "geometry": wkb_geoms,
        },
        schema=schema,
    )
    pq.write_table(table, path)
    return path


# ---------------------------------------------------------------------------
# 1. Registry completeness & open-license governance
# ---------------------------------------------------------------------------


def test_registry_covers_required_sources_and_passes_open_license_audit() -> None:
    registry = load_registry()
    by_id = registry.by_id()

    expected_ids = {
        "fgdc_geoplatform_wildfires_stac",
        "nifc_wfigs_perimeters",
        "earth_search_sentinel2_l2a",
        "noaa_nodd_hrrr_3km",
        "noaa_nodd_nam_hi_3km",
        "noaa_nodd_gfs_025deg",
        "landfire_conus_fuels",
        "landfire_hi_fuels",
        "landfire_ak_fuels",
        "usgs_3dep_elevation",
        "nasa_firms_viirs",
        "synoptic_raws_network",
        "hawaii_mesonet_stations",
        "calfire_dins_damage_labels",
    }
    assert expected_ids.issubset(set(by_id.keys()))
    assert by_id["fgdc_geoplatform_wildfires_stac"].endpoint_host == "stac.geoplatform.gov"
    assert by_id["calfire_dins_damage_labels"].coverage_regions == ("CA_ONLY",)
    assert by_id["noaa_nodd_hrrr_3km"].coverage_regions == ("CONUS",)

    # Every single entry must pass honua_fire.governance.assert_open_license and declare metadata.
    for entry in registry.resources:
        canonical_lic = assert_open_license(entry.license_id, asset_name=entry.resource_id)
        assert canonical_lic
        assert entry.category
        assert entry.protocol
        assert entry.endpoint_host
        assert len(entry.coverage_regions) >= 1
        assert entry.temporal_cadence
        assert entry.operational_latency_hours >= 0.0
        assert len(entry.caveats) >= 1
        assert isinstance(entry.fallback_ids, tuple)

    # Key scientific caveats must be encoded in registry.yaml.
    landfire_hi_caveats = " ".join(by_id["landfire_hi_fuels"].caveats).lower()
    assert "guinea grass" in landfire_hi_caveats
    assert "buffelgrass" in landfire_hi_caveats
    assert "ch / 10" in landfire_hi_caveats

    s2_caveats = " ".join(by_id["earth_search_sentinel2_l2a"].caveats).lower()
    assert "earthsearch:boa_offset_applied" in s2_caveats
    assert "sar" in s2_caveats

    hrrr_caveats = " ".join(by_id["noaa_nodd_hrrr_3km"].caveats).lower()
    assert "conus-only" in hrrr_caveats
    assert "lcc" in hrrr_caveats


def test_registry_rejects_non_permissive_license_and_unsafe_host(tmp_path: Path) -> None:
    bad_license_yaml = tmp_path / "bad_license.yaml"
    bad_license_yaml.write_text(
        yaml.safe_dump(
            {
                "schema_version": "honua.fire.catalog.registry.v1",
                "registry_version": "test",
                "resources": [
                    {
                        "resource_id": "restricted_provider",
                        "name": "Restricted Commercial Feed",
                        "category": "weather",
                        "protocol": "HTTPS_REST_JSON",
                        "endpoint_host": "api.weather.gov",
                        "license_id": "CC-BY-NC-4.0",
                        "coverage_regions": ["CONUS"],
                        "spatial_resolution_m": 1000.0,
                        "temporal_cadence": "hourly",
                        "operational_latency_hours": 1.0,
                        "caveats": ["Restricted."],
                        "fallback_ids": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(LicenseViolationError):
        load_registry(bad_license_yaml)

    imds_host_yaml = tmp_path / "imds_host.yaml"
    imds_host_yaml.write_text(
        yaml.safe_dump(
            {
                "schema_version": "honua.fire.catalog.registry.v1",
                "registry_version": "test",
                "resources": [
                    {
                        "resource_id": "imds_ssrf",
                        "name": "IMDS Probe",
                        "category": "weather",
                        "protocol": "HTTPS_REST_JSON",
                        "endpoint_host": "169.254.169.254",
                        "license_id": "US-Public-Domain",
                        "coverage_regions": ["CONUS"],
                        "spatial_resolution_m": 1000.0,
                        "temporal_cadence": "hourly",
                        "operational_latency_hours": 1.0,
                        "caveats": ["Bad host."],
                        "fallback_ids": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(NetworkPolicyError):
        load_registry(imds_host_yaml)


# ---------------------------------------------------------------------------
# 2. Paradise, CA vs Lahaina, Maui parity, contrast & experimental banner
# ---------------------------------------------------------------------------


def test_paradise_vs_lahaina_same_task_parity_and_contrast() -> None:
    paradise_2018 = discover_aoi(
        PARADISE_CA_BBOX,
        "2018-11-15T18:00:00Z",
        "active-front",
    )
    paradise_2024 = discover_aoi(
        PARADISE_CA_BBOX,
        "2024-08-15T18:00:00Z",
        "active-front",
    )
    lahaina_2023 = discover_aoi(
        LAHAINA_MAUI_BBOX,
        "2023-08-08T18:00:00Z",
        "active-front",
    )
    lahaina_2026 = discover_aoi(
        LAHAINA_MAUI_BBOX,
        "2026-08-08T18:00:00Z",
        "active-front",
    )

    # Paradise CA checks (both Camp Fire 2018 and modern 2024 operational).
    for rep in (paradise_2018, paradise_2024):
        rmap = rep.resource_map()
        assert rep.region_id == "paradise_ca"
        assert rep.scenario_supported is True
        assert rep.in_california_evidence_totals is True
        assert rep.missing_truth_labels is False
        assert rep.experimental_banner is None
        assert rep.evidence_level == EvidenceLevel.L1_INTEGRITY
        assert rmap["noaa_nodd_hrrr_3km"].catalog_eligible is True
        assert rmap["noaa_nodd_hrrr_3km"].selected_as_primary is True
        assert rmap["noaa_nodd_hrrr_3km"].fallback_used is False
        assert rmap["landfire_conus_fuels"].catalog_eligible is True
        assert rmap["earth_search_sentinel2_l2a"].catalog_eligible is True
        assert rmap["synoptic_raws_network"].catalog_eligible is True
        assert rmap["calfire_dins_damage_labels"].catalog_eligible is True
        # Distinguish catalog eligibility from retrieved verified input.
        assert rep.catalog_eligibility_summary["eligible_count"] >= 9
        assert rep.catalog_eligibility_summary["retrieved_verified_remote_count"] == 0
        assert all(not r.retrieved_verified for r in rep.resources)

    # Sentinel-2 BOA metadata distinguishes pre-PB04 (2018) vs PB04+ (2024).
    assert paradise_2018.cloud_and_imagery_summary["boa_offset_applied"] is False
    assert paradise_2024.cloud_and_imagery_summary["boa_offset_applied"] is True

    # Lahaina Maui checks (both Aug 2023 and modern 2026 prospective).
    for rep in (lahaina_2023, lahaina_2026):
        rmap = rep.resource_map()
        assert rep.region_id == "lahaina_maui"
        assert rep.scenario_supported is True
        assert rep.in_california_evidence_totals is False
        assert rep.missing_truth_labels is True
        assert rep.claim_state == ClaimState.FORECAST_NO_TRUTH
        assert rep.experimental_banner == EXPERIMENTAL_SCENARIO_BANNER
        assert rep.experimental_banner == "Experimental scenario — no observed outcome"
        assert rep.skill_verdict_available is False

        # HRRR unavailable -> regional/global fallback surfaced with resolution differences.
        assert rmap["noaa_nodd_hrrr_3km"].catalog_eligible is False
        assert rep.weather_resolution_summary["hrrr_3km_available"] is False
        assert rep.weather_resolution_summary["fallback_used"] is True
        assert rep.weather_resolution_summary["nam_hi_fallback_available"] is True
        assert rep.weather_resolution_summary["gfs_fallback_available"] is True
        assert rep.weather_resolution_summary["gfs_vs_hrrr_resolution_ratio"] > 9.0
        assert rmap["noaa_nodd_nam_hi_3km"].selected_as_primary is True
        assert rmap["noaa_nodd_nam_hi_3km"].fallback_from_id == "noaa_nodd_hrrr_3km"

        # Cloud cover, invasive grass fuels, and missing CA_ONLY DINS truth surfaced.
        assert rep.cloud_and_imagery_summary["cloud_caveat_flagged"] is True
        assert rep.cloud_and_imagery_summary["cloud_cover_fraction"] >= 0.60
        assert rep.fuel_and_terrain_summary["primary_fuels_id"] == "landfire_hi_fuels"
        assert rep.fuel_and_terrain_summary["invasive_grass_fuel_caveat"] is True
        assert rmap["calfire_dins_damage_labels"].catalog_eligible is False
        joined_caveats = " ".join(rep.regional_caveats).lower()
        assert "guinea grass" in joined_caveats
        assert "buffelgrass" in joined_caveats
        assert "excluded from california evidence totals" in joined_caveats

    # Side-by-side comparison keeps Maui strictly outside California evidence totals.
    comp = compare_regions(paradise_2024, lahaina_2026)
    assert comp.california_evidence_scope_regions == ("paradise_ca",)
    assert comp.excluded_non_california_regions == ("lahaina_maui",)
    assert "lahaina_maui" not in comp.california_evidence_scope_regions
    assert comp.weather_contrast["paradise_ca"]["hrrr_3km_available"] is True
    assert comp.weather_contrast["lahaina_maui"]["hrrr_3km_available"] is False
    assert comp.truth_labels_contrast["lahaina_maui"]["claim_state"] == "FORECAST_NO_TRUTH"
    assert (
        comp.truth_labels_contrast["lahaina_maui"]["experimental_banner"]
        == "Experimental scenario — no observed outcome"
    )


def test_offline_snapshots_are_deterministic_and_non_retrieved() -> None:
    snaps = get_builtin_snapshots()
    assert {
        "paradise_ca_camp_2018",
        "paradise_ca_operational_2024",
        "lahaina_maui_aug2023",
        "lahaina_maui_prospective_2026",
    }.issubset(set(snaps.keys()))

    s1 = get_snapshot_by_id("lahaina_maui_prospective_2026")
    s2 = get_snapshot_by_id("lahaina_maui_prospective_2026")
    assert s1.sha256() == s2.sha256()
    assert s1.in_california_evidence_scope is False
    assert all(not obs.retrieved_verified for obs in s1.resources.values())


# ---------------------------------------------------------------------------
# 3. Local GIS analyst overlays (GeoJSON & GeoParquet) + path safety
# ---------------------------------------------------------------------------


def test_local_geojson_and_geoparquet_overlay_ingestion(tmp_path: Path) -> None:
    # Lahaina local parcels + hydrants + evacuation road GeoJSON inside LAHAINA_MAUI_BBOX.
    geojson_path = tmp_path / "lahaina_parcels_and_roads.geojson"
    geojson_payload = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"kind": "parcel", "id": "P-001"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [-156.685, 20.875],
                            [-156.680, 20.875],
                            [-156.680, 20.880],
                            [-156.685, 20.880],
                            [-156.685, 20.875],
                        ]
                    ],
                },
            },
            {
                "type": "Feature",
                "properties": {"kind": "hydrant", "id": "H-12"},
                "geometry": {"type": "Point", "coordinates": [-156.682, 20.878]},
            },
            {
                "type": "Feature",
                "properties": {"kind": "evac_road", "name": "Honoapiilani Hwy"},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-156.690, 20.870], [-156.675, 20.885]],
                },
            },
        ],
    }
    geojson_path.write_text(json.dumps(geojson_payload), encoding="utf-8")

    # GeoParquet overlay with WKB polygon & point + GeoParquet 1.0 'geo' metadata.
    parquet_path = _write_geoparquet(
        tmp_path / "lahaina_hydrants.parquet",
        wkb_geoms=[
            _wkb_point(-156.6825, 20.8783),
            _wkb_polygon(
                [
                    (-156.684, 20.876),
                    (-156.681, 20.876),
                    (-156.681, 20.879),
                    (-156.684, 20.879),
                    (-156.684, 20.876),
                ]
            ),
        ],
        bbox=[-156.684, 20.876, -156.681, 20.879],
    )

    report = discover_aoi(
        LAHAINA_MAUI_BBOX,
        "2026-08-08T18:00:00Z",
        "postfire-triage",
        local_layers=[geojson_path, parquet_path],
        allowed_local_root=tmp_path,
    )

    assert len(report.local_overlays) == 2
    ov_gj, ov_pq = report.local_overlays
    assert ov_gj.format == "GeoJSON"
    assert ov_gj.valid is True
    assert ov_gj.retrieved_verified is True
    assert ov_gj.feature_count == 3
    assert set(ov_gj.geometry_types) == {"LineString", "Point", "Polygon"}
    assert ov_gj.crs_valid is True
    assert ov_gj.intersects_aoi is True
    assert len(ov_gj.sha256) == 64

    assert ov_pq.format == "GeoParquet"
    assert ov_pq.valid is True
    assert ov_pq.retrieved_verified is True
    assert ov_pq.feature_count == 2
    assert set(ov_pq.geometry_types) == {"Point", "Polygon"}
    assert ov_pq.crs_valid is True
    assert ov_pq.intersects_aoi is True

    # Local overlays count as verified retrieved local inputs while remote catalog entries remain 0.
    assert report.catalog_eligibility_summary["retrieved_verified_local_overlay_count"] == 2
    assert report.catalog_eligibility_summary["retrieved_verified_remote_count"] == 0
    assert report.claim_state == ClaimState.FORECAST_NO_TRUTH
    assert report.experimental_banner == EXPERIMENTAL_SCENARIO_BANNER


def test_local_overlay_rejects_bad_geometry_bad_crs_and_path_traversal(tmp_path: Path) -> None:
    # 1. Invalid GeoJSON (unclosed polygon + projected non-WGS84 CRS).
    bad_geojson = tmp_path / "bad_projected.geojson"
    bad_geojson.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "crs": {"type": "name", "properties": {"name": "EPSG:32604"}},
                "features": [
                    {
                        "type": "Feature",
                        "properties": {},
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [
                                [
                                    [740000.0, 2310000.0],
                                    [740100.0, 2310000.0],
                                    [740100.0, 2310100.0],
                                    [740000.0, 2310100.0],
                                ]
                            ],
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    ov_bad = validate_local_overlay(
        bad_geojson, aoi_bbox_wgs84=LAHAINA_MAUI_BBOX, allowed_local_root=tmp_path
    )
    assert ov_bad.valid is False
    assert ov_bad.crs_valid is False
    assert any("non-WGS84" in err for err in ov_bad.errors)
    assert any("outside WGS84" in err for err in ov_bad.errors)

    # Feeding an invalid local overlay to discover_aoi returns INSUFFICIENT_EVIDENCE with exact gap.
    rep_bad = discover_aoi(
        LAHAINA_MAUI_BBOX,
        "2026-08-08T18:00:00Z",
        "postfire-triage",
        local_layers=[bad_geojson],
        allowed_local_root=tmp_path,
    )
    assert rep_bad.scenario_supported is False
    assert rep_bad.claim_state == ClaimState.INSUFFICIENT_EVIDENCE
    assert any(gap.category == "local_overlay" for gap in rep_bad.unsupported_gaps)

    # 2. Invalid GeoParquet with projected UTM CRS.
    bad_pq = _write_geoparquet(
        tmp_path / "utm_parcels.parquet",
        wkb_geoms=[_wkb_point(-156.68, 20.88)],
        crs={"id": {"authority": "EPSG", "code": 32604}, "name": "WGS 84 / UTM zone 4N"},
    )
    ov_bad_pq = validate_local_overlay(
        bad_pq, aoi_bbox_wgs84=LAHAINA_MAUI_BBOX, allowed_local_root=tmp_path
    )
    assert ov_bad_pq.valid is False
    assert ov_bad_pq.crs_valid is False

    # 3. Path traversal, VSI virtual path, and pickle serialization strictly blocked.
    with pytest.raises(OverlaySecurityError):
        validate_local_overlay(
            tmp_path / ".." / "etc" / "passwd.geojson",
            aoi_bbox_wgs84=LAHAINA_MAUI_BBOX,
        )

    with pytest.raises(NetworkPolicyError):
        validate_local_overlay(
            "/vsicurl/https://earth-search.aws.element84.com/parcels.geojson",
            aoi_bbox_wgs84=LAHAINA_MAUI_BBOX,
        )

    pkl_file = tmp_path / "malicious.pkl"
    pkl_file.write_bytes(b"\x80\x04\x95\x00\x00\x00\x00\x00\x00\x00\x00.")
    with pytest.raises(UnsafeSerializationError):
        validate_local_overlay(pkl_file, aoi_bbox_wgs84=LAHAINA_MAUI_BBOX)

    # Symlink escaping allowed_local_root blocked.
    outside_file = tmp_path.parent / "outside_overlay_test.geojson"
    outside_file.write_text(
        json.dumps({"type": "Point", "coordinates": [-156.68, 20.88]}),
        encoding="utf-8",
    )
    symlink_path = tmp_path / "escape.geojson"
    symlink_path.symlink_to(outside_file)
    try:
        with pytest.raises(OverlaySecurityError):
            validate_local_overlay(
                symlink_path,
                aoi_bbox_wgs84=LAHAINA_MAUI_BBOX,
                allowed_local_root=tmp_path,
            )
    finally:
        outside_file.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# 4. Unsupported scenario gap reporting (INSUFFICIENT_EVIDENCE)
# ---------------------------------------------------------------------------


def test_unsupported_scenarios_report_insufficient_evidence_with_exact_gaps() -> None:
    # Case A: Open Pacific Ocean AOI lacks LANDFIRE, USGS 3DEP, and WFIGS/GeoPlatform.
    ocean_bbox = (-142.0, 26.0, -141.0, 27.0)
    ocean_rep = discover_aoi(ocean_bbox, "2024-08-15T18:00:00Z", "active-front")
    assert ocean_rep.scenario_supported is False
    assert ocean_rep.claim_state == ClaimState.INSUFFICIENT_EVIDENCE
    assert ocean_rep.experimental_banner is None
    gap_categories = {g.category for g in ocean_rep.unsupported_gaps}
    assert {"fuels_canopy", "elevation", "perimeters_incidents"}.issubset(gap_categories)
    assert all(g.substitution_prohibited for g in ocean_rep.unsupported_gaps)

    # Case B: Supervised damage validation on Lahaina Maui requires local damage labels -> INSUFFICIENT_EVIDENCE.
    maui_val = discover_aoi(LAHAINA_MAUI_BBOX, "2023-08-08T18:00:00Z", "damage-validation")
    assert maui_val.scenario_supported is False
    assert maui_val.claim_state == ClaimState.INSUFFICIENT_EVIDENCE
    assert maui_val.missing_truth_labels is True
    assert any(g.category == "damage_labels" for g in maui_val.unsupported_gaps)

    # Case C: 100% cloud-occluded Sentinel-2 on postfire-triage cannot silently substitute retrospective imagery.
    base_snap = get_snapshot_by_id("lahaina_maui_aug2023")
    cloudy_resources = dict(base_snap.resources)
    cloudy_resources["earth_search_sentinel2_l2a"] = SnapshotResourceObservation(
        resource_id="earth_search_sentinel2_l2a",
        catalog_eligible=True,
        retrieved_verified=False,
        availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
        cloud_cover_fraction=1.0,
        caveats=("100% cloud occlusion at cutoff.",),
    )
    cloudy_snap = OfflineCatalogSnapshot(
        **{**base_snap.model_dump(), "snapshot_id": "lahaina_100pct_cloud", "resources": cloudy_resources}
    )
    cloudy_rep = discover_aoi(
        LAHAINA_MAUI_BBOX,
        "2023-08-08T18:00:00Z",
        "postfire-triage",
        snapshot_override=cloudy_snap,
    )
    assert cloudy_rep.scenario_supported is False
    assert cloudy_rep.claim_state == ClaimState.INSUFFICIENT_EVIDENCE
    assert any(
        g.category == "optical_imagery" and "cloud-occluded" in g.reason
        for g in cloudy_rep.unsupported_gaps
    )

    # Case D: Pre-archive date (2010) predates Sentinel-2, HRRR, GFS, and USGS 3DEP.
    pre_archive = discover_aoi(PARADISE_CA_BBOX, "2010-08-01T18:00:00Z", "postfire-triage")
    assert pre_archive.scenario_supported is False
    assert pre_archive.claim_state == ClaimState.INSUFFICIENT_EVIDENCE
    assert {"optical_imagery", "elevation", "perimeters_incidents"}.issubset(
        {g.category for g in pre_archive.unsupported_gaps}
    )


def test_naive_timestamp_and_invalid_bbox_rejected() -> None:
    with pytest.raises(TemporalCutoffError):
        discover_aoi(PARADISE_CA_BBOX, "2024-08-15T18:00:00", "active-front")

    with pytest.raises(ValueError):
        discover_aoi((-121.0, 40.0, -122.0, 39.0), "2024-08-15T18:00:00Z", "active-front")


# ---------------------------------------------------------------------------
# 5. Netguard blocking of unapproved live probe URLs & offline replay guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://evil-scraper.example.com/stac/items",
        "http://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a",
        "https://169.254.169.254/latest/meta-data/",
        "http://169.254.169.254/latest/meta-data/",
        "https://127.0.0.1/admin",
        "https://localhost/internal",
        "https://metadata.google.internal/computeMetadata/v1/",
        "/vsicurl/https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a",
        "https://user:pass@earth-search.aws.element84.com/v1",
    ],
)
def test_netguard_blocks_unapproved_live_probe_urls(bad_url: str) -> None:
    with pytest.raises(NetworkPolicyError):
        validate_live_probe_url(bad_url)

    with pytest.raises(NetworkPolicyError):
        discover_aoi(
            LAHAINA_MAUI_BBOX,
            "2026-08-08T18:00:00Z",
            "active-front",
            probe_live=True,
            live_probe_urls=[bad_url],
        )


def test_live_probe_disabled_during_offline_replay_and_mocked_approved_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Live probing must be strictly blocked during offline replay.
    with pytest.raises(NetworkPolicyError):
        discover_aoi(
            PARADISE_CA_BBOX,
            "2024-08-15T18:00:00Z",
            "active-front",
            probe_live=True,
            offline_replay=True,
        )

    # Approved HTTPS URL passes netguard and calls bounded safe_https_get (mocked — zero network!).
    approved_url = "https://stac.geoplatform.gov/collections/wildfires"
    assert "stac.geoplatform.gov" in get_approved_catalog_hosts()
    assert validate_live_probe_url(approved_url) == approved_url

    recorded_calls: list[dict[str, Any]] = []

    def _fake_safe_https_get(
        url: str,
        *,
        offline: bool = True,
        allowed_hosts: Any = None,
        timeout_seconds: float = 10.0,
        max_bytes: int = 10 * 1024 * 1024,
    ) -> bytes:
        recorded_calls.append(
            {
                "url": url,
                "offline": offline,
                "timeout_seconds": timeout_seconds,
                "max_bytes": max_bytes,
                "allowed_hosts": allowed_hosts,
            }
        )
        return b'{"id":"wildfires","type":"Collection"}'

    monkeypatch.setattr("honua_fire.catalog.resolver.safe_https_get", _fake_safe_https_get)

    rep = discover_aoi(
        PARADISE_CA_BBOX,
        "2024-08-15T18:00:00Z",
        "active-front",
        probe_live=True,
        live_probe_urls=[approved_url],
    )
    assert rep.probe_mode == "live_probe"
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["url"] == approved_url
    assert recorded_calls[0]["offline"] is False
    assert recorded_calls[0]["max_bytes"] <= 262_144
    assert len(rep.live_probe_results) == 1
    assert rep.live_probe_results[0].reachable is True
    assert rep.live_probe_results[0].validated_by_netguard is True
    assert rep.live_probe_results[0].bytes_read > 0
