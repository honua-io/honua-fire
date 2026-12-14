"""Deterministic offline catalog snapshots for Paradise, CA and Lahaina, Maui (M5).

Snapshots record *catalog eligibility* from pinned offline metadata and explicitly
keep ``retrieved_verified=False`` so catalog metadata is never confused with
verified, SHA-256-hashed retrieved data bytes.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from honua_fire.contracts import AvailabilityMode, sha256_canonical

# Canonical WGS84 bounding boxes (min_lon, min_lat, max_lon, max_lat).
PARADISE_CA_BBOX: tuple[float, float, float, float] = (-121.70, 39.68, -121.50, 39.82)
LAHAINA_MAUI_BBOX: tuple[float, float, float, float] = (-156.72, 20.84, -156.62, 20.92)

# Broad geographic envelopes for fallback region classification.
_CALIFORNIA_BBOX: tuple[float, float, float, float] = (-124.50, 32.50, -114.10, 42.10)
_CONUS_BBOX: tuple[float, float, float, float] = (-125.00, 24.40, -66.90, 49.50)
_HAWAII_BBOX: tuple[float, float, float, float] = (-160.30, 18.80, -154.70, 22.30)
_ALASKA_BBOX: tuple[float, float, float, float] = (-179.20, 51.20, -129.90, 71.50)

_SNAPSHOT_CAPTURED_UTC = "2026-12-13T00:00:00Z"


def bboxes_intersect(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> bool:
    """Return True if two WGS84 bounding boxes overlap or touch."""
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


class SnapshotResourceObservation(BaseModel):
    """Per-resource offline catalog metadata snapshot (distinct from retrieved bytes)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    resource_id: str = Field(min_length=1)
    catalog_eligible: bool
    retrieved_verified: bool = False
    availability_mode: AvailabilityMode = AvailabilityMode.ARCHIVE_VERIFIED
    observation_or_valid_time_utc: str | None = None
    issue_time_utc: str | None = None
    publication_time_utc: str | None = None
    feature_readiness_utc: str | None = None
    revision: str | None = None
    retrieval_evidence: str = "offline_catalog_snapshot_metadata_only (bytes not retrieved)"
    cloud_cover_fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    first_clear_acquisition_utc: str | None = None
    capture_lag_hours: float | None = Field(default=None, ge=0.0)
    station_count_within_25km: int | None = Field(default=None, ge=0)
    sensor_qc_flags: tuple[str, ...] = ()
    radiometry_metadata: dict[str, Any] = Field(default_factory=dict)
    unavailable_reason: str | None = None
    caveats: tuple[str, ...] = ()


class OfflineCatalogSnapshot(BaseModel):
    """Deterministic offline regional catalog snapshot."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "honua.fire.catalog.snapshot.v1"
    snapshot_id: str = Field(min_length=1)
    region_id: str = Field(min_length=1)
    display_name: str = Field(min_length=1)
    coverage_region_codes: tuple[str, ...]
    in_california_evidence_scope: bool
    bbox_wgs84: tuple[float, float, float, float]
    reference_date_utc: str
    date_window_start_utc: str
    date_window_end_utc: str
    is_prospective_default: bool = False
    observed_outcome_available: bool = False
    snapshot_captured_utc: str = _SNAPSHOT_CAPTURED_UTC
    resources: dict[str, SnapshotResourceObservation]

    def sha256(self) -> str:
        """Compute deterministic SHA-256 hex digest of this snapshot."""
        return sha256_canonical(self.model_dump(mode="json"))


def _build_paradise_camp_2018_snapshot() -> OfflineCatalogSnapshot:
    return OfflineCatalogSnapshot(
        snapshot_id="paradise_ca_camp_2018",
        region_id="paradise_ca",
        display_name="Paradise, CA (CONUS — Camp Fire Nov 2018)",
        coverage_region_codes=("CONUS", "CA_ONLY", "GLOBAL"),
        in_california_evidence_scope=True,
        bbox_wgs84=PARADISE_CA_BBOX,
        reference_date_utc="2018-11-15T18:00:00Z",
        date_window_start_utc="2018-11-08T00:00:00Z",
        date_window_end_utc="2021-12-31T23:59:59Z",
        is_prospective_default=False,
        observed_outcome_available=True,
        resources={
            "fgdc_geoplatform_wildfires_stac": SnapshotResourceObservation(
                resource_id="fgdc_geoplatform_wildfires_stac",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                observation_or_valid_time_utc="2018-11-15T12:00:00Z",
                publication_time_utc="2018-11-15T16:00:00Z",
                feature_readiness_utc="2018-11-15T17:00:00Z",
                revision="geoplatform-wildfires-2018.11",
            ),
            "nifc_wfigs_perimeters": SnapshotResourceObservation(
                resource_id="nifc_wfigs_perimeters",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                observation_or_valid_time_utc="2018-11-15T14:00:00Z",
                publication_time_utc="2018-11-15T15:30:00Z",
                feature_readiness_utc="2018-11-15T16:00:00Z",
                revision="wfigs-camp-2018-11-15-v1",
            ),
            "earth_search_sentinel2_l2a": SnapshotResourceObservation(
                resource_id="earth_search_sentinel2_l2a",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                observation_or_valid_time_utc="2018-11-13T18:56:51Z",
                publication_time_utc="2018-11-14T04:10:00Z",
                feature_readiness_utc="2018-11-14T06:00:00Z",
                revision="S2A_10SFK_20181113_0_L2A",
                cloud_cover_fraction=0.06,
                first_clear_acquisition_utc="2018-11-13T18:56:51Z",
                capture_lag_hours=123.9,
                radiometry_metadata={
                    "s2:processing_baseline": "02.07",
                    "earthsearch:boa_offset_applied": False,
                    "boa_offset_note": "Pre-PB04 scene (no -1000 DN offset applied).",
                },
                caveats=(
                    "Active heavy smoke occluded optical scenes on 2018-11-08; first clear post-fire L2A tile acquired 2018-11-13.",
                ),
            ),
            "noaa_nodd_hrrr_3km": SnapshotResourceObservation(
                resource_id="noaa_nodd_hrrr_3km",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                observation_or_valid_time_utc="2018-11-15T17:00:00Z",
                issue_time_utc="2018-11-15T16:00:00Z",
                publication_time_utc="2018-11-15T16:48:00Z",
                feature_readiness_utc="2018-11-15T17:10:00Z",
                revision="hrrr.v3.conus.f01",
                radiometry_metadata={
                    "hrrr_wind_projection": "LCC_grid_relative_requires_earth_rotation",
                    "GDAL_NETCDF_BOTTOMUP": "NO",
                },
            ),
            "noaa_nodd_nam_hi_3km": SnapshotResourceObservation(
                resource_id="noaa_nodd_nam_hi_3km",
                catalog_eligible=False,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                unavailable_reason="Hawaii-only regional nest; Paradise, CA is in CONUS (covered by HRRR 3 km).",
            ),
            "noaa_nodd_gfs_025deg": SnapshotResourceObservation(
                resource_id="noaa_nodd_gfs_025deg",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                observation_or_valid_time_utc="2018-11-15T18:00:00Z",
                issue_time_utc="2018-11-15T12:00:00Z",
                publication_time_utc="2018-11-15T15:30:00Z",
                feature_readiness_utc="2018-11-15T16:00:00Z",
                revision="gfs.0p25.2018111512",
            ),
            "landfire_conus_fuels": SnapshotResourceObservation(
                resource_id="landfire_conus_fuels",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                observation_or_valid_time_utc="2016-12-31T00:00:00Z",
                publication_time_utc="2018-06-01T00:00:00Z",
                feature_readiness_utc="2018-06-01T00:00:00Z",
                revision="LF_2016_Remap_CONUS_200",
                radiometry_metadata={"landfire_ch_unit": "decimeters_divide_by_10"},
            ),
            "landfire_hi_fuels": SnapshotResourceObservation(
                resource_id="landfire_hi_fuels",
                catalog_eligible=False,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                unavailable_reason="Hawaii-only fuel product; Paradise, CA uses LANDFIRE CONUS.",
            ),
            "landfire_ak_fuels": SnapshotResourceObservation(
                resource_id="landfire_ak_fuels",
                catalog_eligible=False,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                unavailable_reason="Alaska-only fuel product; Paradise, CA uses LANDFIRE CONUS.",
            ),
            "usgs_3dep_elevation": SnapshotResourceObservation(
                resource_id="usgs_3dep_elevation",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                observation_or_valid_time_utc="2017-09-15T00:00:00Z",
                publication_time_utc="2018-02-01T00:00:00Z",
                feature_readiness_utc="2018-02-01T00:00:00Z",
                revision="3DEP_10m_Seamless_ButteCA_2018",
                radiometry_metadata={"lidar_gps_time_verified_pre_cutoff": True},
            ),
            "nasa_firms_viirs": SnapshotResourceObservation(
                resource_id="nasa_firms_viirs",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                observation_or_valid_time_utc="2018-11-15T09:42:00Z",
                publication_time_utc="2018-11-15T12:15:00Z",
                feature_readiness_utc="2018-11-15T12:30:00Z",
                revision="VIIRS_SNPP_C2_375m",
            ),
            "synoptic_raws_network": SnapshotResourceObservation(
                resource_id="synoptic_raws_network",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                observation_or_valid_time_utc="2018-11-15T17:00:00Z",
                publication_time_utc="2018-11-15T17:20:00Z",
                feature_readiness_utc="2018-11-15T17:30:00Z",
                revision="raws-ca-butte-201811",
                station_count_within_25km=7,
                sensor_qc_flags=(
                    "CA_ARCHIVE_QC_WATCH: PPEC1 (stuck_zero), BVRC1 (spiking), MBUC1 (mislocated)",
                ),
            ),
            "hawaii_mesonet_stations": SnapshotResourceObservation(
                resource_id="hawaii_mesonet_stations",
                catalog_eligible=False,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                unavailable_reason="Hawaii-only surface station network.",
            ),
            "calfire_dins_damage_labels": SnapshotResourceObservation(
                resource_id="calfire_dins_damage_labels",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                observation_or_valid_time_utc="2018-11-15T18:00:00Z",
                publication_time_utc="2018-12-03T00:00:00Z",
                feature_readiness_utc="2018-12-03T00:00:00Z",
                revision="calfire-dins-camp-2018-v1",
                caveats=(
                    "Retrospective post-fire structure inspection ground truth; published after incident containment and never available as a pre-cutoff input feature.",
                ),
            ),
        },
    )


def _build_paradise_operational_2024_snapshot() -> OfflineCatalogSnapshot:
    return OfflineCatalogSnapshot(
        snapshot_id="paradise_ca_operational_2024",
        region_id="paradise_ca",
        display_name="Paradise, CA (CONUS — Modern 2024 Operational Window)",
        coverage_region_codes=("CONUS", "CA_ONLY", "GLOBAL"),
        in_california_evidence_scope=True,
        bbox_wgs84=PARADISE_CA_BBOX,
        reference_date_utc="2024-08-15T18:00:00Z",
        date_window_start_utc="2022-01-01T00:00:00Z",
        date_window_end_utc="2025-12-31T23:59:59Z",
        is_prospective_default=False,
        observed_outcome_available=True,
        resources={
            "fgdc_geoplatform_wildfires_stac": SnapshotResourceObservation(
                resource_id="fgdc_geoplatform_wildfires_stac",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                observation_or_valid_time_utc="2024-08-15T12:00:00Z",
                publication_time_utc="2024-08-15T15:00:00Z",
                feature_readiness_utc="2024-08-15T16:00:00Z",
                revision="geoplatform-wildfires-2024.08",
            ),
            "nifc_wfigs_perimeters": SnapshotResourceObservation(
                resource_id="nifc_wfigs_perimeters",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                observation_or_valid_time_utc="2024-08-15T16:30:00Z",
                publication_time_utc="2024-08-15T17:00:00Z",
                feature_readiness_utc="2024-08-15T17:15:00Z",
                revision="wfigs-2024-08-15-v1",
            ),
            "earth_search_sentinel2_l2a": SnapshotResourceObservation(
                resource_id="earth_search_sentinel2_l2a",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                observation_or_valid_time_utc="2024-08-14T18:59:21Z",
                publication_time_utc="2024-08-15T01:30:00Z",
                feature_readiness_utc="2024-08-15T03:00:00Z",
                revision="S2B_10SFK_20240814_0_L2A",
                cloud_cover_fraction=0.04,
                first_clear_acquisition_utc="2024-08-14T18:59:21Z",
                capture_lag_hours=23.0,
                radiometry_metadata={
                    "s2:processing_baseline": "05.11",
                    "earthsearch:boa_offset_applied": True,
                    "boa_offset_note": "PB04+ BOA offset ALREADY applied by Earth Search; do NOT subtract -1000 DN again.",
                },
            ),
            "noaa_nodd_hrrr_3km": SnapshotResourceObservation(
                resource_id="noaa_nodd_hrrr_3km",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                observation_or_valid_time_utc="2024-08-15T18:00:00Z",
                issue_time_utc="2024-08-15T16:00:00Z",
                publication_time_utc="2024-08-15T16:49:00Z",
                feature_readiness_utc="2024-08-15T17:05:00Z",
                revision="hrrr.v4.conus.f02",
                radiometry_metadata={
                    "hrrr_wind_projection": "LCC_grid_relative_requires_earth_rotation",
                    "GDAL_NETCDF_BOTTOMUP": "NO",
                },
            ),
            "noaa_nodd_nam_hi_3km": SnapshotResourceObservation(
                resource_id="noaa_nodd_nam_hi_3km",
                catalog_eligible=False,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                unavailable_reason="Hawaii-only regional nest; Paradise, CA is in CONUS (covered by HRRR 3 km).",
            ),
            "noaa_nodd_gfs_025deg": SnapshotResourceObservation(
                resource_id="noaa_nodd_gfs_025deg",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                observation_or_valid_time_utc="2024-08-15T18:00:00Z",
                issue_time_utc="2024-08-15T12:00:00Z",
                publication_time_utc="2024-08-15T15:30:00Z",
                feature_readiness_utc="2024-08-15T16:00:00Z",
                revision="gfs.0p25.2024081512",
            ),
            "landfire_conus_fuels": SnapshotResourceObservation(
                resource_id="landfire_conus_fuels",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                observation_or_valid_time_utc="2023-12-31T00:00:00Z",
                publication_time_utc="2024-05-01T00:00:00Z",
                feature_readiness_utc="2024-05-01T00:00:00Z",
                revision="LF_2023_CONUS_240",
                radiometry_metadata={"landfire_ch_unit": "decimeters_divide_by_10"},
            ),
            "landfire_hi_fuels": SnapshotResourceObservation(
                resource_id="landfire_hi_fuels",
                catalog_eligible=False,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                unavailable_reason="Hawaii-only fuel product; Paradise, CA uses LANDFIRE CONUS.",
            ),
            "landfire_ak_fuels": SnapshotResourceObservation(
                resource_id="landfire_ak_fuels",
                catalog_eligible=False,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                unavailable_reason="Alaska-only fuel product; Paradise, CA uses LANDFIRE CONUS.",
            ),
            "usgs_3dep_elevation": SnapshotResourceObservation(
                resource_id="usgs_3dep_elevation",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                observation_or_valid_time_utc="2023-10-01T00:00:00Z",
                publication_time_utc="2024-03-15T00:00:00Z",
                feature_readiness_utc="2024-03-15T00:00:00Z",
                revision="3DEP_1m_QL2_ButteCA_2024",
                radiometry_metadata={"lidar_gps_time_verified_pre_cutoff": True},
            ),
            "nasa_firms_viirs": SnapshotResourceObservation(
                resource_id="nasa_firms_viirs",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                observation_or_valid_time_utc="2024-08-15T10:12:00Z",
                publication_time_utc="2024-08-15T12:45:00Z",
                feature_readiness_utc="2024-08-15T13:00:00Z",
                revision="VIIRS_NOAA20_NRT_375m",
            ),
            "synoptic_raws_network": SnapshotResourceObservation(
                resource_id="synoptic_raws_network",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                observation_or_valid_time_utc="2024-08-15T17:00:00Z",
                publication_time_utc="2024-08-15T17:20:00Z",
                feature_readiness_utc="2024-08-15T17:30:00Z",
                revision="raws-ca-butte-202408",
                station_count_within_25km=9,
                sensor_qc_flags=(
                    "CA_ARCHIVE_QC_WATCH: PPEC1 (stuck_zero), BVRC1 (spiking), MBUC1 (mislocated)",
                ),
            ),
            "hawaii_mesonet_stations": SnapshotResourceObservation(
                resource_id="hawaii_mesonet_stations",
                catalog_eligible=False,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                unavailable_reason="Hawaii-only surface station network.",
            ),
            "calfire_dins_damage_labels": SnapshotResourceObservation(
                resource_id="calfire_dins_damage_labels",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                observation_or_valid_time_utc="2024-08-15T18:00:00Z",
                publication_time_utc="2024-09-01T00:00:00Z",
                feature_readiness_utc="2024-09-01T00:00:00Z",
                revision="calfire-dins-ca-2024-v1",
                caveats=(
                    "CA_ONLY retrospective validation dataset; never available prior to post-fire field inspection.",
                ),
            ),
        },
    )


def _build_lahaina_maui_aug2023_snapshot() -> OfflineCatalogSnapshot:
    return OfflineCatalogSnapshot(
        snapshot_id="lahaina_maui_aug2023",
        region_id="lahaina_maui",
        display_name="Lahaina, Maui (Hawaii — August 2023 Event Window)",
        coverage_region_codes=("HI", "GLOBAL"),
        in_california_evidence_scope=False,
        bbox_wgs84=LAHAINA_MAUI_BBOX,
        reference_date_utc="2023-08-08T18:00:00Z",
        date_window_start_utc="2023-08-01T00:00:00Z",
        date_window_end_utc="2024-12-31T23:59:59Z",
        is_prospective_default=False,
        observed_outcome_available=False,
        resources={
            "fgdc_geoplatform_wildfires_stac": SnapshotResourceObservation(
                resource_id="fgdc_geoplatform_wildfires_stac",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                observation_or_valid_time_utc="2023-08-08T12:00:00Z",
                publication_time_utc="2023-08-08T17:00:00Z",
                feature_readiness_utc="2023-08-08T17:30:00Z",
                revision="geoplatform-wildfires-2023.08",
            ),
            "nifc_wfigs_perimeters": SnapshotResourceObservation(
                resource_id="nifc_wfigs_perimeters",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.MODELLED_LATENCY,
                observation_or_valid_time_utc="2023-08-08T18:00:00Z",
                publication_time_utc="2023-08-09T06:00:00Z",
                feature_readiness_utc="2023-08-09T06:30:00Z",
                revision="wfigs-maui-2023-08-initial",
                caveats=(
                    "Initial WFIGS perimeter posting lagged rapid downslope urban ignition in Lahaina on 2023-08-08.",
                ),
            ),
            "earth_search_sentinel2_l2a": SnapshotResourceObservation(
                resource_id="earth_search_sentinel2_l2a",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                observation_or_valid_time_utc="2023-08-09T21:19:31Z",
                publication_time_utc="2023-08-10T03:00:00Z",
                feature_readiness_utc="2023-08-10T04:00:00Z",
                revision="S2A_04QGJ_20230809_0_L2A",
                cloud_cover_fraction=0.78,
                first_clear_acquisition_utc="2023-08-14T21:19:29Z",
                capture_lag_hours=147.3,
                radiometry_metadata={
                    "s2:processing_baseline": "05.09",
                    "earthsearch:boa_offset_applied": True,
                    "boa_offset_note": "PB04+ BOA offset ALREADY applied by Earth Search; do NOT subtract -1000 DN again.",
                },
                caveats=(
                    "Persistent trade-wind and West Maui orographic clouds (78% cloud fraction near cutoff) plus smoke plume delayed first clear Sentinel-2 scene by ~147 hours; SAR fallback needed for timely visibility.",
                ),
            ),
            "noaa_nodd_hrrr_3km": SnapshotResourceObservation(
                resource_id="noaa_nodd_hrrr_3km",
                catalog_eligible=False,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                unavailable_reason="HRRR 3 km is CONUS-only and does not cover Lahaina, Maui (20.88N, 156.68W); fall back to NAM-HI 3 km or GFS 0.25 deg.",
            ),
            "noaa_nodd_nam_hi_3km": SnapshotResourceObservation(
                resource_id="noaa_nodd_nam_hi_3km",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.MODELLED_LATENCY,
                observation_or_valid_time_utc="2023-08-08T18:00:00Z",
                issue_time_utc="2023-08-08T12:00:00Z",
                publication_time_utc="2023-08-08T14:30:00Z",
                feature_readiness_utc="2023-08-08T15:00:00Z",
                revision="nam.hi.3km.2023080812",
                caveats=(
                    "6-hourly initialization cadence (not hourly like CONUS HRRR); steep West Maui leeward downslope gusts may be under-resolved.",
                ),
            ),
            "noaa_nodd_gfs_025deg": SnapshotResourceObservation(
                resource_id="noaa_nodd_gfs_025deg",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                observation_or_valid_time_utc="2023-08-08T18:00:00Z",
                issue_time_utc="2023-08-08T12:00:00Z",
                publication_time_utc="2023-08-08T15:30:00Z",
                feature_readiness_utc="2023-08-08T16:00:00Z",
                revision="gfs.0p25.2023080812",
                caveats=(
                    "Coarse 0.25 deg (~27.75 km) grid is ~9.25x coarser than CONUS HRRR 3 km and cannot resolve West Maui mountain-wave downslope winds.",
                ),
            ),
            "landfire_conus_fuels": SnapshotResourceObservation(
                resource_id="landfire_conus_fuels",
                catalog_eligible=False,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                unavailable_reason="CONUS-only fuel product; Lahaina, Maui requires LANDFIRE HI.",
            ),
            "landfire_hi_fuels": SnapshotResourceObservation(
                resource_id="landfire_hi_fuels",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                observation_or_valid_time_utc="2022-12-31T00:00:00Z",
                publication_time_utc="2023-04-01T00:00:00Z",
                feature_readiness_utc="2023-04-01T00:00:00Z",
                revision="LF_2022_HI_230",
                radiometry_metadata={"landfire_ch_unit": "decimeters_divide_by_10"},
                caveats=(
                    "Non-native invasive tropical grass fuel caveat: LANDFIRE HI under-represents cured guinea grass and buffelgrass loads on fallow leeward West Maui lands.",
                ),
            ),
            "landfire_ak_fuels": SnapshotResourceObservation(
                resource_id="landfire_ak_fuels",
                catalog_eligible=False,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                unavailable_reason="Alaska-only fuel product.",
            ),
            "usgs_3dep_elevation": SnapshotResourceObservation(
                resource_id="usgs_3dep_elevation",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                observation_or_valid_time_utc="2020-06-01T00:00:00Z",
                publication_time_utc="2021-01-15T00:00:00Z",
                feature_readiness_utc="2021-01-15T00:00:00Z",
                revision="3DEP_10m_Seamless_MauiHI_2021",
                radiometry_metadata={"lidar_gps_time_verified_pre_cutoff": True},
            ),
            "nasa_firms_viirs": SnapshotResourceObservation(
                resource_id="nasa_firms_viirs",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                observation_or_valid_time_utc="2023-08-08T12:18:00Z",
                publication_time_utc="2023-08-08T15:00:00Z",
                feature_readiness_utc="2023-08-08T15:15:00Z",
                revision="VIIRS_NOAA20_C2_375m",
            ),
            "synoptic_raws_network": SnapshotResourceObservation(
                resource_id="synoptic_raws_network",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.MODELLED_LATENCY,
                observation_or_valid_time_utc="2023-08-08T17:00:00Z",
                publication_time_utc="2023-08-08T17:30:00Z",
                feature_readiness_utc="2023-08-08T17:45:00Z",
                revision="raws-hi-maui-202308",
                station_count_within_25km=1,
                caveats=(
                    "Sparse federal RAWS coverage across leeward West Maui (1 station within 25 km vs dense California networks).",
                ),
            ),
            "hawaii_mesonet_stations": SnapshotResourceObservation(
                resource_id="hawaii_mesonet_stations",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.MODELLED_LATENCY,
                observation_or_valid_time_utc="2023-08-08T17:45:00Z",
                publication_time_utc="2023-08-08T18:00:00Z",
                feature_readiness_utc="2023-08-08T18:10:00Z",
                revision="hcdp-mesonet-maui-202308",
                station_count_within_25km=2,
                caveats=(
                    "Sparse 2023 leeward West Maui station density; standardized 10-hour DFMC validation sticks absent at local stations.",
                ),
            ),
            "calfire_dins_damage_labels": SnapshotResourceObservation(
                resource_id="calfire_dins_damage_labels",
                catalog_eligible=False,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                unavailable_reason="CA_ONLY damage labels do not cover Lahaina, Maui; standardized open-license local damage truth is missing.",
            ),
        },
    )


def _build_lahaina_maui_prospective_2026_snapshot() -> OfflineCatalogSnapshot:
    return OfflineCatalogSnapshot(
        snapshot_id="lahaina_maui_prospective_2026",
        region_id="lahaina_maui",
        display_name="Lahaina, Maui (Hawaii — Prospective Experimental Scenario)",
        coverage_region_codes=("HI", "GLOBAL"),
        in_california_evidence_scope=False,
        bbox_wgs84=LAHAINA_MAUI_BBOX,
        reference_date_utc="2026-08-08T18:00:00Z",
        date_window_start_utc="2025-01-01T00:00:00Z",
        date_window_end_utc="2030-12-31T23:59:59Z",
        is_prospective_default=True,
        observed_outcome_available=False,
        resources={
            "fgdc_geoplatform_wildfires_stac": SnapshotResourceObservation(
                resource_id="fgdc_geoplatform_wildfires_stac",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.MODELLED_LATENCY,
                observation_or_valid_time_utc="2026-08-08T12:00:00Z",
                publication_time_utc="2026-08-08T16:00:00Z",
                feature_readiness_utc="2026-08-08T17:00:00Z",
                revision="geoplatform-wildfires-prospective-2026",
            ),
            "nifc_wfigs_perimeters": SnapshotResourceObservation(
                resource_id="nifc_wfigs_perimeters",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.MODELLED_LATENCY,
                observation_or_valid_time_utc="2026-08-08T16:00:00Z",
                publication_time_utc="2026-08-08T17:30:00Z",
                feature_readiness_utc="2026-08-08T17:45:00Z",
                revision="wfigs-prospective-2026",
            ),
            "earth_search_sentinel2_l2a": SnapshotResourceObservation(
                resource_id="earth_search_sentinel2_l2a",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.MODELLED_LATENCY,
                observation_or_valid_time_utc="2026-08-06T21:19:29Z",
                publication_time_utc="2026-08-07T04:00:00Z",
                feature_readiness_utc="2026-08-07T06:00:00Z",
                revision="S2A_04QGJ_prospective_L2A",
                cloud_cover_fraction=0.62,
                first_clear_acquisition_utc="2026-08-01T21:19:29Z",
                capture_lag_hours=164.7,
                radiometry_metadata={
                    "s2:processing_baseline": "05.11",
                    "earthsearch:boa_offset_applied": True,
                    "boa_offset_note": "PB04+ BOA offset ALREADY applied by Earth Search; do NOT subtract -1000 DN again.",
                },
                caveats=(
                    "Persistent trade-wind and West Maui orographic cloud cover (62% cloud fraction in latest overpass) limits timely optical visibility; SAR fallback recommended.",
                ),
            ),
            "noaa_nodd_hrrr_3km": SnapshotResourceObservation(
                resource_id="noaa_nodd_hrrr_3km",
                catalog_eligible=False,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                unavailable_reason="HRRR 3 km is CONUS-only and unavailable for Lahaina, Maui; fall back to NAM-HI 3 km or GFS 0.25 deg.",
            ),
            "noaa_nodd_nam_hi_3km": SnapshotResourceObservation(
                resource_id="noaa_nodd_nam_hi_3km",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.MODELLED_LATENCY,
                observation_or_valid_time_utc="2026-08-08T18:00:00Z",
                issue_time_utc="2026-08-08T12:00:00Z",
                publication_time_utc="2026-08-08T14:30:00Z",
                feature_readiness_utc="2026-08-08T15:00:00Z",
                revision="nam.hi.3km.2026080812",
                caveats=(
                    "6-hourly initialization cadence rather than hourly CONUS HRRR; prospective delivery latency is modelled rather than archive-verified.",
                ),
            ),
            "noaa_nodd_gfs_025deg": SnapshotResourceObservation(
                resource_id="noaa_nodd_gfs_025deg",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.MODELLED_LATENCY,
                observation_or_valid_time_utc="2026-08-08T18:00:00Z",
                issue_time_utc="2026-08-08T12:00:00Z",
                publication_time_utc="2026-08-08T15:30:00Z",
                feature_readiness_utc="2026-08-08T16:00:00Z",
                revision="gfs.0p25.2026080812",
                caveats=(
                    "Coarse 0.25 deg (~27.75 km) global grid is ~9.25x coarser than CONUS HRRR 3 km; island-scale terrain winds are under-resolved.",
                ),
            ),
            "landfire_conus_fuels": SnapshotResourceObservation(
                resource_id="landfire_conus_fuels",
                catalog_eligible=False,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                unavailable_reason="CONUS-only fuel product; Lahaina, Maui requires LANDFIRE HI.",
            ),
            "landfire_hi_fuels": SnapshotResourceObservation(
                resource_id="landfire_hi_fuels",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                observation_or_valid_time_utc="2024-12-31T00:00:00Z",
                publication_time_utc="2025-05-01T00:00:00Z",
                feature_readiness_utc="2025-05-01T00:00:00Z",
                revision="LF_2024_HI_250",
                radiometry_metadata={"landfire_ch_unit": "decimeters_divide_by_10"},
                caveats=(
                    "Non-native invasive tropical grass fuel caveat: LANDFIRE HI still exhibits fuel-load and curing mismatch for guinea grass and buffelgrass across West Maui.",
                ),
            ),
            "landfire_ak_fuels": SnapshotResourceObservation(
                resource_id="landfire_ak_fuels",
                catalog_eligible=False,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                unavailable_reason="Alaska-only fuel product.",
            ),
            "usgs_3dep_elevation": SnapshotResourceObservation(
                resource_id="usgs_3dep_elevation",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                observation_or_valid_time_utc="2024-06-01T00:00:00Z",
                publication_time_utc="2025-02-01T00:00:00Z",
                feature_readiness_utc="2025-02-01T00:00:00Z",
                revision="3DEP_10m_Seamless_MauiHI_2025",
                radiometry_metadata={"lidar_gps_time_verified_pre_cutoff": True},
            ),
            "nasa_firms_viirs": SnapshotResourceObservation(
                resource_id="nasa_firms_viirs",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.MODELLED_LATENCY,
                observation_or_valid_time_utc="2026-08-08T12:00:00Z",
                publication_time_utc="2026-08-08T15:00:00Z",
                feature_readiness_utc="2026-08-08T15:15:00Z",
                revision="VIIRS_NRT_prospective_375m",
            ),
            "synoptic_raws_network": SnapshotResourceObservation(
                resource_id="synoptic_raws_network",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.MODELLED_LATENCY,
                observation_or_valid_time_utc="2026-08-08T17:00:00Z",
                publication_time_utc="2026-08-08T17:30:00Z",
                feature_readiness_utc="2026-08-08T17:45:00Z",
                revision="raws-hi-maui-prospective",
                station_count_within_25km=1,
                caveats=(
                    "Sparse federal RAWS coverage on leeward West Maui.",
                ),
            ),
            "hawaii_mesonet_stations": SnapshotResourceObservation(
                resource_id="hawaii_mesonet_stations",
                catalog_eligible=True,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.MODELLED_LATENCY,
                observation_or_valid_time_utc="2026-08-08T17:45:00Z",
                publication_time_utc="2026-08-08T18:00:00Z",
                feature_readiness_utc="2026-08-08T18:10:00Z",
                revision="hcdp-mesonet-maui-2026",
                station_count_within_25km=4,
                caveats=(
                    "Expanded Hawaii Mesonet coverage improves wind/RH telemetry, but prospective scenario has no observed wildfire outcome.",
                ),
            ),
            "calfire_dins_damage_labels": SnapshotResourceObservation(
                resource_id="calfire_dins_damage_labels",
                catalog_eligible=False,
                retrieved_verified=False,
                availability_mode=AvailabilityMode.ARCHIVE_VERIFIED,
                unavailable_reason="CA_ONLY damage labels do not cover Lahaina, Maui; prospective scenario has no observed outcome.",
            ),
        },
    )


_BUILTIN_SNAPSHOTS: dict[str, OfflineCatalogSnapshot] = {
    snap.snapshot_id: snap
    for snap in (
        _build_paradise_camp_2018_snapshot(),
        _build_paradise_operational_2024_snapshot(),
        _build_lahaina_maui_aug2023_snapshot(),
        _build_lahaina_maui_prospective_2026_snapshot(),
    )
}


def get_builtin_snapshots() -> dict[str, OfflineCatalogSnapshot]:
    """Return all deterministic built-in offline catalog snapshots."""
    return dict(_BUILTIN_SNAPSHOTS)


def get_snapshot_by_id(snapshot_id: str) -> OfflineCatalogSnapshot:
    """Fetch a built-in offline snapshot by ID or raise KeyError."""
    if snapshot_id not in _BUILTIN_SNAPSHOTS:
        raise KeyError(
            f"Unknown offline snapshot_id {snapshot_id!r}. Available: {sorted(_BUILTIN_SNAPSHOTS)}"
        )
    return _BUILTIN_SNAPSHOTS[snapshot_id]


def classify_region_codes(
    bbox_wgs84: tuple[float, float, float, float],
) -> tuple[str, str, tuple[str, ...], bool]:
    """Classify an arbitrary WGS84 bbox into (region_id, display_name, coverage_codes, in_ca)."""
    if bboxes_intersect(bbox_wgs84, PARADISE_CA_BBOX):
        return (
            "paradise_ca",
            "Paradise, CA (CONUS)",
            ("CONUS", "CA_ONLY", "GLOBAL"),
            True,
        )
    if bboxes_intersect(bbox_wgs84, LAHAINA_MAUI_BBOX):
        return (
            "lahaina_maui",
            "Lahaina, Maui (Hawaii)",
            ("HI", "GLOBAL"),
            False,
        )
    if bboxes_intersect(bbox_wgs84, _CALIFORNIA_BBOX):
        return (
            "california_generic",
            "California (CONUS)",
            ("CONUS", "CA_ONLY", "GLOBAL"),
            True,
        )
    if bboxes_intersect(bbox_wgs84, _CONUS_BBOX):
        return (
            "conus_non_ca",
            "Continental US (Non-California)",
            ("CONUS", "GLOBAL"),
            False,
        )
    if bboxes_intersect(bbox_wgs84, _HAWAII_BBOX):
        return (
            "hawaii_generic",
            "Hawaii (Outside CONUS)",
            ("HI", "GLOBAL"),
            False,
        )
    if bboxes_intersect(bbox_wgs84, _ALASKA_BBOX):
        return (
            "alaska_generic",
            "Alaska (Outside CONUS)",
            ("AK", "GLOBAL"),
            False,
        )
    return (
        "outside_us_supported_domains",
        "Outside US Supported Regional Domains",
        ("GLOBAL",),
        False,
    )


def match_offline_snapshot(
    bbox_wgs84: tuple[float, float, float, float],
    as_of_utc: datetime,
) -> OfflineCatalogSnapshot:
    """Resolve the deterministic offline catalog snapshot for an AOI and UTC timestamp."""
    if as_of_utc.tzinfo is None:
        raise ValueError("as_of_utc must be timezone-aware (UTC).")
    utc_dt = as_of_utc.astimezone(UTC)

    if bboxes_intersect(bbox_wgs84, PARADISE_CA_BBOX):
        if utc_dt.year <= 2021:
            return _BUILTIN_SNAPSHOTS["paradise_ca_camp_2018"]
        return _BUILTIN_SNAPSHOTS["paradise_ca_operational_2024"]

    if bboxes_intersect(bbox_wgs84, LAHAINA_MAUI_BBOX):
        if utc_dt.year <= 2024:
            return _BUILTIN_SNAPSHOTS["lahaina_maui_aug2023"]
        return _BUILTIN_SNAPSHOTS["lahaina_maui_prospective_2026"]

    region_id, display_name, coverage_codes, in_ca = classify_region_codes(bbox_wgs84)
    is_prospective = utc_dt.year >= 2026
    return OfflineCatalogSnapshot(
        snapshot_id=f"synthetic_offline_{region_id}_{utc_dt.strftime('%Y%m%d')}",
        region_id=region_id,
        display_name=display_name,
        coverage_region_codes=coverage_codes,
        in_california_evidence_scope=in_ca,
        bbox_wgs84=bbox_wgs84,
        reference_date_utc=utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        date_window_start_utc=utc_dt.strftime("%Y-%m-%dT00:00:00Z"),
        date_window_end_utc=utc_dt.strftime("%Y-%m-%dT23:59:59Z"),
        is_prospective_default=is_prospective,
        observed_outcome_available=bool(in_ca and not is_prospective),
        resources={},
    )
