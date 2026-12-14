"""Regional data discovery resolver, local overlay validator, and live probe guard (M5)."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError

import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field

from honua_fire.catalog.offline_snapshots import (
    OfflineCatalogSnapshot,
    SnapshotResourceObservation,
    bboxes_intersect,
    match_offline_snapshot,
)
from honua_fire.contracts import AvailabilityMode, ClaimState, EvidenceLevel, sha256_canonical
from honua_fire.governance import TemporalCutoffError, assert_open_license
from honua_fire.security.netguard import (
    DEFAULT_ALLOWED_HOSTS,
    NetworkPolicyError,
    SecurityError,
    assert_no_vsi_path,
    assert_offline_mode,
    assert_safe_data_file,
    load_safe_json,
    load_safe_yaml,
    safe_https_get,
    validate_url,
)

EXPERIMENTAL_SCENARIO_BANNER = "Experimental scenario — no observed outcome"

_DEFAULT_REGISTRY_PATH = Path(__file__).with_name("registry.yaml")
_ALLOWED_OVERLAY_EXTENSIONS = frozenset({".geojson", ".json", ".parquet", ".geoparquet"})
_PROSPECTIVE_CUTOFF_YEAR = 2026
_OPTICAL_MAX_USABLE_CLOUD_FRACTION = 0.95
_LIVE_PROBE_TIMEOUT_SECONDS = 5.0
_LIVE_PROBE_MAX_BYTES = 262_144  # 256 KiB metadata cap per live probe

_TASK_ALIASES: dict[str, str] = {
    "postfire-triage": "postfire_triage",
    "postfire_triage": "postfire_triage",
    "damage_triage": "postfire_triage",
    "damage-triage": "postfire_triage",
    "e1_damage_triage": "postfire_triage",
    "conformal_tasking": "postfire_triage",
    "conformal-tasking": "postfire_triage",
    "active-front": "active_front",
    "active_front": "active_front",
    "fire_spread": "active_front",
    "fire-spread": "active_front",
    "fire_spread_physics": "active_front",
    "prospective-spread": "active_front",
    "prospective_spread": "active_front",
    "e6_physics": "active_front",
    "dfmc-weather": "dfmc_weather",
    "dfmc_weather": "dfmc_weather",
    "weather": "dfmc_weather",
    "e2_dfmc": "dfmc_weather",
    "prefire-vulnerability": "prefire_vulnerability",
    "prefire_vulnerability": "prefire_vulnerability",
    "e4_prefire": "prefire_vulnerability",
    "damage-validation": "damage_validation",
    "damage_validation": "damage_validation",
    "postfire-validation": "damage_validation",
    "postfire_validation": "damage_validation",
}

_TASK_REQUIRED_CATEGORIES: dict[str, tuple[str, ...]] = {
    "postfire_triage": ("optical_imagery", "elevation", "perimeters_incidents"),
    "active_front": ("weather", "fuels_canopy", "elevation", "perimeters_incidents"),
    "dfmc_weather": ("weather", "surface_stations", "elevation"),
    "prefire_vulnerability": ("fuels_canopy", "elevation", "optical_imagery"),
    "damage_validation": ("optical_imagery", "elevation", "perimeters_incidents", "damage_labels"),
}

_CATEGORY_PRIORITY: dict[str, tuple[str, ...]] = {
    "weather": ("noaa_nodd_hrrr_3km", "noaa_nodd_nam_hi_3km", "noaa_nodd_gfs_025deg"),
    "fuels_canopy": ("landfire_conus_fuels", "landfire_hi_fuels", "landfire_ak_fuels"),
    "optical_imagery": ("earth_search_sentinel2_l2a",),
    "elevation": ("usgs_3dep_elevation",),
    "perimeters_incidents": ("nifc_wfigs_perimeters", "fgdc_geoplatform_wildfires_stac"),
    "active_fire": ("nasa_firms_viirs",),
    "surface_stations": ("synoptic_raws_network", "hawaii_mesonet_stations"),
    "damage_labels": ("calfire_dins_damage_labels",),
}

_GEOJSON_GEOMETRY_TYPES = frozenset(
    {"Point", "MultiPoint", "LineString", "MultiLineString", "Polygon", "MultiPolygon", "GeometryCollection"}
)
_WKB_TYPE_NAMES: dict[int, str] = {
    1: "Point",
    2: "LineString",
    3: "Polygon",
    4: "MultiPoint",
    5: "MultiLineString",
    6: "MultiPolygon",
    7: "GeometryCollection",
}
_PROJECTED_CRS_MARKERS = (
    "UTM", "ZONE", "MERCATOR", "ALBERS", "LAMBERT", "STATEPLANE", "PROJECTED", "3857", "326", "327",
)
_WGS84_CRS_NAMES = frozenset(
    {
        "CRS84", "OGC:CRS84", "EPSG:4326", "WGS84", "WGS 84", "WGS 84 (CRS84)",
        "URN:OGC:DEF:CRS:OGC:1.3:CRS84", "URN:OGC:DEF:CRS:EPSG::4326", "URN:OGC:DEF:CRS:OGC:2:84",
    }
)


class OverlaySecurityError(SecurityError):
    """Raised when a local overlay path violates path traversal, VSI, or format rules."""


class CatalogResourceEntry(BaseModel):
    """Single curated open-license dataset entry from registry.yaml."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    resource_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    category: str = Field(min_length=1)
    protocol: str = Field(min_length=1)
    endpoint_host: str = Field(min_length=1)
    probe_path: str = "/"
    license_id: str = Field(min_length=1)
    coverage_regions: tuple[str, ...] = Field(min_length=1)
    spatial_resolution_m: float | None = Field(default=None, gt=0.0)
    temporal_cadence: str = Field(min_length=1)
    operational_latency_hours: float = Field(ge=0.0)
    temporal_start_utc: str = "2000-01-01T00:00:00Z"
    retrospective_only: bool = False
    caveats: tuple[str, ...] = ()
    fallback_ids: tuple[str, ...] = ()


class CatalogRegistry(BaseModel):
    """Validated versioned catalog registry loaded from registry.yaml."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(min_length=1)
    registry_version: str = Field(min_length=1)
    description: str = ""
    resources: tuple[CatalogResourceEntry, ...] = Field(min_length=1)

    def by_id(self) -> dict[str, CatalogResourceEntry]:
        return {entry.resource_id: entry for entry in self.resources}

    def approved_hosts(self) -> frozenset[str]:
        return DEFAULT_ALLOWED_HOSTS | frozenset(entry.endpoint_host.lower() for entry in self.resources)


class DiscoveredResource(BaseModel):
    """Discovery assessment for one catalog resource on a target AOI and date."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    resource_id: str
    name: str
    category: str
    protocol: str
    endpoint_host: str
    license_id: str
    license_verified: bool
    coverage_regions: tuple[str, ...]
    spatial_resolution_m: float | None = None
    temporal_cadence: str
    operational_latency_hours: float
    catalog_eligible: bool
    retrieved_verified: bool = False
    selected_as_primary: bool = False
    fallback_used: bool = False
    fallback_from_id: str | None = None
    availability_mode: AvailabilityMode = AvailabilityMode.ARCHIVE_VERIFIED
    observation_or_valid_time_utc: str | None = None
    issue_time_utc: str | None = None
    publication_time_utc: str | None = None
    feature_readiness_utc: str | None = None
    revision: str | None = None
    retrieval_evidence: str = "offline_catalog_snapshot_metadata_only (bytes not retrieved)"
    cloud_cover_fraction: float | None = None
    first_clear_acquisition_utc: str | None = None
    capture_lag_hours: float | None = None
    station_count_within_25km: int | None = None
    sensor_qc_flags: tuple[str, ...] = ()
    radiometry_metadata: dict[str, Any] = Field(default_factory=dict)
    unavailable_reason: str | None = None
    caveats: tuple[str, ...] = ()


class LocalOverlayValidation(BaseModel):
    """Validation summary for a local GIS analyst GeoJSON or GeoParquet overlay."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    layer_name: str
    format: str
    sha256: str
    retrieved_verified: bool = True
    valid: bool
    feature_count: int = 0
    geometry_types: tuple[str, ...] = ()
    crs: str = "OGC:CRS84"
    crs_valid: bool = True
    bbox_wgs84: tuple[float, float, float, float] | None = None
    intersects_aoi: bool = False
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


class MissingInputGap(BaseModel):
    """Explicit gap describing a missing or blocked required input for a task."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    category: str
    required_for_task: str
    candidate_resource_ids: tuple[str, ...]
    reason: str
    substitution_prohibited: bool = True


class LiveProbeResult(BaseModel):
    """Result of a bounded, netguard-validated optional HTTPS catalog probe."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    resource_id: str | None = None
    url: str
    validated_by_netguard: bool = True
    reachable: bool
    bytes_read: int = 0
    error: str | None = None


class DiscoveryReport(BaseModel):
    """Structured M5 regional data discovery report."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "honua.fire.discovery.v1"
    report_id: str
    registry_version: str
    region_id: str
    region_display_name: str
    bbox_wgs84: tuple[float, float, float, float]
    as_of_time_utc: str
    task: str
    canonical_task: str
    in_california_evidence_totals: bool
    is_prospective: bool
    probe_mode: str
    snapshot_id: str
    snapshot_sha256: str
    claim_state: ClaimState
    evidence_level: EvidenceLevel = EvidenceLevel.L1_INTEGRITY
    scenario_supported: bool
    experimental_banner: str | None = None
    skill_verdict_available: bool = False
    missing_truth_labels: bool
    catalog_eligibility_summary: dict[str, int]
    resources: tuple[DiscoveredResource, ...]
    weather_resolution_summary: dict[str, Any]
    cloud_and_imagery_summary: dict[str, Any]
    fuel_and_terrain_summary: dict[str, Any]
    local_overlays: tuple[LocalOverlayValidation, ...] = ()
    unsupported_gaps: tuple[MissingInputGap, ...] = ()
    regional_caveats: tuple[str, ...] = ()
    what_this_does_not_show: tuple[str, ...] = ()
    live_probe_results: tuple[LiveProbeResult, ...] = ()

    def resource_map(self) -> dict[str, DiscoveredResource]:
        return {res.resource_id: res for res in self.resources}


class RegionalComparison(BaseModel):
    """Side-by-side comparison of two DiscoveryReports (e.g., Paradise CA vs Lahaina Maui)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task: str
    left_region_id: str
    right_region_id: str
    weather_contrast: dict[str, Any]
    imagery_cloud_contrast: dict[str, Any]
    fuels_contrast: dict[str, Any]
    truth_labels_contrast: dict[str, Any]
    california_evidence_scope_regions: tuple[str, ...]
    excluded_non_california_regions: tuple[str, ...]
    summary_notes: tuple[str, ...]


@dataclass
class _OverlayAccum:
    """Mutable accumulator for geometry/CRS validation across GeoJSON and GeoParquet overlays."""

    geom_types: set[str] = field(default_factory=set)
    coords: list[tuple[float, float]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def bbox(self) -> tuple[float, float, float, float] | None:
        if not self.coords:
            return None
        lons = [c[0] for c in self.coords]
        lats = [c[1] for c in self.coords]
        return (min(lons), min(lats), max(lons), max(lats))


def _parse_utc(value: datetime | str, *, label: str) -> datetime:
    if isinstance(value, str):
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError as exc:
            raise TemporalCutoffError(f"Invalid ISO-8601 timestamp for {label}: {value!r}") from exc
    elif isinstance(value, datetime):
        dt = value
    else:
        raise TemporalCutoffError(
            f"{label} must be a datetime or ISO-8601 string, got {type(value).__name__}."
        )
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise TemporalCutoffError(f"{label} ({dt.isoformat()}) must be timezone-aware (UTC required).")
    return dt.astimezone(UTC)


def _validate_bbox_wgs84(
    bbox_wgs84: tuple[float, float, float, float] | Sequence[float],
) -> tuple[float, float, float, float]:
    if len(bbox_wgs84) != 4:
        raise ValueError(
            f"bbox_wgs84 must have 4 coordinates (min_lon, min_lat, max_lon, max_lat), got {len(bbox_wgs84)}."
        )
    min_lon, min_lat, max_lon, max_lat = (float(v) for v in bbox_wgs84)
    vals = (min_lon, min_lat, max_lon, max_lat)
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"bbox_wgs84 coordinates must be finite numbers: {vals!r}")
    if not (-180.0 <= min_lon < max_lon <= 180.0):
        raise ValueError(f"Invalid WGS84 longitude bounds: min_lon={min_lon}, max_lon={max_lon}")
    if not (-90.0 <= min_lat < max_lat <= 90.0):
        raise ValueError(f"Invalid WGS84 latitude bounds: min_lat={min_lat}, max_lat={max_lat}")
    return vals


def normalize_task_name(task: str) -> str:
    """Normalize CLI or canonical task names to a supported canonical task ID."""
    cleaned = task.strip().lower()
    if cleaned not in _TASK_ALIASES:
        raise ValueError(
            f"Unsupported discovery task {task!r}. Supported tasks: {sorted(set(_TASK_ALIASES.values()))}"
        )
    return _TASK_ALIASES[cleaned]


def load_registry(registry_path: Path | str | None = None) -> CatalogRegistry:
    """Load and validate registry.yaml, enforcing permissive open licenses and HTTPS hosts."""
    path = Path(registry_path) if registry_path is not None else _DEFAULT_REGISTRY_PATH
    raw = load_safe_yaml(path)
    if not isinstance(raw, dict):
        raise ValueError(f"Catalog registry {path} must deserialize to a YAML mapping.")

    registry = CatalogRegistry.model_validate(raw)
    seen_ids: set[str] = set()
    for entry in registry.resources:
        if entry.resource_id in seen_ids:
            raise ValueError(f"Duplicate resource_id in catalog registry: {entry.resource_id!r}")
        seen_ids.add(entry.resource_id)
        assert_open_license(entry.license_id, asset_name=entry.resource_id)
        probe_path = entry.probe_path if entry.probe_path.startswith("/") else f"/{entry.probe_path}"
        validate_url(f"https://{entry.endpoint_host}{probe_path}", allowed_hosts=None, resolve_dns=False)

    for entry in registry.resources:
        for fb_id in entry.fallback_ids:
            if fb_id not in seen_ids:
                raise ValueError(
                    f"Resource {entry.resource_id!r} references unknown fallback_id {fb_id!r}."
                )
    return registry


def get_approved_catalog_hosts(registry: CatalogRegistry | None = None) -> frozenset[str]:
    """Return the approved HTTPS host allowlist derived from netguard defaults and registry.yaml."""
    return (registry if registry is not None else load_registry()).approved_hosts()


def validate_live_probe_url(
    url: str, *, allowed_hosts: Collection[str] | None = None, resolve_dns: bool = False
) -> str:
    """Validate an optional live discovery probe URL strictly through netguard.validate_url."""
    hosts = allowed_hosts if allowed_hosts is not None else get_approved_catalog_hosts()
    return validate_url(url, allowed_hosts=hosts, resolve_dns=resolve_dns)


# ---------------------------------------------------------------------------
# Local GIS analyst overlay validation (GeoJSON & GeoParquet)
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_overlay_path(layer_path: Path | str, *, allowed_local_root: Path | str | None = None) -> Path:
    raw_str = str(layer_path)
    if "\x00" in raw_str:
        raise OverlaySecurityError(f"Local overlay path contains null byte: {raw_str!r}")
    assert_no_vsi_path(raw_str)

    p = Path(raw_str)
    if ".." in p.parts:
        raise OverlaySecurityError(
            f"Path traversal component ('..') is prohibited in local overlay path: {raw_str!r}"
        )
    assert_safe_data_file(p)
    suffix = p.suffix.lower()
    if suffix not in _ALLOWED_OVERLAY_EXTENSIONS:
        raise OverlaySecurityError(
            f"Unsupported local overlay format {suffix!r} for {p.name!r}. "
            f"Allowed formats: {sorted(_ALLOWED_OVERLAY_EXTENSIONS)}"
        )
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Local overlay file does not exist: {p.name}")

    resolved = p.resolve()
    if allowed_local_root is not None:
        try:
            resolved.relative_to(Path(allowed_local_root).resolve())
        except ValueError as exc:
            raise OverlaySecurityError(
                f"Local overlay {p.name!r} escapes allowed_local_root directory."
            ) from exc
    elif p.is_symlink():
        raise OverlaySecurityError(
            f"Symlink local overlay {p.name!r} rejected without an explicit allowed_local_root."
        )
    return resolved


def _is_wgs84_crs_name(text: str) -> bool:
    norm = " ".join(text.strip().upper().split())
    return not any(m in norm for m in _PROJECTED_CRS_MARKERS) and norm in _WGS84_CRS_NAMES


def _is_wgs84_crs_spec(crs_obj: Any) -> bool:
    if crs_obj is None:
        return True
    if isinstance(crs_obj, str):
        return _is_wgs84_crs_name(crs_obj)
    if isinstance(crs_obj, dict):
        crs_id = crs_obj.get("id")
        if isinstance(crs_id, dict) and crs_id.get("authority") and crs_id.get("code") is not None:
            auth = str(crs_id.get("authority", "")).strip().upper()
            code = str(crs_id.get("code", "")).strip().upper()
            return (auth == "EPSG" and code == "4326") or (auth == "OGC" and code == "CRS84")
        if str(crs_obj.get("type", "")).strip().lower() == "projectedcrs":
            return False
        name = crs_obj.get("name")
        if isinstance(name, str) and name.strip():
            return _is_wgs84_crs_name(name)
        props = crs_obj.get("properties")
        if isinstance(props, dict) and isinstance(props.get("name"), str):
            return _is_wgs84_crs_name(props["name"])
    return False


def _describe_crs(crs_obj: Any) -> str:
    if crs_obj is None:
        return "OGC:CRS84"
    if isinstance(crs_obj, str):
        return crs_obj
    if isinstance(crs_obj, dict):
        crs_id = crs_obj.get("id")
        if isinstance(crs_id, dict) and crs_id.get("authority") and crs_id.get("code"):
            return f"{crs_id['authority']}:{crs_id['code']}"
        if crs_obj.get("name"):
            return str(crs_obj["name"])
        props = crs_obj.get("properties")
        if isinstance(props, dict) and props.get("name"):
            return str(props["name"])
    return "UNKNOWN_CRS"


def _validate_position(pos: Any, acc: _OverlayAccum) -> None:
    if not isinstance(pos, (list, tuple)) or len(pos) < 2:
        acc.errors.append("Geometry position must be a [lon, lat] sequence of at least 2 numbers.")
        return
    try:
        lon, lat = float(pos[0]), float(pos[1])
    except (TypeError, ValueError):
        acc.errors.append(f"Non-numeric geometry coordinate encountered: {pos!r}")
        return
    if not (math.isfinite(lon) and math.isfinite(lat)):
        acc.errors.append(f"Non-finite geometry coordinate encountered: {(lon, lat)!r}")
        return
    if not (-180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0):
        acc.errors.append(
            f"Coordinate ({lon}, {lat}) is outside WGS84 lon/lat bounds [-180,180]x[-90,90] (possible unprojected CRS)."
        )
        return
    acc.coords.append((lon, lat))


def _validate_linear_ring(ring: Any, acc: _OverlayAccum) -> None:
    if not isinstance(ring, list) or len(ring) < 4:
        acc.errors.append("Polygon linear ring must have at least 4 positions.")
        return
    ring_start = len(acc.coords)
    for pos in ring:
        _validate_position(pos, acc)
    if len(acc.coords) - ring_start == len(ring) and acc.coords[ring_start] != acc.coords[-1]:
        acc.errors.append("Polygon linear ring is not closed (first position != last position).")


def _validate_pos_seq(coords: Any, acc: _OverlayAccum, min_len: int, empty_error: str) -> None:
    if not isinstance(coords, list) or len(coords) < min_len:
        acc.errors.append(empty_error)
        return
    for pos in coords:
        _validate_position(pos, acc)


def _validate_multi_linestring(coords: Any, acc: _OverlayAccum) -> None:
    if not isinstance(coords, list) or not coords:
        acc.errors.append("MultiLineString must contain at least one LineString.")
        return
    for line in coords:
        _validate_pos_seq(
            line, acc, 2, "Each LineString in MultiLineString must contain at least 2 positions."
        )


def _validate_polygon(coords: Any, acc: _OverlayAccum, empty_error: str) -> None:
    if not isinstance(coords, list) or not coords:
        acc.errors.append(empty_error)
        return
    for ring in coords:
        _validate_linear_ring(ring, acc)


def _validate_multi_polygon(coords: Any, acc: _OverlayAccum) -> None:
    if not isinstance(coords, list) or not coords:
        acc.errors.append("MultiPolygon must contain at least one Polygon.")
        return
    for poly in coords:
        _validate_polygon(
            poly, acc, "Each Polygon in MultiPolygon must contain at least one linear ring."
        )


_GEOJSON_COORD_VALIDATORS: dict[str, Callable[[Any, _OverlayAccum], None]] = {
    "Point": _validate_position,
    "MultiPoint": lambda c, acc: _validate_pos_seq(c, acc, 1, "MultiPoint must contain at least one position."),
    "LineString": lambda c, acc: _validate_pos_seq(c, acc, 2, "LineString must contain at least 2 positions."),
    "MultiLineString": _validate_multi_linestring,
    "Polygon": lambda c, acc: _validate_polygon(c, acc, "Polygon must contain at least one linear ring."),
    "MultiPolygon": _validate_multi_polygon,
}


def _validate_geojson_geometry(geom: Any, acc: _OverlayAccum) -> None:
    if not isinstance(geom, dict):
        acc.errors.append("Geometry object must be a JSON object.")
        return
    gtype = geom.get("type")
    if gtype not in _GEOJSON_GEOMETRY_TYPES:
        acc.errors.append(f"Unsupported or missing GeoJSON geometry type: {gtype!r}")
        return
    acc.geom_types.add(gtype)

    if gtype == "GeometryCollection":
        geoms = geom.get("geometries")
        if not isinstance(geoms, list) or not geoms:
            acc.errors.append("GeometryCollection must contain a non-empty 'geometries' list.")
            return
        for sub in geoms:
            _validate_geojson_geometry(sub, acc)
        return

    _GEOJSON_COORD_VALIDATORS[gtype](geom.get("coordinates"), acc)


def _read_wkb_uint32(buf: bytes, offset: int, endian: str, err: str, acc: _OverlayAccum) -> tuple[int, int] | None:
    if offset + 4 > len(buf):
        acc.errors.append(err)
        return None
    return struct.unpack_from(f"{endian}I", buf, offset)[0], offset + 4


def _read_wkb_header(buf: bytes, offset: int, acc: _OverlayAccum) -> tuple[str, int, str, int, int] | None:
    if offset + 5 > len(buf):
        acc.errors.append("Unexpected end of WKB geometry header.")
        return None
    byte_order = buf[offset]
    if byte_order not in (0, 1):
        acc.errors.append(f"Invalid WKB byte order flag: {byte_order!r}")
        return None
    endian = ">" if byte_order == 0 else "<"
    raw_type = struct.unpack_from(f"{endian}I", buf, offset + 1)[0]
    offset += 5 + (4 if (raw_type & 0x20000000) else 0)
    has_z = bool(raw_type & 0x80000000) or (1000 <= (raw_type & 0xFFFF) < 2000) or (3000 <= (raw_type & 0xFFFF) < 4000)
    has_m = bool(raw_type & 0x40000000) or (2000 <= (raw_type & 0xFFFF) < 4000)
    base_type = (raw_type & 0xFF) if (raw_type & 0xE0000000) else (raw_type % 1000)
    gname = _WKB_TYPE_NAMES.get(base_type)
    if gname is None:
        acc.errors.append(f"Unsupported WKB geometry type code: {raw_type}")
        return None
    return endian, base_type, gname, (2 + int(has_z) + int(has_m)) * 8, offset


def _read_wkb_point(
    buf: bytes, offset: int, endian: str, stride: int, acc: _OverlayAccum
) -> tuple[tuple[float, float] | None, int]:
    if offset + stride > len(buf):
        acc.errors.append("Truncated WKB coordinate tuple.")
        return None, len(buf)
    x, y = struct.unpack_from(f"{endian}dd", buf, offset)
    next_off = offset + stride
    if not (math.isfinite(x) and math.isfinite(y)):
        acc.errors.append(f"Non-finite WKB coordinate: {(x, y)!r}")
        return None, next_off
    if not (-180.0 <= x <= 180.0 and -90.0 <= y <= 90.0):
        acc.errors.append(f"WKB coordinate ({x}, {y}) is outside WGS84 lon/lat bounds [-180,180]x[-90,90].")
        return None, next_off
    acc.coords.append((x, y))
    return (x, y), next_off


def _read_wkb_linestring(buf: bytes, offset: int, endian: str, stride: int, acc: _OverlayAccum) -> int:
    parsed = _read_wkb_uint32(buf, offset, endian, "Truncated WKB LineString count.", acc)
    if parsed is None:
        return len(buf)
    n_pts, offset = parsed
    if n_pts < 2:
        acc.errors.append("WKB LineString must have at least 2 points.")
    for _ in range(n_pts):
        _, offset = _read_wkb_point(buf, offset, endian, stride, acc)
    return offset


def _read_wkb_ring(buf: bytes, offset: int, endian: str, stride: int, acc: _OverlayAccum) -> int:
    parsed = _read_wkb_uint32(buf, offset, endian, "Truncated WKB Polygon ring length.", acc)
    if parsed is None:
        return len(buf)
    n_pts, offset = parsed
    if n_pts < 4:
        acc.errors.append("WKB Polygon ring must have at least 4 points.")
    first_pt: tuple[float, float] | None = None
    last_pt: tuple[float, float] | None = None
    for idx in range(n_pts):
        pt, offset = _read_wkb_point(buf, offset, endian, stride, acc)
        if idx == 0:
            first_pt = pt
        last_pt = pt
    if first_pt is not None and last_pt is not None and first_pt != last_pt:
        acc.errors.append("WKB Polygon ring is not closed.")
    return offset


def _read_wkb_polygon(buf: bytes, offset: int, endian: str, stride: int, acc: _OverlayAccum) -> int:
    parsed = _read_wkb_uint32(buf, offset, endian, "Truncated WKB Polygon ring count.", acc)
    if parsed is None:
        return len(buf)
    n_rings, offset = parsed
    if n_rings < 1:
        acc.errors.append("WKB Polygon must have at least 1 ring.")
    for _ in range(n_rings):
        offset = _read_wkb_ring(buf, offset, endian, stride, acc)
        if offset >= len(buf):
            break
    return offset


def _read_wkb_geom(buf: bytes, offset: int, acc: _OverlayAccum) -> int:
    header = _read_wkb_header(buf, offset, acc)
    if header is None:
        return len(buf)
    endian, base_type, gname, stride, offset = header
    acc.geom_types.add(gname)

    if base_type == 1:
        return _read_wkb_point(buf, offset, endian, stride, acc)[1]
    if base_type == 2:
        return _read_wkb_linestring(buf, offset, endian, stride, acc)
    if base_type == 3:
        return _read_wkb_polygon(buf, offset, endian, stride, acc)
    if base_type in (4, 5, 6, 7):
        parsed = _read_wkb_uint32(buf, offset, endian, f"Truncated WKB {gname} child count.", acc)
        if parsed is None:
            return len(buf)
        n_geoms, offset = parsed
        for _ in range(n_geoms):
            offset = _read_wkb_geom(buf, offset, acc)
    return offset


def _parse_wkb_geometry(raw: bytes, acc: _OverlayAccum) -> None:
    """Minimal pure-Python WKB validator & coordinate extractor (Point/LineString/Polygon/Multi*)."""
    if len(raw) < 5:
        acc.errors.append("WKB geometry payload is truncated (< 5 bytes).")
        return
    _read_wkb_geom(raw, 0, acc)


def _validate_geojson_features(features: Any, acc: _OverlayAccum) -> int:
    if not isinstance(features, list):
        acc.errors.append("GeoJSON FeatureCollection missing 'features' array.")
        return 0
    if not features:
        acc.warnings.append("GeoJSON FeatureCollection contains 0 features.")
    for feat in features:
        if not isinstance(feat, dict) or feat.get("type") != "Feature":
            acc.errors.append("FeatureCollection item is not a valid GeoJSON Feature object.")
            continue
        geom = feat.get("geometry")
        if geom is None:
            acc.warnings.append("Feature encountered with null geometry.")
            continue
        _validate_geojson_geometry(geom, acc)
    return len(features)


def _validate_geojson_overlay(
    resolved: Path, acc: _OverlayAccum
) -> tuple[int, str, bool, tuple[float, float, float, float] | None]:
    payload = load_safe_json(resolved)
    crs_label, crs_valid, feature_count = "OGC:CRS84", True, 0
    if not isinstance(payload, dict):
        acc.errors.append("GeoJSON root must be a JSON object.")
        return feature_count, crs_label, crs_valid, None

    if "crs" in payload:
        crs_label = _describe_crs(payload["crs"])
        if not _is_wgs84_crs_spec(payload["crs"]):
            crs_valid = False
            acc.errors.append(
                f"GeoJSON declares non-WGS84 CRS {crs_label!r}; RFC 7946 requires WGS84 (OGC:CRS84 / EPSG:4326)."
            )

    obj_type = payload.get("type")
    if obj_type == "FeatureCollection":
        feature_count = _validate_geojson_features(payload.get("features"), acc)
    elif obj_type == "Feature":
        feature_count = 1
        geom = payload.get("geometry")
        if geom is None:
            acc.errors.append("Single GeoJSON Feature has null geometry.")
        else:
            _validate_geojson_geometry(geom, acc)
    elif obj_type in _GEOJSON_GEOMETRY_TYPES:
        feature_count = 1
        _validate_geojson_geometry(payload, acc)
    else:
        acc.errors.append(f"Unrecognized GeoJSON root type: {obj_type!r}")
    return feature_count, crs_label, crs_valid, acc.bbox()


def _parse_geoparquet_geo_meta(
    raw_geo: bytes | None, column_names: list[str], acc: _OverlayAccum
) -> tuple[str | None, str, str, bool, tuple[float, float, float, float] | None]:
    if raw_geo is None:
        if "geometry" in column_names:
            acc.warnings.append(
                "Parquet file contains a 'geometry' column without GeoParquet 'geo' schema metadata; assuming WGS84 only after coordinate bounds check."
            )
            return "geometry", "WKB", "MISSING_GEO_METADATA", True, None
        acc.errors.append("Parquet file lacks both GeoParquet 'geo' schema metadata and a 'geometry' column.")
        return None, "WKB", "OGC:CRS84", False, None

    try:
        geo_meta = json.loads(raw_geo.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        acc.errors.append(f"Invalid GeoParquet 'geo' JSON metadata: {exc}")
        return None, "WKB", "OGC:CRS84", True, None

    if not isinstance(geo_meta, dict):
        return None, "WKB", "OGC:CRS84", True, None

    primary_col = geo_meta.get("primary_column")
    columns_meta = geo_meta.get("columns", {})
    if not primary_col or not isinstance(columns_meta, dict) or primary_col not in columns_meta:
        acc.errors.append("GeoParquet 'geo' metadata missing valid 'primary_column' definition.")
        return primary_col, "WKB", "OGC:CRS84", True, None

    col_spec = columns_meta[primary_col]
    encoding = str(col_spec.get("encoding", "WKB"))
    crs_obj = col_spec.get("crs")
    crs_label = _describe_crs(crs_obj)
    crs_valid = _is_wgs84_crs_spec(crs_obj)
    if not crs_valid:
        acc.errors.append(
            f"GeoParquet primary column {primary_col!r} uses non-WGS84 CRS {crs_label!r}; WGS84 (OGC:CRS84 / EPSG:4326) is required."
        )
    meta_bbox: tuple[float, float, float, float] | None = None
    if isinstance(col_spec.get("bbox"), list) and len(col_spec["bbox"]) == 4:
        try:
            meta_bbox = _validate_bbox_wgs84(col_spec["bbox"])
        except ValueError as exc:
            acc.errors.append(f"Invalid GeoParquet metadata bbox: {exc}")
    return primary_col, encoding, crs_label, crs_valid, meta_bbox


def _scan_geoparquet_column(col_values: Sequence[Any], primary_col: str, encoding: str, acc: _OverlayAccum) -> None:
    for val in col_values:
        if val is None:
            acc.warnings.append("Null geometry row encountered in GeoParquet.")
        elif isinstance(val, (bytes, bytearray, memoryview)):
            _parse_wkb_geometry(bytes(val), acc)
        elif isinstance(val, str):
            try:
                geom_obj = json.loads(val)
            except json.JSONDecodeError:
                acc.errors.append(f"Invalid GeoJSON string in GeoParquet column {primary_col!r}.")
                continue
            _validate_geojson_geometry(geom_obj, acc)
        else:
            acc.errors.append(
                f"Unsupported GeoParquet geometry cell type {type(val).__name__} (encoding={encoding!r})."
            )


def _validate_geoparquet_overlay(
    resolved: Path, acc: _OverlayAccum
) -> tuple[int, str, bool, tuple[float, float, float, float] | None]:
    table = pq.read_table(resolved)
    metadata = table.schema.metadata or {}
    primary_col, encoding, crs_label, crs_valid, meta_bbox = _parse_geoparquet_geo_meta(
        metadata.get(b"geo"), list(table.column_names), acc
    )
    if primary_col is not None:
        if primary_col not in table.column_names:
            acc.errors.append(f"Declared primary geometry column {primary_col!r} not found in Parquet columns.")
        else:
            _scan_geoparquet_column(table[primary_col].to_pylist(), primary_col, encoding, acc)
    return int(table.num_rows), crs_label, crs_valid, acc.bbox() or meta_bbox


def validate_local_overlay(
    layer_path: Path | str,
    *,
    aoi_bbox_wgs84: tuple[float, float, float, float],
    allowed_local_root: Path | str | None = None,
) -> LocalOverlayValidation:
    """Validate a local GeoJSON or GeoParquet analyst overlay with CRS, geometry, and security checks."""
    resolved = _validate_overlay_path(layer_path, allowed_local_root=allowed_local_root)
    acc = _OverlayAccum()
    is_geojson = resolved.suffix.lower() in (".geojson", ".json")
    fmt = "GeoJSON" if is_geojson else "GeoParquet"
    validator = _validate_geojson_overlay if is_geojson else _validate_geoparquet_overlay
    feature_count, crs_label, crs_valid, overlay_bbox = validator(resolved, acc)

    intersects = bool(overlay_bbox is not None and bboxes_intersect(overlay_bbox, aoi_bbox_wgs84))
    if overlay_bbox is not None and not intersects:
        acc.warnings.append(
            f"Local overlay {resolved.name!r} bounding box {overlay_bbox} does not intersect requested AOI {aoi_bbox_wgs84}."
        )

    return LocalOverlayValidation(
        layer_name=resolved.name,
        format=fmt,
        sha256=_sha256_file(resolved),
        retrieved_verified=True,
        valid=not acc.errors and crs_valid,
        feature_count=feature_count,
        geometry_types=tuple(sorted(acc.geom_types)),
        crs=crs_label,
        crs_valid=crs_valid,
        bbox_wgs84=overlay_bbox,
        intersects_aoi=intersects,
        errors=tuple(acc.errors),
        warnings=tuple(acc.warnings),
    )


# ---------------------------------------------------------------------------
# Core Discovery Resolver
# ---------------------------------------------------------------------------


def _unavailable_obs(
    resource_id: str, mode: AvailabilityMode, reason: str
) -> tuple[bool, SnapshotResourceObservation]:
    return False, SnapshotResourceObservation(
        resource_id=resource_id,
        catalog_eligible=False,
        retrieved_verified=False,
        availability_mode=mode,
        unavailable_reason=reason,
    )


def _evaluate_resource_against_snapshot(
    entry: CatalogResourceEntry,
    snapshot: OfflineCatalogSnapshot,
    as_of_utc: datetime,
    *,
    is_prospective: bool,
) -> tuple[bool, SnapshotResourceObservation]:
    """Determine offline catalog eligibility for one registry entry."""
    temporal_start = _parse_utc(entry.temporal_start_utc, label=f"{entry.resource_id}.temporal_start_utc")
    obs = snapshot.resources.get(entry.resource_id)

    if as_of_utc < temporal_start:
        return _unavailable_obs(
            entry.resource_id,
            AvailabilityMode.ARCHIVE_VERIFIED,
            f"Requested date {as_of_utc.strftime('%Y-%m-%dT%H:%M:%SZ')} predates "
            f"{entry.resource_id} archive start ({entry.temporal_start_utc}).",
        )

    if obs is not None:
        if entry.retrospective_only and is_prospective:
            return _unavailable_obs(
                entry.resource_id,
                AvailabilityMode.MODELLED_LATENCY,
                f"{entry.resource_id} is retrospective-only and unavailable for prospective "
                f"scenario cutoff {as_of_utc.strftime('%Y-%m-%dT%H:%M:%SZ')}.",
            )
        return obs.catalog_eligible, obs

    if not any(code in snapshot.coverage_region_codes for code in entry.coverage_regions):
        return _unavailable_obs(
            entry.resource_id,
            AvailabilityMode.ARCHIVE_VERIFIED,
            f"{entry.resource_id} covers {list(entry.coverage_regions)}, which does not include "
            f"region {snapshot.region_id!r} ({list(snapshot.coverage_region_codes)}).",
        )

    if entry.retrospective_only and is_prospective:
        return _unavailable_obs(
            entry.resource_id,
            AvailabilityMode.MODELLED_LATENCY,
            f"{entry.resource_id} is retrospective-only and unavailable for prospective cutoffs.",
        )

    mode = AvailabilityMode.MODELLED_LATENCY if is_prospective else AvailabilityMode.ARCHIVE_VERIFIED
    return True, SnapshotResourceObservation(
        resource_id=entry.resource_id,
        catalog_eligible=True,
        retrieved_verified=False,
        availability_mode=mode,
        observation_or_valid_time_utc=as_of_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        retrieval_evidence="offline_catalog_snapshot_metadata_only (bytes not retrieved)",
    )


def _run_live_probes(
    entries: Sequence[CatalogResourceEntry],
    eligible_ids: set[str],
    *,
    allowed_hosts: frozenset[str],
    live_probe_urls: Sequence[str] | None,
) -> tuple[LiveProbeResult, ...]:
    """Run bounded, netguard-validated HTTPS probes (zero redirects)."""
    if live_probe_urls is not None:
        targets: list[tuple[str | None, str]] = [
            (None, validate_url(u, allowed_hosts=allowed_hosts, resolve_dns=False))
            for u in live_probe_urls
        ]
    else:
        targets = []
        for entry in entries:
            if entry.resource_id not in eligible_ids:
                continue
            probe_path = entry.probe_path if entry.probe_path.startswith("/") else f"/{entry.probe_path}"
            url = validate_url(f"https://{entry.endpoint_host}{probe_path}", allowed_hosts=allowed_hosts, resolve_dns=False)
            targets.append((entry.resource_id, url))

    results: list[LiveProbeResult] = []
    for res_id, validated_url in targets:
        try:
            payload = safe_https_get(
                validated_url,
                offline=False,
                allowed_hosts=allowed_hosts,
                timeout_seconds=_LIVE_PROBE_TIMEOUT_SECONDS,
                max_bytes=_LIVE_PROBE_MAX_BYTES,
            )
            results.append(
                LiveProbeResult(resource_id=res_id, url=validated_url, reachable=True, bytes_read=len(payload))
            )
        except NetworkPolicyError:
            raise
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            results.append(
                LiveProbeResult(
                    resource_id=res_id, url=validated_url, reachable=False, error=f"{type(exc).__name__}: {exc}"
                )
            )
    return tuple(results)


def _select_primary_resources(
    eval_obs: dict[str, tuple[bool, SnapshotResourceObservation]],
) -> tuple[dict[str, str | None], dict[str, str]]:
    primary_by_category: dict[str, str | None] = {}
    fallback_origin: dict[str, str] = {}
    for category, priority_ids in _CATEGORY_PRIORITY.items():
        selected: str | None = None
        preferred_id = priority_ids[0]
        for idx, rid in enumerate(priority_ids):
            if eval_obs[rid][0]:
                selected = rid
                if idx > 0 and not eval_obs[preferred_id][0]:
                    fallback_origin[rid] = preferred_id
                break
        primary_by_category[category] = selected
    return primary_by_category, fallback_origin


def _build_discovered_resources(
    registry: CatalogRegistry,
    eval_obs: dict[str, tuple[bool, SnapshotResourceObservation]],
    primary_by_category: dict[str, str | None],
    fallback_origin: dict[str, str],
) -> tuple[list[DiscoveredResource], set[str]]:
    discovered: list[DiscoveredResource] = []
    eligible_ids: set[str] = set()
    for entry in registry.resources:
        eligible, obs = eval_obs[entry.resource_id]
        if eligible:
            eligible_ids.add(entry.resource_id)
        fallback_from = fallback_origin.get(entry.resource_id)
        discovered.append(
            DiscoveredResource(
                resource_id=entry.resource_id,
                name=entry.name,
                category=entry.category,
                protocol=entry.protocol,
                endpoint_host=entry.endpoint_host,
                license_id=entry.license_id,
                license_verified=True,
                coverage_regions=entry.coverage_regions,
                spatial_resolution_m=entry.spatial_resolution_m,
                temporal_cadence=entry.temporal_cadence,
                operational_latency_hours=entry.operational_latency_hours,
                catalog_eligible=eligible,
                retrieved_verified=bool(obs.retrieved_verified),
                selected_as_primary=(primary_by_category.get(entry.category) == entry.resource_id),
                fallback_used=fallback_from is not None,
                fallback_from_id=fallback_from,
                availability_mode=obs.availability_mode,
                observation_or_valid_time_utc=obs.observation_or_valid_time_utc,
                issue_time_utc=obs.issue_time_utc,
                publication_time_utc=obs.publication_time_utc,
                feature_readiness_utc=obs.feature_readiness_utc,
                revision=obs.revision,
                retrieval_evidence=obs.retrieval_evidence,
                cloud_cover_fraction=obs.cloud_cover_fraction,
                first_clear_acquisition_utc=obs.first_clear_acquisition_utc,
                capture_lag_hours=obs.capture_lag_hours,
                station_count_within_25km=obs.station_count_within_25km,
                sensor_qc_flags=obs.sensor_qc_flags,
                radiometry_metadata=dict(obs.radiometry_metadata),
                unavailable_reason=obs.unavailable_reason,
                caveats=tuple(dict.fromkeys((*entry.caveats, *obs.caveats))),
            )
        )
    return discovered, eligible_ids


def _collect_unsupported_gaps(
    canonical_task: str,
    require_truth_labels: bool,
    primary_by_category: dict[str, str | None],
    res_by_id: dict[str, DiscoveredResource],
    overlay_validations: Sequence[LocalOverlayValidation],
) -> list[MissingInputGap]:
    required_categories = list(_TASK_REQUIRED_CATEGORIES[canonical_task])
    if require_truth_labels and "damage_labels" not in required_categories:
        required_categories.append("damage_labels")

    gaps: list[MissingInputGap] = []
    for cat in required_categories:
        candidates = _CATEGORY_PRIORITY.get(cat, ())
        primary_id = primary_by_category.get(cat)
        if primary_id is None:
            reasons = [
                f"{cid}: {res_by_id[cid].unavailable_reason or 'unavailable'}"
                for cid in candidates
                if cid in res_by_id
            ]
            gaps.append(
                MissingInputGap(
                    category=cat,
                    required_for_task=canonical_task,
                    candidate_resource_ids=candidates,
                    reason=(
                        f"No eligible permissive-open-license resource for required category '{cat}' "
                        f"({'; '.join(reasons)})."
                    ),
                )
            )
        elif cat == "optical_imagery":
            s2 = res_by_id[primary_id]
            if s2.cloud_cover_fraction is not None and s2.cloud_cover_fraction >= _OPTICAL_MAX_USABLE_CLOUD_FRACTION:
                gaps.append(
                    MissingInputGap(
                        category="optical_imagery",
                        required_for_task=canonical_task,
                        candidate_resource_ids=candidates,
                        reason=(
                            f"Optical imagery ({primary_id}) is {s2.cloud_cover_fraction * 100:.0f}% "
                            "cloud-occluded near cutoff with no permitted SAR fallback; "
                            "substituting retrospective clear-scene imagery is prohibited."
                        ),
                    )
                )

    for ov in overlay_validations:
        if not ov.valid:
            gaps.append(
                MissingInputGap(
                    category="local_overlay",
                    required_for_task=canonical_task,
                    candidate_resource_ids=(ov.layer_name,),
                    reason=f"Local overlay {ov.layer_name!r} failed validation: {'; '.join(ov.errors)}",
                )
            )
    return gaps


def _build_regional_summaries(
    primary_by_category: dict[str, str | None],
    res_by_id: dict[str, DiscoveredResource],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    hrrr, nam_hi, gfs = (
        res_by_id["noaa_nodd_hrrr_3km"],
        res_by_id["noaa_nodd_nam_hi_3km"],
        res_by_id["noaa_nodd_gfs_025deg"],
    )
    weather_primary_id = primary_by_category.get("weather")
    weather_primary = res_by_id[weather_primary_id] if weather_primary_id else None
    gfs_ratio = round((gfs.spatial_resolution_m or 27750.0) / (hrrr.spatial_resolution_m or 3000.0), 2)
    weather_summary: dict[str, Any] = {
        "hrrr_3km_available": hrrr.catalog_eligible,
        "primary_weather_id": weather_primary_id,
        "primary_resolution_m": weather_primary.spatial_resolution_m if weather_primary else None,
        "primary_cadence": weather_primary.temporal_cadence if weather_primary else None,
        "fallback_used": bool(weather_primary and weather_primary.fallback_used),
        "available_weather_ids": [rid for rid in _CATEGORY_PRIORITY["weather"] if res_by_id[rid].catalog_eligible],
        "gfs_fallback_available": gfs.catalog_eligible,
        "nam_hi_fallback_available": nam_hi.catalog_eligible,
        "gfs_vs_hrrr_resolution_ratio": gfs_ratio,
        "resolution_gap_note": (
            "CONUS hourly HRRR 3 km available (apply LCC grid-to-earth wind rotation)."
            if hrrr.catalog_eligible
            else (
                "CONUS HRRR 3 km unavailable outside continental US; falling back to "
                f"NAM-HI 3 km (6-hourly init, available={nam_hi.catalog_eligible}) and "
                f"GFS 0.25 deg (~27.75 km, {gfs_ratio}x coarser than HRRR, available={gfs.catalog_eligible})."
            )
        ),
    }

    s2 = res_by_id["earth_search_sentinel2_l2a"]
    cloud_summary: dict[str, Any] = {
        "sentinel2_eligible": s2.catalog_eligible,
        "cloud_cover_fraction": s2.cloud_cover_fraction,
        "first_clear_acquisition_utc": s2.first_clear_acquisition_utc,
        "capture_lag_hours": s2.capture_lag_hours,
        "boa_offset_applied": s2.radiometry_metadata.get("earthsearch:boa_offset_applied"),
        "processing_baseline": s2.radiometry_metadata.get("s2:processing_baseline"),
        "cloud_caveat_flagged": bool(s2.cloud_cover_fraction is not None and s2.cloud_cover_fraction >= 0.30),
    }

    fuels_primary_id = primary_by_category.get("fuels_canopy")
    fuels_primary = res_by_id[fuels_primary_id] if fuels_primary_id else None
    fuel_summary: dict[str, Any] = {
        "primary_fuels_id": fuels_primary_id,
        "primary_fuels_resolution_m": fuels_primary.spatial_resolution_m if fuels_primary else None,
        "landfire_conus_available": res_by_id["landfire_conus_fuels"].catalog_eligible,
        "landfire_hi_available": res_by_id["landfire_hi_fuels"].catalog_eligible,
        "invasive_grass_fuel_caveat": fuels_primary_id == "landfire_hi_fuels",
        "canopy_height_scaling_rule": "LANDFIRE CH is encoded in decimeters; divide by 10 (CH / 10) for meters.",
        "elevation_3dep_available": res_by_id["usgs_3dep_elevation"].catalog_eligible,
    }
    return weather_summary, cloud_summary, fuel_summary


def _build_regional_caveats_and_limitations(
    snapshot: OfflineCatalogSnapshot,
    res_by_id: dict[str, DiscoveredResource],
    fuels_primary_id: str | None,
    missing_truth_labels: bool,
    is_prospective: bool,
) -> tuple[list[str], list[str]]:
    caveats: list[str] = []
    if not res_by_id["noaa_nodd_hrrr_3km"].catalog_eligible:
        caveats.append(
            "HRRR 3 km is CONUS-only and unavailable for this AOI; fallback weather (NAM-HI 6-hourly init / GFS 0.25 deg ~27.75 km) introduces cadence and spatial resolution degradation."
        )
    s2 = res_by_id["earth_search_sentinel2_l2a"]
    if s2.cloud_cover_fraction is not None and s2.cloud_cover_fraction >= 0.30:
        caveats.append(
            f"High cloud occlusion ({s2.cloud_cover_fraction * 100:.0f}%) from trade-wind/orographic clouds or smoke degrades timely Sentinel-2 optical imagery (capture lag: {s2.capture_lag_hours} h)."
        )
    if fuels_primary_id == "landfire_hi_fuels":
        caveats.append(
            "LANDFIRE HI invasive grass fuel caveat: non-native guinea grass and buffelgrass loads and seasonal curing on leeward Maui lands are under-represented in biennial LANDFIRE fuel maps."
        )
    if missing_truth_labels:
        caveats.append(
            "Local damage validation truth labels are missing (CAL FIRE DINS is CA_ONLY / unavailable at prospective cutoff); no skill verdict is available."
        )
    if not snapshot.in_california_evidence_scope:
        caveats.append(f"Region {snapshot.region_id!r} is strictly excluded from California evidence totals.")

    limitations = [
        "Catalog eligibility does NOT verify that remote asset bytes were retrieved, SHA-256 hashed, or locally cached (retrieved_verified=False for all remote catalog snapshot entries).",
        "Discovery alone establishes L1 metadata eligibility only and does NOT establish model forecast skill, AUROC, RMSE, or operational readiness.",
    ]
    if missing_truth_labels or is_prospective:
        limitations.append(
            "No observed outcome is available for this scenario (FORECAST_NO_TRUTH); any prospective output is an experimental scenario only."
        )
    if not snapshot.in_california_evidence_scope:
        limitations.append(
            "Non-California regions (including Lahaina, Maui) do not contribute to California rerun evidence totals."
        )
    return caveats, limitations


def discover_aoi(
    bbox_wgs84: tuple[float, float, float, float] | Sequence[float],
    as_of_time: datetime | str,
    task: str,
    local_layers: Sequence[Path | str] | None = None,
    probe_live: bool = False,
    *,
    offline_replay: bool = False,
    prospective: bool | None = None,
    require_truth_labels: bool = False,
    allowed_local_root: Path | str | None = None,
    snapshot_override: OfflineCatalogSnapshot | None = None,
    live_probe_urls: Sequence[str] | None = None,
    registry_path: Path | str | None = None,
) -> DiscoveryReport:
    """Discover regional wildfire datasets for an AOI, UTC timestamp, task, and local overlays."""
    bbox = _validate_bbox_wgs84(bbox_wgs84)
    as_of_utc = _parse_utc(as_of_time, label="as_of_time")
    as_of_iso = as_of_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    canonical_task = normalize_task_name(task)
    if probe_live:
        assert_offline_mode(offline=offline_replay, operation="live catalog discovery")

    registry = load_registry(registry_path)
    snapshot = snapshot_override if snapshot_override is not None else match_offline_snapshot(bbox, as_of_utc)
    is_prospective = (
        prospective
        if prospective is not None
        else (snapshot.is_prospective_default or as_of_utc.year >= _PROSPECTIVE_CUTOFF_YEAR)
    )

    eval_obs = {
        e.resource_id: _evaluate_resource_against_snapshot(e, snapshot, as_of_utc, is_prospective=is_prospective)
        for e in registry.resources
    }
    primary_by_category, fallback_origin = _select_primary_resources(eval_obs)
    discovered_resources, eligible_ids = _build_discovered_resources(
        registry, eval_obs, primary_by_category, fallback_origin
    )
    res_by_id = {r.resource_id: r for r in discovered_resources}
    overlay_validations = [
        validate_local_overlay(layer, aoi_bbox_wgs84=bbox, allowed_local_root=allowed_local_root)
        for layer in (local_layers or ())
    ]
    live_probe_results = (
        _run_live_probes(
            registry.resources, eligible_ids, allowed_hosts=registry.approved_hosts(), live_probe_urls=live_probe_urls
        )
        if probe_live
        else ()
    )

    unsupported_gaps = _collect_unsupported_gaps(
        canonical_task, require_truth_labels, primary_by_category, res_by_id, overlay_validations
    )
    missing_truth_labels = (
        (not res_by_id["calfire_dins_damage_labels"].catalog_eligible)
        or is_prospective
        or (not snapshot.observed_outcome_available)
    )
    if unsupported_gaps:
        scenario_supported, claim_state, experimental_banner = False, ClaimState.INSUFFICIENT_EVIDENCE, None
    elif is_prospective or missing_truth_labels:
        scenario_supported, claim_state, experimental_banner = True, ClaimState.FORECAST_NO_TRUTH, EXPERIMENTAL_SCENARIO_BANNER
    else:
        scenario_supported, claim_state, experimental_banner = True, ClaimState.INCONCLUSIVE, None

    weather_summary, cloud_summary, fuel_summary = _build_regional_summaries(primary_by_category, res_by_id)
    regional_caveats, what_this_does_not_show = _build_regional_caveats_and_limitations(
        snapshot, res_by_id, primary_by_category.get("fuels_canopy"), missing_truth_labels, is_prospective
    )
    eligible_count = sum(1 for r in discovered_resources if r.catalog_eligible)
    catalog_summary = {
        "total_catalog_resources": len(discovered_resources),
        "eligible_count": eligible_count,
        "unavailable_count": len(discovered_resources) - eligible_count,
        "retrieved_verified_remote_count": sum(1 for r in discovered_resources if r.retrieved_verified),
        "retrieved_verified_local_overlay_count": sum(
            1 for ov in overlay_validations if ov.retrieved_verified and ov.valid
        ),
    }
    report_digest = sha256_canonical(
        {
            "region_id": snapshot.region_id,
            "bbox": list(bbox),
            "as_of": as_of_iso,
            "task": canonical_task,
            "snapshot_id": snapshot.snapshot_id,
            "claim_state": claim_state.value,
            "overlays": [ov.sha256 for ov in overlay_validations],
        }
    )[:16]

    return DiscoveryReport(
        report_id=f"discover-{snapshot.region_id}-{report_digest}",
        registry_version=registry.registry_version,
        region_id=snapshot.region_id,
        region_display_name=snapshot.display_name,
        bbox_wgs84=bbox,
        as_of_time_utc=as_of_iso,
        task=task,
        canonical_task=canonical_task,
        in_california_evidence_totals=snapshot.in_california_evidence_scope,
        is_prospective=is_prospective,
        probe_mode="live_probe" if probe_live else "offline_snapshot",
        snapshot_id=snapshot.snapshot_id,
        snapshot_sha256=snapshot.sha256(),
        claim_state=claim_state,
        evidence_level=EvidenceLevel.L1_INTEGRITY,
        scenario_supported=scenario_supported,
        experimental_banner=experimental_banner,
        skill_verdict_available=False,
        missing_truth_labels=missing_truth_labels,
        catalog_eligibility_summary=catalog_summary,
        resources=tuple(discovered_resources),
        weather_resolution_summary=weather_summary,
        cloud_and_imagery_summary=cloud_summary,
        fuel_and_terrain_summary=fuel_summary,
        local_overlays=tuple(overlay_validations),
        unsupported_gaps=tuple(unsupported_gaps),
        regional_caveats=tuple(regional_caveats),
        what_this_does_not_show=tuple(what_this_does_not_show),
        live_probe_results=live_probe_results,
    )


def compare_regions(left: DiscoveryReport, right: DiscoveryReport) -> RegionalComparison:
    """Contrast two regional DiscoveryReports on the same task (e.g., Paradise CA vs Lahaina Maui)."""
    if left.canonical_task != right.canonical_task:
        raise ValueError(
            f"Cannot compare regions across different tasks: {left.canonical_task!r} != {right.canonical_task!r}"
        )

    ca_regions = tuple(r.region_id for r in (left, right) if r.in_california_evidence_totals)
    excluded_regions = tuple(r.region_id for r in (left, right) if not r.in_california_evidence_totals)
    notes: list[str] = []
    if left.weather_resolution_summary["hrrr_3km_available"] != right.weather_resolution_summary["hrrr_3km_available"]:
        notes.append(
            "Weather domain asymmetry: CONUS HRRR 3 km hourly is available in one region while the other relies on regional/global fallback (NAM-HI 6-hourly / GFS 0.25 deg)."
        )
    if (
        left.fuel_and_terrain_summary["invasive_grass_fuel_caveat"]
        or right.fuel_and_terrain_summary["invasive_grass_fuel_caveat"]
    ):
        notes.append(
            "Fuel domain asymmetry: Hawaii relies on LANDFIRE HI with documented invasive guinea/buffelgrass fuel mismatch."
        )
    if left.missing_truth_labels != right.missing_truth_labels:
        notes.append(
            "Validation truth asymmetry: California has historical CAL FIRE DINS eligibility while non-California regions lack equivalent public damage truth."
        )
    if excluded_regions:
        notes.append(
            f"Strict evidence isolation: {list(excluded_regions)} kept outside California evidence totals."
        )

    return RegionalComparison(
        task=left.canonical_task,
        left_region_id=left.region_id,
        right_region_id=right.region_id,
        weather_contrast={left.region_id: left.weather_resolution_summary, right.region_id: right.weather_resolution_summary},
        imagery_cloud_contrast={left.region_id: left.cloud_and_imagery_summary, right.region_id: right.cloud_and_imagery_summary},
        fuels_contrast={left.region_id: left.fuel_and_terrain_summary, right.region_id: right.fuel_and_terrain_summary},
        truth_labels_contrast={
            r.region_id: {
                "missing_truth_labels": r.missing_truth_labels,
                "claim_state": r.claim_state.value,
                "experimental_banner": r.experimental_banner,
            }
            for r in (left, right)
        },
        california_evidence_scope_regions=ca_regions,
        excluded_non_california_regions=excluded_regions,
        summary_notes=tuple(notes),
    )
