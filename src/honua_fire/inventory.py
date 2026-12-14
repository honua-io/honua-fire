"""M0 offline archive inventory scanner for the California E1-E6 studies."""

from __future__ import annotations

import csv
import gzip
import hashlib
import importlib.util
import json
import os
import platform
import sys
import zipfile
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from honua_fire.contracts import (
    AvailabilityMode,
    EvidenceLevel,
    StudyStatus,
    canonical_json_dumps,
    default_applicability_matrix,
)
from honua_fire.governance import is_permissive_open_license
from honua_fire.security.netguard import assert_no_vsi_path

LARGE_INPUT_THRESHOLD_BYTES: int = 50 * 1024 * 1024  # 50 MiB (Plan v4 Sec 5)

_WORKSTATION_PATH_MARKERS: tuple[str, ...] = (
    "/home/",
    "/Users/",
    "/mnt/",
    "C:\\",
    "D:\\",
)


def _rights_record(
    *,
    source: str,
    license_id: str,
    redistributable_public: bool,
    notes: str = "",
) -> dict[str, Any]:
    return {
        "source": source,
        "license": license_id,
        "policy_compliant": is_permissive_open_license(license_id),
        "redistributable_public": redistributable_public,
        "notes": notes,
    }


_RIGHTS_CATALOG: dict[str, dict[str, Any]] = {
    "dins_and_s2_derived": _rights_record(
        source="CAL FIRE DINS + Copernicus Sentinel-2 L2A (derived tables/chips)",
        license_id="US-Public-Domain AND CC-BY-4.0",
        redistributable_public=True,
        notes="Derived from public CAL FIRE DINS records and Copernicus open Sentinel-2 data.",
    ),
    "clay_derived_predictions": _rights_record(
        source="Clay v1.5 (Apache-2.0) derived embeddings/predictions over Sentinel-2 L2A",
        license_id="Apache-2.0",
        redistributable_public=True,
        notes="Archived inference outputs only; Clay model weights omitted from release.",
    ),
    "prithvi_derived_embeddings": _rights_record(
        source="Prithvi-EO-2.0 (Apache-2.0) derived embeddings over Sentinel-2 L2A",
        license_id="Apache-2.0",
        redistributable_public=True,
        notes="Archived inference outputs only; Prithvi model weights omitted from release.",
    ),
    "noaa_raws_weather": _rights_record(
        source="NOAA HRRR / GOES-16/17 + RAWS / GridMET / SJSU WIRC derived tables",
        license_id="US-Public-Domain",
        redistributable_public=True,
        notes="Derived from NOAA public weather products and public fire-weather observations; verify Synoptic redistribution terms before publishing raw RAWS extracts.",
    ),
    "prefire_landfire_footprints": _rights_record(
        source="LANDFIRE / USGS 3DEP / Microsoft Building Footprints (ODbL/ODC-BY) / CAL FIRE DINS",
        license_id="US-Public-Domain",
        redistributable_public=True,
        notes="Derived metrics from US public-domain LANDFIRE/3DEP and open building footprints; confirm footprint license before public redistribution.",
    ),
    "active_front_viirs_goes": _rights_record(
        source="NASA FIRMS VIIRS / NOAA GOES FDC / NIFC WFIGS perimeters",
        license_id="US-Public-Domain",
        redistributable_public=True,
        notes="US Federal public-domain fire detection and perimeter summaries.",
    ),
    "project_code": _rights_record(
        source="Honua Fire historical research reference scripts",
        license_id="Apache-2.0",
        redistributable_public=True,
        notes="Reference scripts treated as untrusted until inputs and network behavior are audited.",
    ),
}


def resolve_archive_root(root: Path | str | None = None) -> Path:
    """Resolve the local archive root from explicit argument or $FIRE_ARCHIVE."""
    raw = str(root) if root is not None else os.environ.get("FIRE_ARCHIVE", "").strip()
    if not raw:
        raise ValueError(
            "Archive root not provided. Pass --root or set the FIRE_ARCHIVE environment variable."
        )
    assert_no_vsi_path(raw)
    resolved = Path(raw).expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"Archive root directory does not exist: {resolved}")
    return resolved


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a local file by streaming."""
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def _detect_format(path: Path) -> str:
    name = path.name.lower()
    if name.endswith(".csv.gz"):
        return "csv.gz"
    return path.suffix.lower().lstrip(".") or "unknown"


def _inspect_file_schema(path: Path, fmt: str) -> tuple[int | None, list[str] | None]:
    """Return (row_count, columns_or_keys) without pulling large binary payloads into RAM."""
    if fmt == "parquet":
        meta = pq.read_metadata(path)
        schema = pq.read_schema(path)
        return int(meta.num_rows), list(schema.names)

    if fmt in ("csv", "csv.gz"):
        opener = gzip.open if fmt == "csv.gz" else open
        with opener(path, "rt", encoding="utf-8", errors="replace", newline="") as fp:
            reader = csv.reader(fp)
            try:
                header = next(reader)
            except StopIteration:
                return 0, []
            row_count = sum(1 for _ in reader)
        return row_count, list(header)

    if fmt == "json":
        with path.open("r", encoding="utf-8") as fp:
            payload = json.load(fp)
        if isinstance(payload, dict):
            return len(payload), sorted(str(k) for k in payload.keys())
        if isinstance(payload, list):
            return len(payload), None
        return 1, None

    if fmt == "npz":
        with zipfile.ZipFile(path, mode="r") as zf:
            keys = sorted(
                name[:-4] if name.endswith(".npy") else name
                for name in zf.namelist()
            )
        return len(keys), keys

    if fmt in ("py", "md", "txt"):
        with path.open("r", encoding="utf-8", errors="replace") as fp:
            line_count = sum(1 for _ in fp)
        return line_count, None

    return None, None


def scan_file(
    archive_root: Path,
    relative_path: str,
    *,
    role: str,
    rights_key: str,
    allow_parent: bool = False,
) -> dict[str, Any]:
    """Scan a single local file relative to archive_root without emitting absolute paths."""
    assert_no_vsi_path(relative_path)
    norm_rel = Path(relative_path).as_posix()
    if not allow_parent and (norm_rel.startswith("..") or norm_rel.startswith("/")):
        raise ValueError(f"Unsafe relative path for archive scan: {relative_path!r}")

    target = (archive_root / norm_rel).resolve()
    if allow_parent:
        # Allow referencing the immediate parent directory (e.g. ../fire_v2_task_check.py) only.
        parent_root = archive_root.parent.resolve()
        try:
            target.relative_to(parent_root)
        except ValueError as exc:
            raise ValueError(f"Parent reference escapes archive parent: {relative_path!r}") from exc
    else:
        try:
            target.relative_to(archive_root.resolve())
        except ValueError as exc:
            raise ValueError(f"Path escapes archive root: {relative_path!r}") from exc

    rights = _RIGHTS_CATALOG[rights_key]
    if not target.is_file():
        return {
            "relative_path": norm_rel,
            "exists": False,
            "role": role,
            "format": _detect_format(target),
            "size_bytes": None,
            "sha256": None,
            "row_count": None,
            "columns": None,
            "exceeds_50mb_bundle_limit": False,
            "rights": rights,
        }

    fmt = _detect_format(target)
    size_bytes = int(target.stat().st_size)
    digest = sha256_file(target)
    row_count, columns = _inspect_file_schema(target, fmt)
    return {
        "relative_path": norm_rel,
        "exists": True,
        "role": role,
        "format": fmt,
        "size_bytes": size_bytes,
        "sha256": digest,
        "row_count": row_count,
        "columns": columns,
        "exceeds_50mb_bundle_limit": size_bytes > LARGE_INPUT_THRESHOLD_BYTES,
        "rights": rights,
    }


def scan_collection(
    archive_root: Path,
    relative_dir: str,
    pattern: str,
    *,
    role: str,
    rights_key: str,
) -> dict[str, Any]:
    """Scan a directory of files matching glob pattern and compute deterministic manifest SHA-256."""
    assert_no_vsi_path(relative_dir)
    norm_dir = Path(relative_dir).as_posix().rstrip("/")
    target_dir = (archive_root / norm_dir).resolve()
    try:
        target_dir.relative_to(archive_root.resolve())
    except ValueError as exc:
        raise ValueError(f"Collection dir escapes archive root: {relative_dir!r}") from exc

    rights = _RIGHTS_CATALOG[rights_key]
    if not target_dir.is_dir():
        return {
            "relative_dir": norm_dir,
            "pattern": pattern,
            "exists": False,
            "role": role,
            "file_count": 0,
            "total_size_bytes": 0,
            "manifest_sha256": None,
            "sample_keys": None,
            "exceeds_50mb_bundle_limit": False,
            "rights": rights,
            "files": [],
        }

    matched = sorted(p for p in target_dir.glob(pattern) if p.is_file())
    entries: list[dict[str, Any]] = []
    total_size = 0
    sample_keys: list[str] | None = None

    for fp in matched:
        rel_file = fp.relative_to(archive_root.resolve()).as_posix()
        sz = int(fp.stat().st_size)
        dg = sha256_file(fp)
        total_size += sz
        if sample_keys is None:
            _, cols = _inspect_file_schema(fp, _detect_format(fp))
            if cols is not None:
                sample_keys = cols[:25]
        entries.append(
            {
                "relative_path": rel_file,
                "size_bytes": sz,
                "sha256": dg,
            }
        )

    manifest_sha = (
        hashlib.sha256(canonical_json_dumps(entries).encode("utf-8")).hexdigest()
        if entries
        else None
    )
    return {
        "relative_dir": norm_dir,
        "pattern": pattern,
        "exists": True,
        "role": role,
        "file_count": len(entries),
        "total_size_bytes": total_size,
        "manifest_sha256": manifest_sha,
        "sample_keys": sample_keys,
        "exceeds_50mb_bundle_limit": total_size > LARGE_INPUT_THRESHOLD_BYTES,
        "rights": rights,
        "files": entries,
    }


def _file_present(files: list[dict[str, Any]], rel_path: str) -> bool:
    for item in files:
        if item["relative_path"] == rel_path and item["exists"]:
            return True
    return False


def _collection_count(collections: list[dict[str, Any]], rel_dir: str) -> int:
    for item in collections:
        if item["relative_dir"] == rel_dir and item["exists"]:
            return int(item["file_count"])
    return 0


def _highest_level(levels: list[EvidenceLevel]) -> EvidenceLevel:
    if not levels:
        return EvidenceLevel.L1_INTEGRITY
    return max(levels, key=lambda lvl: lvl.rank)


def _inventory_e1(root: Path) -> dict[str, Any]:
    files = [
        scan_file(root, "w5_decisive_tests/damage_39fire_forward/damage_39fire_forward_report.md", role="report", rights_key="dins_and_s2_derived"),
        scan_file(root, "w5_decisive_tests/damage_39fire_forward/results.json", role="audit", rights_key="dins_and_s2_derived"),
        scan_file(root, "w5_decisive_tests/damage_39fire_forward/data/per_fire_forward_n38.csv", role="data", rights_key="dins_and_s2_derived"),
        scan_file(root, "w5_decisive_tests/damage_39fire_forward/data/per_fire_unrestricted_n39.csv", role="data", rights_key="dins_and_s2_derived"),
        scan_file(root, "w5_decisive_tests/damage_39fire_forward/data/predictions_forward_n38.parquet", role="predictions", rights_key="clay_derived_predictions"),
        scan_file(root, "w5_decisive_tests/damage_39fire_forward/data/predictions_unrestricted_n39.parquet", role="predictions", rights_key="clay_derived_predictions"),
        scan_file(root, "w5_decisive_tests/damage_39fire_forward/data/s3_legacy_prior_scores.parquet", role="predictions", rights_key="clay_derived_predictions"),
        scan_file(root, "w5_decisive_tests/damage_39fire_forward/data/causal39_forward_day3.csv", role="data", rights_key="dins_and_s2_derived"),
        scan_file(root, "w5_decisive_tests/damage_39fire_forward/data/causal39_forward_day7.csv", role="data", rights_key="dins_and_s2_derived"),
        scan_file(root, "w5_decisive_tests/damage_39fire_forward/data/causal39_forward_day14.csv", role="data", rights_key="dins_and_s2_derived"),
        scan_file(root, "w5_decisive_tests/damage_39fire_forward/data/causal39_forward_day30.csv", role="data", rights_key="dins_and_s2_derived"),
        scan_file(root, "w5_decisive_tests/damage_39fire_forward/data/causal39_forward_results.json", role="audit", rights_key="dins_and_s2_derived"),
        scan_file(root, "w5_decisive_tests/damage_39fire_forward/data/retrospective_39fire_results.json", role="audit", rights_key="dins_and_s2_derived"),
        scan_file(root, "w5_decisive_tests/damage_39fire_forward/data/causal_chips_audit.json", role="manifest", rights_key="dins_and_s2_derived"),
        scan_file(root, "w3_geonemo_4x_39fire/data/exp_b_39fires_scores.parquet", role="predictions", rights_key="clay_derived_predictions"),
        scan_file(root, "w4_causal39_and_prithvi/data/part1b_causal39_predictions.parquet", role="predictions", rights_key="clay_derived_predictions"),
    ]
    code_refs = [
        scan_file(root, "w5_decisive_tests/damage_39fire_forward/scripts/01_extract_11x11_chips.py", role="script", rights_key="project_code"),
        scan_file(root, "w5_decisive_tests/damage_39fire_forward/scripts/02_eval_39fire_forward_ladder.py", role="script", rights_key="project_code"),
        scan_file(root, "w5_decisive_tests/damage_39fire_forward/scripts/03a_extract_causal39_chips.py", role="script", rights_key="project_code"),
        scan_file(root, "w5_decisive_tests/damage_39fire_forward/scripts/03b_eval_causal39_forward.py", role="script", rights_key="project_code"),
        scan_file(root, "w5_decisive_tests/damage_39fire_forward/scripts/models_and_metrics.py", role="script", rights_key="project_code"),
    ]
    collections = [
        scan_collection(root, "w5_decisive_tests/damage_39fire_forward/data/chips", "*.npz", role="features", rights_key="dins_and_s2_derived"),
        scan_collection(root, "w5_decisive_tests/damage_39fire_forward/data/causal_chips", "*.npz", role="features", rights_key="dins_and_s2_derived"),
        scan_collection(root, "w3_geonemo_4x_39fire/data/gpu_outputs", "*.npz", role="features", rights_key="clay_derived_predictions"),
        scan_collection(root, "w4_causal39_and_prithvi/data/gpu_outputs", "c39_*.npz", role="features", rights_key="clay_derived_predictions"),
    ]

    has_retro_chips = _collection_count(collections, "w5_decisive_tests/damage_39fire_forward/data/chips") >= 38
    has_causal_chips = _collection_count(collections, "w5_decisive_tests/damage_39fire_forward/data/causal_chips") >= 38
    has_w3_clay_emb = _collection_count(collections, "w3_geonemo_4x_39fire/data/gpu_outputs") >= 38
    has_w4_clay_emb = _collection_count(collections, "w4_causal39_and_prithvi/data/gpu_outputs") >= 38
    has_pred_n38 = _file_present(files, "w5_decisive_tests/damage_39fire_forward/data/predictions_forward_n38.parquet")
    has_legacy_scores = _file_present(files, "w5_decisive_tests/damage_39fire_forward/data/s3_legacy_prior_scores.parquet")
    has_causal_preds = _file_present(files, "w4_causal39_and_prithvi/data/part1b_causal39_predictions.parquet")

    # Check if raw legacy 320m Clay feature vectors or Clay model checkpoints exist locally.
    w5_damage_dir = root / "w5_decisive_tests/damage_39fire_forward"
    has_clay_weights = w5_damage_dir.is_dir() and any(
        True
        for pat in ("*.ckpt", "*.pt", "*.pth", "*.safetensors")
        for _ in w5_damage_dir.rglob(pat)
    )
    has_legacy_clay_vectors = (
        root / "w5_decisive_tests/damage_39fire_forward/data/legacy_320m_clay_vectors.parquet"
    ).is_file()

    missing_inputs: list[dict[str, Any]] = []
    if not has_causal_chips:
        missing_inputs.append(
            {
                "artifact_id": "e1_causal_chips_dir",
                "expected_relative_path": "w5_decisive_tests/damage_39fire_forward/data/causal_chips/",
                "category": "day_specific_imagery_chips",
                "blocking_arms": [
                    "E1.causal.day3.cnn_and_hgbc7",
                    "E1.causal.day7.cnn_and_hgbc7",
                    "E1.causal.day14.cnn_and_hgbc7",
                    "E1.causal.day30.cnn_and_hgbc7",
                ],
                "impact": "Blocks operational day +3/+7/+14/+30 11x11 chip CNN and 7-band HGBC refitting. Do NOT substitute retrospective clear-scene chips.",
                "missing_input_policy": "Emit INSUFFICIENT_EVIDENCE for day-specific chip arms; preserve L2/L3 scoring for cached tabular/embedding arms.",
            }
        )
    if not has_legacy_clay_vectors:
        missing_inputs.append(
            {
                "artifact_id": "e1_legacy_320m_clay_vectors",
                "expected_relative_path": "w5_decisive_tests/damage_39fire_forward/data/legacy_320m_clay_vectors.parquet",
                "category": "omitted_clay_feature_vectors",
                "blocking_arms": ["E1.retro.n38.clay4x_vs_legacy320m"],
                "impact": "Legacy 320 m Clay raw feature vectors are omitted; only archived S3 prior scores (s3_legacy_prior_scores.parquet) are retained locally.",
                "missing_input_policy": "Cap legacy_320m_clay comparator at L2_METRIC_REPLAY; block L3 refitting.",
            }
        )
    if not has_clay_weights:
        missing_inputs.append(
            {
                "artifact_id": "e1_clay_v1_5_weights_and_raw_s2",
                "expected_relative_path": "w5_decisive_tests/damage_39fire_forward/models/clay_v1_5.ckpt",
                "category": "omitted_foundation_model_weights_and_rasters",
                "blocking_arms": ["E1.retro.n38.*", "E1.causal.*"],
                "impact": "Clay v1.5 checkpoint weights and raw Sentinel-2 L2A GeoTIFFs are intentionally excluded from this offline release.",
                "missing_input_policy": "Cap Clay arms at L3_MODEL_REPLAY (probe refit over archived npz embeddings) or L2_METRIC_REPLAY (archived predictions); block L4_PIPELINE_REPLAY.",
            }
        )

    matrix = default_applicability_matrix("damage_triage")
    req_checks = sorted(matrix.required_check_ids())

    retro_clay_level = (
        EvidenceLevel.L3_MODEL_REPLAY
        if (has_retro_chips and has_w3_clay_emb)
        else (EvidenceLevel.L2_METRIC_REPLAY if has_pred_n38 else EvidenceLevel.L1_INTEGRITY)
    )
    legacy_level = EvidenceLevel.L2_METRIC_REPLAY if (has_pred_n38 and has_legacy_scores) else EvidenceLevel.L1_INTEGRITY
    causal_tabular_level = (
        EvidenceLevel.L3_MODEL_REPLAY
        if has_w4_clay_emb
        else (EvidenceLevel.L2_METRIC_REPLAY if has_causal_preds else EvidenceLevel.L1_INTEGRITY)
    )
    causal_chip_level = EvidenceLevel.L3_MODEL_REPLAY if has_causal_chips else EvidenceLevel.L1_INTEGRITY

    comparisons = [
        {
            "comparison_id": "E1.retro.n38.clay4x_vs_legacy320m",
            "protocol": "forward_in_time_prior_years_n38",
            "cutoff": "retrospective_clear_scene",
            "model_variant": "clay_4x_plus_spectral",
            "comparator": "legacy_320m_clay",
            "availability_mode": AvailabilityMode.UNKNOWN.value,
            "highest_feasible_evidence_level": legacy_level.value,
            "required_checks": req_checks,
            "missing_input_policy": "Score archived legacy_320m_clay predictions at L2; refitting blocked without legacy Clay vectors.",
            "status": "partial_offline" if legacy_level == EvidenceLevel.L2_METRIC_REPLAY else "blocked_missing_inputs",
        },
        {
            "comparison_id": "E1.retro.n38.clay4x_vs_legacy_terrain",
            "protocol": "forward_in_time_prior_years_n38",
            "cutoff": "retrospective_clear_scene",
            "model_variant": "clay_4x_plus_spectral",
            "comparator": "legacy_terrain_no_clay",
            "availability_mode": AvailabilityMode.UNKNOWN.value,
            "highest_feasible_evidence_level": legacy_level.value,
            "required_checks": req_checks,
            "missing_input_policy": "Score archived comparator predictions at L2; preserve separate comparator identity.",
            "status": "partial_offline" if legacy_level == EvidenceLevel.L2_METRIC_REPLAY else "blocked_missing_inputs",
        },
        {
            "comparison_id": "E1.retro.n38.clay4x_vs_hgbc7",
            "protocol": "forward_in_time_prior_years_n38",
            "cutoff": "retrospective_clear_scene",
            "model_variant": "clay_4x_plus_spectral",
            "comparator": "hgbc_boa_7band",
            "availability_mode": AvailabilityMode.UNKNOWN.value,
            "highest_feasible_evidence_level": retro_clay_level.value,
            "required_checks": req_checks,
            "missing_input_policy": "Refit 7-band HGBC and Clay 4x probes from local chips/npz at L3; L4 blocked without Clay weights/raw S2.",
            "status": "ready_offline" if retro_clay_level.meets(EvidenceLevel.L2_METRIC_REPLAY) else "blocked_missing_inputs",
        },
        {
            "comparison_id": "E1.retro.n24_2021_2025.clay4x_vs_hgbc7",
            "protocol": "forward_in_time_2021_2025_subset_n24",
            "cutoff": "retrospective_clear_scene",
            "model_variant": "clay_4x_plus_spectral",
            "comparator": "hgbc_boa_7band",
            "availability_mode": AvailabilityMode.UNKNOWN.value,
            "highest_feasible_evidence_level": retro_clay_level.value,
            "required_checks": req_checks,
            "missing_input_policy": "Maintain separate contract from n=38 cohort; never mix cohorts.",
            "status": "ready_offline" if retro_clay_level.meets(EvidenceLevel.L2_METRIC_REPLAY) else "blocked_missing_inputs",
        },
    ]
    for day in (3, 7, 14, 30):
        comparisons.append(
            {
                "comparison_id": f"E1.causal.day{day}.clay4x_vs_spectral_linear",
                "protocol": "forward_in_time_causal39_fixed_budget",
                "cutoff": f"day+{day}",
                "model_variant": "clay_4x_plus_spectral_py",
                "comparator": "spectral_linear_py",
                "availability_mode": AvailabilityMode.MODELLED_LATENCY.value,
                "highest_feasible_evidence_level": causal_tabular_level.value,
                "required_checks": req_checks,
                "missing_input_policy": "Score/refit from archived Wave-4 causal embeddings & multiband parquet; keep separate from retrospective top-20%.",
                "status": "ready_offline" if causal_tabular_level.meets(EvidenceLevel.L2_METRIC_REPLAY) else "blocked_missing_inputs",
            }
        )
        comparisons.append(
            {
                "comparison_id": f"E1.causal.day{day}.cnn_and_hgbc7",
                "protocol": "forward_in_time_causal39_fixed_budget",
                "cutoff": f"day+{day}",
                "model_variant": "cnn_3x3_plus_clay_4x_py",
                "comparator": "hgbc_boa_7band_py",
                "availability_mode": AvailabilityMode.MODELLED_LATENCY.value,
                "highest_feasible_evidence_level": causal_chip_level.value,
                "required_checks": req_checks,
                "missing_input_policy": "Blocked when data/causal_chips/ is absent; emit INSUFFICIENT_EVIDENCE and prohibit retrospective chip substitution.",
                "status": "ready_offline" if has_causal_chips else "blocked_missing_inputs",
            }
        )

    study_ceiling = _highest_level([retro_clay_level, legacy_level, causal_tabular_level])
    return {
        "study_id": "E1",
        "title": "39-fire chronological structure damage triage",
        "task": "damage_triage",
        "question": "Which model finds more destroyed structures at a fixed inspection budget?",
        "study_status": StudyStatus.EXPLORATORY.value,
        "highest_feasible_evidence_level": study_ceiling.value,
        "protocols_and_comparisons": comparisons,
        "code_references": code_refs,
        "files": files,
        "collections": collections,
        "missing_inputs": missing_inputs,
    }


def _inventory_e2(root: Path) -> dict[str, Any]:
    files = [
        scan_file(root, "w5_decisive_tests/dfmc_hourly_weather/dfmc_hourly_weather_report.md", role="report", rights_key="noaa_raws_weather"),
        scan_file(root, "w5_decisive_tests/dfmc_hourly_weather/results.json", role="audit", rights_key="noaa_raws_weather"),
        scan_file(root, "w5_decisive_tests/dfmc_hourly_weather/data/hrrr_f00_hourly.csv.gz", role="features", rights_key="noaa_raws_weather"),
        scan_file(root, "w5_decisive_tests/dfmc_hourly_weather/data/hrrr_f01_hourly.csv.gz", role="features", rights_key="noaa_raws_weather"),
        scan_file(root, "w5_decisive_tests/dfmc_hourly_weather/data/hrrr_station_geometry.csv", role="data", rights_key="noaa_raws_weather"),
        scan_file(root, "w5_decisive_tests/dfmc_hourly_weather/data/hrrr_stream_audit.json", role="audit", rights_key="noaa_raws_weather"),
        scan_file(root, "w5_decisive_tests/dfmc_hourly_weather/data/loeo_predictions_hourly_hrrr.csv.gz", role="predictions", rights_key="noaa_raws_weather"),
        scan_file(root, "w5_decisive_tests/dfmc_hourly_weather/data/wirc_2019_2020_collocated.csv.gz", role="data", rights_key="noaa_raws_weather"),
        scan_file(root, "w5_decisive_tests/dfmc_hourly_weather/data/wirc_extraction_audit.json", role="audit", rights_key="noaa_raws_weather"),
        scan_file(root, "w2_coastal_thermal/data/dataset.csv.gz", role="data", rights_key="noaa_raws_weather"),
        scan_file(root, "w2_coastal_thermal/data/goes_hourly_grid.csv.gz", role="features", rights_key="noaa_raws_weather"),
        scan_file(root, "w2_coastal_thermal/data/loeo_predictions.csv.gz", role="predictions", rights_key="noaa_raws_weather"),
        scan_file(root, "w2_coastal_thermal/data/collection_audit.json", role="audit", rights_key="noaa_raws_weather"),
    ]
    code_refs = [
        scan_file(root, "w5_decisive_tests/dfmc_hourly_weather/run_dfmc_hourly_weather.py", role="script", rights_key="project_code"),
        scan_file(root, "w5_decisive_tests/dfmc_hourly_weather/dfmc_hourly_physics.py", role="script", rights_key="project_code"),
        scan_file(root, "w5_decisive_tests/dfmc_hourly_weather/stream_hrrr_hourly.py", role="script", rights_key="project_code"),
        scan_file(root, "w5_decisive_tests/dfmc_hourly_weather/extract_wirc_overlap.py", role="script", rights_key="project_code"),
    ]

    has_hourly_inputs = (
        _file_present(files, "w5_decisive_tests/dfmc_hourly_weather/data/hrrr_f00_hourly.csv.gz")
        and _file_present(files, "w5_decisive_tests/dfmc_hourly_weather/data/hrrr_f01_hourly.csv.gz")
        and _file_present(files, "w2_coastal_thermal/data/dataset.csv.gz")
        and _file_present(files, "w2_coastal_thermal/data/goes_hourly_grid.csv.gz")
    )
    has_preds = _file_present(files, "w5_decisive_tests/dfmc_hourly_weather/data/loeo_predictions_hourly_hrrr.csv.gz")
    level = (
        EvidenceLevel.L3_MODEL_REPLAY
        if has_hourly_inputs
        else (EvidenceLevel.L2_METRIC_REPLAY if has_preds else EvidenceLevel.L1_INTEGRITY)
    )

    missing_inputs = [
        {
            "artifact_id": "e2_raw_hrrr_grib2_and_goes_netcdf",
            "expected_relative_path": "w5_decisive_tests/dfmc_hourly_weather/data/raw_rasters/",
            "category": "omitted_raw_weather_rasters",
            "blocking_arms": ["E2.protoA.*", "E2.protoB.*"],
            "impact": "Raw HRRR GRIB2 and GOES-16/17 NetCDF files were streamed and deleted (0 B retained raw rasters).",
            "missing_input_policy": "Replay models at L3 from archived station-collocated CSVs; L4 raw raster re-extraction blocked offline.",
        }
    ]

    req_checks = sorted(default_applicability_matrix("dfmc_weather").required_check_ids())
    comparisons = [
        {
            "comparison_id": "E2.protoA.loeo15.hrrr_vs_gridmet",
            "protocol": "protocol_A_loeo_15_episodes",
            "cutoff": "hourly_f00_and_f01_separate",
            "model_variant": "hgbr_and_ridge_hourly_hrrr",
            "comparator": "gridmet_1day_lagged",
            "availability_mode": AvailabilityMode.MODELLED_LATENCY.value,
            "highest_feasible_evidence_level": level.value,
            "required_checks": req_checks,
            "missing_input_policy": "Keep f00 vs f01, HGBR vs Ridge, and pooled vs equal-episode separate; flag PPEC1/BVRC1.",
            "status": "ready_offline" if has_hourly_inputs else "blocked_missing_inputs",
        },
        {
            "comparison_id": "E2.protoA.loeo15.hrrr_goes_vs_hrrr",
            "protocol": "protocol_A_loeo_15_episodes",
            "cutoff": "hourly_f00_and_f01_separate",
            "model_variant": "hourly_hrrr_plus_goes_lst",
            "comparator": "hourly_hrrr_baseline",
            "availability_mode": AvailabilityMode.MODELLED_LATENCY.value,
            "highest_feasible_evidence_level": level.value,
            "required_checks": req_checks,
            "missing_input_policy": "Report seeded whole-day shuffle placebo separately.",
            "status": "ready_offline" if has_hourly_inputs else "blocked_missing_inputs",
        },
        {
            "comparison_id": "E2.protoB.fwd8.hrrr_vs_gridmet",
            "protocol": "protocol_B_forward_prior_years_25km_buffer_8ep",
            "cutoff": "hourly_f00_and_f01_separate",
            "model_variant": "hgbr_and_ridge_hourly_hrrr",
            "comparator": "gridmet_1day_lagged",
            "availability_mode": AvailabilityMode.MODELLED_LATENCY.value,
            "highest_feasible_evidence_level": level.value,
            "required_checks": req_checks,
            "missing_input_policy": "Keep 6 coastal episodes separate from full 8-episode 2021-25 set.",
            "status": "ready_offline" if has_hourly_inputs else "blocked_missing_inputs",
        },
        {
            "comparison_id": "E2.protoB.fwd8.hrrr_goes_vs_hrrr",
            "protocol": "protocol_B_forward_prior_years_25km_buffer_8ep",
            "cutoff": "hourly_f00_and_f01_separate",
            "model_variant": "hourly_hrrr_plus_goes_lst",
            "comparator": "hourly_hrrr_baseline",
            "availability_mode": AvailabilityMode.MODELLED_LATENCY.value,
            "highest_feasible_evidence_level": level.value,
            "required_checks": req_checks,
            "missing_input_policy": "Forward split alone cannot establish timely product access; report whole-day placebo separately.",
            "status": "ready_offline" if has_hourly_inputs else "blocked_missing_inputs",
        },
    ]

    return {
        "study_id": "E2",
        "title": "15-episode California DFMC hourly weather vs GOES thermal",
        "task": "dfmc_weather",
        "question": "Does satellite temperature add value beyond hourly weather?",
        "study_status": StudyStatus.EXPLORATORY.value,
        "highest_feasible_evidence_level": level.value,
        "protocols_and_comparisons": comparisons,
        "code_references": code_refs,
        "files": files,
        "collections": [],
        "missing_inputs": missing_inputs,
    }


def _inventory_e3(root: Path) -> dict[str, Any]:
    files = [
        scan_file(root, "w4_causal39_and_prithvi/causal39_prithvi_report.md", role="report", rights_key="prithvi_derived_embeddings"),
        scan_file(root, "w4_causal39_and_prithvi/data/part2_prithvi_vs_clay_results.json", role="audit", rights_key="prithvi_derived_embeddings"),
        scan_file(root, "w4_causal39_and_prithvi/data/manifests/part2_prithvi_tasks.json", role="manifest", rights_key="prithvi_derived_embeddings"),
        scan_file(root, "w4_causal39_and_prithvi/data/gpu_outputs/prithvi_eaton_s2.npz", role="features", rights_key="prithvi_derived_embeddings"),
        scan_file(root, "w4_causal39_and_prithvi/data/gpu_outputs/prithvi_palisades_s2.npz", role="features", rights_key="prithvi_derived_embeddings"),
        scan_file(root, "p1_mechanism/mechanism_study.md", role="report", rights_key="dins_and_s2_derived"),
        scan_file(root, "p1_mechanism/results.json", role="audit", rights_key="dins_and_s2_derived"),
        scan_file(root, "p1_mechanism/qa_adjudication_60.csv", role="data", rights_key="dins_and_s2_derived"),
        scan_file(root, "p1_mechanism/lidar_audit.json", role="audit", rights_key="dins_and_s2_derived"),
        scan_file(root, "p1_mechanism/s2_extraction_audit.json", role="audit", rights_key="dins_and_s2_derived"),
    ]
    code_refs = [
        scan_file(root, "p1_mechanism/analyze_mechanism.py", role="script", rights_key="project_code"),
        scan_file(root, "p1_mechanism/extract_s2_rings.py", role="script", rights_key="project_code"),
        scan_file(root, "p1_mechanism/extract_lidar_metrics.py", role="script", rights_key="project_code"),
    ]

    has_prithvi_npz = (
        _file_present(files, "w4_causal39_and_prithvi/data/gpu_outputs/prithvi_eaton_s2.npz")
        and _file_present(files, "w4_causal39_and_prithvi/data/gpu_outputs/prithvi_palisades_s2.npz")
    )
    has_results = _file_present(files, "w4_causal39_and_prithvi/data/part2_prithvi_vs_clay_results.json")
    level = (
        EvidenceLevel.L3_MODEL_REPLAY
        if has_prithvi_npz
        else (EvidenceLevel.L1_INTEGRITY if has_results else EvidenceLevel.L1_INTEGRITY)
    )

    missing_inputs = [
        {
            "artifact_id": "e3_prithvi_and_clay_weights_and_raw_rasters",
            "expected_relative_path": "w4_causal39_and_prithvi/models/prithvi_eo_2_0.pt",
            "category": "omitted_foundation_model_weights_and_rasters",
            "blocking_arms": ["E3.eaton_to_palisades", "E3.palisades_to_eaton"],
            "impact": "Prithvi-EO-2.0 / Clay v1.5 weights and raw Sentinel-2 / NOAA aerial / LiDAR rasters are excluded from offline archive.",
            "missing_input_policy": "Replay probes at L3 from cached Eaton/Palisades npz embeddings; prohibit statewide generalization claims from two incidents sharing imagery.",
        }
    ]
    req_checks = sorted(default_applicability_matrix("e3_transfer").required_check_ids())
    comparisons = [
        {
            "comparison_id": "E3.eaton_to_palisades.prithvi_vs_clay_and_baselines",
            "protocol": "two_fire_cross_transfer_eaton_to_palisades",
            "cutoff": "retrospective_jan2025_shared_s2",
            "model_variant": "prithvi_eo_2_0_and_clay_4x",
            "comparator": "dnbr_hgbc_cnn_matched_rows",
            "availability_mode": AvailabilityMode.UNKNOWN.value,
            "highest_feasible_evidence_level": level.value,
            "required_checks": req_checks,
            "missing_input_policy": "Keep transfer direction explicit; descriptive differences only (2 incidents cannot support statewide equivalence).",
            "status": "ready_offline" if has_prithvi_npz else "partial_offline",
        },
        {
            "comparison_id": "E3.palisades_to_eaton.prithvi_vs_clay_and_baselines",
            "protocol": "two_fire_cross_transfer_palisades_to_eaton",
            "cutoff": "retrospective_jan2025_shared_s2",
            "model_variant": "prithvi_eo_2_0_and_clay_4x",
            "comparator": "dnbr_hgbc_cnn_matched_rows",
            "availability_mode": AvailabilityMode.UNKNOWN.value,
            "highest_feasible_evidence_level": level.value,
            "required_checks": req_checks,
            "missing_input_policy": "Keep transfer direction explicit; include 20 m neighborhood and 100 m shift controls where supported.",
            "status": "ready_offline" if has_prithvi_npz else "partial_offline",
        },
    ]

    return {
        "study_id": "E3",
        "title": "Eaton and Palisades cross-incident transfer and mechanism study",
        "task": "e3_transfer",
        "question": "What transfers between Eaton and Palisades?",
        "study_status": StudyStatus.EXPLORATORY.value,
        "highest_feasible_evidence_level": level.value,
        "protocols_and_comparisons": comparisons,
        "code_references": code_refs,
        "files": files,
        "collections": [],
        "missing_inputs": missing_inputs,
    }


def _inventory_e4(root: Path) -> dict[str, Any]:
    files = [
        scan_file(root, "p3_prefire_gap/prefire_vulnerability_note.md", role="report", rights_key="prefire_landfire_footprints"),
        scan_file(root, "p3_prefire_gap/results.json", role="audit", rights_key="prefire_landfire_footprints"),
        scan_file(root, "p3_prefire_gap/data/canopy.parquet", role="features", rights_key="prefire_landfire_footprints"),
        scan_file(root, "p3_prefire_gap/data/edge_gaps.parquet", role="features", rights_key="prefire_landfire_footprints"),
        scan_file(root, "p3_prefire_gap/data/s2_prefire.parquet", role="features", rights_key="dins_and_s2_derived"),
        scan_file(root, "p3_prefire_gap/data/scored_15m_C100.parquet", role="predictions", rights_key="prefire_landfire_footprints"),
        scan_file(root, "p3_prefire_gap/data/scored_15m_lofo_cv.parquet", role="predictions", rights_key="prefire_landfire_footprints"),
        scan_file(root, "p3_prefire_gap/data/operational_bridge_roster.csv", role="data", rights_key="prefire_landfire_footprints"),
        scan_file(root, "p3_prefire_gap/data/operational_bridge_binary.csv", role="data", rights_key="prefire_landfire_footprints"),
        scan_file(root, "p3_prefire_gap/data/per_fire_15m_C100.csv", role="data", rights_key="prefire_landfire_footprints"),
        scan_file(root, "p3_prefire_gap/data/per_fire_15m_lofo_cv.csv", role="data", rights_key="prefire_landfire_footprints"),
        scan_file(root, "p3_prefire_gap/data/ablation_results.json", role="audit", rights_key="prefire_landfire_footprints"),
        scan_file(root, "p3_prefire_gap/data/operational_bridge_results.json", role="audit", rights_key="prefire_landfire_footprints"),
        scan_file(root, "p3_prefire_gap/data/arm6_naip_clay_results.json", role="audit", rights_key="clay_derived_predictions"),
    ]
    code_refs = [
        scan_file(root, "p3_prefire_gap/ablation_and_diagnostics.py", role="script", rights_key="project_code"),
        scan_file(root, "p3_prefire_gap/operational_bridge.py", role="script", rights_key="project_code"),
        scan_file(root, "p3_prefire_gap/extract_edge_gaps.py", role="script", rights_key="project_code"),
        scan_file(root, "p3_prefire_gap/clay_arm6_naip.py", role="script", rights_key="project_code"),
    ]

    has_features = (
        _file_present(files, "p3_prefire_gap/data/canopy.parquet")
        and _file_present(files, "p3_prefire_gap/data/edge_gaps.parquet")
        and _file_present(files, "p3_prefire_gap/data/operational_bridge_roster.csv")
    )
    has_scored = _file_present(files, "p3_prefire_gap/data/scored_15m_lofo_cv.parquet")
    level = (
        EvidenceLevel.L3_MODEL_REPLAY
        if has_features
        else (EvidenceLevel.L2_METRIC_REPLAY if has_scored else EvidenceLevel.L1_INTEGRITY)
    )

    missing_inputs = [
        {
            "artifact_id": "e4_raw_naip_landfire_and_clay_vectors",
            "expected_relative_path": "p3_prefire_gap/data/naip_clay_vectors.parquet",
            "category": "omitted_clay_feature_vectors_and_rasters",
            "blocking_arms": ["E4.prefire.arm6_naip_clay"],
            "impact": "Raw NAIP imagery, LANDFIRE canopy rasters, and NAIP Clay embedding vectors are omitted; Arm 6 only has results JSON.",
            "missing_input_policy": "Replay geometry/edge-gap/canopy models at L3 from cached parquets; cap Arm 6 NAIP Clay at L1 historical summary only.",
        }
    ]
    req_checks = sorted(default_applicability_matrix("e4_prefire").required_check_ids())
    comparisons = [
        {
            "comparison_id": "E4.prefire.2021_22_to_2024_25.geometry_edge_canopy",
            "protocol": "train_2021_2022_eval_2024_2025",
            "cutoff": "pre_fire_before_ignition",
            "model_variant": "geometry_plus_edge_gap_and_canopy",
            "comparator": "building_density_and_geometry_alone",
            "availability_mode": AvailabilityMode.ARCHIVE_VERIFIED.value,
            "highest_feasible_evidence_level": level.value,
            "required_checks": req_checks,
            "missing_input_policy": "Expose missing-data indicator effects and incident exclusions; verify canopy vintage against cutoff.",
            "status": "ready_offline" if has_features else "blocked_missing_inputs",
        },
        {
            "comparison_id": "E4.prefire.arm6_naip_clay",
            "protocol": "train_2021_2022_eval_2024_2025",
            "cutoff": "pre_fire_before_ignition",
            "model_variant": "naip_clay_arm6",
            "comparator": "geometry_plus_canopy",
            "availability_mode": AvailabilityMode.UNKNOWN.value,
            "highest_feasible_evidence_level": EvidenceLevel.L1_INTEGRITY.value,
            "required_checks": req_checks,
            "missing_input_policy": "Results JSON alone supports attributed historical summary at most; mark L2/L3 unavailable without NAIP Clay vectors.",
            "status": "blocked_missing_inputs",
        },
    ]

    return {
        "study_id": "E4",
        "title": "Pre-fire structure geometry, edge gaps, and canopy vulnerability transfer",
        "task": "e4_prefire",
        "question": "Does pre-fire geometry or canopy improve transfer?",
        "study_status": StudyStatus.EXPLORATORY.value,
        "highest_feasible_evidence_level": level.value,
        "protocols_and_comparisons": comparisons,
        "code_references": code_refs,
        "files": files,
        "collections": [],
        "missing_inputs": missing_inputs,
    }


def _inventory_e5(root: Path) -> dict[str, Any]:
    files = [
        scan_file(root, "w2_unified_assessment/unified_assessment_report.md", role="report", rights_key="dins_and_s2_derived"),
        scan_file(root, "w2_unified_assessment/results.json", role="audit", rights_key="dins_and_s2_derived"),
        scan_file(root, "w2_unified_assessment/data/unified_conformal_tasking_results.json", role="audit", rights_key="dins_and_s2_derived"),
        scan_file(root, "w2_unified_assessment/data/unified_39_predictions.parquet", role="predictions", rights_key="dins_and_s2_derived"),
        scan_file(root, "w2_unified_assessment/data/worldcover_39fires.parquet", role="features", rights_key="dins_and_s2_derived"),
        scan_file(root, "w2_unified_assessment/data/targets.csv", role="data", rights_key="dins_and_s2_derived"),
        scan_file(root, "w2_unified_assessment/data/extra.csv", role="data", rights_key="dins_and_s2_derived"),
    ]
    code_refs = [
        scan_file(root, "w2_unified_assessment/scripts/06_unified_conformal_tasking.py", role="script", rights_key="project_code"),
        scan_file(root, "w2_unified_assessment/scripts/metrics_core.py", role="script", rights_key="project_code"),
        scan_file(root, "../fire_v2_task_check.py", role="script", rights_key="project_code", allow_parent=True),
    ]

    has_fixed_score_inputs = (
        _file_present(files, "w2_unified_assessment/data/unified_39_predictions.parquet")
        and _file_present(files, "w2_unified_assessment/data/worldcover_39fires.parquet")
        and _file_present(files, "w2_unified_assessment/data/targets.csv")
        and _file_present(files, "w2_unified_assessment/data/extra.csv")
    )
    level = EvidenceLevel.L3_MODEL_REPLAY if has_fixed_score_inputs else EvidenceLevel.L1_INTEGRITY

    missing_inputs = [
        {
            "artifact_id": "e5_upstream_base_imagery_pipeline",
            "expected_relative_path": "w2_unified_assessment/data/raw_s2_sar_rasters/",
            "category": "upstream_fixed_score_scope_boundary",
            "blocking_arms": ["E5.mosquito.full_end_to_end_l4"],
            "impact": "Archived Mosquito audit replays calibration & blindspot peer models over fixed upstream scores (unified_39_predictions.parquet); raw Sentinel-2/SAR rasters are omitted.",
            "missing_input_policy": "Track partial replay scope explicitly (L3 calibration/blindspot replay over fixed scores + distributable synthetic clean/faulty pair).",
        }
    ]
    req_checks = sorted(default_applicability_matrix("conformal_tasking").required_check_ids())
    comparisons = [
        {
            "comparison_id": "E5.mosquito.conformal_leakage_canary",
            "protocol": "outer_incident_holdout_mosquito_day30",
            "cutoff": "day+30_conformal_tasking",
            "model_variant": "faulty_shared_peer_calibration_vs_clean_nested_control",
            "comparator": "clean_outer_incident_excluded_control",
            "availability_mode": AvailabilityMode.ARCHIVE_VERIFIED.value,
            "highest_feasible_evidence_level": level.value,
            "required_checks": req_checks,
            "missing_input_policy": "Require exact equality on discrete decisions under held-out label flip; trigger LABEL_LEAKAGE_DETECTED even when held-out scores are unchanged.",
            "status": "ready_offline" if has_fixed_score_inputs else "blocked_missing_inputs",
        }
    ]

    return {
        "study_id": "E5",
        "title": "Mosquito conformal tasking calibration leakage canary",
        "task": "conformal_tasking",
        "question": "Can held-out labels change an inspection decision?",
        "study_status": StudyStatus.EXPLORATORY.value,
        "highest_feasible_evidence_level": level.value,
        "protocols_and_comparisons": comparisons,
        "code_references": code_refs,
        "files": files,
        "collections": [],
        "missing_inputs": missing_inputs,
    }


def _inventory_e6(root: Path) -> dict[str, Any]:
    files = [
        scan_file(root, "p4_active_front/earth2_active_front_report.md", role="report", rights_key="active_front_viirs_goes"),
        scan_file(root, "p4_active_front/results.json", role="audit", rights_key="active_front_viirs_goes"),
        scan_file(root, "p4_active_front/active_front_results.json", role="audit", rights_key="active_front_viirs_goes"),
        scan_file(root, "p4_active_front/part_c_audits.json", role="audit", rights_key="active_front_viirs_goes"),
        scan_file(root, "p4_active_front/soft_collar_controls.json", role="audit", rights_key="active_front_viirs_goes"),
        scan_file(root, "w2_active_front_v2/active_front_v2_report.md", role="report", rights_key="active_front_viirs_goes"),
        scan_file(root, "w2_active_front_v2/results.json", role="audit", rights_key="active_front_viirs_goes"),
        scan_file(root, "w2_active_front_v2/part1_active_front_v2_results.json", role="audit", rights_key="active_front_viirs_goes"),
        scan_file(root, "w2_active_front_v2/part2_run1_results.json", role="audit", rights_key="active_front_viirs_goes"),
    ]
    code_refs = [
        scan_file(root, "p4_active_front/run_active_front_experiment.py", role="script", rights_key="project_code"),
        scan_file(root, "p4_active_front/audit_part_c.py", role="script", rights_key="project_code"),
        scan_file(root, "w2_active_front_v2/run_part1_active_front_v2.py", role="script", rights_key="project_code"),
        scan_file(root, "w2_active_front_v2/run_part2_run1_replay.py", role="script", rights_key="project_code"),
    ]
    collections = [
        scan_collection(root, "p4_active_front/viirs", "*.json", role="data", rights_key="active_front_viirs_goes"),
        scan_collection(root, "w2_active_front_v2/thermal", "*.json", role="data", rights_key="active_front_viirs_goes"),
    ]

    has_pyrothermel = importlib.util.find_spec("pyrothermel") is not None
    has_spread_results = (
        _file_present(files, "p4_active_front/results.json")
        and _file_present(files, "w2_active_front_v2/results.json")
    )

    ref_level = EvidenceLevel.L3_MODEL_REPLAY if has_pyrothermel else EvidenceLevel.L1_INTEGRITY
    spread_level = EvidenceLevel.L2_METRIC_REPLAY if has_spread_results else EvidenceLevel.L1_INTEGRITY

    missing_inputs = [
        {
            "artifact_id": "e6_raw_landfire_fuel_and_wind_grids",
            "expected_relative_path": "w2_active_front_v2/data/fuel_and_wind_grids/",
            "category": "omitted_raw_physics_grids",
            "blocking_arms": ["E6.spread.historical_8fire_hh_full_replay"],
            "impact": "Raw LANDFIRE fuel/slope/aspect rasters and gridded wind fields are not retained locally (0 B retained rasters).",
            "missing_input_policy": "Run Behave/Rothermel reference + wind-rotation checks at L3 locally; reconcile 8-fire HH historical spread summaries at L2 without raw raster downloads.",
        }
    ]
    req_checks = sorted(default_applicability_matrix("fire_spread_physics").required_check_ids())
    comparisons = [
        {
            "comparison_id": "E6.reference.behave_and_rotation",
            "protocol": "independent_behave_golden_and_rotation_symmetry",
            "cutoff": "deterministic_physics_benchmark",
            "model_variant": "pyrothermel_and_stencil_implementation",
            "comparator": "pinned_behave_reference_values",
            "availability_mode": AvailabilityMode.ARCHIVE_VERIFIED.value,
            "highest_feasible_evidence_level": ref_level.value,
            "required_checks": req_checks,
            "missing_input_policy": "Require independently sourced Behave reference values; inject speed-unit and N-S stencil faults separately.",
            "status": "ready_offline" if has_pyrothermel else "blocked_missing_inputs",
        },
        {
            "comparison_id": "E6.spread.historical_8fire_hh",
            "protocol": "eight_fire_hh_full_perimeter_baseline",
            "cutoff": "historical_active_front_reconciliation",
            "model_variant": "hh_full_perimeter_baseline",
            "comparator": "rotated_and_uniform_collar_controls",
            "availability_mode": AvailabilityMode.ARCHIVE_VERIFIED.value,
            "highest_feasible_evidence_level": spread_level.value,
            "required_checks": req_checks,
            "missing_input_policy": "Bind 0.2550 Dice / 8.69 area ratio to 8-fire HH arm only; exclude Maui scenario from California totals.",
            "status": "partial_offline" if has_spread_results else "blocked_missing_inputs",
        },
    ]

    study_ceiling = _highest_level([ref_level, spread_level])
    return {
        "study_id": "E6",
        "title": "Physical fire-spread reference checks and 8-fire active-front reconciliation",
        "task": "fire_spread_physics",
        "question": "Can physical checks detect broken implementations?",
        "study_status": StudyStatus.EXPLORATORY.value,
        "highest_feasible_evidence_level": study_ceiling.value,
        "protocols_and_comparisons": comparisons,
        "code_references": code_refs,
        "files": files,
        "collections": collections,
        "missing_inputs": missing_inputs,
    }


def assert_no_workstation_paths(payload: Any, *, forbidden_root: str | None = None) -> None:
    """Verify serialized inventory contains zero absolute workstation paths."""
    serialized = json.dumps(payload, sort_keys=True)
    for marker in _WORKSTATION_PATH_MARKERS:
        if marker in serialized:
            raise ValueError(
                f"Workstation path marker {marker!r} leaked into inventory payload."
            )
    if forbidden_root and forbidden_root in serialized:
        raise ValueError("Absolute archive_root path leaked into inventory payload.")


def freeze_expected_contract_digests(
    inventory: dict[str, Any],
    expected_contract_digests: Mapping[str, str],
) -> dict[str, Any]:
    """Return a deep copy of inventory with frozen expected_contract_digest per comparison_id."""
    frozen: dict[str, Any] = json.loads(json.dumps(inventory))
    for study in frozen.get("studies", {}).values():
        for comp in study.get("protocols_and_comparisons", []):
            cid = str(comp.get("comparison_id", ""))
            if cid in expected_contract_digests:
                digest = str(expected_contract_digests[cid]).strip()
                if len(digest) != 64:
                    raise ValueError(
                        f"Invalid expected_contract_digest for '{cid}': expected 64-char SHA-256 hex."
                    )
                comp["expected_contract_digest"] = digest
    assert_no_workstation_paths(frozen)
    return frozen


def build_california_inventory(
    archive_root: Path | str,
    *,
    suite: str = "california",
    expected_contract_digests: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Run offline M0 inventory scan across California studies E1-E6 using relative paths only."""
    if suite.lower() != "california":
        raise ValueError(f"Unsupported suite {suite!r}; expected 'california'.")

    root = resolve_archive_root(archive_root)

    studies = {
        "E1": _inventory_e1(root),
        "E2": _inventory_e2(root),
        "E3": _inventory_e3(root),
        "E4": _inventory_e4(root),
        "E5": _inventory_e5(root),
        "E6": _inventory_e6(root),
    }

    total_files_scanned = 0
    total_files_existing = 0
    total_collection_files = 0
    total_missing_inputs = 0
    evidence_ceilings: dict[str, str] = {}
    planned_comparisons = 0

    for sid, entry in studies.items():
        evidence_ceilings[sid] = entry["highest_feasible_evidence_level"]
        planned_comparisons += len(entry["protocols_and_comparisons"])
        total_missing_inputs += len(entry["missing_inputs"])
        for file_rec in entry["files"] + entry["code_references"]:
            total_files_scanned += 1
            if file_rec["exists"]:
                total_files_existing += 1
        for col in entry["collections"]:
            total_collection_files += int(col["file_count"])

    manifest: dict[str, Any] = {
        "schema_version": "honua.fire.inventory.v1",
        "suite": "california",
        "generated_utc": datetime.now(UTC).isoformat(),
        "offline_mode": True,
        "network_calls_made": 0,
        "archive_root_name": root.name,
        "path_basis": "relative_to_archive_root",
        "environment": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "pyrothermel_installed": importlib.util.find_spec("pyrothermel") is not None,
        },
        "summary": {
            "study_count": len(studies),
            "planned_comparison_count": planned_comparisons,
            "total_files_scanned": total_files_scanned,
            "total_files_existing": total_files_existing,
            "total_collection_files": total_collection_files,
            "total_missing_inputs": total_missing_inputs,
            "evidence_ceilings": evidence_ceilings,
        },
        "studies": studies,
    }

    if expected_contract_digests:
        manifest = freeze_expected_contract_digests(manifest, expected_contract_digests)

    assert_no_workstation_paths(manifest, forbidden_root=str(root))
    return manifest


def write_inventory(manifest: dict[str, Any], out_path: Path | str) -> Path:
    """Write deterministic inventory JSON after checking for workstation path leaks."""
    assert_no_workstation_paths(manifest)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out
