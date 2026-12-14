"""License governance, temporal cutoffs, sensor QC, and NoData target-leakage audits."""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import re
from collections.abc import Collection, Iterable, Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from honua_fire.contracts import AvailabilityMode


class LicenseViolationError(ValueError):
    """Raised when a software package or dataset violates the permissive open-license policy."""


class TemporalCutoffError(ValueError):
    """Raised when an observation or forecast violates the temporal availability cutoff."""


# Canonical permissive open-source and public-domain licenses allowed by project policy.
PERMISSIVE_OPEN_LICENSES: frozenset[str] = frozenset(
    {
        "Apache-2.0",
        "MIT",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "ISC",
        "CC0-1.0",
        "CC-BY-4.0",
        "CC-BY-3.0",
        "CC-BY",
        "OpenMDW-1.1",
        "MPL-2.0",
        "ODC-BY-1.0",
        "US-Public-Domain",
        # Standard permissive Python ecosystem identifiers encountered in transitive dependencies:
        "0BSD",
        "Unlicense",
        "PSF-2.0",
        "Zlib",
        "MIT-CMU",
        "BSL-1.0",
    }
)

# Packages explicitly prohibited under project policy regardless of declared metadata.
BLOCKED_PACKAGES: frozenset[str] = frozenset({"pyretechnics"})

# Alias normalization map from common classifier/metadata strings to canonical IDs.
_LICENSE_ALIASES: dict[str, str] = {
    "apache 2.0": "Apache-2.0",
    "apache-2.0": "Apache-2.0",
    "apache2": "Apache-2.0",
    "apache software license": "Apache-2.0",
    "apache license 2.0": "Apache-2.0",
    "apache license, version 2.0": "Apache-2.0",
    "the apache software license, version 2.0": "Apache-2.0",
    "mit": "MIT",
    "mit license": "MIT",
    "the mit license (mit)": "MIT",
    "bsd": "BSD-3-Clause",
    "bsd license": "BSD-3-Clause",
    "bsd-3-clause": "BSD-3-Clause",
    "bsd 3-clause": "BSD-3-Clause",
    "bsd 3-clause license": "BSD-3-Clause",
    "new bsd license": "BSD-3-Clause",
    "modified bsd license": "BSD-3-Clause",
    "3-clause bsd": "BSD-3-Clause",
    "bsd-2-clause": "BSD-2-Clause",
    "bsd 2-clause": "BSD-2-Clause",
    "bsd 2-clause license": "BSD-2-Clause",
    "simplified bsd license": "BSD-2-Clause",
    "2-clause bsd": "BSD-2-Clause",
    "0bsd": "0BSD",
    "isc": "ISC",
    "isc license": "ISC",
    "isc license (iscl)": "ISC",
    "cc0": "CC0-1.0",
    "cc0-1.0": "CC0-1.0",
    "cc0 1.0": "CC0-1.0",
    "cc0 1.0 universal": "CC0-1.0",
    "cc-by": "CC-BY",
    "cc-by-3.0": "CC-BY-3.0",
    "cc-by-4.0": "CC-BY-4.0",
    "cc by 4.0": "CC-BY-4.0",
    "openmdw-1.1": "OpenMDW-1.1",
    "openmdw 1.1": "OpenMDW-1.1",
    "mpl-2.0": "MPL-2.0",
    "mozilla public license 2.0 (mpl 2.0)": "MPL-2.0",
    "mozilla public license 2.0": "MPL-2.0",
    "odc-by-1.0": "ODC-BY-1.0",
    "odc-by": "ODC-BY-1.0",
    "us public domain": "US-Public-Domain",
    "us-public-domain": "US-Public-Domain",
    "u.s. public domain": "US-Public-Domain",
    "public domain": "US-Public-Domain",
    "public-domain": "US-Public-Domain",
    "unlicense": "Unlicense",
    "psf": "PSF-2.0",
    "psf-2.0": "PSF-2.0",
    "python software foundation license": "PSF-2.0",
    "zlib": "Zlib",
    "zlib/libpng license": "Zlib",
    "mit-cmu": "MIT-CMU",
    "hpnd": "MIT-CMU",
    "historical permission notice and disclaimer (hpnd)": "MIT-CMU",
    "bsl-1.0": "BSL-1.0",
    "boost software license 1.0 (bsl-1.0)": "BSL-1.0",
}

# Disallowed substrings/tokens that must always trigger rejection.
_FORBIDDEN_LICENSE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bgpl(?:[-_\s]?v?\d(?:\.\d)?)?\b", re.IGNORECASE),
    re.compile(r"\bagpl\b", re.IGNORECASE),
    re.compile(r"\blgpl\b", re.IGNORECASE),
    re.compile(r"\bgnu\s+(?:general|affero|lesser)\b", re.IGNORECASE),
    re.compile(r"\bcc-by-[a-z-]*nc\b", re.IGNORECASE),
    re.compile(r"\bcc-by-[a-z-]*sa\b", re.IGNORECASE),
    re.compile(r"\bcc-by-[a-z-]*nd\b", re.IGNORECASE),
    re.compile(r"\bnon[-\s]?commercial\b", re.IGNORECASE),
    re.compile(r"\bshare[-\s]?alike\b", re.IGNORECASE),
    re.compile(r"\bno[-\s]?deriv", re.IGNORECASE),
    re.compile(r"\bcommercial\b", re.IGNORECASE),
    re.compile(r"\bproprietary\b", re.IGNORECASE),
    re.compile(r"\bcustom\b", re.IGNORECASE),
    re.compile(r"\bunknown\b", re.IGNORECASE),
    re.compile(r"\ball rights reserved\b", re.IGNORECASE),
    re.compile(r"\bcopyleft\b", re.IGNORECASE),
    re.compile(r"\b(?:nc|sa|nd)\b", re.IGNORECASE),
)


def _normalize_single_token(token: str) -> str:
    cleaned = re.sub(r"\s+", " ", token.strip().strip("()")).strip()
    lowered = cleaned.lower()
    if lowered in _LICENSE_ALIASES:
        return _LICENSE_ALIASES[lowered]
    for canonical in PERMISSIVE_OPEN_LICENSES:
        if lowered == canonical.lower():
            return canonical
    return cleaned


def _contains_forbidden_license(raw: str) -> bool:
    for pattern in _FORBIDDEN_LICENSE_PATTERNS:
        if pattern.search(raw):
            return True
    return False


def _evaluate_license_expression(raw: str) -> tuple[bool, str]:
    """Evaluate a single license, multi-line license text, or SPDX AND/OR expression."""
    stripped = raw.strip()
    if not stripped:
        return False, "UNKNOWN"

    # Handle multi-line full license texts (e.g. packages embedding LICENSE verbatim in metadata).
    if "\n" in stripped:
        if _contains_forbidden_license(stripped):
            return False, stripped.splitlines()[0].strip()
        first_line = stripped.splitlines()[0].strip()
        ok, norm = _evaluate_license_expression(first_line)
        if ok:
            return True, norm
        lowered_full = stripped.lower()
        if "permission is hereby granted, free of charge" in lowered_full:
            return True, "MIT"
        if "redistribution and use in source and binary forms" in lowered_full:
            return True, "BSD-3-Clause"
        if "apache license" in lowered_full and "version 2.0" in lowered_full:
            return True, "Apache-2.0"
        return False, first_line

    # Strip outer parentheses when balanced.
    while stripped.startswith("(") and stripped.endswith(")"):
        depth = 0
        balanced = True
        for idx, ch in enumerate(stripped):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx < len(stripped) - 1:
                    balanced = False
                    break
        if balanced:
            stripped = stripped[1:-1].strip()
        else:
            break

    # Split top-level SPDX OR branches first: any permissive OR branch satisfies dual licensing.
    or_parts = _split_top_level(stripped, "OR")
    if len(or_parts) > 1:
        for part in or_parts:
            ok, normalized = _evaluate_license_expression(part)
            if ok:
                return True, normalized
        return False, stripped

    # Split top-level SPDX AND branches: every AND branch must be permissive.
    and_parts = _split_top_level(stripped, "AND")
    if len(and_parts) > 1:
        normalized_parts: list[str] = []
        for part in and_parts:
            ok, norm = _evaluate_license_expression(part)
            if not ok:
                return False, stripped
            normalized_parts.append(norm)
        return True, " AND ".join(normalized_parts)

    # Single token check.
    if _contains_forbidden_license(stripped):
        return False, stripped

    canonical = _normalize_single_token(stripped)
    if canonical in PERMISSIVE_OPEN_LICENSES:
        return True, canonical

    return False, canonical


def _split_top_level(expr: str, op: str) -> list[str]:
    """Split a single-line SPDX expression on top-level uppercase AND/OR operators."""
    parts: list[str] = []
    depth = 0
    start = 0
    pattern = re.compile(rf"\s+{op}\s+")
    idx = 0
    while idx < len(expr):
        ch = expr[idx]
        if ch == "(":
            depth += 1
            idx += 1
        elif ch == ")":
            depth = max(0, depth - 1)
            idx += 1
        elif depth == 0:
            match = pattern.match(expr, idx)
            if match:
                parts.append(expr[start:idx].strip())
                idx = match.end()
                start = idx
            else:
                idx += 1
        else:
            idx += 1
    parts.append(expr[start:].strip())
    return [p for p in parts if p]


def is_permissive_open_license(license_id: str | None) -> bool:
    """Return True iff the license string resolves to an approved permissive open license."""
    if license_id is None or not str(license_id).strip():
        return False
    ok, _ = _evaluate_license_expression(str(license_id))
    return ok


def assert_open_license(license_id: str | None, *, asset_name: str = "asset") -> str:
    """Validate that an asset uses an approved permissive open-source or public-domain license."""
    if license_id is None or not str(license_id).strip():
        raise LicenseViolationError(
            f"Asset '{asset_name}' has missing or unknown license; distribution and evaluation blocked."
        )
    ok, canonical = _evaluate_license_expression(str(license_id))
    if not ok:
        raise LicenseViolationError(
            f"Asset '{asset_name}' has disallowed license {license_id!r}. "
            f"Allowed permissive licenses: {sorted(PERMISSIVE_OPEN_LICENSES)}"
        )
    return canonical


def _extract_distribution_license(dist: Any) -> tuple[str, str | None]:
    """Extract (package_name, license_string) from either a tuple or an importlib Distribution."""
    if isinstance(dist, tuple) and len(dist) == 2:
        return str(dist[0]), (None if dist[1] is None else str(dist[1]))

    meta = dist.metadata
    name = str(meta.get("Name") or getattr(dist, "name", "unknown"))

    # Prefer PEP 639 License-Expression first.
    lic_expr = meta.get("License-Expression")
    if lic_expr and str(lic_expr).strip() and str(lic_expr).strip().upper() != "UNKNOWN":
        return name, str(lic_expr).strip()

    # Next inspect License classifiers (often cleaner than full license body in License field).
    classifiers = meta.get_all("Classifier") or []
    lic_classifiers = [
        c.split("::")[-1].strip()
        for c in classifiers
        if c.startswith("License ::") and "OSI Approved" not in c.split("::")[-1]
    ]
    if lic_classifiers:
        # Join multiple classifiers with OR only if they are alternatives, else inspect each.
        for candidate in lic_classifiers:
            if is_permissive_open_license(candidate):
                return name, candidate
        return name, lic_classifiers[0]

    raw_lic = meta.get("License")
    if raw_lic and str(raw_lic).strip() and str(raw_lic).strip().upper() != "UNKNOWN":
        return name, str(raw_lic).strip()

    return name, None


def _normalize_pkg_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.strip().lower())


def assert_software_licenses(
    distributions: Iterable[Any] | None = None,
    *,
    blocked_packages: Collection[str] = BLOCKED_PACKAGES,
) -> list[dict[str, str]]:
    """Audit installed (or supplied) Python distributions against permissive license & blocklist policy."""
    blocked_norm = {_normalize_pkg_name(pkg) for pkg in blocked_packages}
    target_dists = (
        list(importlib_metadata.distributions())
        if distributions is None
        else list(distributions)
    )

    audited: list[dict[str, str]] = []
    violations: list[str] = []

    for dist in target_dists:
        name, raw_license = _extract_distribution_license(dist)
        norm_name = _normalize_pkg_name(name)
        if norm_name in blocked_norm:
            violations.append(
                f"Blocked package '{name}' is installed/present (explicitly prohibited by policy)."
            )
            continue

        ok, canonical = _evaluate_license_expression(raw_license or "")
        if not ok:
            violations.append(
                f"Package '{name}' has disallowed/unknown license: {raw_license!r}"
            )
            continue

        audited.append(
            {
                "package": name,
                "license": canonical,
                "raw_license": raw_license or "",
            }
        )

    if violations:
        raise LicenseViolationError(
            "Software license audit failed:\n- " + "\n- ".join(violations)
        )

    return sorted(audited, key=lambda row: row["package"].lower())


def _parse_utc_datetime(value: datetime | str, *, label: str) -> datetime:
    if isinstance(value, str):
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
    elif isinstance(value, datetime):
        dt = value
    else:
        raise TemporalCutoffError(f"{label} must be a datetime or ISO-8601 string, got {type(value).__name__}.")

    if dt.tzinfo is None or dt.utcoffset() is None:
        raise TemporalCutoffError(f"{label} ({dt.isoformat()}) must be timezone-aware (UTC required).")
    return dt.astimezone(UTC)


def assert_temporal_cutoff(
    observation_time: datetime | str,
    cutoff_time: datetime | str,
    *,
    is_forecast: bool = False,
    issue_time: datetime | str | None = None,
    availability_time: datetime | str | None = None,
    availability_mode: AvailabilityMode = AvailabilityMode.ARCHIVE_VERIFIED,
    require_operational: bool = False,
    source_name: str = "source",
) -> dict[str, Any]:
    """Enforce Plan v4 temporal cutoff rules for observations and forecasts in UTC."""
    obs_utc = _parse_utc_datetime(observation_time, label=f"{source_name}.observation_time")
    cut_utc = _parse_utc_datetime(cutoff_time, label=f"{source_name}.cutoff_time")
    avail_utc = (
        _parse_utc_datetime(availability_time, label=f"{source_name}.availability_time")
        if availability_time is not None
        else None
    )
    issue_utc = (
        _parse_utc_datetime(issue_time, label=f"{source_name}.issue_time")
        if issue_time is not None
        else None
    )

    if require_operational and availability_mode == AvailabilityMode.UNKNOWN:
        raise TemporalCutoffError(
            f"Source '{source_name}' has availability_mode='unknown'; operational claims are prohibited."
        )

    if avail_utc is not None and avail_utc > cut_utc:
        raise TemporalCutoffError(
            f"Source '{source_name}' availability_time {avail_utc.isoformat()} exceeds cutoff {cut_utc.isoformat()}."
        )

    if is_forecast:
        if issue_utc is None:
            raise TemporalCutoffError(
                f"Forecast source '{source_name}' must declare issue_time to verify cutoff compliance."
            )
        if issue_utc > cut_utc:
            raise TemporalCutoffError(
                f"Forecast source '{source_name}' issue_time {issue_utc.isoformat()} exceeds cutoff {cut_utc.isoformat()}."
            )
    else:
        if obs_utc > cut_utc:
            raise TemporalCutoffError(
                f"Observation source '{source_name}' valid time {obs_utc.isoformat()} exceeds cutoff {cut_utc.isoformat()}."
            )

    return {
        "source": source_name,
        "is_forecast": is_forecast,
        "observation_time_utc": obs_utc.isoformat(),
        "issue_time_utc": issue_utc.isoformat() if issue_utc else None,
        "availability_time_utc": avail_utc.isoformat() if avail_utc else None,
        "cutoff_time_utc": cut_utc.isoformat(),
        "availability_mode": availability_mode.value,
        "operational_claim_allowed": availability_mode == AvailabilityMode.ARCHIVE_VERIFIED,
        "passed": True,
    }


def _longest_constant_run(values: np.ndarray, *, atol: float = 1e-9) -> tuple[int, float | None]:
    finite_mask = np.isfinite(values)
    if not np.any(finite_mask):
        return 0, None
    best_len = 0
    best_val: float | None = None
    cur_len = 0
    cur_val: float | None = None
    for val in values:
        if not np.isfinite(val):
            cur_len = 0
            cur_val = None
            continue
        fval = float(val)
        if cur_val is not None and abs(fval - cur_val) <= atol:
            cur_len += 1
        else:
            cur_val = fval
            cur_len = 1
        if cur_len > best_len:
            best_len = cur_len
            best_val = cur_val
    return best_len, best_val


def audit_stuck_sensors(
    df: pd.DataFrame,
    *,
    station_col: str = "station_id",
    time_col: str | None = "timestamp",
    value_col: str = "dfmc",
    min_stuck_run: int = 24,
    max_zero_fraction: float = 0.25,
    spike_abs_threshold: float | None = 50.0,
    spike_delta_threshold: float | None = 25.0,
) -> dict[str, Any]:
    """Audit station time series for stuck sensors (e.g., PPEC1) and implausible spikes (e.g., BVRC1)."""
    for col in (station_col, value_col):
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' not found in DataFrame.")

    stuck_stations: list[str] = []
    spike_stations: list[str] = []
    per_station: dict[str, dict[str, Any]] = {}

    for station_id, group in df.groupby(station_col, sort=True):
        ordered = group.sort_values(time_col) if (time_col and time_col in group.columns) else group
        vals = pd.to_numeric(ordered[value_col], errors="coerce").to_numpy(dtype=float)
        finite = vals[np.isfinite(vals)]
        n_valid = int(finite.size)
        if n_valid == 0:
            per_station[str(station_id)] = {
                "n_valid": 0,
                "max_constant_run": 0,
                "constant_value": None,
                "zero_fraction": None,
                "max_abs_value": None,
                "max_step_delta": None,
                "flags": ["ALL_MISSING"],
            }
            stuck_stations.append(str(station_id))
            continue

        max_run, const_val = _longest_constant_run(vals)
        zero_frac = float(np.mean(np.isclose(finite, 0.0, atol=1e-9)))
        max_abs = float(np.max(np.abs(finite)))
        max_delta = float(np.max(np.abs(np.diff(finite)))) if finite.size > 1 else 0.0

        flags: list[str] = []
        if max_run >= min_stuck_run:
            flags.append(f"STUCK_RUN(len={max_run},val={const_val})")
        if zero_frac >= max_zero_fraction:
            flags.append(f"EXCESSIVE_ZEROS(frac={zero_frac:.3f})")
        if flags:
            stuck_stations.append(str(station_id))

        spike_flag = False
        if spike_abs_threshold is not None and max_abs > spike_abs_threshold:
            flags.append(f"SPIKE_ABS(max={max_abs:.2f})")
            spike_flag = True
        if spike_delta_threshold is not None and max_delta > spike_delta_threshold:
            flags.append(f"SPIKE_DELTA(max={max_delta:.2f})")
            spike_flag = True
        if spike_flag:
            spike_stations.append(str(station_id))

        per_station[str(station_id)] = {
            "n_valid": n_valid,
            "max_constant_run": max_run,
            "constant_value": const_val,
            "zero_fraction": round(zero_frac, 6),
            "max_abs_value": round(max_abs, 6),
            "max_step_delta": round(max_delta, 6),
            "flags": flags,
        }

    flagged = sorted(set(stuck_stations) | set(spike_stations))
    return {
        "passed": len(flagged) == 0,
        "flagged_stations": flagged,
        "stuck_stations": sorted(set(stuck_stations)),
        "spike_stations": sorted(set(spike_stations)),
        "per_station_summary": per_station,
    }


def audit_nodata_target_leakage(
    df: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
    target_col: str,
    nodata_values: Sequence[float] = (),
    max_missing_rate_diff: float = 0.10,
    alpha: float = 0.01,
) -> dict[str, Any]:
    """Detect target-dependent NoData / missingness leakage across candidate features."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")
    y = df[target_col]
    valid_y_mask = y.notna()
    y_clean = y[valid_y_mask]
    unique_targets = pd.unique(y_clean)

    leaking_features: list[str] = []
    per_feature_stats: dict[str, dict[str, Any]] = {}

    for col in feature_cols:
        if col not in df.columns:
            raise ValueError(f"Feature column '{col}' not found in DataFrame.")
        series = df.loc[valid_y_mask, col]
        is_missing = series.isna()
        if nodata_values:
            numeric = pd.to_numeric(series, errors="coerce")
            for sentinel in nodata_values:
                is_missing = is_missing | np.isclose(numeric.to_numpy(dtype=float), sentinel, equal_nan=False)

        miss_arr = is_missing.to_numpy(dtype=bool)
        overall_miss = float(np.mean(miss_arr)) if miss_arr.size else 0.0

        if miss_arr.sum() == 0 or miss_arr.sum() == miss_arr.size:
            per_feature_stats[col] = {
                "overall_missing_rate": round(overall_miss, 6),
                "missing_rate_diff": 0.0,
                "p_value": 1.0,
                "leaking": False,
            }
            continue

        if len(unique_targets) == 2:
            t0, t1 = sorted(unique_targets.tolist())
            m0 = miss_arr[(y_clean == t0).to_numpy()]
            m1 = miss_arr[(y_clean == t1).to_numpy()]
            rate0 = float(np.mean(m0)) if m0.size else 0.0
            rate1 = float(np.mean(m1)) if m1.size else 0.0
            diff = abs(rate1 - rate0)
            table = np.array(
                [
                    [int(m0.sum()), int((~m0).sum())],
                    [int(m1.sum()), int((~m1).sum())],
                ],
                dtype=int,
            )
            _, p_val = stats.fisher_exact(table)
            leaking = bool(diff >= max_missing_rate_diff and float(p_val) < alpha)
            per_feature_stats[col] = {
                "overall_missing_rate": round(overall_miss, 6),
                "missing_rate_by_target": {str(t0): round(rate0, 6), str(t1): round(rate1, 6)},
                "missing_rate_diff": round(diff, 6),
                "p_value": float(p_val),
                "leaking": leaking,
            }
        else:
            y_num = pd.to_numeric(y_clean, errors="coerce").to_numpy(dtype=float)
            valid_num = np.isfinite(y_num)
            if valid_num.sum() < 4:
                corr, p_val = 0.0, 1.0
            else:
                res = stats.pointbiserialr(miss_arr[valid_num].astype(float), y_num[valid_num])
                corr = float(abs(res.statistic))
                p_val = float(res.pvalue)
            leaking = bool(corr >= max_missing_rate_diff and p_val < alpha)
            per_feature_stats[col] = {
                "overall_missing_rate": round(overall_miss, 6),
                "abs_pointbiserial_r": round(corr, 6),
                "p_value": p_val,
                "leaking": leaking,
            }

        if per_feature_stats[col]["leaking"]:
            leaking_features.append(col)

    return {
        "passed": len(leaking_features) == 0,
        "leaking_features": sorted(leaking_features),
        "per_feature_stats": per_feature_stats,
    }
