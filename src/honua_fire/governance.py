"""License governance, temporal cutoffs, sensor QC, and NoData target-leakage audits."""

from __future__ import annotations

import fnmatch
import importlib.metadata as importlib_metadata
import re
from collections.abc import Collection, Iterable, Sequence
from datetime import UTC, datetime
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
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
    "bsd-3-clause-open-mpi": "BSD-3-Clause",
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


def _evaluate_multiline_license(stripped: str) -> tuple[bool, str]:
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


def _strip_balanced_outer_parens(expr: str) -> str:
    stripped = expr
    while stripped.startswith("(") and stripped.endswith(")"):
        depth = 0
        balanced = True
        for idx, ch in enumerate(stripped):
            depth += 1 if ch == "(" else (-1 if ch == ")" else 0)
            if depth == 0 and idx < len(stripped) - 1:
                balanced = False
                break
        if not balanced:
            break
        stripped = stripped[1:-1].strip()
    return stripped


def _evaluate_spdx_compound(stripped: str) -> tuple[bool, str] | None:
    or_parts = _split_top_level(stripped, "OR")
    if len(or_parts) > 1:
        for part in or_parts:
            ok, normalized = _evaluate_license_expression(part)
            if ok:
                return True, normalized
        return False, stripped
    and_parts = _split_top_level(stripped, "AND")
    if len(and_parts) > 1:
        normalized_parts: list[str] = []
        for part in and_parts:
            ok, norm = _evaluate_license_expression(part)
            if not ok:
                return False, stripped
            normalized_parts.append(norm)
        return True, " AND ".join(normalized_parts)
    return None


def _evaluate_license_expression(raw: str) -> tuple[bool, str]:
    """Evaluate a single license, multi-line license text, or SPDX AND/OR expression."""
    stripped = raw.strip()
    if not stripped:
        return False, "UNKNOWN"
    if "\n" in stripped:
        return _evaluate_multiline_license(stripped)

    stripped = _strip_balanced_outer_parens(stripped)
    compound = _evaluate_spdx_compound(stripped)
    if compound is not None:
        return compound
    if _contains_forbidden_license(stripped):
        return False, stripped
    canonical = _normalize_single_token(stripped)
    return (canonical in PERMISSIVE_OPEN_LICENSES), canonical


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


_SHARED_LIB_RE = re.compile(r"(?:^|/)\.libs/|(?:^|/)[^/]+\.libs/.*\.(?:so(?:\.\d+)*|dylib|dll)$", re.IGNORECASE)
_DIST_INFO_NOTICE_RE = re.compile(
    r"\.dist-info/(?:licenses?/|licences?/)?.*(?:license|licence|copying|notice)",
    re.IGNORECASE,
)
_COPYLEFT_FILENAME_RE = re.compile(r"\b(?:l?gpl|agpl)\b", re.IGNORECASE)
_GCC_EXCEPTION_RE = re.compile(r"gcc\s+runtime\s+library\s+exception", re.IGNORECASE)
_GPLV3_BODY_RE = re.compile(r"gnu\s+general\s+public\s+license.*version\s+3|\bgplv3\b", re.IGNORECASE)
_LGPL_BODY_RE = re.compile(r"gnu\s+lesser\s+general\s+public\s+license|\blgpl(?:[-_\s]?v?\d(?:\.\d)?)?\b", re.IGNORECASE)
_AGPL_BODY_RE = re.compile(r"gnu\s+affero\s+general\s+public\s+license|\bagpl\b", re.IGNORECASE)
_GPL_BODY_RE = re.compile(r"gnu\s+general\s+public\s+license", re.IGNORECASE)


def _extract_distribution_license(dist: Any) -> tuple[str, str | None, str]:
    """Extract (package_name, license_string, metadata_source) from a tuple or Distribution."""
    if isinstance(dist, tuple) and len(dist) == 2:
        return str(dist[0]), (None if dist[1] is None else str(dist[1])), "tuple"

    meta = dist.metadata
    name = str(meta.get("Name") or getattr(dist, "name", "unknown"))

    # Prefer PEP 639 License-Expression first.
    lic_expr = meta.get("License-Expression")
    if lic_expr and str(lic_expr).strip() and str(lic_expr).strip().upper() != "UNKNOWN":
        return name, str(lic_expr).strip(), "License-Expression"

    # Next inspect License classifiers; never mask a forbidden classifier behind a permissive one.
    classifiers = meta.get_all("Classifier") or []
    lic_classifiers = [
        c.split("::")[-1].strip()
        for c in classifiers
        if c.startswith("License ::") and "OSI Approved" not in c.split("::")[-1]
    ]
    if lic_classifiers:
        for candidate in lic_classifiers:
            if _contains_forbidden_license(candidate):
                return name, candidate, "Classifier"
        for candidate in lic_classifiers:
            if is_permissive_open_license(candidate):
                return name, candidate, "Classifier"
        return name, lic_classifiers[0], "Classifier"

    raw_lic = meta.get("License")
    if raw_lic and str(raw_lic).strip() and str(raw_lic).strip().upper() != "UNKNOWN":
        return name, str(raw_lic).strip(), "License"

    return name, None, "missing"


def _match_bundled_files(files_pattern: str, all_files: Sequence[str]) -> list[str]:
    """Match a notice file glob (e.g. scipy.libs/libquadmath*.so or libgeos-*.so.*) against wheel files."""
    if not files_pattern:
        return []
    matched: list[str] = []
    for raw_pat in re.split(r"[\s,]+", files_pattern.strip()):
        pat = raw_pat.strip()
        if not pat:
            continue
        match_basename = "/" not in pat
        for rel in all_files:
            candidate = rel.rsplit("/", 1)[-1] if match_basename else rel
            if fnmatch.fnmatch(candidate, pat) or fnmatch.fnmatch(candidate, f"{pat}*"):
                if rel not in matched:
                    matched.append(rel)
    return sorted(matched)


def _infer_body_copyleft_license(body_lines: Sequence[str]) -> str | None:
    """Infer non-permissive license from a bundled-component stanza lacking a License: header."""
    body = "\n".join(body_lines)
    if not body.strip():
        return None
    if _GCC_EXCEPTION_RE.search(body) and _GPLV3_BODY_RE.search(body):
        return "GPL-3.0-or-later WITH GCC-exception-3.1"
    if _AGPL_BODY_RE.search(body):
        return "AGPL"
    if _LGPL_BODY_RE.search(body):
        return "LGPL"
    if _GPL_BODY_RE.search(body):
        return "GPL"
    return None


def _finalize_bundled_stanza(
    stanza: dict[str, Any],
    *,
    notice_file: str,
    all_files: Sequence[str],
) -> tuple[dict[str, Any] | None, list[str]]:
    """Convert one parsed bundled-component stanza into (non_permissive_finding_or_none, matched_files)."""
    component = str(stanza.get("component") or "").strip()
    files_pat = str(stanza.get("files_pattern") or "").strip()
    lic = str(stanza.get("license") or "").strip()
    line_num = int(stanza.get("license_line") or stanza.get("line") or 1)
    if not lic and files_pat:
        lic = _infer_body_copyleft_license(stanza.get("body_lines", [])) or ""
    matched_files = _match_bundled_files(files_pat, all_files) if (files_pat and lic) else []
    if not lic or is_permissive_open_license(lic):
        return None, matched_files
    if not component and not files_pat and not _contains_forbidden_license(lic):
        return None, matched_files
    return (
        {
            "component": component or files_pat or "bundled_component",
            "files_pattern": files_pat,
            "matched_files": matched_files,
            "license": lic,
            "notice_file": notice_file,
            "line": line_num,
            "permissive": False,
        },
        matched_files,
    )


def _new_stanza(*, component: str = "", files_pattern: str = "", lic: str = "", line: int) -> dict[str, Any]:
    return {
        "component": component,
        "files_pattern": files_pattern,
        "license": lic,
        "line": line,
        "license_line": line if lic else None,
        "body_lines": [],
    }


def _apply_stanza_line(
    stripped: str,
    lineno: int,
    current: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Update active stanza from one line; returns (completed_stanza_or_none, next_active_stanza)."""
    if re.fullmatch(r"[-=]{4,}", stripped):
        return current, None
    if stripped.startswith("Name:"):
        return current, _new_stanza(component=stripped.split(":", 1)[1].strip(), line=lineno)
    if stripped.startswith("Files:"):
        val = stripped.split(":", 1)[1].strip()
        if current is None or current.get("files_pattern"):
            return current, _new_stanza(files_pattern=val, line=lineno)
        current["files_pattern"] = val
        return None, current
    if stripped.startswith("License:"):
        val = stripped.split(":", 1)[1].strip()
        if current is None:
            return None, _new_stanza(lic=val, line=lineno)
        current["license"] = val
        current["license_line"] = lineno
        return None, current
    if current is not None and len(current["body_lines"]) < 30:
        current["body_lines"].append(stripped)
    return None, current


def _parse_bundled_component_notice(
    text: str,
    *,
    notice_file: str,
    all_files: Sequence[str],
) -> tuple[list[dict[str, Any]], set[str]]:
    """Parse DEP-5 / auditwheel-style stanzas, returning (non_permissive_findings, attributed_files)."""
    findings: list[dict[str, Any]] = []
    attributed: set[str] = set()
    current: dict[str, Any] | None = None

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        completed, current = _apply_stanza_line(raw_line.strip(), lineno, current)
        if completed is not None:
            item, matched = _finalize_bundled_stanza(
                completed, notice_file=notice_file, all_files=all_files
            )
            attributed.update(matched)
            if item is not None:
                findings.append(item)

    if current is not None:
        item, matched = _finalize_bundled_stanza(
            current, notice_file=notice_file, all_files=all_files
        )
        attributed.update(matched)
        if item is not None:
            findings.append(item)
    return findings, attributed


def _parse_bundled_component_stanzas(
    text: str,
    *,
    notice_file: str,
    all_files: Sequence[str],
) -> list[dict[str, Any]]:
    """Parse DEP-5 / auditwheel-style Name:/Files:/License: bundled component notices."""
    findings, _ = _parse_bundled_component_notice(
        text, notice_file=notice_file, all_files=all_files
    )
    return findings


def _read_dist_file_text(file_entry: Any) -> str | None:
    """Safely read text from an importlib PackagePath or mock wheel file object."""
    try:
        if hasattr(file_entry, "read_text"):
            return str(file_entry.read_text(encoding="utf-8"))
        located = file_entry.locate() if hasattr(file_entry, "locate") else None
        if located is not None and located.is_file():
            return located.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    return None


def _append_unique_findings(
    findings: list[dict[str, Any]],
    seen_keys: set[tuple[str, str, str]],
    candidates: Iterable[dict[str, Any]],
) -> None:
    for item in candidates:
        key = (str(item["component"]), str(item["files_pattern"]), str(item["license"]))
        if key not in seen_keys:
            seen_keys.add(key)
            findings.append(item)


def _inspect_notice_file(
    file_entry: Any,
    rel: str,
    all_files: Sequence[str],
) -> tuple[bool, list[dict[str, Any]], set[str]]:
    """Inspect a single dist-info license/notice file; returns (readable, findings, attributed_files)."""
    text = _read_dist_file_text(file_entry)
    if text is None:
        return False, [], set()
    found, attributed = (
        _parse_bundled_component_notice(text, notice_file=rel, all_files=all_files)
        if text.strip()
        else ([], set())
    )
    basename = rel.rsplit("/", 1)[-1]
    if not found and _COPYLEFT_FILENAME_RE.search(basename):
        found.append(
            {
                "component": basename,
                "files_pattern": rel,
                "matched_files": [rel],
                "license": "copyleft_notice_file",
                "notice_file": rel,
                "line": 1,
                "permissive": False,
            }
        )
    return True, found, attributed


def _resolve_component_inventory_reason(
    *,
    has_file_inventory: bool,
    unreadable_notice_files: Sequence[str],
    unattributed_shared_libs: Sequence[str],
    readable_notice_files: int,
    has_multiline_meta_license: bool,
) -> str | None:
    """Return missing/incomplete inventory reason, or None when coverage is complete."""
    if not has_file_inventory:
        return "missing_file_inventory"
    if unreadable_notice_files:
        return "unreadable_notice_files:" + ",".join(sorted(unreadable_notice_files))
    if unattributed_shared_libs:
        return "unattributed_bundled_shared_libraries:" + ",".join(sorted(unattributed_shared_libs))
    if readable_notice_files == 0 and not has_multiline_meta_license:
        return "missing_component_notice"
    return None


def inspect_bundled_wheel_components(dist: Any) -> dict[str, Any]:
    """Inspect bundled wheel shared libraries and dist-info notices separately from package metadata.

    Surfaces non-permissive or copyleft/LGPL bundled components (e.g. ``scipy.libs/libquadmath*.so``
    declared as ``LGPL-2.1-or-later`` inside ``scipy-*.dist-info/LICENSE.txt``) so callers can
    distinguish package-label compliance (``metadata_ok``) from bundled-component compliance
    (``bundled_components_ok``). Missing or incomplete artifact/notice inventories are reported
    as unknown (``bundled_components_checked=False``, ``bundled_components_ok=None``) rather than
    passing silently. Makes no legal determination.
    """
    if isinstance(dist, tuple):
        return {
            "bundled_components_checked": False,
            "bundled_components_ok": None,
            "bundled_shared_libraries": [],
            "bundled_component_findings": [],
            "unattributed_shared_libraries": [],
            "inventory_missing_reason": "tuple_metadata_only_no_file_inventory",
        }

    raw_files_attr = getattr(dist, "files", None)
    raw_files = list(raw_files_attr) if raw_files_attr is not None else []
    all_files = [str(f).replace("\\", "/") for f in raw_files]
    bundled_shared_libs = sorted(f for f in all_files if _SHARED_LIB_RE.search(f))

    findings: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str]] = set()
    attributed_files: set[str] = set()
    readable_notice_files = 0
    unreadable_notice_files: list[str] = []

    for f_entry, rel in zip(raw_files, all_files, strict=False):
        if _DIST_INFO_NOTICE_RE.search(rel):
            readable, found, matched = _inspect_notice_file(f_entry, rel, all_files)
            if not readable:
                unreadable_notice_files.append(rel)
            else:
                readable_notice_files += 1
                attributed_files.update(matched)
                _append_unique_findings(findings, seen_keys, found)

    meta = getattr(dist, "metadata", None)
    raw_lic = meta.get("License") if meta is not None else None
    has_multiline_meta_license = bool(raw_lic and "\n" in str(raw_lic))
    if has_multiline_meta_license:
        meta_found, meta_matched = _parse_bundled_component_notice(
            str(raw_lic),
            notice_file="METADATA:License",
            all_files=all_files,
        )
        attributed_files.update(meta_matched)
        _append_unique_findings(findings, seen_keys, meta_found)

    unattributed_shared_libs = sorted(
        f for f in bundled_shared_libs if f not in attributed_files
    )
    missing_reason = _resolve_component_inventory_reason(
        has_file_inventory=bool(raw_files),
        unreadable_notice_files=unreadable_notice_files,
        unattributed_shared_libs=unattributed_shared_libs,
        readable_notice_files=readable_notice_files,
        has_multiline_meta_license=has_multiline_meta_license,
    )

    if missing_reason is not None:
        return {
            "bundled_components_checked": False,
            "bundled_components_ok": False if findings else None,
            "bundled_shared_libraries": bundled_shared_libs,
            "bundled_component_findings": findings,
            "unattributed_shared_libraries": unattributed_shared_libs,
            "inventory_missing_reason": missing_reason,
        }

    return {
        "bundled_components_checked": True,
        "bundled_components_ok": len(findings) == 0,
        "bundled_shared_libraries": bundled_shared_libs,
        "bundled_component_findings": findings,
        "unattributed_shared_libraries": [],
        "inventory_missing_reason": None,
    }


def _normalize_pkg_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.strip().lower())


def assert_software_licenses(
    distributions: Iterable[Any] | None = None,
    *,
    blocked_packages: Collection[str] = BLOCKED_PACKAGES,
    strict_bundled_components: bool = False,
) -> list[dict[str, Any]]:
    """Audit Python distributions, reporting package metadata and bundled wheel components separately.

    Raises ``LicenseViolationError`` on any blocked package or disallowed/unknown package metadata
    license. When ``strict_bundled_components=True``, also raises ``LicenseViolationError`` if any
    inspected wheel bundles non-permissive/copyleft components (e.g. LGPL/GPL shared libraries)
    OR lacks a complete, checkable component inventory/notice (fails closed on unknown coverage).
    """
    blocked_norm = {_normalize_pkg_name(pkg) for pkg in blocked_packages}
    target_dists = (
        list(importlib_metadata.distributions())
        if distributions is None
        else list(distributions)
    )

    audited: list[dict[str, Any]] = []
    violations: list[str] = []

    for dist in target_dists:
        name, raw_license, metadata_source = _extract_distribution_license(dist)
        norm_name = _normalize_pkg_name(name)
        if norm_name in blocked_norm:
            violations.append(
                f"Blocked package '{name}' is installed/present (explicitly prohibited by policy)."
            )
            continue

        ok, canonical = _evaluate_license_expression(raw_license or "")
        if not ok:
            violations.append(
                f"Package '{name}' has disallowed/unknown metadata license: {raw_license!r}"
            )
            continue

        bundled = inspect_bundled_wheel_components(dist)
        if strict_bundled_components:
            if bundled["bundled_components_ok"] is False:
                finding_desc = "; ".join(
                    f"{f['component']} ({f['license']})"
                    for f in bundled["bundled_component_findings"]
                )
                violations.append(
                    f"Package '{name}' has permissive metadata ({canonical}) but bundles non-permissive components: {finding_desc}"
                )
                continue
            if (
                not bundled["bundled_components_checked"]
                or bundled["bundled_components_ok"] is not True
            ):
                reason = bundled.get("inventory_missing_reason") or "missing_component_inventory"
                violations.append(
                    f"Package '{name}' has permissive metadata ({canonical}) but bundled component inventory/notice is missing or incomplete ({reason}); strict mode fails closed."
                )
                continue

        if not bundled["bundled_components_checked"]:
            scope = (
                "metadata_permissive_bundled_component_findings"
                if bundled["bundled_components_ok"] is False
                else "metadata_only_component_inventory_missing"
            )
        elif bundled["bundled_components_ok"]:
            scope = "metadata_and_bundled_components_permissive"
        else:
            scope = "metadata_permissive_bundled_component_findings"

        audited.append(
            {
                "package": name,
                "license": canonical,
                "raw_license": raw_license or "",
                "metadata_source": metadata_source,
                "metadata_ok": True,
                "bundled_components_checked": bundled["bundled_components_checked"],
                "bundled_components_ok": bundled["bundled_components_ok"],
                "bundled_shared_libraries": bundled["bundled_shared_libraries"],
                "bundled_component_findings": bundled["bundled_component_findings"],
                "unattributed_shared_libraries": bundled["unattributed_shared_libraries"],
                "inventory_missing_reason": bundled["inventory_missing_reason"],
                "compliance_scope": scope,
            }
        )

    if violations:
        raise LicenseViolationError(
            "Software license audit failed:\n- " + "\n- ".join(violations)
        )

    return sorted(audited, key=lambda row: row["package"].lower())


def audit_software_licenses(
    distributions: Iterable[Any] | None = None,
    *,
    blocked_packages: Collection[str] = BLOCKED_PACKAGES,
    strict_bundled_components: bool = False,
) -> dict[str, Any]:
    """Return structured software license summary separating package metadata from bundled components."""
    rows = assert_software_licenses(
        distributions,
        blocked_packages=blocked_packages,
        strict_bundled_components=strict_bundled_components,
    )
    bundled_findings: list[dict[str, Any]] = []
    pkgs_with_findings: list[str] = []
    pkgs_missing_inventory: list[str] = []
    n_checked = 0
    for row in rows:
        if row["bundled_components_checked"]:
            n_checked += 1
        else:
            pkgs_missing_inventory.append(str(row["package"]))
        if row["bundled_component_findings"]:
            pkgs_with_findings.append(str(row["package"]))
            for finding in row["bundled_component_findings"]:
                bundled_findings.append({"package": row["package"], **finding})
    all_bundled_ok = (
        len(rows) > 0
        and len(bundled_findings) == 0
        and n_checked == len(rows)
        and all(row["bundled_components_ok"] is True for row in rows)
    )
    return {
        "metadata_ok": True,
        "bundled_components_ok": all_bundled_ok,
        "n_packages": len(rows),
        "n_packages_checked_for_bundled_components": n_checked,
        "packages_missing_component_inventory": sorted(pkgs_missing_inventory),
        "packages_with_bundled_findings": sorted(pkgs_with_findings),
        "bundled_component_findings": bundled_findings,
        "packages": rows,
    }


ModelWeightLicenseScope = Literal[
    "permissive_open",
    "nvidia_community_license",
    "nvidia_ai_product_agreement",
    "restricted_noncommercial",
]

_NVIDIA_EXTERNAL_SCOPES: frozenset[str] = frozenset(
    {"nvidia_community_license", "nvidia_ai_product_agreement"}
)


class ModelWeightLicenseRecord(BaseModel):
    """Governance record for external model weights or NIM containers (separate from Apache-2.0 code)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    license_name: str = Field(min_length=1)
    license_scope: ModelWeightLicenseScope
    weights_distributed_in_package: bool = False
    notes: str = ""


def _audit_single_model_weight_record(
    rec: ModelWeightLicenseRecord,
) -> tuple[dict[str, Any], list[str], list[str]]:
    pkg_violations: list[str] = []
    pol_violations: list[str] = []

    if rec.license_scope == "permissive_open":
        if not is_permissive_open_license(rec.license_name):
            pol_violations.append(
                f"Model '{rec.model_id}' declares permissive_open scope but license_name "
                f"{rec.license_name!r} is not an approved permissive open license."
            )
            if rec.weights_distributed_in_package:
                pkg_violations.append(
                    f"Model '{rec.model_id}' cannot distribute non-permissive weights "
                    f"({rec.license_name!r}) inside the Apache-2.0 package."
                )
    else:
        if rec.weights_distributed_in_package:
            pkg_violations.append(
                f"Model '{rec.model_id}' ({rec.license_scope}, {rec.license_name}) cannot be "
                "distributed inside the Apache-2.0 honua-fire package."
            )
        if rec.license_scope == "restricted_noncommercial":
            pol_violations.append(
                f"Model '{rec.model_id}' ({rec.license_name}) has restricted_noncommercial scope; "
                "prohibited for commercial/operational distribution."
            )

    row = {
        **rec.model_dump(mode="json"),
        "distributed_outside_apache2_package": not rec.weights_distributed_in_package,
        "package_redistribution_ok": len(pkg_violations) == 0,
        "policy_ok": len(pkg_violations) == 0 and len(pol_violations) == 0,
    }
    return row, pkg_violations, pol_violations


def audit_model_weight_licenses(
    records: Iterable[ModelWeightLicenseRecord],
    *,
    strict: bool = False,
) -> dict[str, Any]:
    """Audit external model weight and NIM container licenses separately from Apache-2.0 code.

    Tracks NVIDIA Community License weights and NVIDIA AI Product Agreement NIM containers
    distinctly from Honua's Apache-2.0 Python code and bundled wheel binaries, blocking any
    non-permissive weights marked as distributed inside the package and flagging restricted
    noncommercial assets.
    """
    counts_by_scope: dict[str, int] = {
        "permissive_open": 0,
        "nvidia_community_license": 0,
        "nvidia_ai_product_agreement": 0,
        "restricted_noncommercial": 0,
    }
    rows: list[dict[str, Any]] = []
    permissive_models: list[str] = []
    nvidia_external_models: list[str] = []
    restricted_models: list[str] = []
    package_violations: list[str] = []
    all_violations: list[str] = []

    for rec in records:
        row, pkg_v, pol_v = _audit_single_model_weight_record(rec)
        rows.append(row)
        counts_by_scope[rec.license_scope] += 1
        package_violations.extend(pkg_v)
        all_violations.extend(pkg_v)
        all_violations.extend(pol_v)
        if rec.license_scope == "permissive_open":
            permissive_models.append(rec.model_id)
        elif rec.license_scope in _NVIDIA_EXTERNAL_SCOPES:
            nvidia_external_models.append(rec.model_id)
        elif rec.license_scope == "restricted_noncommercial":
            restricted_models.append(rec.model_id)

    if strict and all_violations:
        raise LicenseViolationError(
            "Model weight license audit failed:\n- " + "\n- ".join(all_violations)
        )

    rows.sort(key=lambda item: str(item["model_id"]).lower())
    return {
        "governance_domain": "external_model_weights_and_nim",
        "separate_from_apache2_code": True,
        "n_models": len(rows),
        "ok": len(all_violations) == 0,
        "package_redistribution_ok": len(package_violations) == 0,
        "all_permissive_open": all(
            r["license_scope"] == "permissive_open" and r["policy_ok"] for r in rows
        ),
        "counts_by_scope": counts_by_scope,
        "permissive_open_models": sorted(permissive_models),
        "nvidia_licensed_external_models": sorted(nvidia_external_models),
        "restricted_noncommercial_models": sorted(restricted_models),
        "package_distribution_violations": package_violations,
        "violations": all_violations,
        "models": rows,
    }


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


def _audit_single_station_series(
    vals: np.ndarray,
    *,
    min_stuck_run: int,
    max_zero_fraction: float,
    spike_abs_threshold: float | None,
    spike_delta_threshold: float | None,
) -> tuple[dict[str, Any], bool, bool]:
    finite = vals[np.isfinite(vals)]
    n_valid = int(finite.size)
    if n_valid == 0:
        return (
            {
                "n_valid": 0,
                "max_constant_run": 0,
                "constant_value": None,
                "zero_fraction": None,
                "max_abs_value": None,
                "max_step_delta": None,
                "flags": ["ALL_MISSING"],
            },
            True,
            False,
        )

    max_run, const_val = _longest_constant_run(vals)
    zero_frac = float(np.mean(np.isclose(finite, 0.0, atol=1e-9)))
    max_abs = float(np.max(np.abs(finite)))
    max_delta = float(np.max(np.abs(np.diff(finite)))) if finite.size > 1 else 0.0

    flags: list[str] = []
    if max_run >= min_stuck_run:
        flags.append(f"STUCK_RUN(len={max_run},val={const_val})")
    if zero_frac >= max_zero_fraction:
        flags.append(f"EXCESSIVE_ZEROS(frac={zero_frac:.3f})")
    is_stuck = bool(flags)

    is_spike = False
    if spike_abs_threshold is not None and max_abs > spike_abs_threshold:
        flags.append(f"SPIKE_ABS(max={max_abs:.2f})")
        is_spike = True
    if spike_delta_threshold is not None and max_delta > spike_delta_threshold:
        flags.append(f"SPIKE_DELTA(max={max_delta:.2f})")
        is_spike = True

    summary = {
        "n_valid": n_valid,
        "max_constant_run": max_run,
        "constant_value": const_val,
        "zero_fraction": round(zero_frac, 6),
        "max_abs_value": round(max_abs, 6),
        "max_step_delta": round(max_delta, 6),
        "flags": flags,
    }
    return summary, is_stuck, is_spike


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
        summary, is_stuck, is_spike = _audit_single_station_series(
            vals,
            min_stuck_run=min_stuck_run,
            max_zero_fraction=max_zero_fraction,
            spike_abs_threshold=spike_abs_threshold,
            spike_delta_threshold=spike_delta_threshold,
        )
        per_station[str(station_id)] = summary
        if is_stuck:
            stuck_stations.append(str(station_id))
        if is_spike:
            spike_stations.append(str(station_id))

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
