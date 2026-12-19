"""Tests for the REFORMS location guide and README link (rules R8, R13)."""

from __future__ import annotations

import re
from pathlib import Path

from honua_fire.bundle import MEMBERS

_REPO = Path(__file__).resolve().parents[1]
_REFORMS = _REPO / "docs" / "REFORMS.md"
_README = _REPO / "README.md"

_EXPECTED_ITEMS = (
    "1a", "1b", "1c",
    "2a", "2b", "2c", "2d", "2e",
    "3a", "3b", "3c", "3d", "3e", "3f", "3g",
    "4a", "4b", "4c",
    "5a", "5b", "5c", "5d", "5e", "5f",
    "6a", "6b", "6c",
    "7a", "7b", "7c",
    "8a", "8b",
)


def test_reforms_table_has_exact_identifiers_and_valid_bundle_members() -> None:
    """R8, R13: docs/REFORMS.md has one row per REFORMS identifier and only valid MEMBERS."""
    text = _REFORMS.read_text(encoding="utf-8")
    rows: list[tuple[str, str, str]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if len(cells) != 3:
            continue
        if cells[0] == "Item" or all(set(cell) <= {"-"} for cell in cells):
            continue
        rows.append((cells[0], cells[1], cells[2]))

    items = [row[0] for row in rows]
    assert len(items) == len(_EXPECTED_ITEMS)
    assert len(set(items)) == len(_EXPECTED_ITEMS)
    assert tuple(items) == _EXPECTED_ITEMS

    backticked_files = [tok for tok in re.findall(r"`([^`\n]+)`", text) if "." in tok]
    plain_files = re.findall(r"\b[A-Za-z0-9_-]+\.(?:json|jsonl|parquet)\b", text)
    named_members = set(backticked_files) | set(plain_files)
    assert named_members
    assert named_members <= set(MEMBERS)


def test_readme_links_reforms_guide() -> None:
    """R8, R13: README.md links to docs/REFORMS.md."""
    readme = _README.read_text(encoding="utf-8")
    assert "docs/REFORMS.md" in readme
