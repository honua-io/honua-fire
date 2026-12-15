"""Standard test, owned by the outside checker. Commit unchanged.

Rule R4. Every entry of the catalogue of planted leaks goes through the label test and ends as the
catalogue says: a clean pipeline passes, a planted leak fails, a leak out of reach passes and is
listed as such in docs/SPEC.md, and a producer that does not repeat itself is not judged.
The slow test writes docs/generated/leak_catalogue.json when HONUA_FIRE_WRITE_GENERATED is 1 and
otherwise fails if the committed file differs from what it computes.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from leak_catalogue import CLUSTERS, ENTRIES, outcomes

from honua_fire.contract import canonical_json
from honua_fire.leakage import CANARY_KINDS

REPO = Path(__file__).resolve().parents[2]
TABLE = REPO / "docs" / "generated" / "leak_catalogue.json"
SCHEMA = "honua.fire.leak_catalogue.v1"
TRIALS = 40
QUICK_TRIALS = 2
LABELS = ("binary", "continuous")
# What every trial of an entry must end as. "sometimes" is caught in some trials, not in others.
MUST_END = {"clean": "pass", "caught": "fail", "out_of_reach": "pass", "untestable": "not_run"}


def _rows(trials: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for entry in ENTRIES:
        for labels in LABELS:
            shares = outcomes(entry, labels == "binary", trials)
            rows.append(
                {"name": entry.name, "expected": entry.expected, "labels": labels, **shares}
            )
    return rows


def _wrong(rows: list[dict[str, object]]) -> list[str]:
    """Entries that did not end as the catalogue says."""
    wrong = []
    for row in rows:
        label = f"{row['name']} ({row['labels']})"
        if row["expected"] == "sometimes":
            if row["not_run"] != 0.0:
                wrong.append(f"{label}: some trials were not judged")
        elif row[MUST_END[str(row["expected"])]] != 1.0:
            wrong.append(f"{label}: expected {row['expected']}, got {row}")
    return wrong


def test_catalogue_names_are_unique_and_expectations_known() -> None:
    names = [entry.name for entry in ENTRIES]
    assert len(set(names)) == len(names)
    assert {entry.expected for entry in ENTRIES} <= set(MUST_END) | {"sometimes"}


def test_every_entry_ends_as_the_catalogue_says_in_a_few_trials() -> None:
    assert _wrong(_rows(QUICK_TRIALS)) == []


@pytest.mark.slow
def test_generated_table_is_current() -> None:
    rows = _rows(TRIALS)
    assert _wrong(rows) == []
    caught_sometimes = [row for row in rows if row["expected"] == "sometimes"]
    assert all(0.0 < float(str(row["fail"])) < 1.0 for row in caught_sometimes)
    document = {
        "schema": SCHEMA,
        "clusters": CLUSTERS,
        "trials": TRIALS,
        "kinds": list(CANARY_KINDS),
        "entries": rows,
    }
    text = canonical_json(document) + "\n"
    if os.environ.get("HONUA_FIRE_WRITE_GENERATED") == "1":
        TABLE.write_text(text, encoding="utf-8")
    assert TABLE.is_file(), (
        f"{TABLE} is missing: run the slow tier with HONUA_FIRE_WRITE_GENERATED=1"
    )
    assert TABLE.read_text(encoding="utf-8") == text
