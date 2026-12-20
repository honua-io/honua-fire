"""Tests for SourceCard, ModelCard, and card folder loaders (rule R2)."""

from __future__ import annotations

import copy
import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml

from honua_fire.cli import main as cli_main
from honua_fire.modelcards import (
    CardInput,
    CardOutput,
    LeadRange,
    ModelCard,
    Period,
    Weights,
    load_model_cards,
)
from honua_fire.sources import Citation, SourceCard, load_source_cards

HEX_A = "a" * 64


def _cite(field: str) -> dict[str, Any]:
    return {
        "field": field,
        "url": "https://example.org/docs",
        "read_on": "2026-12-14",
        "read_by": "tester",
        "says": f"Publisher statement for {field}.",
    }


def _base_source_dict(card_id: str = "era5", *, with_delay: bool = True) -> dict[str, Any]:
    citations = [_cite("licence")]
    if with_delay:
        citations.append(_cite("delay_hours"))
    return {
        "id": card_id,
        "name": "Example Source",
        "publisher": "Example Org",
        "kind": "reanalysis",
        "licence": "cc-by-4.0",
        "delay_hours": 120.0 if with_delay else None,
        "citations": citations,
        "notes": ["Example note."],
    }


def _base_model_dict(
    card_id: str = "test_model",
    *,
    with_lead: bool = True,
    with_eval: bool = True,
    with_sha: bool = True,
) -> dict[str, Any]:
    citations = [_cite("inputs"), _cite("outputs"), _cite("training"), _cite("licence")]
    if with_lead:
        citations.append(_cite("lead"))
    if with_eval:
        citations.append(_cite("evaluated"))
    if with_sha:
        citations.append(_cite("weights"))
    return {
        "id": card_id,
        "name": "Test Model",
        "publisher": "Test Lab",
        "version": "v1",
        "inputs": [{"source": "era5", "variables": ["v10m", "t2m"]}],
        "outputs": {
            "variables": ["u10m", "t2m"],
            "grid": "0.25 degree global",
            "area": {"west": -180.0, "south": -90.0, "east": 180.0, "north": 90.0},
        },
        "lead": {"min_hours": 3, "max_hours": 15, "step_hours": 6} if with_lead else None,
        "training": {"start": "2020-01-01", "end": "2022-12-31"},
        "evaluated": {"start": "2023-01-01", "end": "2023-12-31"} if with_eval else None,
        "licence": "apache-2.0",
        "weights": {
            "location": "https://example.org/weights",
            "sha256": HEX_A if with_sha else None,
        },
        "citations": citations,
        "notes": ["First note."],
    }


def test_citation_and_source_card_refusals_and_citations() -> None:
    """R2: Citation and SourceCard enforce every refusal rule and citation requirement."""
    # Citation rule 1
    for bad_url in ("http://example.org", "ftp://example.org", "example.org", ""):
        c = _cite("licence")
        c["url"] = bad_url
        with pytest.raises(ValueError):
            Citation.model_validate_json(json.dumps(c))
    for field_name in ("field", "read_by", "says"):
        c = _cite("licence")
        c[field_name] = "   "
        with pytest.raises(ValueError):
            Citation.model_validate_json(json.dumps(c))

    # Missing any field on Citation or SourceCard is refused
    for model_cls, base in ((Citation, _cite("licence")), (SourceCard, _base_source_dict())):
        for field_name in base:
            mutated = copy.deepcopy(base)
            del mutated[field_name]
            with pytest.raises(ValueError):
                model_cls.model_validate_json(json.dumps(mutated))

    # SourceCard rule 2: blank name/publisher, negative/non-finite delay, blank note, bad id/licence
    ok_zero_delay = _base_source_dict(with_delay=True)
    ok_zero_delay["delay_hours"] = 0.0
    assert SourceCard.model_validate_json(json.dumps(ok_zero_delay)).delay_hours == 0.0

    for patch in (
        {"id": "Bad-Id"},
        {"name": "   "},
        {"publisher": ""},
        {"kind": "unknown"},
        {"licence": "CC-BY-4.0"},
        {"delay_hours": -0.5},
        {"notes": ["ok", "  "]},
    ):
        d = _base_source_dict()
        d.update(patch)
        with pytest.raises(ValueError):
            SourceCard.model_validate_json(json.dumps(d))

    with pytest.raises(ValueError):
        SourceCard(
            id="era5",
            name="ERA5",
            publisher="ECMWF",
            kind="reanalysis",
            licence="cc-by-4.0",
            delay_hours=float("nan"),
            citations=(
                Citation(
                    field="licence",
                    url="https://example.org",
                    read_on=date(2026, 12, 14),
                    read_by="tester",
                    says="CC-BY",
                ),
                Citation(
                    field="delay_hours",
                    url="https://example.org",
                    read_on=date(2026, 12, 14),
                    read_by="tester",
                    says="5 days",
                ),
            ),
            notes=(),
        )

    # SourceCard rule 3: citation fields
    # Unknown citation field refused
    d_extra = _base_source_dict()
    d_extra["citations"].append(_cite("name"))
    with pytest.raises(ValueError):
        SourceCard.model_validate_json(json.dumps(d_extra))

    # Missing licence citation refused
    d_no_lic = _base_source_dict()
    d_no_lic["citations"] = [_cite("delay_hours")]
    with pytest.raises(ValueError):
        SourceCard.model_validate_json(json.dumps(d_no_lic))

    # delay_hours given without citation refused
    d_no_delay_cite = _base_source_dict(with_delay=True)
    d_no_delay_cite["citations"] = [_cite("licence")]
    with pytest.raises(ValueError):
        SourceCard.model_validate_json(json.dumps(d_no_delay_cite))

    # delay_hours None without delay_hours citation is accepted
    d_none_delay = _base_source_dict(with_delay=False)
    assert SourceCard.model_validate_json(json.dumps(d_none_delay)).delay_hours is None


def test_model_card_submodels_and_refusal_rules_1_to_6() -> None:
    """R2: ModelCard and its submodels enforce rules 1 to 6, sorting, and conditional citations."""
    # Sorting of variables and order preservation of inputs
    m_data = _base_model_dict()
    m_data["inputs"] = [
        {"source": "hrrr", "variables": ["t2m", "r2m"]},
        {"source": "era5", "variables": ["v10m", "u10m"]},
    ]
    card = ModelCard.model_validate_json(json.dumps(m_data))
    assert tuple(i.source for i in card.inputs) == ("hrrr", "era5")
    assert card.inputs[0].variables == ("r2m", "t2m")
    assert card.inputs[1].variables == ("u10m", "v10m")
    assert card.outputs.variables == ("t2m", "u10m")

    # Rule 1: CardInput and CardOutput empty/duplicate/bad variables, bad source, blank grid
    with pytest.raises(ValueError):
        CardInput(source="Bad-Src", variables=("t2m",))
    with pytest.raises(ValueError):
        CardInput(source="era5", variables=())
    with pytest.raises(ValueError):
        CardInput(source="era5", variables=("t2m", "t2m"))
    with pytest.raises(ValueError):
        CardInput(source="era5", variables=("BadVar",))
    with pytest.raises(ValueError):
        CardOutput.model_validate_json(json.dumps({**m_data["outputs"], "variables": []}))
    with pytest.raises(ValueError):
        CardOutput.model_validate_json(
            json.dumps({**m_data["outputs"], "variables": ["t2m", "t2m"]})
        )
    with pytest.raises(ValueError):
        CardOutput.model_validate_json(json.dumps({**m_data["outputs"], "variables": ["BadVar"]}))
    with pytest.raises(ValueError):
        CardOutput.model_validate_json(json.dumps({**m_data["outputs"], "grid": "   "}))

    # Rule 2: LeadRange (including non-half-step min_hours=1, step_hours=3)
    assert LeadRange(min_hours=0, max_hours=0, step_hours=1).min_hours == 0
    assert LeadRange(min_hours=3, max_hours=15, step_hours=6).max_hours == 15
    assert LeadRange(min_hours=1, max_hours=7, step_hours=3).max_hours == 7
    for kwargs in (
        {"min_hours": -1, "max_hours": 6, "step_hours": 1},
        {"min_hours": 0, "max_hours": 6, "step_hours": 0},
        {"min_hours": 12, "max_hours": 6, "step_hours": 6},
        {"min_hours": 3, "max_hours": 14, "step_hours": 6},
        {"min_hours": 1, "max_hours": 8, "step_hours": 3},
    ):
        with pytest.raises(ValueError):
            LeadRange(**kwargs)

    # Rule 3: Period
    assert Period(start=date(2024, 1, 1), end=date(2024, 1, 1)).start == date(2024, 1, 1)
    with pytest.raises(ValueError):
        Period(start=date(2024, 1, 2), end=date(2024, 1, 1))

    # Rule 4: Weights
    assert Weights(location="https://example.org/w", sha256=None).sha256 is None
    with pytest.raises(ValueError):
        Weights(location="   ", sha256=None)
    for bad_hex in ("A" * 64, "a" * 63, "z" * 64):
        with pytest.raises(ValueError):
            Weights(location="https://example.org/w", sha256=bad_hex)

    # Rule 5: ModelCard bad id/licence, blank text, empty/duplicate inputs, blank note
    for patch in (
        {"id": "Bad-Id"},
        {"licence": "Apache-2.0"},
        {"name": " "},
        {"publisher": ""},
        {"version": "  "},
        {"inputs": []},
        {
            "inputs": [
                {"source": "era5", "variables": ["t2m"]},
                {"source": "era5", "variables": ["u10m"]},
            ]
        },
        {"notes": ["  "]},
    ):
        bad = _base_model_dict()
        bad.update(patch)
        with pytest.raises(ValueError):
            ModelCard.model_validate_json(json.dumps(bad))

    # Rule 6: citations (unknown field, required fields, conditional fields)
    bad_extra = _base_model_dict()
    bad_extra["citations"].append(_cite("version"))
    with pytest.raises(ValueError):
        ModelCard.model_validate_json(json.dumps(bad_extra))

    for req_field in ("inputs", "outputs", "training", "licence", "lead", "evaluated", "weights"):
        missing_c = _base_model_dict(with_lead=True, with_eval=True, with_sha=True)
        missing_c["citations"] = [c for c in missing_c["citations"] if c["field"] != req_field]
        with pytest.raises(ValueError):
            ModelCard.model_validate_json(json.dumps(missing_c))

    # Optional fields omitted -> citations for them not required
    minimal = _base_model_dict(with_lead=False, with_eval=False, with_sha=False)
    parsed_min = ModelCard.model_validate_json(json.dumps(minimal))
    assert parsed_min.lead is None
    assert parsed_min.evaluated is None
    assert parsed_min.weights.sha256 is None

    # Missing any field on ModelCard or its submodels is refused
    full = _base_model_dict()
    for model_cls, base in (
        (CardInput, full["inputs"][0]),
        (CardOutput, full["outputs"]),
        (LeadRange, full["lead"]),
        (Period, full["training"]),
        (Weights, full["weights"]),
        (ModelCard, full),
    ):
        for field_name in base:
            mutated = copy.deepcopy(base)
            del mutated[field_name]
            with pytest.raises(ValueError):
                model_cls.model_validate_json(json.dumps(mutated))


def test_load_cards_folder_rules_order_and_read_only(tmp_path: Path) -> None:
    """R2: card folder loaders enforce .yaml naming, id match, sorting, and read-only mapping."""
    # Sound source folder written in reverse id order
    src_dir = tmp_path / "sources_ok"
    src_dir.mkdir()
    for cid in ("zeta", "alpha"):
        (src_dir / f"{cid}.yaml").write_text(
            yaml.safe_dump(_base_source_dict(cid)), encoding="utf-8"
        )
    loaded_src = load_source_cards(src_dir)
    assert list(loaded_src.keys()) == ["alpha", "zeta"]
    with pytest.raises(TypeError):
        loaded_src["new"] = loaded_src["alpha"]  # type: ignore[index]

    # Sound model folder written in reverse id order
    mod_dir = tmp_path / "models_ok"
    mod_dir.mkdir()
    for cid in ("model_b", "model_a"):
        (mod_dir / f"{cid}.yaml").write_text(
            yaml.safe_dump(_base_model_dict(cid)), encoding="utf-8"
        )
    loaded_mod = load_model_cards(mod_dir)
    assert list(loaded_mod.keys()) == ["model_a", "model_b"]
    with pytest.raises(TypeError):
        loaded_mod["new"] = loaded_mod["model_a"]  # type: ignore[index]

    # Filename not matching card id
    mismatch_dir = tmp_path / "mismatch"
    mismatch_dir.mkdir()
    (mismatch_dir / "wrong_name.yaml").write_text(
        yaml.safe_dump(_base_source_dict("era5")), encoding="utf-8"
    )
    with pytest.raises(ValueError):
        load_source_cards(mismatch_dir)

    # Non-.yaml file (.json, .yml, .YAML, subdirectory)
    for idx, make_bad in enumerate(
        (
            lambda d: (d / "era5.json").write_text(
                json.dumps(_base_source_dict("era5")), encoding="utf-8"
            ),
            lambda d: (d / "era5.yml").write_text(
                yaml.safe_dump(_base_source_dict("era5")), encoding="utf-8"
            ),
            lambda d: (d / "era5.YAML").write_text(
                yaml.safe_dump(_base_source_dict("era5")), encoding="utf-8"
            ),
            lambda d: (d / "subdir.yaml").mkdir(),
        )
    ):
        bad_dir = tmp_path / f"bad_entry_{idx}"
        bad_dir.mkdir()
        make_bad(bad_dir)
        with pytest.raises(ValueError):
            load_source_cards(bad_dir)

    # Empty folder
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError):
        load_source_cards(empty_dir)
    with pytest.raises(ValueError):
        load_model_cards(empty_dir)

    # Repeated key in card file
    dup_dir = tmp_path / "dup_card"
    dup_dir.mkdir()
    dup_text = yaml.safe_dump(_base_source_dict("era5")) + "\nname: Duplicate\n"
    (dup_dir / "era5.yaml").write_text(dup_text, encoding="utf-8")
    with pytest.raises(ValueError):
        load_source_cards(dup_dir)

    # Missing folder raises OSError; bad type raises ValueError
    with pytest.raises(OSError):
        load_source_cards(tmp_path / "nonexistent")
    with pytest.raises(ValueError):
        load_model_cards(123)  # type: ignore[arg-type]


def test_shipped_cards_load_with_exact_standard_ids() -> None:
    """R2: shipped source and model cards load read-only with the twelve standard ids."""
    sources = load_source_cards()
    models = load_model_cards()
    assert tuple(sources.keys()) == (
        "era5",
        "feds",
        "gefs",
        "gem15",
        "gfs",
        "gridmet",
        "hrrr",
        "iem_hads",
        "nifc_wfigs",
    )
    assert tuple(models.keys()) == ("aifs_single_1_1", "corrdiff_us_gefs_hrrr", "fourcastnet3")
    with pytest.raises(TypeError):
        sources["x"] = sources["era5"]  # type: ignore[index]
    with pytest.raises(TypeError):
        models["x"] = models["fourcastnet3"]  # type: ignore[index]


_CONTENT_TOPICS = ("coverage", "grid", "cadence", "variables", "members", "attributes")


@pytest.mark.parametrize("topic", _CONTENT_TOPICS)
def test_source_card_accepts_each_content_topic_citation(topic: str) -> None:
    """R3: SourceCard accepts a citation naming each of the six content topics."""
    data = _base_source_dict()
    data["citations"].append(_cite(topic))
    card = SourceCard.model_validate_json(json.dumps(data))
    assert topic in {c.field for c in card.citations}


def test_source_card_content_topics_keep_unknown_and_licence_refusals() -> None:
    """R3: SourceCard still refuses unknown citation fields and requires licence."""
    data_unknown = _base_source_dict()
    data_unknown["citations"].append(_cite("coverage"))
    data_unknown["citations"].append(_cite("unknown_topic"))
    with pytest.raises(ValueError):
        SourceCard.model_validate_json(json.dumps(data_unknown))

    data_no_licence = _base_source_dict()
    data_no_licence["citations"] = [_cite("delay_hours"), *(_cite(t) for t in _CONTENT_TOPICS)]
    with pytest.raises(ValueError):
        SourceCard.model_validate_json(json.dumps(data_no_licence))


@pytest.mark.parametrize("topic", _CONTENT_TOPICS)
def test_model_card_still_refuses_content_topic_citation(topic: str) -> None:
    """R3: ModelCard refuses a citation naming any source content topic."""
    data = _base_model_dict()
    data["citations"].append(_cite(topic))
    with pytest.raises(ValueError):
        ModelCard.model_validate_json(json.dumps(data))


def test_packaged_source_cards_and_cli_sources_include_content_citations(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R3: packaged source cards load and CLI sources lists nine cards with content citations."""
    cards = load_source_cards()
    assert len(cards) == 9
    content_set = set(_CONTENT_TOPICS)
    all_seen: set[str] = set()
    for card in cards.values():
        card_topics = {c.field for c in card.citations} & content_set
        assert card_topics
        all_seen |= card_topics
    assert all_seen == content_set

    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    now = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)
    code = cli_main(["--workspace", str(ws_dir), "sources"], clock=lambda: now)
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["step"] == "sources"
    assert len(payload["sources"]) == 9
    by_id = {item["id"]: item for item in payload["sources"]}
    assert sorted(by_id) == sorted(cards)
    for card_id, card in cards.items():
        expected = [c.model_dump(mode="json") for c in card.citations]
        assert by_id[card_id]["citations"] == expected
        assert {c["field"] for c in by_id[card_id]["citations"]} & content_set
