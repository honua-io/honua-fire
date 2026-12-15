"""Tests for RunPlan, RunRecord, loaders, and check_inputs_present (rule R9)."""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
import yaml

from honua_fire.claims import CheckStatus
from honua_fire.predictions import make_predictions
from honua_fire.run import (
    RUN_SCHEMA,
    Area,
    Cost,
    Fold,
    InputUse,
    RunPlan,
    RunRecord,
    load_run_plan,
    load_run_record,
)
from honua_fire.sources import check_inputs_present

HEX_A = "a" * 64
HEX_B = "b" * 64
HEX_C = "c" * 64


def _base_area_dict() -> dict[str, Any]:
    return {"west": -125.0, "south": 32.0, "east": -114.0, "north": 42.0}


def _base_plan_dict(*, with_model: bool = True) -> dict[str, Any]:
    if with_model:
        return {
            "model_card": "fourcastnet3",
            "model_inputs": ["era5"],
            "input_sources": ["era5", "hrrr"],
            "variables": ["t2m", "u10m"],
            "area": _base_area_dict(),
            "lead_hours": [6, 12],
            "valid_from": "2024-07-01T00:00:00Z",
            "valid_to": "2024-07-10T00:00:00Z",
        }
    return {
        "model_card": None,
        "model_inputs": [],
        "input_sources": ["hrrr"],
        "variables": [],
        "area": None,
        "lead_hours": [],
        "valid_from": "2024-07-01T00:00:00Z",
        "valid_to": "2024-07-10T00:00:00Z",
    }


def _base_input_dict(source: str = "era5") -> dict[str, Any]:
    return {
        "source": source,
        "data_from": "2024-06-20T00:00:00Z",
        "data_to": "2024-06-25T00:00:00Z",
        "latest_offset_hours": -120.0,
        "digest": HEX_A,
    }


def _base_record_dict(*, with_model: bool = True, fitted: bool = False) -> dict[str, Any]:
    plan = _base_plan_dict(with_model=with_model)
    inputs = (
        [_base_input_dict("era5"), _base_input_dict("hrrr")]
        if with_model
        else [_base_input_dict("hrrr")]
    )
    return {
        "schema_version": RUN_SCHEMA,
        "run_id": "run-2024-001",
        "plan": plan,
        "started_at": "2024-07-11T00:00:00Z",
        "finished_at": "2024-07-11T01:00:00Z",
        "code_version": "0.3.0",
        "code_digest": HEX_B,
        "weights_sha256": HEX_C if with_model else None,
        "weights_licence": "apache-2.0" if with_model else None,
        "fitted": fitted,
        "label_version": "labels-v1" if fitted else None,
        "folds": [
            {
                "scored": ["fire:a", "fire:b"],
                "fitted_on": ["fire:train_1"] if fitted else [],
                "labels_until": None,
            }
        ],
        "inputs": inputs,
        "seed": 42,
        "device": "cpu",
        "synthetic": False,
        "cost": {"estimate_usd": 1.25, "cap_usd": 10.0},
    }


def _parse_plan(data: dict[str, Any]) -> RunPlan:
    return RunPlan.model_validate_json(json.dumps(data))


def _parse_record(data: dict[str, Any]) -> RunRecord:
    return RunRecord.model_validate_json(json.dumps(data))


def test_missing_any_field_refused_across_all_run_models() -> None:
    """R9: omitting any single field in Area, RunPlan, Fold, InputUse, Cost, or RunRecord fails."""
    model_fixtures: list[tuple[type[Any], dict[str, Any]]] = [
        (Area, _base_area_dict()),
        (RunPlan, _base_plan_dict()),
        (Fold, {"scored": ["fire:a"], "fitted_on": [], "labels_until": None}),
        (InputUse, _base_input_dict()),
        (Cost, {"estimate_usd": 0.0, "cap_usd": 5.0}),
        (RunRecord, _base_record_dict()),
    ]
    for model_cls, base in model_fixtures:
        model_cls.model_validate_json(json.dumps(base))
        for field_name in base:
            mutated = copy.deepcopy(base)
            del mutated[field_name]
            with pytest.raises(ValueError, match="."):
                model_cls.model_validate_json(json.dumps(mutated))


def test_sorting_uniqueness_and_order_preservation_in_run_models() -> None:
    """R9: id/variable/lead lists and inputs sort uniquely while folds keep given order."""
    rec_data = _base_record_dict(with_model=True, fitted=True)
    rec_data["plan"]["model_inputs"] = ["hrrr", "era5"]
    rec_data["plan"]["input_sources"] = ["hrrr", "gefs", "era5"]
    rec_data["plan"]["variables"] = ["v10m", "t2m", "u10m"]
    rec_data["plan"]["lead_hours"] = [24, 6, 12]
    rec_data["folds"] = [
        {"scored": ["fire:z", "fire:m"], "fitted_on": ["fire:c", "fire:a"], "labels_until": None},
        {"scored": ["fire:b", "fire:a"], "fitted_on": ["fire:z", "fire:m"], "labels_until": None},
    ]
    rec_data["inputs"] = [_base_input_dict("hrrr"), _base_input_dict("era5")]

    rec = _parse_record(rec_data)
    assert rec.plan.model_inputs == ("era5", "hrrr")
    assert rec.plan.input_sources == ("era5", "gefs", "hrrr")
    assert rec.plan.variables == ("t2m", "u10m", "v10m")
    assert rec.plan.lead_hours == (6, 12, 24)
    assert rec.folds[0].scored == ("fire:m", "fire:z")
    assert rec.folds[0].fitted_on == ("fire:a", "fire:c")
    assert rec.folds[1].scored == ("fire:a", "fire:b")
    assert tuple(inp.source for inp in rec.inputs) == ("era5", "hrrr")

    # Repeated entries refused in each sorted list
    for field_name, dup_vals in (
        ("model_inputs", ["era5", "era5"]),
        ("input_sources", ["era5", "era5"]),
        ("variables", ["t2m", "t2m"]),
        ("lead_hours", [6, 6]),
    ):
        bad_plan = _base_plan_dict()
        bad_plan[field_name] = dup_vals
        with pytest.raises(ValueError):
            _parse_plan(bad_plan)

    with pytest.raises(ValueError):
        Fold(scored=("fire:a", "fire:a"), fitted_on=(), labels_until=None)
    with pytest.raises(ValueError):
        Fold(scored=("fire:a",), fitted_on=("fire:b", "fire:b"), labels_until=None)


def test_timestamps_and_identifier_patterns_in_run_models() -> None:
    """R9: run models require UTC offset zero and enforce card, variable, cluster, licence regex."""
    # +00:00 accepted, naive and non-zero offsets refused
    ok_plan = _base_plan_dict()
    ok_plan["valid_from"] = "2024-07-01T00:00:00+00:00"
    ok_plan["valid_to"] = "2024-07-10T00:00:00+00:00"
    parsed_ok = _parse_plan(ok_plan)
    assert parsed_ok.valid_from == datetime(2024, 7, 1, tzinfo=UTC)

    for bad_ts in ("2024-07-01T00:00:00", "2024-07-01T00:00:00+02:00", "2024-07-01T00:00:00-07:00"):
        for field in ("valid_from", "valid_to"):
            p = _base_plan_dict()
            p[field] = bad_ts
            with pytest.raises(ValueError):
                _parse_plan(p)

        for field in ("data_from", "data_to"):
            inp = _base_input_dict()
            inp[field] = bad_ts
            with pytest.raises(ValueError):
                InputUse.model_validate_json(json.dumps(inp))

        for field in ("started_at", "finished_at"):
            rec = _base_record_dict()
            rec[field] = bad_ts
            with pytest.raises(ValueError):
                _parse_record(rec)

    # Python datetime with non-zero tzinfo also refused
    non_utc = datetime(2024, 7, 1, 0, 0, tzinfo=timezone(timedelta(hours=1)))
    with pytest.raises(ValueError):
        InputUse(
            source="era5",
            data_from=non_utc,
            data_to=datetime(2024, 7, 2, tzinfo=UTC),
            latest_offset_hours=None,
            digest=HEX_A,
        )

    # Card id and variable name pattern [a-z][a-z0-9_]*
    for bad_id in ("", "Era5", "1era5", "era-5", "era 5"):
        p = _base_plan_dict()
        p["model_card"] = bad_id
        with pytest.raises(ValueError):
            _parse_plan(p)
        p2 = _base_plan_dict()
        p2["variables"] = [bad_id]
        with pytest.raises(ValueError):
            _parse_plan(p2)
        p3 = _base_plan_dict()
        p3["input_sources"] = [bad_id]
        p3["model_inputs"] = [bad_id]
        with pytest.raises(ValueError):
            _parse_plan(p3)
        inp_bad = _base_input_dict()
        inp_bad["source"] = bad_id
        with pytest.raises(ValueError):
            InputUse.model_validate_json(json.dumps(inp_bad))

    # Cluster id pattern [a-z][a-z0-9_]*:\S+
    for bad_cid in ("", "fire", "Fire:a", "1fire:a", "fire:", "fire:a b"):
        with pytest.raises(ValueError):
            Fold(scored=(bad_cid,), fitted_on=(), labels_until=None)
        with pytest.raises(ValueError):
            Fold(scored=("fire:ok",), fitted_on=(bad_cid,), labels_until=None)

    # Licence pattern [a-z0-9][a-z0-9.+-]*
    for good_lic in ("apache-2.0", "cc-by-4.0", "0bsd", "gpl-2.0+"):
        rec = _base_record_dict()
        rec["weights_licence"] = good_lic
        assert _parse_record(rec).weights_licence == good_lic
    for bad_lic in ("", "Apache-2.0", "-apache", "apache_2", "apache 2.0"):
        rec = _base_record_dict()
        rec["weights_licence"] = bad_lic
        with pytest.raises(ValueError):
            _parse_record(rec)


def test_refusal_rules_1_to_6_single_change_each() -> None:
    """R9: refusal rules 1 to 6 reject each bad condition by single change and allow boundaries."""
    # Rule 1: Area boundaries and refusals
    Area(west=-180.0, south=-90.0, east=180.0, north=90.0)
    Area(west=-120.0, south=35.0, east=-120.0, north=35.0)
    for patch in (
        {"west": -110.0, "east": -114.0},
        {"south": 45.0, "north": 42.0},
        {"west": -180.1},
        {"east": 180.1},
        {"south": -90.1},
        {"north": 90.1},
    ):
        a = _base_area_dict()
        a.update(patch)
        with pytest.raises(ValueError):
            Area.model_validate_json(json.dumps(a))

    # Rule 2: RunPlan input_sources, model_inputs subset, lead_hours, valid_to >= valid_from
    p_eq = _base_plan_dict()
    p_eq["valid_to"] = p_eq["valid_from"]
    p_eq["lead_hours"] = [0]
    assert _parse_plan(p_eq).lead_hours == (0,)

    for patch in (
        {"input_sources": [], "model_inputs": []},
        {"model_inputs": ["gfs"]},
        {"lead_hours": [-1]},
        {"valid_to": "2024-06-30T23:59:59Z"},
    ):
        p = _base_plan_dict()
        p.update(patch)
        with pytest.raises(ValueError):
            _parse_plan(p)

    # Rule 2: no model_card and empty input_sources is refused on its own
    p_no_card_no_src = _base_plan_dict(with_model=False)
    p_no_card_no_src["input_sources"] = []
    with pytest.raises(ValueError):
        _parse_plan(p_no_card_no_src)

    # Rule 3: model_card None vs given
    p_no_card_with_area = _base_plan_dict(with_model=False)
    p_no_card_with_area["area"] = _base_area_dict()
    assert _parse_plan(p_no_card_with_area).area is not None

    for patch in (
        {"model_inputs": ["hrrr"]},
        {"variables": ["t2m"]},
        {"lead_hours": [6]},
    ):
        p = _base_plan_dict(with_model=False)
        p.update(patch)
        with pytest.raises(ValueError):
            _parse_plan(p)

    p_card_no_leads = _base_plan_dict(with_model=True)
    p_card_no_leads["lead_hours"] = []
    assert _parse_plan(p_card_no_leads).lead_hours == ()

    for patch in (
        {"model_inputs": []},
        {"variables": []},
        {"area": None},
    ):
        p = _base_plan_dict(with_model=True)
        p.update(patch)
        with pytest.raises(ValueError):
            _parse_plan(p)

    # Rule 4: Fold empty scored refused; overlap of scored and fitted_on accepted
    with pytest.raises(ValueError):
        Fold(scored=(), fitted_on=("fire:a",), labels_until=None)
    overlap_fold = Fold(scored=("fire:a",), fitted_on=("fire:a",), labels_until=None)
    assert overlap_fold.scored == ("fire:a",) and overlap_fold.fitted_on == ("fire:a",)

    # Rule 5: InputUse data_to < data_from, non-finite offset, bad hex digest
    eq_inp = _base_input_dict()
    eq_inp["data_to"] = eq_inp["data_from"]
    InputUse.model_validate_json(json.dumps(eq_inp))

    bad_range = _base_input_dict()
    bad_range["data_to"] = "2024-06-19T23:59:59Z"
    with pytest.raises(ValueError):
        InputUse.model_validate_json(json.dumps(bad_range))
    with pytest.raises(ValueError):
        InputUse(
            source="era5",
            data_from=datetime(2024, 6, 20, tzinfo=UTC),
            data_to=datetime(2024, 6, 25, tzinfo=UTC),
            latest_offset_hours=float("nan"),
            digest=HEX_A,
        )
    for bad_hex in ("A" * 64, "a" * 63, "g" * 64):
        bad_dig = _base_input_dict()
        bad_dig["digest"] = bad_hex
        with pytest.raises(ValueError):
            InputUse.model_validate_json(json.dumps(bad_dig))

    # Rule 6: Cost negative or non-finite refused; zero accepted
    Cost(estimate_usd=0.0, cap_usd=0.0)
    for est, cap in ((-0.01, 1.0), (1.0, -0.01), (float("inf"), 1.0), (1.0, float("nan"))):
        with pytest.raises(ValueError):
            Cost(estimate_usd=est, cap_usd=cap)


def test_refusal_rules_7_to_10_single_change_each() -> None:
    """R9: refusal rules 7 to 10 reject each RunRecord violation by a single change."""
    # Boundaries accepted: finished_at == started_at, seed == 0, seed == None, empty inputs
    ok_b = _base_record_dict()
    ok_b["finished_at"] = ok_b["started_at"]
    ok_b["seed"] = 0
    ok_b["inputs"] = []
    assert _parse_record(ok_b).seed == 0
    ok_b["seed"] = None
    assert _parse_record(ok_b).seed is None

    # Rule 7: blank text fields, bad hex digests, finished_at < started_at, negative seed
    for patch in (
        {"run_id": "   "},
        {"code_version": ""},
        {"device": " \t "},
        {"code_digest": "B" * 64},
        {"weights_sha256": "c" * 63},
        {"finished_at": "2024-07-10T23:59:59Z"},
        {"seed": -1},
    ):
        rec = _base_record_dict()
        rec.update(patch)
        with pytest.raises(ValueError):
            _parse_record(rec)

    blank_lv = _base_record_dict(fitted=True)
    blank_lv["label_version"] = "   "
    with pytest.raises(ValueError):
        _parse_record(blank_lv)

    # Rule 8: weights presence must match plan.model_card
    for field_name in ("weights_sha256", "weights_licence"):
        rec_with = _base_record_dict(with_model=True)
        rec_with[field_name] = None
        with pytest.raises(ValueError):
            _parse_record(rec_with)

    rec_no_m1 = _base_record_dict(with_model=False)
    rec_no_m1["weights_sha256"] = HEX_C
    with pytest.raises(ValueError):
        _parse_record(rec_no_m1)

    rec_no_m2 = _base_record_dict(with_model=False)
    rec_no_m2["weights_licence"] = "apache-2.0"
    with pytest.raises(ValueError):
        _parse_record(rec_no_m2)

    # Rule 9: fitted vs label_version and fitted_on
    rec_fit_no_lv = _base_record_dict(fitted=True)
    rec_fit_no_lv["label_version"] = None
    with pytest.raises(ValueError):
        _parse_record(rec_fit_no_lv)

    rec_fit_no_fo = _base_record_dict(fitted=True)
    rec_fit_no_fo["folds"] = [{"scored": ["fire:a"], "fitted_on": [], "labels_until": None}]
    with pytest.raises(ValueError):
        _parse_record(rec_fit_no_fo)

    rec_unfit_lv = _base_record_dict(fitted=False)
    rec_unfit_lv["label_version"] = "v1"
    with pytest.raises(ValueError):
        _parse_record(rec_unfit_lv)

    rec_unfit_fo = _base_record_dict(fitted=False)
    rec_unfit_fo["folds"] = [{"scored": ["fire:a"], "fitted_on": ["fire:b"], "labels_until": None}]
    with pytest.raises(ValueError):
        _parse_record(rec_unfit_fo)

    # Rule 10: empty folds, cluster scored in two folds, duplicate input source
    rec_no_folds = _base_record_dict()
    rec_no_folds["folds"] = []
    with pytest.raises(ValueError):
        _parse_record(rec_no_folds)

    rec_dup_scored = _base_record_dict()
    rec_dup_scored["folds"] = [
        {"scored": ["fire:a", "fire:b"], "fitted_on": [], "labels_until": None},
        {"scored": ["fire:b", "fire:c"], "fitted_on": [], "labels_until": None},
    ]
    with pytest.raises(ValueError):
        _parse_record(rec_dup_scored)

    rec_dup_inp = _base_record_dict()
    rec_dup_inp["inputs"] = [_base_input_dict("era5"), _base_input_dict("era5")]
    with pytest.raises(ValueError):
        _parse_record(rec_dup_inp)

    # Cluster in both scored and fitted_on of same fold accepted in RunRecord
    rec_leak = _base_record_dict(fitted=True)
    rec_leak["folds"] = [{"scored": ["fire:a"], "fitted_on": ["fire:a"], "labels_until": None}]
    assert _parse_record(rec_leak).folds[0].scored == ("fire:a",)


def test_run_record_digest_known_answer_and_field_sensitivity() -> None:
    """R9: RunRecord.digest matches hand-written canonical JSON SHA-256 and changes on any edit."""
    base_data = _base_record_dict(with_model=True, fitted=True)
    base_data["folds"] = [{"scored": ["fire:a"], "fitted_on": ["fire:b"], "labels_until": None}]
    base_data["inputs"] = [_base_input_dict("era5")]
    base_data["plan"]["input_sources"] = ["era5"]
    rec = _parse_record(base_data)

    hand_canonical = (
        '{"code_digest":"'
        + HEX_B
        + '","code_version":"0.3.0","cost":{"cap_usd":10.0,"estimate_usd":1.25},'
        '"device":"cpu","finished_at":"2024-07-11T01:00:00Z","fitted":true,'
        '"folds":[{"fitted_on":["fire:b"],"labels_until":null,"scored":["fire:a"]}],'
        '"inputs":[{"data_from":"2024-06-20T00:00:00Z","data_to":"2024-06-25T00:00:00Z",'
        '"digest":"' + HEX_A + '","latest_offset_hours":-120.0,"source":"era5"}],'
        '"label_version":"labels-v1",'
        '"plan":{"area":{"east":-114.0,"north":42.0,"south":32.0,"west":-125.0},'
        '"input_sources":["era5"],"lead_hours":[6,12],"model_card":"fourcastnet3",'
        '"model_inputs":["era5"],"valid_from":"2024-07-01T00:00:00Z",'
        '"valid_to":"2024-07-10T00:00:00Z","variables":["t2m","u10m"]},'
        '"run_id":"run-2024-001","schema_version":"honua.fire.run.v2","seed":42,'
        '"started_at":"2024-07-11T00:00:00Z","synthetic":false,'
        '"weights_licence":"apache-2.0","weights_sha256":"' + HEX_C + '"}'
    )
    expected = hashlib.sha256(hand_canonical.encode("utf-8")).hexdigest()
    assert rec.digest() == expected

    # Mutate each top-level field (and plan/cost/fold/input) one at a time
    mutations: list[dict[str, Any]] = [
        {"run_id": "run-2024-002"},
        {"started_at": "2024-07-11T00:00:01Z"},
        {"finished_at": "2024-07-11T01:00:01Z"},
        {"code_version": "0.3.1"},
        {"code_digest": HEX_A},
        {"weights_sha256": HEX_A},
        {"weights_licence": "mit"},
        {"label_version": "labels-v2"},
        {"folds": [{"scored": ["fire:a"], "fitted_on": ["fire:c"], "labels_until": None}]},
        {
            "folds": [
                {
                    "scored": ["fire:a"],
                    "fitted_on": ["fire:b"],
                    "labels_until": "2024-06-30T00:00:00Z",
                }
            ]
        },
        {"inputs": []},
        {"seed": 43},
        {"device": "cuda:0"},
        {"synthetic": True},
        {"cost": None},
        {"plan": {**base_data["plan"], "lead_hours": [6]}},
    ]
    for patch in mutations:
        other_data = copy.deepcopy(base_data)
        other_data.update(patch)
        assert _parse_record(other_data).digest() != expected

    # Toggle fitted (with consistent label_version and fitted_on) also changes digest
    unfit = copy.deepcopy(base_data)
    unfit["fitted"] = False
    unfit["label_version"] = None
    unfit["folds"] = [{"scored": ["fire:a"], "fitted_on": [], "labels_until": None}]
    assert _parse_record(unfit).digest() != expected


def test_fold_labels_until_and_run_v2_schema_refusals() -> None:
    """R9: Fold labels_until rules, digest sensitivity, and old honua.fire.run.v1 refusal."""
    ts = datetime(2024, 6, 30, 12, 0, tzinfo=UTC)
    f_with = Fold(scored=("fire:a",), fitted_on=("fire:b",), labels_until=ts)
    f_null = Fold(scored=("fire:a",), fitted_on=("fire:b",), labels_until=None)
    assert f_with.labels_until == ts
    assert f_null.labels_until is None

    # +00:00 accepted and normalized to UTC
    f_plus_zero = Fold.model_validate_json(
        json.dumps(
            {
                "scored": ["fire:a"],
                "fitted_on": ["fire:b"],
                "labels_until": "2024-06-30T12:00:00+00:00",
            }
        )
    )
    assert f_plus_zero.labels_until == ts

    # Refused: labels_until given when fitted_on is empty
    with pytest.raises(ValueError):
        Fold(scored=("fire:a",), fitted_on=(), labels_until=ts)
    with pytest.raises(ValueError):
        Fold.model_validate_json(
            json.dumps(
                {"scored": ["fire:a"], "fitted_on": [], "labels_until": "2024-06-30T12:00:00Z"}
            )
        )

    # Refused: naive timestamp, non-zero offset, and omitted labels_until field
    for bad_ts in ("2024-06-30T12:00:00", "2024-06-30T12:00:00+02:00", "2024-06-30T12:00:00-05:00"):
        with pytest.raises(ValueError):
            Fold.model_validate_json(
                json.dumps({"scored": ["fire:a"], "fitted_on": ["fire:b"], "labels_until": bad_ts})
            )
    with pytest.raises(ValueError):
        Fold(
            scored=("fire:a",),
            fitted_on=("fire:b",),
            labels_until=datetime(2024, 6, 30, 12, 0, tzinfo=timezone(timedelta(hours=-2))),
        )
    with pytest.raises(ValueError):
        Fold.model_validate_json(json.dumps({"scored": ["fire:a"], "fitted_on": ["fire:b"]}))

    # Digest differs between two records differing only in labels_until
    r1_data = _base_record_dict(fitted=True)
    r1_data["folds"] = [
        {"scored": ["fire:a"], "fitted_on": ["fire:b"], "labels_until": "2024-06-29T00:00:00Z"}
    ]
    r2_data = copy.deepcopy(r1_data)
    r2_data["folds"][0]["labels_until"] = "2024-06-30T00:00:00Z"
    assert _parse_record(r1_data).digest() != _parse_record(r2_data).digest()

    # Old schema honua.fire.run.v1 is refused
    old_schema = _base_record_dict()
    old_schema["schema_version"] = "honua.fire.run.v1"
    with pytest.raises(ValueError):
        _parse_record(old_schema)


def test_load_run_plan_and_record_from_json_and_yaml(tmp_path: Path) -> None:
    """R9: load_run_plan and load_run_record load JSON and YAML and refuse duplicate keys."""
    plan_data = _base_plan_dict()
    rec_data = _base_record_dict()

    p_json = tmp_path / "plan.json"
    p_yaml = tmp_path / "plan.yaml"
    p_json.write_text(json.dumps(plan_data), encoding="utf-8")
    p_yaml.write_text(yaml.safe_dump(plan_data), encoding="utf-8")
    assert load_run_plan(p_json) == load_run_plan(p_yaml)

    r_json = tmp_path / "record.json"
    r_yaml = tmp_path / "record.yaml"
    r_json.write_text(json.dumps(rec_data), encoding="utf-8")
    r_yaml.write_text(yaml.safe_dump(rec_data), encoding="utf-8")
    assert load_run_record(r_json) == load_run_record(r_yaml)

    dup_plan = tmp_path / "dup_plan.yaml"
    dup_plan.write_text(yaml.safe_dump(plan_data) + "\nmodel_card: gfs\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_run_plan(dup_plan)

    dup_rec = tmp_path / "dup_rec.json"
    dup_rec.write_text(json.dumps(rec_data)[:-1] + ',"device":"gpu"}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_run_record(dup_rec)


def test_check_inputs_present_all_four_fails_and_pass() -> None:
    """R9: check_inputs_present catches each of four mismatches alone and passes when clean."""
    base_rec = _parse_record(_base_record_dict(with_model=True))
    preds = make_predictions(
        {
            "unit_id": ["raws:u1"],
            "cluster_id": ["fire:a"],
            "arm": ["cand"],
            "valid_at": [datetime(2024, 7, 2, tzinfo=UTC)],
            "prediction": [1.0],
        },
        units="k",
        synthetic=False,
        run_id="run-2024-001",
    )

    ok = check_inputs_present(base_rec, preds)
    assert ok.check == "inputs.present"
    assert ok.status == CheckStatus.PASS

    # 1. Missing planned source
    missing_data = _base_record_dict(with_model=True)
    missing_data["inputs"] = [_base_input_dict("era5")]
    r_missing = check_inputs_present(_parse_record(missing_data), preds)
    assert r_missing.status == CheckStatus.FAIL
    assert "hrrr" in r_missing.reason

    # 2. Extra source in record not in plan
    extra_data = _base_record_dict(with_model=True)
    extra_data["inputs"].append(_base_input_dict("gfs"))
    r_extra = check_inputs_present(_parse_record(extra_data), preds)
    assert r_extra.status == CheckStatus.FAIL
    assert "gfs" in r_extra.reason

    # 3. run_id differs (names both)
    diff_id_data = _base_record_dict(with_model=True)
    diff_id_data["run_id"] = "run-other-999"
    r_id = check_inputs_present(_parse_record(diff_id_data), preds)
    assert r_id.status == CheckStatus.FAIL
    assert "run-other-999" in r_id.reason
    assert "run-2024-001" in r_id.reason

    # 4. synthetic flag differs
    diff_synth_data = _base_record_dict(with_model=True)
    diff_synth_data["synthetic"] = True
    r_synth = check_inputs_present(_parse_record(diff_synth_data), preds)
    assert r_synth.status == CheckStatus.FAIL
    assert "synthetic" in r_synth.reason.lower()

    # Multiple failures together report every finding
    combo_data = _base_record_dict(with_model=True)
    combo_data["inputs"] = [_base_input_dict("gfs")]
    combo_data["run_id"] = "run-combo"
    combo_data["synthetic"] = True
    r_combo = check_inputs_present(_parse_record(combo_data), preds)
    assert r_combo.status == CheckStatus.FAIL
    for token in ("era5", "hrrr", "gfs", "run-combo", "run-2024-001"):
        assert token in r_combo.reason

    # Wrong argument types refused
    with pytest.raises(ValueError):
        check_inputs_present("not-a-record", preds)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        check_inputs_present(base_rec, "not-preds")  # type: ignore[arg-type]
