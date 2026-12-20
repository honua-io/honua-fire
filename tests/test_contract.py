"""Tests for frozen evaluation contracts and canonical digests (rule R1)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from prior_helper import example_prior_work, example_prior_work_dict
from pydantic import ValidationError

from honua_fire.contract import (
    DEFAULT_ALPHA,
    EXEMPTABLE_CHECKS,
    MAX_ALPHA,
    SCHEMA_VERSION,
    Arms,
    Contract,
    Decision,
    Entity,
    Exemption,
    Inference,
    Metric,
    MetricSpec,
    Rule,
    Shape,
    Split,
    SplitKind,
    Status,
    Timing,
    TimingMode,
    canonical_json,
    cluster_digest,
    load_contract,
    min_clusters_floor,
    read_document,
    sha256_hex,
)

DIGEST_A = "a" * 64
DIGEST_B = "b" * 64


def _base_contract_dict() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "prior_work": example_prior_work_dict(),
        "contract_id": "ctr-001",
        "study_id": "study-dfmc",
        "question": "Does candidate reduce dead fuel moisture error across fires?",
        "unit": {"namespace": "raws", "description": "station-hour observation"},
        "cluster": {"namespace": "fire", "description": "distinct wildfire episode"},
        "arms": {"candidate": "earth2_cand", "baseline": "hrrr_base"},
        "metric": {"name": "rmse", "units": "pct_moisture"},
        "decision": {"rule": "directional", "minimum_meaningful_effect": 0.1},
        "inference": {
            "alpha": DEFAULT_ALPHA,
            "family_size": 1,
            "min_clusters": 6,
            "undefined_clusters_allowed": 0,
            "null_shape": "normal",
        },
        "timing": {"mode": "forecast"},
        "split": {
            "kind": "holdout",
            "scored_clusters_digest": DIGEST_A,
            "enrolment_digest": DIGEST_A,
        },
        "exempt": [],
        "status": "exploratory",
        "synthetic": False,
        "in_sample_ok": False,
        "supersedes": None,
    }


def _make_contract(**overrides: Any) -> Contract:
    data = _base_contract_dict()
    data.update(overrides)
    return Contract.model_validate_json(json.dumps(data))


def test_canonical_json_and_sha256_known_answers() -> None:
    """R1: canonical JSON and sha256_hex match hand-computed standard encodings."""
    assert canonical_json({"b": 1, "a": [2, "caf\u00e9"]}) == '{"a":[2,"caf\\u00e9"],"b":1}'
    assert sha256_hex("") == ("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
    assert sha256_hex("abc") == ("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    assert sha256_hex(b"abc") == sha256_hex("abc")
    with pytest.raises(ValueError):
        canonical_json({"x": float("nan")})
    with pytest.raises(ValueError):
        canonical_json({"x": float("inf")})


def test_cluster_digest_is_order_and_duplicate_invariant() -> None:
    """R1: cluster_digest hashes unique sorted ids canonically regardless of input order."""
    expected = hashlib.sha256(b'["fire:a","fire:b","fire:c"]').hexdigest()
    assert cluster_digest(["fire:c", "fire:a", "fire:b", "fire:a"]) == expected
    assert cluster_digest(["fire:a", "fire:b", "fire:c"]) == expected


@pytest.mark.parametrize(
    ("alpha", "family_size", "expected"),
    [
        (0.05, 1, 6),
        (0.05, 4, 8),
        (0.5, 1, 2),
        (0.0625, 1, 5),
        (0.01, 1, 8),
        (0.05, 10, 9),
        (0.9, 1, 2),
    ],
)
def test_min_clusters_floor_known_answers(alpha: float, family_size: int, expected: int) -> None:
    """R1: min_clusters_floor returns the exact smallest n satisfying the power-of-two bound."""
    n = min_clusters_floor(alpha, family_size)
    assert n == expected
    assert 2 ** (1 - n) <= alpha / family_size
    assert 2 ** (1 - (n - 1)) > alpha / family_size


@pytest.mark.parametrize(
    ("alpha", "family_size"),
    [
        (0.0, 1),
        (-0.1, 1),
        (1.0, 1),
        (1.5, 1),
        (float("nan"), 1),
        (0.05, 0),
        (0.05, -2),
        (True, 1),
        (0.05, True),
    ],
)
def test_min_clusters_floor_refusals(alpha: Any, family_size: Any) -> None:
    """R1: min_clusters_floor refuses invalid alpha or family_size values."""
    with pytest.raises(ValueError):
        min_clusters_floor(alpha, family_size)


def test_contract_properties_and_known_digest() -> None:
    """R1: contract properties bar, level, canonical_json and digest match direct SHA-256."""
    contract = _make_contract(
        inference={
            "alpha": 0.05,
            "family_size": 4,
            "min_clusters": 8,
            "undefined_clusters_allowed": 1,
            "null_shape": "normal",
        }
    )
    assert contract.bar == pytest.approx(0.1)
    assert contract.level == pytest.approx(1.0 - 0.05 / 4)
    expected_json = json.dumps(
        contract.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    assert contract.canonical_json() == expected_json
    assert contract.digest() == hashlib.sha256(expected_json.encode("utf-8")).hexdigest()


def test_contract_is_frozen_and_strict() -> None:
    """R1: contracts are immutable, forbid extra fields, and reject coerced text values."""
    contract = _make_contract()
    with pytest.raises(ValidationError):
        contract.contract_id = "other"  # type: ignore[misc]
    extra = _base_contract_dict()
    extra["unknown_key"] = 1
    with pytest.raises(ValidationError):
        Contract.model_validate_json(json.dumps(extra))
    bad_str_float = _base_contract_dict()
    bad_str_float["inference"]["alpha"] = "0.05"
    with pytest.raises(ValidationError):
        Contract.model_validate_json(json.dumps(bad_str_float))
    bad_str_bool = _base_contract_dict()
    bad_str_bool["synthetic"] = "false"
    with pytest.raises(ValidationError):
        Contract.model_validate_json(json.dumps(bad_str_bool))
    bad_float_int = _base_contract_dict()
    bad_float_int["inference"]["min_clusters"] = 6.0
    with pytest.raises(ValidationError):
        Contract.model_validate_json(json.dumps(bad_float_int))


def test_changing_any_field_changes_digest_and_appears_in_diff() -> None:
    """R1: mutating any contract field changes digest and reports the exact leaf path in diff."""
    base = _make_contract()
    assert base.diff(base) == {}

    mutations: list[tuple[str, dict[str, Any]]] = [
        ("contract_id", {"contract_id": "ctr-002"}),
        ("study_id", {"study_id": "study-other"}),
        ("question", {"question": "Different question?"}),
        (
            "unit.namespace",
            {"unit": {"namespace": "asos", "description": "station-hour observation"}},
        ),
        ("unit.description", {"unit": {"namespace": "raws", "description": "hourly structure"}}),
        (
            "cluster.namespace",
            {"cluster": {"namespace": "basin", "description": "distinct wildfire episode"}},
        ),
        ("cluster.description", {"cluster": {"namespace": "fire", "description": "episode group"}}),
        ("arms.candidate", {"arms": {"candidate": "cand_v2", "baseline": "hrrr_base"}}),
        ("arms.baseline", {"arms": {"candidate": "earth2_cand", "baseline": "gfs_base"}}),
        ("metric.name", {"metric": {"name": "mae", "units": "pct_moisture"}}),
        ("metric.units", {"metric": {"name": "rmse", "units": "kelvin"}}),
        (
            "decision.minimum_meaningful_effect",
            {"decision": {"rule": "directional", "minimum_meaningful_effect": 0.0}},
        ),
        (
            "inference.alpha",
            {
                "inference": {
                    "alpha": 0.04,
                    "family_size": 1,
                    "min_clusters": 6,
                    "undefined_clusters_allowed": 0,
                    "null_shape": "normal",
                }
            },
        ),
        (
            "inference.family_size",
            {
                "inference": {
                    "alpha": 0.05,
                    "family_size": 2,
                    "min_clusters": 7,
                    "undefined_clusters_allowed": 0,
                    "null_shape": "normal",
                }
            },
        ),
        (
            "inference.min_clusters",
            {
                "inference": {
                    "alpha": 0.05,
                    "family_size": 1,
                    "min_clusters": 10,
                    "undefined_clusters_allowed": 0,
                    "null_shape": "normal",
                }
            },
        ),
        (
            "inference.undefined_clusters_allowed",
            {
                "inference": {
                    "alpha": 0.05,
                    "family_size": 1,
                    "min_clusters": 6,
                    "undefined_clusters_allowed": 2,
                    "null_shape": "normal",
                }
            },
        ),
        (
            "inference.null_shape",
            {
                "inference": {
                    "alpha": 0.05,
                    "family_size": 1,
                    "min_clusters": 6,
                    "undefined_clusters_allowed": 0,
                    "null_shape": "heavy_tailed",
                }
            },
        ),
        ("timing.mode", {"timing": {"mode": "hindcast"}}),
        (
            "split.kind",
            {
                "split": {
                    "kind": "cluster_folds",
                    "scored_clusters_digest": DIGEST_A,
                    "enrolment_digest": DIGEST_A,
                }
            },
        ),
        (
            "split.scored_clusters_digest",
            {
                "split": {
                    "kind": "holdout",
                    "scored_clusters_digest": DIGEST_B,
                    "enrolment_digest": DIGEST_A,
                }
            },
        ),
        (
            "split.enrolment_digest",
            {
                "split": {
                    "kind": "holdout",
                    "scored_clusters_digest": DIGEST_A,
                    "enrolment_digest": DIGEST_B,
                }
            },
        ),
        ("exempt", {"exempt": [{"check": EXEMPTABLE_CHECKS[0], "reason": "unfitted run"}]}),
        ("status", {"status": "confirmatory"}),
        ("synthetic", {"synthetic": True}),
        ("in_sample_ok", {"in_sample_ok": True}),
        ("supersedes", {"supersedes": DIGEST_B}),
    ]
    for expected_path, patch in mutations:
        other = _make_contract(**patch)
        assert other.digest() != base.digest(), f"digest unchanged for {expected_path}"
        delta = base.diff(other)
        assert expected_path in delta, f"{expected_path} missing from diff: {delta}"
        assert delta[expected_path][0] != delta[expected_path][1]


def test_diff_between_directional_and_equivalence_and_list_as_leaf() -> None:
    """R1: diff reports rule change leaves and treats exempt list as a single leaf."""
    a = _make_contract(exempt=[{"check": "split.label_canary", "reason": "no fit"}])
    b = _make_contract(
        decision={"rule": "equivalence", "equivalence_margin": 0.2},
        exempt=[],
    )
    delta = a.diff(b)
    assert set(delta) == {
        "decision.rule",
        "decision.minimum_meaningful_effect",
        "decision.equivalence_margin",
        "exempt",
    }
    assert delta["exempt"] == ([{"check": "split.label_canary", "reason": "no fit"}], [])


def test_refusal_rules_1_to_4() -> None:
    """R1: contract refuses blank text, bad namespace, equal arms, bad inference, low clusters."""
    # Rule 1: blank text and bad namespace
    for key in ("contract_id", "study_id", "question"):
        with pytest.raises(ValueError):
            _make_contract(**{key: "   "})
    for bad_ns in ("", "Fire", "1fire", "fire-id", "fire id", "fire\n"):
        with pytest.raises(ValueError):
            Entity(namespace=bad_ns, description="valid")
    with pytest.raises(ValueError):
        Entity(namespace="fire", description="  ")
    with pytest.raises(ValueError):
        MetricSpec(name=Metric.RMSE, units="")

    # Rule 2: equal arm names
    with pytest.raises(ValueError):
        Arms(candidate="same", baseline="same")

    # Rule 3: invalid alpha, family_size, undefined_clusters_allowed
    for bad_inf in (
        {"alpha": 0.0, "family_size": 1, "min_clusters": 6, "null_shape": Shape.NORMAL},
        {"alpha": 1.0, "family_size": 1, "min_clusters": 6, "null_shape": Shape.NORMAL},
        {"alpha": 0.05, "family_size": 0, "min_clusters": 6, "null_shape": Shape.NORMAL},
        {
            "alpha": 0.05,
            "family_size": 1,
            "min_clusters": 6,
            "undefined_clusters_allowed": -1,
            "null_shape": Shape.NORMAL,
        },
    ):
        with pytest.raises(ValueError):
            Inference(**bad_inf)  # type: ignore[arg-type]

    # Rule 4: min_clusters below floor
    with pytest.raises(ValueError):
        Inference(alpha=0.05, family_size=1, min_clusters=5, null_shape=Shape.NORMAL)
    with pytest.raises(ValueError):
        Inference(alpha=0.05, family_size=4, min_clusters=7, null_shape=Shape.NORMAL)


def test_refusal_rules_5_to_9() -> None:
    """R1: contract refuses invalid decision bars, exemptions, confirmatory exempts, bad hex."""
    # Rule 5: directional rule
    assert (
        Decision(rule=Rule.DIRECTIONAL, minimum_meaningful_effect=0.0).minimum_meaningful_effect
        == 0.0
    )
    for kwargs in (
        {"rule": Rule.DIRECTIONAL},
        {"rule": Rule.DIRECTIONAL, "minimum_meaningful_effect": -0.01},
        {"rule": Rule.DIRECTIONAL, "minimum_meaningful_effect": float("nan")},
        {"rule": Rule.DIRECTIONAL, "minimum_meaningful_effect": 0.1, "equivalence_margin": 0.1},
    ):
        with pytest.raises(ValueError):
            Decision(**kwargs)  # type: ignore[arg-type]

    # Rule 6: equivalence rule
    assert Decision(rule=Rule.EQUIVALENCE, equivalence_margin=0.05).equivalence_margin == 0.05
    for kwargs in (
        {"rule": Rule.EQUIVALENCE},
        {"rule": Rule.EQUIVALENCE, "equivalence_margin": 0.0},
        {"rule": Rule.EQUIVALENCE, "equivalence_margin": -0.2},
        {"rule": Rule.EQUIVALENCE, "equivalence_margin": float("inf")},
        {"rule": Rule.EQUIVALENCE, "equivalence_margin": 0.1, "minimum_meaningful_effect": 0.1},
    ):
        with pytest.raises(ValueError):
            Decision(**kwargs)  # type: ignore[arg-type]

    # Rule 7: exemption outside EXEMPTABLE_CHECKS, empty reason, duplicate check
    with pytest.raises(ValueError):
        Exemption(check="fit.model", reason="not exemptable")
    with pytest.raises(ValueError):
        Exemption(check="split.label_canary", reason="   ")
    with pytest.raises(ValueError):
        _make_contract(
            exempt=[
                {"check": "split.label_canary", "reason": "first"},
                {"check": "split.label_canary", "reason": "second"},
            ]
        )

    # Rule 8: confirmatory with exemption
    with pytest.raises(ValueError):
        _make_contract(
            status="confirmatory",
            exempt=[{"check": "split.label_canary", "reason": "not allowed"}],
        )

    # Rule 9: scored_clusters_digest, enrolment_digest or supersedes not 64 lower-case hex
    for bad_hex in ("A" * 64, "a" * 63, "a" * 65, "g" * 64, "a" * 64 + "\n", ""):
        with pytest.raises(ValueError):
            Split(kind=SplitKind.HOLDOUT, scored_clusters_digest=bad_hex, enrolment_digest=DIGEST_A)
        with pytest.raises(ValueError):
            Split(kind=SplitKind.HOLDOUT, scored_clusters_digest=DIGEST_A, enrolment_digest=bad_hex)
        with pytest.raises(ValueError):
            _make_contract(supersedes=bad_hex)
    with pytest.raises(ValueError):
        Split(kind=SplitKind.HOLDOUT, scored_clusters_digest=DIGEST_A, enrolment_digest=123)  # type: ignore[arg-type]


def test_load_contract_json_yaml_and_refusals(tmp_path: Path) -> None:
    """R1: load_contract loads JSON and YAML identically and refuses bad files or suffixes."""
    expected = _make_contract()
    raw = _base_contract_dict()

    json_path = tmp_path / "contract.json"
    json_path.write_text(json.dumps(raw), encoding="utf-8")
    assert load_contract(json_path) == expected

    yaml_path = tmp_path / "contract.yaml"
    yaml_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert load_contract(yaml_path) == expected

    yml_path = tmp_path / "contract.yml"
    yml_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert load_contract(yml_path) == expected

    # Unsupported extension
    txt_path = tmp_path / "contract.txt"
    txt_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        load_contract(txt_path)

    # Missing file raises OSError
    with pytest.raises(OSError):
        load_contract(tmp_path / "missing.json")

    # YAML strict type rejection (string for float, string for bool)
    bad_yaml = tmp_path / "bad_strict.yaml"
    bad_data = _base_contract_dict()
    bad_data["inference"]["alpha"] = "0.05"
    bad_yaml.write_text(yaml.safe_dump(bad_data), encoding="utf-8")
    with pytest.raises(ValueError):
        load_contract(bad_yaml)

    # Broken YAML syntax
    broken_yaml = tmp_path / "broken.yaml"
    broken_yaml.write_text("a: [1, 2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_contract(broken_yaml)

    # Confirm direct Python construction also matches
    direct = Contract(
        schema_version=SCHEMA_VERSION,
        prior_work=example_prior_work(),
        contract_id="ctr-001",
        study_id="study-dfmc",
        question="Does candidate reduce dead fuel moisture error across fires?",
        unit=Entity(namespace="raws", description="station-hour observation"),
        cluster=Entity(namespace="fire", description="distinct wildfire episode"),
        arms=Arms(candidate="earth2_cand", baseline="hrrr_base"),
        metric=MetricSpec(name=Metric.RMSE, units="pct_moisture"),
        decision=Decision(rule=Rule.DIRECTIONAL, minimum_meaningful_effect=0.1),
        inference=Inference(
            alpha=DEFAULT_ALPHA, family_size=1, min_clusters=6, null_shape=Shape.NORMAL
        ),
        timing=Timing(mode=TimingMode.FORECAST),
        split=Split(
            kind=SplitKind.HOLDOUT, scored_clusters_digest=DIGEST_A, enrolment_digest=DIGEST_A
        ),
        status=Status.EXPLORATORY,
    )
    assert direct == expected


def test_inference_defaults_match_literal_api_values() -> None:
    """R1: Inference defaults equal literal alpha 0.05, family_size 1, and undefined 0."""
    inf = Inference(min_clusters=6, null_shape=Shape.NORMAL)
    assert inf.alpha == 0.05
    assert inf.family_size == 1
    assert inf.undefined_clusters_allowed == 0


def test_min_clusters_floor_rejects_text_and_non_integer_types() -> None:
    """R1: min_clusters_floor refuses string alpha and non-integer family_size values."""
    with pytest.raises(ValueError):
        min_clusters_floor("0.05", 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        min_clusters_floor(0.05, "1")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        min_clusters_floor(0.05, 1.5)  # type: ignore[arg-type]


def test_contract_diff_refuses_non_contract_argument() -> None:
    """R1: Contract.diff refuses an argument that is not a Contract instance."""
    contract = _make_contract()
    with pytest.raises(ValueError):
        contract.diff("not-a-contract")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        contract.diff(_base_contract_dict())  # type: ignore[arg-type]


def test_load_contract_refuses_non_json_yaml_types(tmp_path: Path) -> None:
    """R1: load_contract refuses YAML values that JSON cannot serialize such as dates."""
    raw = _base_contract_dict()
    yaml_text = yaml.safe_dump(raw)
    yaml_text = yaml_text.replace("supersedes: null", "supersedes: 2024-07-01")
    date_yaml = tmp_path / "date_value.yaml"
    date_yaml.write_text(yaml_text, encoding="utf-8")
    with pytest.raises(ValueError):
        load_contract(date_yaml)


def test_read_document_known_canonical_answers_and_case_insensitive_suffix(tmp_path: Path) -> None:
    """SEAM: read_document returns identical canonical JSON for json, yaml, yml, and uppercase."""
    expected = '{"a":[1,true,null,"caf\\u00e9"],"b":{"x":2,"y":"2024-07-01"}}'
    json_text = '{\n  "b": {"y": "2024-07-01", "x": 2},\n  "a": [1, true, null, "caf\u00e9"]\n}\n'
    yaml_text = 'b:\n  y: "2024-07-01"\n  x: 2\na:\n  - 1\n  - true\n  - null\n  - "caf\u00e9"\n'
    for name, text in (
        ("doc.json", json_text),
        ("doc.yaml", yaml_text),
        ("doc.yml", yaml_text),
        ("doc.JSON", json_text),
        ("doc.YAML", yaml_text),
        ("doc.YML", yaml_text),
    ):
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        assert read_document(path) == expected


def test_read_document_refusals_and_load_contract_duplicate_keys(tmp_path: Path) -> None:
    """SEAM: read_document refuses bad suffixes, duplicates, multi-doc, non-text keys, and dates."""
    cases: list[tuple[str, str]] = [
        ("other.txt", '{"a": 1}'),
        ("dup_top.json", '{"a": 1, "a": 2}'),
        ("dup_nested.json", '{"outer": {"k": 1, "k": 2}}'),
        ("dup_list.json", '{"items": [{"k": 1, "k": 2}]}'),
        ("nan.json", '{"x": NaN}'),
        ("inf.json", '{"x": Infinity}'),
        ("dup_top.yaml", "a: 1\na: 2\n"),
        ("dup_nested.yaml", 'outer:\n  k: 1\n  "k": 2\n'),
        ("dup_list.yaml", "items:\n  - k: 1\n    k: 2\n"),
        ("two_docs.yaml", "a: 1\n---\nb: 2\n"),
        ("int_key.yaml", "1: value\n"),
        ("bool_key.yaml", "true: value\n"),
        ("null_key.yaml", "null: value\n"),
        ("seq_key.yaml", "[1, 2]: value\n"),
        ("unquoted_date.yaml", "day: 2024-07-01\n"),
        ("unquoted_timestamp.yaml", "ts: 2024-07-01T00:00:00Z\n"),
        ("nan.yaml", "x: .nan\n"),
        ("inf.yaml", "x: .inf\n"),
        ("cyclic.yaml", "a: &loop [*loop]\n"),
    ]
    for name, content in cases:
        path = tmp_path / name
        path.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError):
            read_document(path)

    with pytest.raises(OSError):
        read_document(tmp_path / "does_not_exist.json")
    with pytest.raises(ValueError):
        read_document(123)  # type: ignore[arg-type]

    # load_contract refuses duplicate keys in both JSON and YAML
    raw = _base_contract_dict()
    dup_json = json.dumps(raw)[:-1] + ',"study_id":"duplicate"}'
    p_json = tmp_path / "dup_contract.json"
    p_json.write_text(dup_json, encoding="utf-8")
    with pytest.raises(ValueError):
        load_contract(p_json)

    dup_yaml = yaml.safe_dump(raw) + "\nstudy_id: duplicate\n"
    p_yaml = tmp_path / "dup_contract.yaml"
    p_yaml.write_text(dup_yaml, encoding="utf-8")
    with pytest.raises(ValueError):
        load_contract(p_yaml)

    # Non-cyclic YAML alias reuse succeeds
    alias_yaml = tmp_path / "alias.yaml"
    alias_yaml.write_text("a: &shared\n  k: 1\nb: *shared\n", encoding="utf-8")
    assert read_document(alias_yaml) == '{"a":{"k":1},"b":{"k":1}}'


def test_contract_v2_refused_and_enrolment_digest_frozen(tmp_path: Path) -> None:
    """R1: schema v2 contracts are refused and enrolment_digest changes the contract digest."""
    # v2 contract without enrolment_digest is refused
    v2_no_enr = _base_contract_dict()
    v2_no_enr["schema_version"] = "honua.fire.contract.v2"
    del v2_no_enr["split"]["enrolment_digest"]
    p_v2 = tmp_path / "v2.json"
    p_v2.write_text(json.dumps(v2_no_enr), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_contract(p_v2)

    # v2 contract even with enrolment_digest is refused
    v2_with_enr = _base_contract_dict()
    v2_with_enr["schema_version"] = "honua.fire.contract.v2"
    p_v2b = tmp_path / "v2_with_enr.json"
    p_v2b.write_text(json.dumps(v2_with_enr), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_contract(p_v2b)

    # v3 contract missing enrolment_digest is refused
    v3_missing = _base_contract_dict()
    del v3_missing["split"]["enrolment_digest"]
    with pytest.raises(ValidationError):
        Contract.model_validate_json(json.dumps(v3_missing))

    # Changing enrolment_digest changes digest and appears in diff
    c1 = _make_contract(
        split={"kind": "holdout", "scored_clusters_digest": DIGEST_A, "enrolment_digest": DIGEST_A}
    )
    c2 = _make_contract(
        split={"kind": "holdout", "scored_clusters_digest": DIGEST_A, "enrolment_digest": DIGEST_B}
    )
    assert c1.digest() != c2.digest()
    assert c1.diff(c2) == {"split.enrolment_digest": (DIGEST_A, DIGEST_B)}


def test_contract_v3_missing_and_unknown_null_shape_refused_and_digest(tmp_path: Path) -> None:
    """R1: v3 contracts, missing or unknown null_shape are refused and null_shape affects digest."""
    # v3 contract without null_shape is refused
    v3_no_shape = _base_contract_dict()
    v3_no_shape["schema_version"] = "honua.fire.contract.v3"
    del v3_no_shape["inference"]["null_shape"]
    p_v3 = tmp_path / "v3.json"
    p_v3.write_text(json.dumps(v3_no_shape), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_contract(p_v3)

    # v3 contract even with null_shape is refused
    v3_with_shape = _base_contract_dict()
    v3_with_shape["schema_version"] = "honua.fire.contract.v3"
    p_v3b = tmp_path / "v3_with_shape.json"
    p_v3b.write_text(json.dumps(v3_with_shape), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_contract(p_v3b)

    # v4 contract without null_shape is refused (both via JSON and direct Inference)
    v4_missing = _base_contract_dict()
    del v4_missing["inference"]["null_shape"]
    with pytest.raises(ValidationError):
        Contract.model_validate_json(json.dumps(v4_missing))
    with pytest.raises(ValidationError):
        Inference(min_clusters=6)  # type: ignore[call-arg]

    # Unknown or non-string null_shape is refused
    for bad_shape in ("uniform", "skewed", "", "NORMAL", 1, None, True):
        bad = _base_contract_dict()
        bad["inference"]["null_shape"] = bad_shape
        with pytest.raises(ValidationError):
            Contract.model_validate_json(json.dumps(bad))

    # All three valid shapes parse and produce distinct digests and diffs
    digests = {}
    contracts = {}
    for shape in (Shape.NORMAL, Shape.HEAVY_TAILED, Shape.LEFT_SKEWED):
        inf = dict(_base_contract_dict()["inference"], null_shape=shape.value)
        ctr = _make_contract(inference=inf)
        assert ctr.inference.null_shape == shape
        contracts[shape] = ctr
        digests[shape] = ctr.digest()
    assert len(set(digests.values())) == 3
    assert contracts[Shape.NORMAL].diff(contracts[Shape.LEFT_SKEWED]) == {
        "inference.null_shape": ("normal", "left_skewed")
    }


def test_inference_alpha_ceiling_and_json_nesting_refusal(tmp_path: Path) -> None:
    """R1: Inference refuses alpha above MAX_ALPHA and read_document handles deep nesting."""
    assert MAX_ALPHA == 0.10
    assert Inference(alpha=MAX_ALPHA, min_clusters=5, null_shape=Shape.NORMAL).alpha == 0.10
    msg = r"alpha \(0\.11\) is above the largest allowed \(0\.1\)"
    with pytest.raises(ValidationError, match=msg):
        Inference(alpha=0.11, min_clusters=5, null_shape=Shape.NORMAL)

    deep_json = tmp_path / "deep.json"
    deep_json.write_text("[" * 100_000 + "]" * 100_000, encoding="utf-8")
    with pytest.raises(ValueError):
        load_contract(deep_json)

    deep_yaml = tmp_path / "deep.yaml"
    deep_yaml.write_text("[" * 2_000 + "]" * 2_000, encoding="utf-8")
    with pytest.raises(ValueError):
        read_document(deep_yaml)
