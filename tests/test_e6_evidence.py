"""Reference replay fidelity and original-source checks on the historical spread summary."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from honua_fire import ca_manifest
from honua_fire.bundles import replay_firebundle
from honua_fire.contracts import CheckStatus, EvidenceLevel
from honua_fire.studies.e6_physics_and_spread import (
    E6_REQUIRED_FILES,
    build_e6_spread_contract,
    read_e6_historical_spread,
    run_e6_study,
)


@pytest.fixture
def inventory_args():
    inventory = json.loads((Path(__file__).parents[1] / "runs/inventory.json").read_text())
    return {
        "inventory": inventory,
        "inventory_digest": ca_manifest.compute_inventory_digest(inventory),
    }


@pytest.fixture
def spread_archive(tmp_path):
    if not os.environ.get("FIRE_ARCHIVE"):
        pytest.skip("Set FIRE_ARCHIVE to test the historical spread evidence.")
    for rel in E6_REQUIRED_FILES:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(os.environ["FIRE_ARCHIVE"]) / rel, tmp_path / rel)
    return tmp_path


def test_e6_freezes_observed_ir_windows_and_draws():
    contract = build_e6_spread_contract(arm_id="full_perimeter")
    dates = contract.time_and_geography
    assert "park=2024-07-28T17:30:00Z" in dates.prediction_origin_per_unit
    assert "park=17.639h (2024-07-29T11:08:22Z)" in dates.horizon
    assert "basin=22.000h" in dates.horizon
    assert "boise=29.014h" in dates.horizon
    assert contract.inference.n_bootstrap == 2000


@pytest.mark.parametrize("section", ["golden_summary", "held_out_diagnostics", "rotation_symmetry"])
def test_e6_replay_checks_all_physics_metrics(monkeypatch, tmp_path, inventory_args, section):
    create = ca_manifest.create_firebundle

    def edited_bundle(*args, **kwargs):
        metrics = kwargs["metrics"]
        if section == "rotation_symmetry":
            del metrics[section]
        else:
            metrics[section]["max_flame_length_rel_error"] = 0.0
        return create(*args, **kwargs)

    monkeypatch.setattr(ca_manifest, "create_firebundle", edited_bundle)
    reference = ca_manifest.package_e6_bundles(None, tmp_path, **inventory_args)[0]
    replay = replay_firebundle(reference["bundle_path"])
    assert not replay.matched
    assert replay.recomputation_status == "DIVERGED"
    assert replay.achieved_evidence_level == EvidenceLevel.L1_INTEGRITY
    assert any(section in difference for difference in replay.divergences)


def test_e6_rejects_inconsistent_physics_contract_digest(tmp_path, inventory_args):
    original = run_e6_study(tmp_path)
    wrong = original.reference_cases.model_copy(update={"reference_contract_sha256": "0" * 64})
    report = original.model_copy(update={"reference_cases": wrong})
    with pytest.raises(ValueError, match="reference_contract_sha256"):
        ca_manifest.package_e6_bundles(None, tmp_path, e6_report=report, **inventory_args)
    assert not list(tmp_path.glob("*.firebundle"))


@pytest.mark.parametrize("fault", ["live", "reference", "missing", "wave1_case"])
def test_e6_parity_compares_actual_case_even_with_zero_stored_difference(spread_archive, fault):
    p4_path, w2_path = (spread_archive / rel for rel in E6_REQUIRED_FILES)
    if fault == "wave1_case":
        p4 = json.loads(p4_path.read_text())
        boone = p4["part_b_active_front_experiment"]["cases"]["boone"]
        boone["initializations"]["full_perimeter"]["arms"]["HH"]["dice"] = 0.1
        p4_path.write_text(json.dumps(p4))
    else:
        w2 = json.loads(w2_path.read_text())
        part = w2["part1_active_front_v2"]
        if fault == "missing":
            del part["wave1_parity_check"]
        else:
            field = "live_boone_HH_dice" if fault == "live" else "wave1_ref_dice"
            part["wave1_parity_check"][field] = 0.1
        w2_path.write_text(json.dumps(w2))
    spread = read_e6_historical_spread(spread_archive)
    assert not spread.wave1_reconciliation.reconciled
    assert spread.check_results[0].status == CheckStatus.FAIL


@pytest.mark.parametrize("field", ["duration_h", "target_map"])
def test_e6_rejects_drifted_ir_window(spread_archive, field):
    path = spread_archive / E6_REQUIRED_FILES[1]
    w2 = json.loads(path.read_text())
    park = w2["part1_active_front_v2"]["cases"]["park"]
    if field == "duration_h":
        park[field] = 24.0
    else:
        park["meta"][field] = "2024-07-29T17:30:00Z"
    path.write_text(json.dumps(w2))
    with pytest.raises(ValueError, match="frozen window"):
        read_e6_historical_spread(spread_archive)


def test_e6_packaging_recomputes_supplied_spread_even_with_correct_input_digests(
    spread_archive, inventory_args
):
    original = run_e6_study(spread_archive)
    wrong = original.historical_spread.model_copy(update={"bound_baseline_mean_dice": 0.99})
    report = original.model_copy(update={"historical_spread": wrong})
    with pytest.raises(ValueError, match="historical_spread"):
        ca_manifest.package_e6_bundles(
            spread_archive, spread_archive, e6_report=report, **inventory_args
        )
    assert not list(spread_archive.glob("*.firebundle"))
