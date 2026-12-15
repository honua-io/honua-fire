"""Slow statistical calibration test for paired t, bootstrap, and sign-flip (rule R5)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from honua_fire.contract import canonical_json
from honua_fire.stats import (
    paired_t_interval,
    percentile_bootstrap_interval,
    sign_flip_p_value,
)

REPO = Path(__file__).resolve().parents[1]
CALIBRATION_PATH = REPO / "docs" / "generated" / "calibration.json"

SCHEMA = "honua.fire.calibration.v1"
ALPHA = 0.05
LEVEL = 1.0 - ALPHA
TRIALS = 4000
PLANTED_EFFECT = 0.5
SEED = 20261214
BOOTSTRAP_RESAMPLES = 2000
SHAPES = ("normal", "heavy_tailed", "left_skewed")
CLUSTER_COUNTS = (6, 8, 10, 15, 20, 30, 50)


def _draw_differences(rng: np.random.Generator, shape: str, n_clusters: int) -> np.ndarray:
    if shape == "normal":
        return rng.standard_normal((TRIALS, n_clusters))
    if shape == "heavy_tailed":
        return rng.standard_t(3.0, size=(TRIALS, n_clusters))
    if shape == "left_skewed":
        return -(rng.lognormal(0.0, 1.0, size=(TRIALS, n_clusters)) - math.exp(0.5))
    raise ValueError(f"unknown shape: {shape!r}")


def _simulate_cell(rng: np.random.Generator, shape: str, n_clusters: int) -> dict[str, Any]:
    draws = _draw_differences(rng, shape, n_clusters)
    t_false_better = 0
    t_covered = 0
    boot_false_better = 0
    sf_false_better = 0
    for row in draws:
        t_null = paired_t_interval(row, LEVEL)
        if t_null.low > 0.0:
            t_false_better += 1
        t_alt = paired_t_interval(row + PLANTED_EFFECT, LEVEL)
        if t_alt.low <= PLANTED_EFFECT <= t_alt.high:
            t_covered += 1
        b_null = percentile_bootstrap_interval(row, LEVEL, n_resamples=BOOTSTRAP_RESAMPLES)
        if b_null.low > 0.0:
            boot_false_better += 1
        p_val, _ = sign_flip_p_value(row)
        if p_val <= ALPHA and float(np.mean(row)) > 0.0:
            sf_false_better += 1
    return {
        "shape": shape,
        "clusters": n_clusters,
        "false_better": t_false_better / TRIALS,
        "coverage": t_covered / TRIALS,
        "bootstrap_false_better": boot_false_better / TRIALS,
        "sign_flip_false_better": sf_false_better / TRIALS,
    }


def _compute_calibration() -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    cells = [_simulate_cell(rng, shape, n) for shape in SHAPES for n in CLUSTER_COUNTS]
    return {
        "schema": SCHEMA,
        "alpha": ALPHA,
        "trials": TRIALS,
        "planted_effect": PLANTED_EFFECT,
        "seed": SEED,
        "cells": cells,
    }


@pytest.mark.slow
def test_statistical_calibration_table() -> None:
    """R5: paired t-interval holds normal false-better and coverage limits across cluster sizes."""
    computed = _compute_calibration()

    for cell in computed["cells"]:
        if cell["shape"] == "normal":
            assert cell["false_better"] <= 0.033, f"false_better out of bounds: {cell}"
            assert 0.936 <= cell["coverage"] <= 0.964, f"coverage out of bounds: {cell}"

    if os.environ.get("HONUA_FIRE_WRITE_GENERATED") == "1":
        CALIBRATION_PATH.parent.mkdir(parents=True, exist_ok=True)
        CALIBRATION_PATH.write_text(canonical_json(computed) + "\n", encoding="utf-8")
    else:
        assert CALIBRATION_PATH.is_file(), f"missing generated file: {CALIBRATION_PATH}"
        committed = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
        assert committed == computed
