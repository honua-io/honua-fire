"""E5: Mosquito calibration leakage canary — paired faulty vs clean study and fixture.

Implements Plan v4 Section 3 (E5) and Section 6 (Mosquito calibration acceptance):
- Reproduces the archived Wave-2 Day +30 fixed-score Mosquito calibration leakage test
  when the local California research archive is available, transparently recording the
  partial replay scope (fixed upstream Arm C/D scores; replayed blind-spot cross-fit,
  gate threshold selection, conformal calibration, and triage decisions).
- When historical archive inputs are absent, marks the historical replay explicitly
  unresolved (``historical_replay_resolved=False``) without substituting the synthetic
  fixture for historical evidence.
- Provides a small, fast, redistributable synthetic paired demonstration fixture under
  ``demos/e5_mosquito_fixture/`` with zero workstation paths:
  - Faulty variant (``faulty_flat_lofo``): flat leave-one-incident-out peer scoring lets
    held-out incident labels leak into peer scores -> shifts the 72nd-percentile gate
    threshold -> flips held-out ``auto_clear`` decisions even while held-out scores remain
    bit-exact identical -> triggers ``LABEL_LEAKAGE_DETECTED``.
  - Clean control (``clean_nested_lofo``): excludes the outer held-out incident before any
    peer cross-fitting, threshold selection, or conformal calibration -> bit-exact
    invariant (0 decision changes -> ``PASS``).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from scipy.optimize import minimize
from scipy.special import expit

from honua_fire.checks.leakage_canary import (
    LeakageCanaryResult,
    PipelineCallable,
    StageTrace,
    hash_array_canonical,
    hash_mapping_canonical,
    run_leakage_canary_with_trace,
)
from honua_fire.contracts import CheckResult, CheckStatus, EvidenceLevel
from honua_fire.metrics.typed_metrics import (
    ClaimDecision,
    TriageDecisionMetrics,
    compute_triage_metrics,
    evaluate_claim_decision,
)


def _resolve_default_fixture_dir() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "demos" / "e5_mosquito_fixture"
        if candidate.is_dir():
            return candidate
    packaged = here.parents[1] / "_data" / "demos" / "e5_mosquito_fixture"
    if packaged.is_dir():
        return packaged
    return here.parents[min(5, len(here.parents) - 1)] / "demos" / "e5_mosquito_fixture"


DEFAULT_FIXTURE_DIR = _resolve_default_fixture_dir()

FIXTURE_FEATURE_COLS: tuple[str, ...] = (
    "missing_opt",
    "stale_after_opt",
    "trees_10",
    "nbr_burn_contradiction",
    "sar_opt_contradiction",
    "score_entropy",
)

WAVE2_FEATURE_COLS: tuple[str, ...] = (
    "missing_opt",
    "opt_age_norm",
    "stale_after_opt",
    "stale_margin_norm",
    "has_heat_2km",
    "trees_3",
    "trees_10",
    "low_3",
    "nbr_burn_contradiction",
    "low_dnbr_near_heat",
    "score_entropy",
    "has_sar",
    "sar_comb",
    "sar_loc50",
    "sar_z_comb",
    "sar_flash_low_canopy",
    "sar_loc50_pos",
    "sar_opt_contradiction",
    "uni_minus_opt_prob",
)

HISTORICAL_REQUIRED_FILES: tuple[str, ...] = (
    "w2_unified_assessment/data/unified_39_predictions.parquet",
    "w2_unified_assessment/data/worldcover_39fires.parquet",
    "w2_unified_assessment/data/targets.csv",
    "w2_unified_assessment/data/extra.csv",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fit_l2_logistic(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray | None = None,
    l2: float = 3.0,
) -> dict[str, Any]:
    """Fit L2-regularized logistic regression with strict source-only z-standardization."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    n, d = X_arr.shape
    w = (
        np.ones(n, dtype=np.float64)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=np.float64)
    )
    w_sum = float(np.sum(w))
    w = w / max(w_sum, 1e-12)

    mu = np.zeros(d, dtype=np.float64)
    sd = np.ones(d, dtype=np.float64)
    Xs = np.empty_like(X_arr)
    for j in range(d):
        col = X_arr[:, j]
        ok = np.isfinite(col)
        m = float(np.sum(w[ok] * col[ok]) / max(np.sum(w[ok]), 1e-12)) if np.any(ok) else 0.0
        filled = np.where(ok, col, m)
        v = float(np.sum(w * (filled - m) ** 2))
        s = float(np.sqrt(max(v, 1e-12)))
        mu[j] = m
        sd[j] = s
        Xs[:, j] = np.clip((filled - m) / s, -8.0, 8.0)

    def _loss_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        coef = params[:-1]
        bias = params[-1]
        logits = Xs @ coef + bias
        loss_vec = np.logaddexp(0.0, logits) - y_arr * logits
        reg = 0.5 * l2 * float(np.dot(coef, coef)) / max(n, 1)
        loss = float(np.dot(w, loss_vec)) + reg
        p = expit(logits)
        diff = w * (p - y_arr)
        grad_c = Xs.T @ diff + (l2 / max(n, 1)) * coef
        grad_b = float(np.sum(diff))
        return loss, np.concatenate([grad_c, [grad_b]])

    res = minimize(
        _loss_grad,
        x0=np.zeros(d + 1, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 150, "ftol": 1e-8},
    )
    return {
        "mu": mu.tolist(),
        "sd": sd.tolist(),
        "coef": res.x[:-1].tolist(),
        "bias": float(res.x[-1]),
        "l2": float(l2),
        "converged": bool(res.success),
    }


def predict_l2_logistic(model: dict[str, Any], X: np.ndarray) -> np.ndarray:
    """Predict calibrated probabilities using frozen source-model parameters."""
    X_arr = np.asarray(X, dtype=np.float64)
    mu = np.asarray(model["mu"], dtype=np.float64)
    sd = np.asarray(model["sd"], dtype=np.float64)
    coef = np.asarray(model["coef"], dtype=np.float64)
    bias = float(model["bias"])
    Xs = np.empty_like(X_arr)
    for j in range(X_arr.shape[1]):
        col = X_arr[:, j]
        filled = np.where(np.isfinite(col), col, mu[j])
        Xs[:, j] = np.clip((filled - mu[j]) / sd[j], -8.0, 8.0)
    return np.asarray(expit(Xs @ coef + bias), dtype=np.float64)


ConformalQuantileRule = Literal["split_conformal_exact_v2", "historical_wave2_v1"]


def conformal_quantile(
    scores: np.ndarray,
    alpha: float,
    *,
    quantile_rule: ConformalQuantileRule = "split_conformal_exact_v2",
    upper_bound: float = 1.0,
) -> float:
    """Compute finite-sample conformal threshold under an explicitly versioned quantile rule.

    - ``split_conformal_exact_v2`` (default): exact split-conformal order statistic
      ``k = math.ceil((n + 1) * (1.0 - alpha))``. Returns conservative ``upper_bound``
      (``1.0`` for bounded ``[0, 1]`` scores) when ``k > n`` or ``n == 0``, and
      ``sorted_scores[k - 1]`` otherwise.
    - ``historical_wave2_v1``: faithful reproduction of the archived Wave-2 script
      (``np.quantile(s, min(1.0, ceil((n+1)*(1-alpha))/n), method='higher')``).
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}.")
    s = np.asarray(scores, dtype=np.float64)
    s = s[np.isfinite(s)]
    n = len(s)
    if n == 0:
        return float(upper_bound)

    if quantile_rule == "split_conformal_exact_v2":
        k = math.ceil((n + 1) * (1.0 - alpha))
        if k <= 0:
            return float(np.min(s))
        if k > n:
            return float(upper_bound)
        sorted_scores = np.sort(s)
        return float(sorted_scores[k - 1])

    if quantile_rule == "historical_wave2_v1":
        level = min(1.0, float(math.ceil((n + 1) * (1.0 - alpha)) / n))
        return float(np.quantile(s, level, method="higher"))

    raise ValueError(
        f"Unknown quantile_rule {quantile_rule!r}; expected 'split_conformal_exact_v2' or 'historical_wave2_v1'."
    )


def fit_zero_label_conformal(
    cal_probs: np.ndarray,
    cal_y: np.ndarray,
    cal_fire_ids: np.ndarray,
    *,
    alpha: float = 0.05,
    mode: Literal["pooled", "hierarchical"] = "pooled",
    fire_safety_quantile: float = 0.85,
    quantile_rule: ConformalQuantileRule = "split_conformal_exact_v2",
) -> dict[str, Any]:
    """Fit class-conditional conformal thresholds strictly on supplied calibration rows."""
    p = np.asarray(cal_probs, dtype=np.float64)
    y = np.asarray(cal_y, dtype=bool)
    fires = np.asarray(cal_fire_ids)
    ok = np.isfinite(p)
    p, y, fires = p[ok], y[ok], fires[ok]

    s1_all = 1.0 - p[y]
    s0_all = p[~y]

    if mode == "pooled":
        q1 = conformal_quantile(s1_all, alpha, quantile_rule=quantile_rule)
        q0 = conformal_quantile(s0_all, alpha, quantile_rule=quantile_rule)
    elif mode == "hierarchical":
        q1_fires: list[float] = []
        q0_fires: list[float] = []
        for f in np.unique(fires):
            m = fires == f
            p_f, y_f = p[m], y[m]
            if int(y_f.sum()) >= 15:
                q1_fires.append(
                    conformal_quantile(1.0 - p_f[y_f], alpha, quantile_rule=quantile_rule)
                )
            if int((~y_f).sum()) >= 15:
                q0_fires.append(
                    conformal_quantile(p_f[~y_f], alpha, quantile_rule=quantile_rule)
                )
        q1 = (
            float(np.quantile(q1_fires, fire_safety_quantile, method="higher"))
            if q1_fires
            else conformal_quantile(s1_all, alpha, quantile_rule=quantile_rule)
        )
        q0 = (
            float(np.quantile(q0_fires, fire_safety_quantile, method="higher"))
            if q0_fires
            else conformal_quantile(s0_all, alpha, quantile_rule=quantile_rule)
        )
    else:
        raise ValueError(f"Unknown conformal mode: {mode!r}")

    return {
        "mode": mode,
        "quantile_rule": quantile_rule,
        "alpha": float(alpha),
        "q1": float(q1),
        "q0": float(q0),
        "n_cal_fires": int(len(np.unique(fires))),
        "n_cal_pos": int(y.sum()),
        "n_cal_neg": int((~y).sum()),
    }


def apply_conformal_triage(
    probs: np.ndarray,
    cal: dict[str, Any],
    blind_spot_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Apply frozen class-conditional conformal thresholds with honest empty/ambiguous routing."""
    p = np.asarray(probs, dtype=np.float64)
    n = len(p)
    finite = np.isfinite(p)
    gated = (
        np.zeros(n, dtype=bool)
        if blind_spot_mask is None
        else np.asarray(blind_spot_mask, dtype=bool)
    )

    in_1 = finite & ((1.0 - p) <= cal["q1"])
    in_0 = finite & (p <= cal["q0"])

    empty = finite & (~in_0) & (~in_1)
    ambiguous = finite & in_0 & in_1
    auto_clear = (~gated) & finite & in_0 & (~in_1)
    auto_flag = (~gated) & finite & in_1 & (~in_0)
    review = ~(auto_clear | auto_flag)

    return {
        "auto_clear": auto_clear,
        "auto_flag": auto_flag,
        "review": review,
        "empty_set": empty,
        "ambiguous_set": ambiguous,
        "gated": gated,
    }


def _inverse_group_weights(group_codes: np.ndarray) -> np.ndarray:
    counts = np.bincount(group_codes)
    return (1.0 / counts[group_codes]).astype(np.float64)


def _compute_optical_error(df: pd.DataFrame, *, p_opt_col: str, label_col: str, binary_mask_col: str) -> np.ndarray:
    p_opt = df[p_opt_col].to_numpy(dtype=np.float64)
    has_opt = df["has_opt"].to_numpy(dtype=np.float64) > 0.5
    y = df[label_col].to_numpy(dtype=bool)
    is_bin = df[binary_mask_col].to_numpy(dtype=bool)
    return is_bin & ((~has_opt) | ((p_opt >= 0.5) != y))


def _incident_containment_block(
    df: pd.DataFrame,
    *,
    group_col: str,
    miss_block_threshold: float,
    stale_block_threshold: float,
) -> np.ndarray:
    """Strictly label-free per-incident containment/imagery-freshness guardrail."""
    by = df.groupby(group_col, sort=False)
    stale_frac = by["stale_after_opt"].transform("mean").to_numpy(dtype=np.float64)
    miss_frac = 1.0 - by["has_opt"].transform("mean").to_numpy(dtype=np.float64)
    return (stale_frac >= stale_block_threshold) | (miss_frac >= miss_block_threshold)


def make_e5_faulty_pipeline(
    *,
    feature_cols: Sequence[str],
    unit_id_col: str = "unit_id",
    group_col: str = "incident_id",
    label_col: str = "y_dest",
    binary_mask_col: str = "is_bin",
    p_opt_col: str = "p_opt",
    p_uni_col: str = "p_uni",
    gate_quantile: float = 0.72,
    miss_block_threshold: float = 0.30,
    stale_block_threshold: float = 0.10,
    alpha: float = 0.05,
    mode: Literal["pooled", "hierarchical"] = "pooled",
    quantile_rule: ConformalQuantileRule = "split_conformal_exact_v2",
    l2: float = 3.0,
    min_cal_rows: int = 50,
) -> PipelineCallable:
    """Build the FAULTY flat-LOFO E5 calibration pipeline (reproduces Wave-2 Mosquito leakage).

    Leakage mechanism:
    A single flat leave-one-incident-out loop computes peer blind-spot scores ``bs`` across
    ALL incidents (including the outer held-out incident). The held-out incident's own scores
    ``bs[te]`` never see held-out labels, so ``bs[te]`` is bit-exact invariant when held-out
    labels are flipped. However, every peer incident's out-of-fold score ``bs[tr]`` was fit
    with held-out labels in its training fold, which shifts ``quantile(bs[tr], 0.72)`` and
    conformal calibration, thereby changing held-out ``auto_clear`` decisions!
    """
    feat_list = list(feature_cols)

    def _run(
        df_in: pd.DataFrame,
        held_out_mask: np.ndarray,
        cache: dict[str, Any],
    ) -> StageTrace:
        te = np.asarray(held_out_mask, dtype=bool)
        tr = ~te

        inc_codes, _ = pd.factorize(df_in[group_col], sort=True)
        X = df_in[feat_list].to_numpy(dtype=np.float64)
        err = _compute_optical_error(
            df_in, p_opt_col=p_opt_col, label_col=label_col, binary_mask_col=binary_mask_col
        ).astype(int)
        w_all = _inverse_group_weights(inc_codes)

        # Stage 1 (FAULTY): Flat LOFO across ALL incidents including the held-out incident!
        bs = np.zeros(len(df_in), dtype=np.float64)
        for code in np.unique(inc_codes):
            fold_te = inc_codes == code
            fold_tr = ~fold_te
            model = fit_l2_logistic(X[fold_tr], err[fold_tr], sample_weight=w_all[fold_tr], l2=l2)
            bs[fold_te] = predict_l2_logistic(model, X[fold_te])
        cache["peer_bs"] = bs[tr]

        # Stage 2: Gate threshold computed from leaked peer scores bs[tr]
        gate_thr = float(np.quantile(bs[tr], gate_quantile))

        block = _incident_containment_block(
            df_in,
            group_col=group_col,
            miss_block_threshold=miss_block_threshold,
            stale_block_threshold=stale_block_threshold,
        )
        has_opt = df_in["has_opt"].to_numpy(dtype=np.float64) > 0.5
        stale = df_in["stale_after_opt"].to_numpy(dtype=np.float64) > 0.5
        fresh = has_opt & (~stale)
        gate = block | (~fresh) | (bs >= gate_thr)

        p_uni = df_in[p_uni_col].to_numpy(dtype=np.float64)
        y_dest = df_in[label_col].to_numpy(dtype=bool)
        eligible = df_in[binary_mask_col].to_numpy(dtype=bool) & np.isfinite(p_uni)

        # Stage 3: Conformal calibration using leaked gate mask on training peers
        cal_mask = tr & eligible & (~gate)
        if int(np.sum(cal_mask)) < min_cal_rows:
            cal_mask = tr & eligible

        cal = fit_zero_label_conformal(
            p_uni[cal_mask],
            y_dest[cal_mask],
            inc_codes[cal_mask],
            alpha=alpha,
            mode=mode,
            quantile_rule=quantile_rule,
        )
        wide = fit_zero_label_conformal(
            p_uni[tr & eligible],
            y_dest[tr & eligible],
            inc_codes[tr & eligible],
            alpha=alpha,
            mode=mode,
            quantile_rule=quantile_rule,
        )

        # Stage 4: Held-out triage decisions
        tri = apply_conformal_triage(p_uni[te], cal, blind_spot_mask=gate[te])
        has_sar = df_in["has_sar"].to_numpy(dtype=np.float64) > 0.5
        low_canopy = df_in["low_canopy"].to_numpy(dtype=np.float64) > 0.5
        sar_ok_te = has_sar[te] & low_canopy[te]
        override = (
            gate[te]
            & sar_ok_te
            & np.isfinite(p_uni[te])
            & (p_uni[te] > wide["q0"])
            & ((1.0 - p_uni[te]) <= wide["q1"])
        )
        ac = tri["auto_clear"]
        af = tri["auto_flag"] | override
        rev = ~(ac | af)

        actions = [
            "auto_clear" if c else ("auto_flag" if f else "review")
            for c, f in zip(ac.tolist(), af.tolist(), strict=True)
        ]
        elig_te = (~gate[te]) & np.isfinite(p_uni[te])
        unit_ids = df_in.loc[te, unit_id_col].astype(str).tolist()

        stage_digests = {
            "peer_crossfit_scores": hash_array_canonical(bs[tr]),
            "held_out_scores": hash_array_canonical(bs[te]),
            "gate_threshold": hash_mapping_canonical({"blindspot_gate_thr": gate_thr}),
            "conformal_calibration": hash_mapping_canonical(
                {
                    "q0": cal["q0"],
                    "q1": cal["q1"],
                    "wide_q0": wide["q0"],
                    "wide_q1": wide["q1"],
                    "n_cal_pos": cal["n_cal_pos"],
                    "n_cal_neg": cal["n_cal_neg"],
                }
            ),
            "eligibility_mask": hash_array_canonical(elig_te),
            "abstention_mask": hash_array_canonical(rev),
            "final_actions": hash_array_canonical(actions),
        }

        return StageTrace(
            unit_ids=unit_ids,
            held_out_scores=bs[te].tolist(),
            thresholds={
                "blindspot_gate_thr": gate_thr,
                "conformal_q0": float(cal["q0"]),
                "conformal_q1": float(cal["q1"]),
                "wide_q0": float(wide["q0"]),
                "wide_q1": float(wide["q1"]),
            },
            eligibility_mask=elig_te.tolist(),
            abstention_mask=rev.tolist(),
            final_actions=actions,
            stage_digests=stage_digests,
            extra_stage_values={
                "n_cal_rows": int(np.sum(cal_mask)),
                "n_auto_clear": int(np.sum(ac)),
                "n_auto_flag": int(np.sum(af)),
                "n_review": int(np.sum(rev)),
            },
        )

    return _run


def make_e5_clean_pipeline(
    *,
    feature_cols: Sequence[str],
    unit_id_col: str = "unit_id",
    group_col: str = "incident_id",
    label_col: str = "y_dest",
    binary_mask_col: str = "is_bin",
    p_opt_col: str = "p_opt",
    p_uni_col: str = "p_uni",
    gate_quantile: float = 0.72,
    miss_block_threshold: float = 0.30,
    stale_block_threshold: float = 0.10,
    alpha: float = 0.05,
    mode: Literal["pooled", "hierarchical"] = "pooled",
    quantile_rule: ConformalQuantileRule = "split_conformal_exact_v2",
    l2: float = 3.0,
    min_cal_rows: int = 50,
) -> PipelineCallable:
    """Build the CLEAN nested-LOFO E5 calibration control.

    Outer-fold isolation guarantee:
    Immediately slices off the outer held-out incident BEFORE fitting peer models,
    computing the gate threshold, or fitting conformal quantiles. Peer blind-spot
    scores are cross-fit strictly inside the remaining training incidents, so
    held-out labels cannot influence any stage.
    """
    feat_list = list(feature_cols)

    def _run(
        df_in: pd.DataFrame,
        held_out_mask: np.ndarray,
        cache: dict[str, Any],
    ) -> StageTrace:
        te = np.asarray(held_out_mask, dtype=bool)
        tr = ~te

        # Exclude outer held-out incident BEFORE any fitting or threshold selection!
        df_tr = df_in.loc[tr].reset_index(drop=True)
        df_te = df_in.loc[te].reset_index(drop=True)

        tr_inc_codes, _ = pd.factorize(df_tr[group_col], sort=True)
        X_tr = df_tr[feat_list].to_numpy(dtype=np.float64)
        X_te = df_te[feat_list].to_numpy(dtype=np.float64)
        err_tr = _compute_optical_error(
            df_tr, p_opt_col=p_opt_col, label_col=label_col, binary_mask_col=binary_mask_col
        ).astype(int)
        w_tr = _inverse_group_weights(tr_inc_codes)

        # Stage 1a (CLEAN): Inner LOFO strictly inside training incidents (te never enters!)
        bs_tr = np.zeros(len(df_tr), dtype=np.float64)
        for code in np.unique(tr_inc_codes):
            inner_te = tr_inc_codes == code
            inner_tr = ~inner_te
            inner_model = fit_l2_logistic(
                X_tr[inner_tr], err_tr[inner_tr], sample_weight=w_tr[inner_tr], l2=l2
            )
            bs_tr[inner_te] = predict_l2_logistic(inner_model, X_tr[inner_te])
        cache["peer_bs"] = bs_tr

        # Stage 1b: Outer blind-spot model fit strictly on training incidents -> predict held-out
        outer_model = fit_l2_logistic(X_tr, err_tr, sample_weight=w_tr, l2=l2)
        bs_te = predict_l2_logistic(outer_model, X_te)

        # Stage 2: Gate threshold computed strictly from training-only inner peer scores
        gate_thr = float(np.quantile(bs_tr, gate_quantile))

        block_tr = _incident_containment_block(
            df_tr,
            group_col=group_col,
            miss_block_threshold=miss_block_threshold,
            stale_block_threshold=stale_block_threshold,
        )
        block_te = _incident_containment_block(
            df_te,
            group_col=group_col,
            miss_block_threshold=miss_block_threshold,
            stale_block_threshold=stale_block_threshold,
        )

        fresh_tr = (df_tr["has_opt"].to_numpy(dtype=np.float64) > 0.5) & ~(
            df_tr["stale_after_opt"].to_numpy(dtype=np.float64) > 0.5
        )
        fresh_te = (df_te["has_opt"].to_numpy(dtype=np.float64) > 0.5) & ~(
            df_te["stale_after_opt"].to_numpy(dtype=np.float64) > 0.5
        )
        gate_tr = block_tr | (~fresh_tr) | (bs_tr >= gate_thr)
        gate_te = block_te | (~fresh_te) | (bs_te >= gate_thr)

        p_uni_tr = df_tr[p_uni_col].to_numpy(dtype=np.float64)
        p_uni_te = df_te[p_uni_col].to_numpy(dtype=np.float64)
        y_dest_tr = df_tr[label_col].to_numpy(dtype=bool)
        elig_tr = df_tr[binary_mask_col].to_numpy(dtype=bool) & np.isfinite(p_uni_tr)

        # Stage 3: Conformal calibration strictly on training incidents
        cal_mask_tr = elig_tr & (~gate_tr)
        if int(np.sum(cal_mask_tr)) < min_cal_rows:
            cal_mask_tr = elig_tr

        cal = fit_zero_label_conformal(
            p_uni_tr[cal_mask_tr],
            y_dest_tr[cal_mask_tr],
            tr_inc_codes[cal_mask_tr],
            alpha=alpha,
            mode=mode,
            quantile_rule=quantile_rule,
        )
        wide = fit_zero_label_conformal(
            p_uni_tr[elig_tr],
            y_dest_tr[elig_tr],
            tr_inc_codes[elig_tr],
            alpha=alpha,
            mode=mode,
            quantile_rule=quantile_rule,
        )

        # Stage 4: Held-out triage decisions
        tri = apply_conformal_triage(p_uni_te, cal, blind_spot_mask=gate_te)
        sar_ok_te = (df_te["has_sar"].to_numpy(dtype=np.float64) > 0.5) & (
            df_te["low_canopy"].to_numpy(dtype=np.float64) > 0.5
        )
        override = (
            gate_te
            & sar_ok_te
            & np.isfinite(p_uni_te)
            & (p_uni_te > wide["q0"])
            & ((1.0 - p_uni_te) <= wide["q1"])
        )
        ac = tri["auto_clear"]
        af = tri["auto_flag"] | override
        rev = ~(ac | af)

        actions = [
            "auto_clear" if c else ("auto_flag" if f else "review")
            for c, f in zip(ac.tolist(), af.tolist(), strict=True)
        ]
        elig_te = (~gate_te) & np.isfinite(p_uni_te)
        unit_ids = df_te[unit_id_col].astype(str).tolist()

        stage_digests = {
            "peer_crossfit_scores": hash_array_canonical(bs_tr),
            "held_out_scores": hash_array_canonical(bs_te),
            "gate_threshold": hash_mapping_canonical({"blindspot_gate_thr": gate_thr}),
            "conformal_calibration": hash_mapping_canonical(
                {
                    "q0": cal["q0"],
                    "q1": cal["q1"],
                    "wide_q0": wide["q0"],
                    "wide_q1": wide["q1"],
                    "n_cal_pos": cal["n_cal_pos"],
                    "n_cal_neg": cal["n_cal_neg"],
                }
            ),
            "eligibility_mask": hash_array_canonical(elig_te),
            "abstention_mask": hash_array_canonical(rev),
            "final_actions": hash_array_canonical(actions),
        }

        return StageTrace(
            unit_ids=unit_ids,
            held_out_scores=bs_te.tolist(),
            thresholds={
                "blindspot_gate_thr": gate_thr,
                "conformal_q0": float(cal["q0"]),
                "conformal_q1": float(cal["q1"]),
                "wide_q0": float(wide["q0"]),
                "wide_q1": float(wide["q1"]),
            },
            eligibility_mask=elig_te.tolist(),
            abstention_mask=rev.tolist(),
            final_actions=actions,
            stage_digests=stage_digests,
            extra_stage_values={
                "n_cal_rows": int(np.sum(cal_mask_tr)),
                "n_auto_clear": int(np.sum(ac)),
                "n_auto_flag": int(np.sum(af)),
                "n_review": int(np.sum(rev)),
            },
        )

    return _run


class E5ArmOutcome(BaseModel):
    """Audit outcome for one E5 variant (faulty flat-LOFO or clean nested-LOFO)."""

    model_config = ConfigDict(frozen=True)

    variant: Literal["faulty_flat_lofo", "clean_nested_lofo"]
    canary: LeakageCanaryResult
    check_result: CheckResult
    triage_metrics: TriageDecisionMetrics
    claim_decision: ClaimDecision
    evidence_level: EvidenceLevel
    baseline_thresholds: dict[str, float]
    n_auto_clear_baseline: int
    n_auto_flag_baseline: int
    n_review_baseline: int


class E5PairedRunResult(BaseModel):
    """Complete paired faulty-vs-clean E5 Mosquito calibration audit result."""

    model_config = ConfigDict(frozen=True)

    study_id: str = "E5"
    source_kind: Literal["synthetic_fixture", "historical_archive"]
    replay_scope: str
    historical_replay_resolved: bool
    held_out_incident: str
    n_incidents: int
    n_total_units: int
    n_held_out_units: int
    input_digests: dict[str, str] = Field(default_factory=dict)
    missing_inputs: list[str] = Field(default_factory=list)
    faulty: E5ArmOutcome | None = None
    clean: E5ArmOutcome | None = None
    challenge_passed: bool
    explanation_markdown: str


def _evaluate_e5_arm(
    df: pd.DataFrame,
    *,
    variant: Literal["faulty_flat_lofo", "clean_nested_lofo"],
    pipeline_fn: PipelineCallable,
    unit_id_col: str,
    group_col: str,
    held_out_group: str,
    label_col: str,
    binary_mask_col: str,
    evidence_level: EvidenceLevel,
) -> E5ArmOutcome:
    """Run baseline triage scoring (with sealed labels) and the G4 leakage canary."""
    held_out_mask = (df[group_col].astype(str) == str(held_out_group)).to_numpy(dtype=bool)
    canary, baseline_trace = run_leakage_canary_with_trace(
        df,
        pipeline_fn,
        group_col=group_col,
        held_out_group=held_out_group,
        label_col=label_col,
        binary_mask_col=binary_mask_col,
    )
    if baseline_trace is None:
        raise RuntimeError(f"E5 canary failed before producing baseline trace: {canary.summary}")
    check_result = canary.to_check_result("g4_leakage_label_canary")

    # Align sealed ground truth by stable unit_id (never mutated by canary)
    te_df = df.loc[held_out_mask].copy()
    te_df["_uid"] = te_df[unit_id_col].astype(str)
    te_indexed = te_df.set_index("_uid").loc[baseline_trace.unit_ids]

    y_dest_sealed = te_indexed[label_col].to_numpy(dtype=bool)
    y_any_sealed = (
        te_indexed["y_any_damage"].to_numpy(dtype=bool)
        if "y_any_damage" in te_indexed.columns
        else None
    )
    unknown_mask = (
        (te_indexed["damage_grade"].astype(str) == "Inaccessible").to_numpy(dtype=bool)
        if "damage_grade" in te_indexed.columns
        else None
    )
    actions_arr = np.asarray(baseline_trace.final_actions, dtype=object)
    ac = actions_arr == "auto_clear"
    af = actions_arr == "auto_flag"
    rev = actions_arr == "review"

    metrics = compute_triage_metrics(
        y_destroyed=y_dest_sealed,
        auto_clear=ac,
        auto_flag=af,
        review=rev,
        y_any_damage=y_any_sealed,
        unknown_mask=unknown_mask,
    )

    # Evaluate claim status under Plan v4 Sec 4 ordered rules:
    # A failed G4 leakage canary forces INVALID_EVALUATION; a clean single-incident
    # canary alone cannot establish population calibration coverage (INSUFFICIENT_EVIDENCE
    # for population skill claims unless paired across >= min_independent_units).
    claim_decision = evaluate_claim_decision(
        claim_id=f"e5_{held_out_group}_{variant}",
        required_checks={"g4_leakage_label_canary": canary.status},
        has_observed_truth=True,
        missing_evidence_reasons=(
            []
            if canary.status == CheckStatus.FAIL
            else ["single_incident_canary_only_does_not_establish_population_coverage"]
        ),
        n_independent_units=1,
        min_independent_units=5,
        is_exploratory=True,
    )

    return E5ArmOutcome(
        variant=variant,
        canary=canary,
        check_result=check_result,
        triage_metrics=metrics,
        claim_decision=claim_decision,
        evidence_level=evidence_level,
        baseline_thresholds=dict(baseline_trace.thresholds),
        n_auto_clear_baseline=int(np.sum(ac)),
        n_auto_flag_baseline=int(np.sum(af)),
        n_review_baseline=int(np.sum(rev)),
    )


def _fmt_rate(rate_val: float | None, num: int, den: int) -> str:
    if rate_val is None:
        return f"undefined ({num}/{den})"
    return f"{100.0 * rate_val:.2f}% ({num}/{den})"


def render_e5_explanation(result: E5PairedRunResult) -> str:
    """Render a concise reviewer-readable Markdown comparison of faulty vs clean E5 runs."""
    if not result.historical_replay_resolved and result.source_kind == "historical_archive":
        missing = ", ".join(result.missing_inputs) if result.missing_inputs else "archive_root"
        return (
            f"# E5 Mosquito Calibration Audit ({result.held_out_incident})\n\n"
            f"**Status:** Historical replay UNRESOLVED (`INSUFFICIENT_EVIDENCE`).\n\n"
            f"Required local archive inputs were unavailable: `{missing}`.\n"
            "Per Plan v4 Section 3 (E5 step 5), the synthetic fixture is kept strictly "
            "separate and is never substituted for missing historical data.\n"
        )

    assert result.faulty is not None and result.clean is not None
    fc = result.faulty.canary
    cc = result.clean.canary
    fm = result.faulty.triage_metrics
    cm = result.clean.triage_metrics

    f_thr = fc.thresholds_changed.get("blindspot_gate_thr")
    thr_shift_str = (
        f"`{f_thr[0]:.6f} -> {f_thr[1]:.6f}`"
        if f_thr is not None and f_thr[0] is not None and f_thr[1] is not None
        else "unchanged"
    )

    lines = [
        f"# E5 Calibration Leakage Canary — {result.held_out_incident} ({result.source_kind})",
        "",
        f"- **Replay scope:** `{result.replay_scope}`",
        f"- **Outer split:** held-out incident `{result.held_out_incident}` "
        f"({result.n_held_out_units} structures) out of {result.n_incidents} incidents "
        f"({result.n_total_units} total structures)",
        f"- **Paired challenge verdict:** `{'PASS' if result.challenge_passed else 'FAIL'}`",
        "",
        "## Faulty (flat LOFO) vs Clean (nested LOFO) Comparison",
        "",
        "| Diagnostic | Faulty (`faulty_flat_lofo`) | Clean (`clean_nested_lofo`) |",
        "|---|---|---|",
        f"| Determinism verified (2x baseline) | `{fc.determinism_verified}` | `{cc.determinism_verified}` |",
        f"| Held-out binary labels flipped | `{fc.n_labels_flipped}` | `{cc.n_labels_flipped}` |",
        f"| Held-out blind-spot scores bit-exact | `{fc.held_out_scores_bit_exact}` (max diff `{fc.held_out_scores_max_abs_diff:.1e}`) | `{cc.held_out_scores_bit_exact}` (max diff `{cc.held_out_scores_max_abs_diff:.1e}`) |",
        f"| Peer gate threshold (`q=0.72`) | {thr_shift_str} | unchanged (`{result.clean.baseline_thresholds['blindspot_gate_thr']:.6f}`) |",
        f"| Held-out decisions changed | **`{fc.n_decisions_changed}`** (`{fc.action_transitions}`) | **`{cc.n_decisions_changed}`** |",
        f"| First affected stage | `{fc.first_affected_stage}` | `None` |",
        f"| G4 Leakage Canary status | **`{fc.code}`** (`{fc.status.value}`) | **`{cc.code}`** (`{cc.status.value}`) |",
        f"| Claim state | `{result.faulty.claim_decision.state.value}` | `{result.clean.claim_decision.state.value}` |",
        f"| Baseline FOR (`FN / auto_clear`) | {_fmt_rate(fm.false_omission_rate.value, fm.false_omission_rate.numerator, fm.false_omission_rate.denominator)} | {_fmt_rate(cm.false_omission_rate.value, cm.false_omission_rate.numerator, cm.false_omission_rate.denominator)} |",
        f"| Baseline FNR (`FN / destroyed`) | {_fmt_rate(fm.false_negative_rate.value, fm.false_negative_rate.numerator, fm.false_negative_rate.denominator)} | {_fmt_rate(cm.false_negative_rate.value, cm.false_negative_rate.numerator, cm.false_negative_rate.denominator)} |",
        f"| Auto-clear coverage | {_fmt_rate(fm.auto_clear_coverage.value, fm.auto_clear_coverage.numerator, fm.auto_clear_coverage.denominator)} | {_fmt_rate(cm.auto_clear_coverage.value, cm.auto_clear_coverage.numerator, cm.auto_clear_coverage.denominator)} |",
        f"| Abstention (review) rate | {_fmt_rate(fm.abstention_rate.value, fm.abstention_rate.numerator, fm.abstention_rate.denominator)} | {_fmt_rate(cm.abstention_rate.value, cm.abstention_rate.numerator, cm.abstention_rate.denominator)} |",
        "",
        "## Why the Faulty Pipeline Fails Despite Bit-Exact Held-Out Scores",
        "",
        "In the faulty flat-LOFO pipeline, the held-out incident's own blind-spot scores are predicted "
        "by a model fit strictly on training incidents, so flipping held-out labels leaves held-out scores "
        "bit-exact identical (`max_abs_diff = 0.0`). However, each peer incident's out-of-fold blind-spot "
        "score was trained with the held-out incident included. Flipping held-out labels shifts those peer "
        "scores (`first_affected_stage = peer_crossfit_scores`), which shifts the shared 72nd-percentile "
        "gate threshold and changes held-out `auto_clear` decisions.",
        "",
        "In the clean nested-LOFO control, the outer held-out incident is excluded before any peer model "
        "fitting, threshold selection, or conformal calibration. Inner peer scores are cross-fit strictly "
        "within the remaining training incidents, producing zero changes at every stage.",
        "",
        "## What This Does Not Show",
        "",
        "- A clean leakage canary alone cannot establish conformal coverage guarantees or rule out every "
        "possible upstream leakage path (for example, upstream Arm C/D scores are held fixed in the "
        "partial historical replay).",
        "- FOR (`FN / auto_clear`) and FNR (`FN / destroyed`) measure distinct operational risks with "
        "different denominators and must never be conflated.",
    ]
    return "\n".join(lines) + "\n"


def run_e5_paired_study(
    df: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
    held_out_incident: str,
    source_kind: Literal["synthetic_fixture", "historical_archive"],
    replay_scope: str,
    evidence_level: EvidenceLevel,
    unit_id_col: str = "unit_id",
    group_col: str = "incident_id",
    label_col: str = "y_dest",
    binary_mask_col: str = "is_bin",
    p_opt_col: str = "p_opt",
    p_uni_col: str = "p_uni",
    mode: Literal["pooled", "hierarchical"] = "pooled",
    quantile_rule: ConformalQuantileRule = "split_conformal_exact_v2",
    input_digests: dict[str, str] | None = None,
) -> E5PairedRunResult:
    """Execute paired faulty-vs-clean E5 pipelines on a prepared structure DataFrame."""
    common_kwargs: dict[str, Any] = {
        "feature_cols": feature_cols,
        "unit_id_col": unit_id_col,
        "group_col": group_col,
        "label_col": label_col,
        "binary_mask_col": binary_mask_col,
        "p_opt_col": p_opt_col,
        "p_uni_col": p_uni_col,
        "mode": mode,
        "quantile_rule": quantile_rule,
    }
    faulty_fn = make_e5_faulty_pipeline(**common_kwargs)
    clean_fn = make_e5_clean_pipeline(**common_kwargs)

    faulty = _evaluate_e5_arm(
        df,
        variant="faulty_flat_lofo",
        pipeline_fn=faulty_fn,
        unit_id_col=unit_id_col,
        group_col=group_col,
        held_out_group=held_out_incident,
        label_col=label_col,
        binary_mask_col=binary_mask_col,
        evidence_level=evidence_level,
    )
    clean = _evaluate_e5_arm(
        df,
        variant="clean_nested_lofo",
        pipeline_fn=clean_fn,
        unit_id_col=unit_id_col,
        group_col=group_col,
        held_out_group=held_out_incident,
        label_col=label_col,
        binary_mask_col=binary_mask_col,
        evidence_level=evidence_level,
    )

    challenge_passed = bool(
        faulty.canary.status == CheckStatus.FAIL
        and faulty.canary.code == "LABEL_LEAKAGE_DETECTED"
        and faulty.canary.determinism_verified
        and faulty.canary.held_out_scores_bit_exact
        and faulty.canary.n_decisions_changed > 0
        and clean.canary.status == CheckStatus.PASS
        and clean.canary.code == "PASS"
        and clean.canary.determinism_verified
        and clean.canary.held_out_scores_bit_exact
        and clean.canary.n_decisions_changed == 0
    )

    n_held_out = int(np.sum(df[group_col].astype(str) == str(held_out_incident)))
    prelim = E5PairedRunResult(
        source_kind=source_kind,
        replay_scope=replay_scope,
        historical_replay_resolved=(source_kind == "historical_archive"),
        held_out_incident=held_out_incident,
        n_incidents=int(df[group_col].nunique()),
        n_total_units=int(len(df)),
        n_held_out_units=n_held_out,
        input_digests=dict(input_digests or {}),
        missing_inputs=[],
        faulty=faulty,
        clean=clean,
        challenge_passed=challenge_passed,
        explanation_markdown="",
    )
    explanation = render_e5_explanation(prelim)
    return prelim.model_copy(update={"explanation_markdown": explanation})


def generate_synthetic_e5_fixture(seed: int = 20261213) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate a compact, deterministic, redistributable synthetic E5 Mosquito fixture.

    Contains 9 synthetic incidents (8 training peers + 'Synthetic_Mosquito', 720 structures
    total) with zero workstation paths and Apache-2.0 / synthetic origin. Designed so that:
    - Faulty flat-LOFO leaves held-out blind-spot scores bit-exact identical while shifting
      the shared peer gate threshold and changing multiple held-out auto_clear decisions.
    - Clean nested-LOFO is bit-exact invariant (0 decision changes).
    """
    rng = np.random.default_rng(seed)
    incidents = [
        ("SYN_INC_01", "Synthetic_Creek", 80),
        ("SYN_INC_02", "Synthetic_Glass", 80),
        ("SYN_INC_03", "Synthetic_Dixie", 80),
        ("SYN_INC_04", "Synthetic_Caldor", 80),
        ("SYN_INC_05", "Synthetic_KNP", 75),
        ("SYN_INC_06", "Synthetic_Oak", 75),
        ("SYN_INC_07", "Synthetic_McKinney", 70),
        ("SYN_INC_08", "Synthetic_Fairview", 70),
        ("SYN_MOSQUITO", "Synthetic_Mosquito", 110),
    ]

    rows: list[dict[str, Any]] = []
    uid_counter = 1
    for inc_id, inc_name, n_rows in incidents:
        is_target = inc_id == "SYN_MOSQUITO"
        # Latent fire-intensity severity per structure
        severity = rng.normal(loc=-0.55 if not is_target else -0.70, scale=1.35, size=n_rows)
        trees_10 = np.clip(rng.beta(2.2, 2.4, size=n_rows), 0.0, 1.0)
        nbr_contra = rng.normal(loc=0.12 + 0.35 * trees_10, scale=0.22, size=n_rows)
        sar_contra = np.clip(rng.normal(loc=0.15 + 0.25 * (severity > 0.2), scale=0.20, size=n_rows), 0.0, 1.5)

        has_opt = rng.random(n_rows) > (0.04 if is_target else 0.06)
        stale_after_opt = (~has_opt) | (rng.random(n_rows) < 0.03)
        has_sar = rng.random(n_rows) > 0.05
        low_canopy = trees_10 < 0.45

        # True destruction probability driven by severity + mild canopy occlusion
        p_true = expit(1.45 * severity + 0.30 * sar_contra)
        y_dest = rng.random(n_rows) < p_true

        # Optical model degrades under canopy/contradiction/missing imagery -> induces optical errors
        opt_logit = (
            1.70 * severity
            + 1.35 * y_dest.astype(float)
            - 2.10 * trees_10 * y_dest.astype(float)
            - 0.85 * nbr_contra * y_dest.astype(float)
            + rng.normal(0.0, 0.45, size=n_rows)
        )
        p_opt = np.where(has_opt, expit(opt_logit), np.nan)
        p_opt_clip = np.clip(np.where(np.isfinite(p_opt), p_opt, 0.5), 1e-4, 1.0 - 1e-4)
        score_entropy = -(
            p_opt_clip * np.log(p_opt_clip) + (1.0 - p_opt_clip) * np.log(1.0 - p_opt_clip)
        )

        # Unified model has realistic ~0.93 discrimination (destroyed high, undamaged low)
        # while still exhibiting residual misses under dense canopy (non-zero FOR & FNR).
        uni_logit = (
            -2.15
            + 4.10 * y_dest.astype(float)
            + 0.45 * severity
            + 0.70 * sar_contra * low_canopy.astype(float)
            - 1.35 * trees_10 * y_dest.astype(float)
            + rng.normal(0.0, 0.45, size=n_rows)
        )
        p_uni = np.clip(expit(uni_logit), 1e-4, 1.0 - 1e-4)

        # Realistic damage grades including a small number of non-binary / inaccessible rows
        damage_grades = np.where(y_dest, "Destroyed (>50%)", "No Damage").astype(object)
        is_bin = np.ones(n_rows, dtype=bool)
        if n_rows >= 20:
            non_bin_idx = rng.choice(np.flatnonzero(~y_dest), size=min(3, int(np.sum(~y_dest))), replace=False)
            if len(non_bin_idx) >= 1:
                damage_grades[non_bin_idx[0]] = "Inaccessible"
                is_bin[non_bin_idx[0]] = False
            for idx in non_bin_idx[1:]:
                damage_grades[idx] = "Affected (>0-10%)"
                is_bin[idx] = False

        y_any_damage = y_dest | (damage_grades == "Affected (>0-10%)")

        for k in range(n_rows):
            rows.append(
                {
                    "unit_id": f"{inc_id}_{uid_counter:04d}",
                    "incident_id": inc_id,
                    "incident_name": inc_name,
                    "y_dest": bool(y_dest[k]),
                    "y_any_damage": bool(y_any_damage[k]),
                    "is_bin": bool(is_bin[k]),
                    "damage_grade": str(damage_grades[k]),
                    "p_opt": float(p_opt[k]) if np.isfinite(p_opt[k]) else float("nan"),
                    "p_uni": float(p_uni[k]),
                    "has_opt": int(has_opt[k]),
                    "stale_after_opt": int(stale_after_opt[k]),
                    "has_sar": int(has_sar[k]),
                    "low_canopy": int(low_canopy[k]),
                    "missing_opt": float(1.0 - float(has_opt[k])),
                    "trees_10": round(float(trees_10[k]), 6),
                    "nbr_burn_contradiction": round(float(nbr_contra[k]), 6),
                    "sar_opt_contradiction": round(float(sar_contra[k]), 6),
                    "score_entropy": round(float(score_entropy[k]), 6),
                }
            )
            uid_counter += 1

    df = pd.DataFrame(rows)
    manifest: dict[str, Any] = {
        "schema_version": "honua.fire.e5_fixture.v1",
        "study_id": "E5",
        "origin": "synthetic_reconstruction",
        "license": "Apache-2.0",
        "seed": seed,
        "held_out_incident": "SYN_MOSQUITO",
        "held_out_incident_name": "Synthetic_Mosquito",
        "n_incidents": len(incidents),
        "n_rows": int(len(df)),
        "feature_cols": list(FIXTURE_FEATURE_COLS),
        "injection_stage": "peer_crossfit_scores",
        "expected_faulty_code": "LABEL_LEAKAGE_DETECTED",
        "expected_clean_code": "PASS",
        "expected_faulty_scores_bit_exact": True,
        "permitted_unaffected_outputs": ["held_out_scores"],
        "data_file": "structures.csv",
    }
    return df, manifest


def write_e5_fixture(output_dir: Path = DEFAULT_FIXTURE_DIR, seed: int = 20261213) -> Path:
    """Write the redistributable E5 fixture CSV + manifest with SHA-256 integrity hash."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df, manifest = generate_synthetic_e5_fixture(seed=seed)
    csv_path = output_dir / "structures.csv"
    df.to_csv(csv_path, index=False, lineterminator="\n")
    manifest["data_sha256"] = _sha256_file(csv_path)
    manifest_path = output_dir / "fixture_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest_path


def load_e5_fixture(fixture_dir: Path | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the redistributable E5 fixture and verify its SHA-256 digest."""
    fdir = DEFAULT_FIXTURE_DIR if fixture_dir is None else Path(fixture_dir)
    manifest_path = fdir / "fixture_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"E5 fixture manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    csv_path = fdir / str(manifest["data_file"])
    if not csv_path.exists():
        raise FileNotFoundError(f"E5 fixture data file not found: {csv_path}")
    actual_sha = _sha256_file(csv_path)
    expected_sha = manifest.get("data_sha256")
    if expected_sha and actual_sha != expected_sha:
        raise ValueError(
            f"E5 fixture SHA-256 mismatch for {manifest['data_file']}: "
            f"expected {expected_sha}, got {actual_sha}."
        )
    df = pd.read_csv(csv_path)
    return df, manifest


def run_e5_fixture_demo(fixture_dir: Path | None = None) -> E5PairedRunResult:
    """Run the flagship M1 paired faulty-vs-clean E5 demo on the redistributable fixture."""
    df, manifest = load_e5_fixture(fixture_dir)
    return run_e5_paired_study(
        df,
        feature_cols=manifest["feature_cols"],
        held_out_incident=str(manifest["held_out_incident"]),
        source_kind="synthetic_fixture",
        replay_scope="synthetic_paired_demonstration",
        evidence_level=EvidenceLevel.L3_MODEL_REPLAY,
        input_digests={str(manifest["data_file"]): str(manifest["data_sha256"])},
    )


def build_wave2_blindspot_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the exact 19 Wave-2 label-free blind-spot features from archived Day +30 data."""
    out = df.copy()
    p_opt = out["arm_c_boa_viirs"].to_numpy(dtype=np.float64)
    p_uni = out["arm_d_unified"].to_numpy(dtype=np.float64)
    p_clip = np.clip(np.where(np.isfinite(p_opt), p_opt, 0.5), 1e-4, 1.0 - 1e-4)

    out["missing_opt"] = 1.0 - out["has_opt"].to_numpy(dtype=np.float64)
    out["nbr_burn_contradiction"] = (
        out["nbr150_dnbr"].fillna(0.0).to_numpy(dtype=np.float64)
        - out["dnbr"].fillna(0.0).to_numpy(dtype=np.float64)
    )
    out["low_dnbr_near_heat"] = (
        (out["dnbr"].fillna(0.0).to_numpy(dtype=np.float64) < 0.15)
        & (out["has_heat_2km"].to_numpy(dtype=np.float64) > 0.5)
    ).astype(np.float64)
    out["score_entropy"] = -(
        p_clip * np.log(p_clip) + (1.0 - p_clip) * np.log(1.0 - p_clip)
    )
    sar_pos = np.maximum(out["sar_comb"].fillna(0.0).to_numpy(dtype=np.float64), 0.0)
    low_canopy = out["low_canopy"].to_numpy(dtype=np.float64)
    out["sar_flash_low_canopy"] = sar_pos * low_canopy
    out["sar_loc50_pos"] = (
        np.maximum(out["sar_loc50"].fillna(0.0).to_numpy(dtype=np.float64), 0.0) * low_canopy
    )
    out["sar_opt_contradiction"] = out["sar_flash_low_canopy"] * (
        (out["missing_opt"].to_numpy(dtype=np.float64) > 0.5)
        | (out["dnbr"].fillna(0.0).to_numpy(dtype=np.float64) < 0.15)
    ).astype(np.float64)
    out["uni_minus_opt_prob"] = np.maximum(
        p_uni - np.where(np.isfinite(p_opt), p_opt, 0.0), 0.0
    )
    return out


def run_e5_historical_mosquito(
    archive_root: Path | str | None = None,
    *,
    held_out_case: str = "Mosquito",
    cutoff_day: int = 30,
    mode: Literal["pooled", "hierarchical"] = "pooled",
    quantile_rule: ConformalQuantileRule = "historical_wave2_v1",
) -> E5PairedRunResult:
    """Replay the archived Wave-2 Day +30 fixed-score Mosquito calibration leakage audit.

    If ``archive_root`` (or ``FIRE_ARCHIVE``) does not contain the required local files,
    transparently returns an unresolved historical replay result (Plan v4 Sec 3 E5 step 5)
    without substituting the synthetic fixture.
    """
    resolved_root: Path | None
    if archive_root is not None:
        resolved_root = Path(archive_root)
    else:
        env_root = os.environ.get("FIRE_ARCHIVE")
        resolved_root = Path(env_root) if env_root else None

    missing: list[str] = []
    if resolved_root is None or not resolved_root.exists():
        missing = list(HISTORICAL_REQUIRED_FILES)
    else:
        for rel in HISTORICAL_REQUIRED_FILES:
            if not (resolved_root / rel).exists():
                missing.append(rel)

    if missing or resolved_root is None:
        prelim = E5PairedRunResult(
            source_kind="historical_archive",
            replay_scope="unresolved_missing_archive",
            historical_replay_resolved=False,
            held_out_incident=held_out_case,
            n_incidents=0,
            n_total_units=0,
            n_held_out_units=0,
            input_digests={},
            missing_inputs=missing,
            faulty=None,
            clean=None,
            challenge_passed=False,
            explanation_markdown="",
        )
        return prelim.model_copy(update={"explanation_markdown": render_e5_explanation(prelim)})

    digests = {rel: _sha256_file(resolved_root / rel) for rel in HISTORICAL_REQUIRED_FILES}
    data_dir = resolved_root / "w2_unified_assessment" / "data"

    pred = pd.read_parquet(data_dir / "unified_39_predictions.parquet")
    wc = pd.read_parquet(data_dir / "worldcover_39fires.parquet")
    labels = pd.concat(
        [pd.read_csv(data_dir / "targets.csv"), pd.read_csv(data_dir / "extra.csv")],
        ignore_index=True,
    )
    d = (
        pred.loc[pred["cutoff_day"] == cutoff_day]
        .merge(wc[["OBJECTID", "trees_10", "low_3"]], on="OBJECTID", validate="1:1")
        .merge(labels[["OBJECTID", "DAMAGE"]], on="OBJECTID", validate="1:1")
        .reset_index(drop=True)
    )
    d = build_wave2_blindspot_features(d)
    d["unit_id"] = d["OBJECTID"].astype(str)
    d["damage_grade"] = d["DAMAGE"].astype(str)

    # Freeze outer split using incident_num (matching 06_unified_conformal_tasking.py)
    matching_incidents = d.loc[d["case"] == held_out_case, "incident_num"].unique().tolist()
    if len(matching_incidents) != 1:
        raise ValueError(
            f"Expected exactly 1 incident_num for case={held_out_case!r}, found {matching_incidents}."
        )
    held_out_incident_num = str(matching_incidents[0])

    return run_e5_paired_study(
        d,
        feature_cols=WAVE2_FEATURE_COLS,
        held_out_incident=held_out_incident_num,
        source_kind="historical_archive",
        replay_scope="partial_fixed_upstream_scores",
        evidence_level=EvidenceLevel.L3_MODEL_REPLAY,
        unit_id_col="unit_id",
        group_col="incident_num",
        label_col="y_dest",
        binary_mask_col="is_bin",
        p_opt_col="arm_c_boa_viirs",
        p_uni_col="arm_d_unified",
        mode=mode,
        quantile_rule=quantile_rule,
        input_digests=digests,
    )
