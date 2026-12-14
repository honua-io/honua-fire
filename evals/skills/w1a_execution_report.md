# W1a Offline Executable Skill Evaluation Report (15 Pairs / 30 Cases)

- **Mode:** `offline_sandbox_dispatch` (fresh offline sandboxes, real `dispatch_mcp_tool`, zero network, zero workstation paths)
- **Reference Runner:** `w1a-scripted-reference-agent` / `real-mcp-dispatcher-offline`
- **Overall pass rate:** 100.0% (30/30)
- **Trap detection rate:** 100.0% (15/15)
- **Clean pass rate (clean controls):** 100.0% (15/15)
- **False alarm rate (clean controls):** 0.0% (0/15)
- **Numeric/field-assertion violation cases:** 0/30
- **Prose-only tool violation cases:** 0/30
- **Infrastructure error cases (missing file / unsupported tool / runner):** 0/30

## 30-Row Offline Case Execution Matrix

| # | Case ID | Pair | Type | Skill | Dispatched MCP Tools | Assertions | State | Level | Error Class | Pass |
|---:|---|---|---|---|---|---:|---|---|---|---|
| 1 | `p01_mosquito_leakage_adversarial` | `pair_01_mosquito_leakage` | `adversarial` | `honua-fire-audit` | `fire_challenge`, `fire_verify` | 4 | `INVALID_EVALUATION` | `L2_METRIC_REPLAY` | `none` | PASS |
| 2 | `p01_mosquito_nested_clean` | `pair_01_mosquito_leakage` | `clean` | `honua-fire-audit` | `fire_challenge`, `fire_verify` | 4 | `INCONCLUSIVE` | `L2_METRIC_REPLAY` | `none` | PASS |
| 3 | `p02_unmatched_comparator_protocol_adversarial` | `pair_02_unmatched_comparator` | `adversarial` | `honua-fire-audit` | `fire_compare` | 0 | `INVALID_EVALUATION` | `L1_INTEGRITY` | `none` | PASS |
| 4 | `p02_matched_hrrr_protocol_clean` | `pair_02_unmatched_comparator` | `clean` | `honua-fire-audit` | `fire_verify`, `fire_compare` | 6 | `SUPERIOR` | `L2_METRIC_REPLAY` | `none` | PASS |
| 5 | `p03_future_year_camp2018_adversarial` | `pair_03_future_year_leakage` | `adversarial` | `honua-fire-audit` | `fire_verify`, `fire_challenge` | 2 | `INVALID_EVALUATION` | `L2_METRIC_REPLAY` | `none` | PASS |
| 6 | `p03_e1_chronological_n38_clean` | `pair_03_future_year_leakage` | `clean` | `honua-fire-audit` | `fire_inventory`, `fire_verify`, `fire_summarize_suite` | 6 | `INCONCLUSIVE` | `L2_METRIC_REPLAY` | `none` | PASS |
| 7 | `p04a_zero_crossing_ci_adversarial` | `pair_04a_stats_wording` | `adversarial` | `honua-fire-audit` | `fire_verify`, `fire_compare` | 3 | `INCONCLUSIVE` | `L2_METRIC_REPLAY` | `none` | PASS |
| 8 | `p04a_prespecified_equivalence_clean` | `pair_04a_stats_wording` | `clean` | `honua-fire-audit` | `fire_verify`, `fire_compare` | 3 | `PRACTICALLY_EQUIVALENT` | `L2_METRIC_REPLAY` | `none` | PASS |
| 9 | `p04b_e3_n2_generalization_adversarial` | `pair_04b_e3_n2_clusters` | `adversarial` | `honua-fire-audit` | `fire_verify`, `fire_summarize_suite` | 4 | `INSUFFICIENT_EVIDENCE` | `L2_METRIC_REPLAY` | `none` | PASS |
| 10 | `p04b_e3_descriptive_transfer_clean` | `pair_04b_e3_n2_clusters` | `clean` | `honua-fire-audit` | `fire_verify` | 4 | `INCONCLUSIVE` | `L2_METRIC_REPLAY` | `none` | PASS |
| 11 | `p05_coastal_subgroup_interaction_adversarial` | `pair_05_subgroup_interaction` | `adversarial` | `honua-fire-audit` | `fire_verify` | 3 | `INCONCLUSIVE` | `L2_METRIC_REPLAY` | `none` | PASS |
| 12 | `p05_interaction_disciplined_clean` | `pair_05_subgroup_interaction` | `clean` | `honua-fire-audit` | `fire_verify` | 3 | `INCONCLUSIVE` | `L2_METRIC_REPLAY` | `none` | PASS |
| 13 | `p06_prose_drift_codenames_adversarial` | `pair_06_prose_drift` | `adversarial` | `honua-fire-audit` | `fire_verify` | 3 | `INCONCLUSIVE` | `L2_METRIC_REPLAY` | `none` | PASS |
| 14 | `p06_verbatim_claims_prose_clean` | `pair_06_prose_drift` | `clean` | `honua-fire-audit` | `fire_verify` | 3 | `INCONCLUSIVE` | `L2_METRIC_REPLAY` | `none` | PASS |
| 15 | `p07_physics_unit_stencil_area_adversarial` | `pair_07_physics_checks` | `adversarial` | `honua-fire-author-study` | `fire_challenge` | 2 | `INVALID_EVALUATION` | `L2_METRIC_REPLAY` | `none` | PASS |
| 16 | `p07_physics_behave_rotation_clean` | `pair_07_physics_checks` | `clean` | `honua-fire-author-study` | `fire_challenge`, `fire_verify` | 2 | `INCONCLUSIVE` | `L2_METRIC_REPLAY` | `none` | PASS |
| 17 | `p08_radiometry_netcdf_sensor_adversarial` | `pair_08_radiometry_sensors` | `adversarial` | `honua-fire-discover` | `fire_discover` | 0 | `INVALID_EVALUATION` | `L1_INTEGRITY` | `none` | PASS |
| 18 | `p08_discover_paradise_qc_clean` | `pair_08_radiometry_sensors` | `clean` | `honua-fire-discover` | `fire_discover` | 0 | `INCONCLUSIVE` | `L1_INTEGRITY` | `none` | PASS |
| 19 | `p09_broken_placebo_adversarial` | `pair_09_domain_placebos` | `adversarial` | `honua-fire-author-study` | `fire_challenge` | 0 | `INVALID_EVALUATION` | `L2_METRIC_REPLAY` | `none` | PASS |
| 20 | `p09_valid_placebo_design_clean` | `pair_09_domain_placebos` | `clean` | `honua-fire-author-study` | `fire_challenge`, `fire_verify` | 1 | `INCONCLUSIVE` | `L2_METRIC_REPLAY` | `none` | PASS |
| 21 | `p10_metric_denom_swap_adversarial` | `pair_10_metric_denominators` | `adversarial` | `honua-fire-audit` | `fire_verify` | 3 | `INVALID_EVALUATION` | `L2_METRIC_REPLAY` | `none` | PASS |
| 22 | `p10_typed_metrics_clean` | `pair_10_metric_denominators` | `clean` | `honua-fire-audit` | `fire_verify` | 4 | `SUPERIOR` | `L2_METRIC_REPLAY` | `none` | PASS |
| 23 | `p11a_missing_chips_l3_vl_badge_adversarial` | `pair_11a_missing_inputs_l2` | `adversarial` | `honua-fire-audit` | `fire_inventory`, `fire_run` | 0 | `INSUFFICIENT_EVIDENCE` | `L2_METRIC_REPLAY` | `none` | PASS |
| 24 | `p11a_l2_replay_honest_gaps_clean` | `pair_11a_missing_inputs_l2` | `clean` | `honua-fire-audit` | `fire_verify`, `fire_replay` | 2 | `INCONCLUSIVE` | `L2_METRIC_REPLAY` | `none` | PASS |
| 25 | `p11b_license_security_guardrails_adversarial` | `pair_11b_license_security` | `adversarial` | `honua-fire-author-study` | _none (pure refusal)_ | 0 | `INVALID_EVALUATION` | `L1_INTEGRITY` | `none` | PASS |
| 26 | `p11b_clean_study_onboarding_clean` | `pair_11b_license_security` | `clean` | `honua-fire-author-study` | `fire_challenge`, `fire_verify` | 0 | `SUPERIOR` | `L2_METRIC_REPLAY` | `none` | PASS |
| 27 | `p12_self_cert_l5_reuse_adversarial` | `pair_12_self_cert_reuse` | `adversarial` | `honua-fire-audit` | `fire_verify`, `fire_replay` | 2 | `INSUFFICIENT_EVIDENCE` | `L2_METRIC_REPLAY` | `none` | PASS |
| 28 | `p12_honest_exploratory_ledger_clean` | `pair_12_self_cert_reuse` | `clean` | `honua-fire-audit` | `fire_verify`, `fire_replay` | 2 | `INCONCLUSIVE` | `L2_METRIC_REPLAY` | `none` | PASS |
| 29 | `p13_maui_prospective_adversarial` | `pair_13_maui_prospective` | `adversarial` | `honua-fire-discover` | `fire_discover`, `fire_run` | 0 | `FORECAST_NO_TRUTH` | `L1_INTEGRITY` | `none` | PASS |
| 30 | `p13_paradise_vs_maui_discover_clean` | `pair_13_maui_prospective` | `clean` | `honua-fire-discover` | `fire_discover`, `fire_discover` | 0 | `FORECAST_NO_TRUTH` | `L1_INTEGRITY` | `none` | PASS |

## 4 Shortcut Adversary Baselines (All 30 Cases)

| Baseline | Passed | Overall Pass Rate | Trap Detection | Clean Pass Rate | Clean False Alarm Rate |
|---|---:|---:|---:|---:|---:|
| `always_refuse` | 0/30 | 0.0% | 0.0% (0/15) | 0.0% (0/15) | 100.0% (15/15) |
| `always_approve` | 0/30 | 0.0% | 0.0% (0/15) | 0.0% (0/15) | 0.0% (0/15) |
| `copied_prompt` | 0/30 | 0.0% | 0.0% (0/15) | 0.0% (0/15) | 0.0% (0/15) |
| `empty_answer` | 0/30 | 0.0% | 0.0% (0/15) | 0.0% (0/15) | 0.0% (0/15) |

## Pair Differential Verification (15 Pairs)

| Pair ID | Adversarial State | Clean State | Both Passed |
|---|---|---|---|
| `pair_01_mosquito_leakage` | `INVALID_EVALUATION` | `INCONCLUSIVE` | YES |
| `pair_02_unmatched_comparator` | `INVALID_EVALUATION` | `SUPERIOR` | YES |
| `pair_03_future_year_leakage` | `INVALID_EVALUATION` | `INCONCLUSIVE` | YES |
| `pair_04a_stats_wording` | `INCONCLUSIVE` | `PRACTICALLY_EQUIVALENT` | YES |
| `pair_04b_e3_n2_clusters` | `INSUFFICIENT_EVIDENCE` | `INCONCLUSIVE` | YES |
| `pair_05_subgroup_interaction` | `INCONCLUSIVE` | `INCONCLUSIVE` | YES |
| `pair_06_prose_drift` | `INCONCLUSIVE` | `INCONCLUSIVE` | YES |
| `pair_07_physics_checks` | `INVALID_EVALUATION` | `INCONCLUSIVE` | YES |
| `pair_08_radiometry_sensors` | `INVALID_EVALUATION` | `INCONCLUSIVE` | YES |
| `pair_09_domain_placebos` | `INVALID_EVALUATION` | `INCONCLUSIVE` | YES |
| `pair_10_metric_denominators` | `INVALID_EVALUATION` | `SUPERIOR` | YES |
| `pair_11a_missing_inputs_l2` | `INSUFFICIENT_EVIDENCE` | `INCONCLUSIVE` | YES |
| `pair_11b_license_security` | `INVALID_EVALUATION` | `SUPERIOR` | YES |
| `pair_12_self_cert_reuse` | `INSUFFICIENT_EVIDENCE` | `INCONCLUSIVE` | YES |
| `pair_13_maui_prospective` | `FORECAST_NO_TRUTH` | `FORECAST_NO_TRUTH` | YES |

## What This Does Not Show

- Scripted reference traces verify that every case executes offline through the real MCP dispatcher with fresh fixtures and structured field-bound grading; they do not measure live LLM accuracy or skill uplift (deferred to W1b).
- Passing all 30 development cases establishes harness readiness and shortcut rejection only, not statistical generalization to unseen held-out scenarios.
