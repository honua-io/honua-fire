"""Validation checks for honua-fire (G4 label-leakage canary and companion checks)."""

from honua_fire.checks.leakage_canary import (
    LeakageCanaryResult,
    StageDiff,
    StageTrace,
    hash_array_canonical,
    hash_mapping_canonical,
    run_leakage_canary,
    run_leakage_canary_with_trace,
)

__all__ = [
    "LeakageCanaryResult",
    "StageDiff",
    "StageTrace",
    "hash_array_canonical",
    "hash_mapping_canonical",
    "run_leakage_canary",
    "run_leakage_canary_with_trace",
]
