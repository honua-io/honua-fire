"""Strongly typed wildfire evaluation metrics, paired cluster bootstrap, and claim rules."""

from honua_fire.metrics.typed_metrics import (
    BinaryConfusionMetrics,
    ClaimDecision,
    MetricKind,
    PairedClusterBootstrapResult,
    TriageDecisionMetrics,
    TypedRate,
    assert_metric_kind,
    compute_binary_confusion_metrics,
    compute_triage_metrics,
    evaluate_claim_decision,
    kish_effective_sample_size,
    make_typed_rate,
    paired_cluster_bootstrap_equal,
    paired_cluster_bootstrap_pooled,
)

__all__ = [
    "BinaryConfusionMetrics",
    "ClaimDecision",
    "MetricKind",
    "PairedClusterBootstrapResult",
    "TriageDecisionMetrics",
    "TypedRate",
    "assert_metric_kind",
    "compute_binary_confusion_metrics",
    "compute_triage_metrics",
    "evaluate_claim_decision",
    "kish_effective_sample_size",
    "make_typed_rate",
    "paired_cluster_bootstrap_equal",
    "paired_cluster_bootstrap_pooled",
]
