"""Sparger blockage, thermocouple spike interception, and high-grade natural rutile preservation."""

from .contracts import (
    SAFETY_WATCH_CHANNELS,
    MissingChannelEvidence,
    ReactorSafetyRule,
    ShardHealthReport,
    WatchDecision,
)
from .service import (
    adjudicate_charge,
    evaluate_charge_batch,
    load_safety_rule_from_file,
    merge_rule_patch,
    resolve_watch_channels,
    weights_map_from_report,
)

__all__ = [
    "SAFETY_WATCH_CHANNELS",
    "MissingChannelEvidence",
    "ReactorSafetyRule",
    "ShardHealthReport",
    "WatchDecision",
    "adjudicate_charge",
    "evaluate_charge_batch",
    "load_safety_rule_from_file",
    "merge_rule_patch",
    "resolve_watch_channels",
    "weights_map_from_report",
]
