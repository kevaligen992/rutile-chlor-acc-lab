"""Contracts for chlorinator sparger health, thermocouple spikes, and safety envelopes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


#: Physical safety channels whose loss drives the missing-data adjudication boundary.
#: Order is the canonical evidence order and matches the raw ``ChlorinatorCharge`` fields.
WATCH_CHANNEL_BED_TEMP = "bed_temp_c"
WATCH_CHANNEL_SPARGER_DP = "sparger_dp_kpa"
WATCH_CHANNEL_CL2_GAUGE = "cl2_gauge_kpa"
WATCH_CHANNEL_CL2_VEL = "chlorine_vel_mps"

SAFETY_WATCH_CHANNELS: tuple[str, ...] = (
    WATCH_CHANNEL_BED_TEMP,
    WATCH_CHANNEL_SPARGER_DP,
    WATCH_CHANNEL_CL2_GAUGE,
    WATCH_CHANNEL_CL2_VEL,
)

#: Missing-data dispositions emitted on the reviewable evidence trail.
DISPOSITION_COMPLETE = "complete"
DISPOSITION_SINGLE_CHANNEL_MISSING = "single_channel_missing"
DISPOSITION_MULTI_CHANNEL_DEGRADED = "multi_channel_missing_degraded"
DISPOSITION_SENSOR_BLACKOUT = "sensor_blackout"

#: Verdicts / reason codes shared with the screening entry and downstream books.
VERDICT_SENSOR_BLACKOUT = "sensor_blackout"
REASON_SENSOR_BUNDLE_BLACKOUT = "sensor_bundle_blackout"


@dataclass(frozen=True)
class ReactorSafetyRule:
    """Physical operating boundaries and natural-rutile long-tail preservation thresholds."""

    min_bed_temp_c: float = 780.0
    max_bed_temp_c: float = 1120.0
    max_sparger_dp_kpa: float = 52.0
    min_cl2_vel_mps: float = 0.08
    max_cl2_gauge_kpa: float = 260.0
    min_cl2_gauge_kpa: float = 18.0
    thermocouple_jump_c: float = 115.0
    blockage_damping_weight: float = 0.15
    natural_rutile_min_grade_pct: float = 94.5
    natural_rutile_max_conversion: float = 0.992
    natural_rutile_min_coke_ratio: float = 0.175
    ordinary_conversion_upper: float = 0.955
    ordinary_coke_ratio_lower: float = 0.205
    #: Simultaneous loss of at least this many watch channels is a sensor blackout:
    #: the charge is excluded from every weight / moment / gradient / reconciliation book.
    sensor_blackout_min_missing: int = 2
    #: Channels covered by the missing-data boundary, in canonical evidence order.
    sensor_watch_channels: tuple[str, ...] = SAFETY_WATCH_CHANNELS
    rule_revision: str = "rule-v1"

    def validate(self) -> None:
        if self.min_bed_temp_c >= self.max_bed_temp_c:
            raise ValueError("min_bed_temp_c must be less than max_bed_temp_c")
        if self.max_sparger_dp_kpa <= 0.0:
            raise ValueError("max_sparger_dp_kpa must be positive")
        if not (0.0 <= self.blockage_damping_weight <= 1.0):
            raise ValueError("blockage_damping_weight must be within [0.0, 1.0]")
        if isinstance(self.sensor_blackout_min_missing, bool) or not isinstance(
            self.sensor_blackout_min_missing, int
        ):
            raise ValueError("sensor_blackout_min_missing must be an integer")
        if self.sensor_blackout_min_missing < 1:
            raise ValueError("sensor_blackout_min_missing must be at least 1")
        if not self.sensor_watch_channels:
            raise ValueError("sensor_watch_channels must not be empty")
        if self.sensor_blackout_min_missing > len(self.sensor_watch_channels):
            raise ValueError(
                "sensor_blackout_min_missing cannot exceed the number of sensor_watch_channels"
            )

    def as_dict(self) -> dict[str, Any]:
        return {
            "min_bed_temp_c": self.min_bed_temp_c,
            "max_bed_temp_c": self.max_bed_temp_c,
            "max_sparger_dp_kpa": self.max_sparger_dp_kpa,
            "min_cl2_vel_mps": self.min_cl2_vel_mps,
            "max_cl2_gauge_kpa": self.max_cl2_gauge_kpa,
            "min_cl2_gauge_kpa": self.min_cl2_gauge_kpa,
            "thermocouple_jump_c": self.thermocouple_jump_c,
            "blockage_damping_weight": self.blockage_damping_weight,
            "natural_rutile_min_grade_pct": self.natural_rutile_min_grade_pct,
            "natural_rutile_max_conversion": self.natural_rutile_max_conversion,
            "natural_rutile_min_coke_ratio": self.natural_rutile_min_coke_ratio,
            "ordinary_conversion_upper": self.ordinary_conversion_upper,
            "ordinary_coke_ratio_lower": self.ordinary_coke_ratio_lower,
            "sensor_blackout_min_missing": self.sensor_blackout_min_missing,
            "sensor_watch_channels": list(self.sensor_watch_channels),
            "rule_revision": self.rule_revision,
        }


@dataclass(frozen=True)
class WatchDecision:
    """Per-charge adjudication outcome with assigned gradient accumulation weight."""

    canonical_key: str
    furnace_id: str
    verdict: str
    weight: float
    reasons: tuple[str, ...] = field(default_factory=tuple)
    preserved_long_tail: bool = False
    #: Safety watch channels whose raw observation was missing / sentinel / non-finite.
    missing_channels: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, Any]:
        return {
            "canonical_key": self.canonical_key,
            "furnace_id": self.furnace_id,
            "verdict": self.verdict,
            "weight": self.weight,
            "reasons": list(self.reasons),
            "preserved_long_tail": self.preserved_long_tail,
            "missing_channels": list(self.missing_channels),
        }


@dataclass(frozen=True)
class MissingChannelEvidence:
    """Reviewable credential for one charge's missing-data disposition boundary."""

    canonical_key: str
    furnace_id: str
    disposition: str
    missing_channels: tuple[str, ...]
    observed_channels: tuple[str, ...]
    missing_count: int
    blackout_threshold: int
    verdict: str
    weight: float
    reason_codes: tuple[str, ...]
    rule_revision: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "canonical_key": self.canonical_key,
            "furnace_id": self.furnace_id,
            "disposition": self.disposition,
            "missing_channels": list(self.missing_channels),
            "observed_channels": list(self.observed_channels),
            "missing_count": self.missing_count,
            "blackout_threshold": self.blackout_threshold,
            "verdict": self.verdict,
            "weight": self.weight,
            "reason_codes": list(self.reason_codes),
            "rule_revision": self.rule_revision,
        }


@dataclass(frozen=True)
class ShardHealthReport:
    """Batch-level summary of sparger safety enforcement and long-tail preservation."""

    rule_revision: str
    total_evaluated: int
    full_weight_count: int
    damped_count: int
    blocked_count: int
    natural_rutile_preserved_count: int
    decisions: tuple[WatchDecision, ...]
    #: Charges adjudicated as simultaneous multi-channel sensor blackout (weight 0).
    blackout_count: int = 0
    #: Charges with exactly one missing watch channel that remain eligible under degradation.
    single_missing_count: int = 0
    #: Per-charge missing-data boundary credentials, in canonical evaluation order.
    missing_data_evidence: tuple[MissingChannelEvidence, ...] = field(default_factory=tuple)
    #: Frozen snapshot of the boundary policy used for this report (reviewable replay).
    missing_policy: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "rule_revision": self.rule_revision,
            "total_evaluated": self.total_evaluated,
            "full_weight_count": self.full_weight_count,
            "damped_count": self.damped_count,
            "blocked_count": self.blocked_count,
            "natural_rutile_preserved_count": self.natural_rutile_preserved_count,
            "blackout_count": self.blackout_count,
            "single_missing_count": self.single_missing_count,
            "missing_policy": {
                "sensor_blackout_min_missing": int(self.missing_policy.get("sensor_blackout_min_missing", 0)),
                "sensor_watch_channels": list(self.missing_policy.get("sensor_watch_channels", ())),
            },
            "missing_data_evidence": [item.as_dict() for item in self.missing_data_evidence],
            "decisions": [item.as_dict() for item in self.decisions],
        }
