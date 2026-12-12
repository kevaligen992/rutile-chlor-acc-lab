"""Service routines for sparger anomaly adjudication and natural-rutile long-tail protection.

Missing-data boundary (see ``config/reactor_rules.json`` -> ``sparger_safety``):

* A watch channel is absent when its raw reading is ``None`` / non-finite / a configured
  sentinel; absent channels are never replaced by nominal imputations inside screening.
* Exactly one absent watch channel is handled as *missing*: the physical check that
  depends on it is skipped (in particular no thermocouple jump is fabricated from an
  imputed bed temperature), while all observable channels are still adjudicated and the
  charge keeps its weight when no observable fault is found.
* At least ``sensor_blackout_min_missing`` (default 2) simultaneous watch channels are
  adjudicated as ``sensor_blackout`` with weight ``0.0``. Such charges never enter the
  weight map, fixed-point fold, gradient buffer, checkpoint weight totals, or residual
  reconciliation; a ``MissingChannelEvidence`` credential is emitted for every charge.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from rutile_chlor_acc.coke_normalize.contracts import FEATURE_ORDER, NormalizedCharge

from .contracts import (
    REASON_SENSOR_BUNDLE_BLACKOUT,
    VERDICT_SENSOR_BLACKOUT,
    WATCH_CHANNEL_BED_TEMP,
    WATCH_CHANNEL_CL2_GAUGE,
    WATCH_CHANNEL_CL2_VEL,
    WATCH_CHANNEL_SPARGER_DP,
    DISPOSITION_COMPLETE,
    DISPOSITION_MULTI_CHANNEL_DEGRADED,
    DISPOSITION_SENSOR_BLACKOUT,
    DISPOSITION_SINGLE_CHANNEL_MISSING,
    MissingChannelEvidence,
    ReactorSafetyRule,
    ShardHealthReport,
    WatchDecision,
)

#: NormalizedCharge raw attribute backing each canonical watch channel.
_WATCH_RAW_ATTR: Mapping[str, str] = {
    "bed_temp_c": "raw_bed_temp_c",
    "sparger_dp_kpa": "raw_sparger_dp_kpa",
    "cl2_gauge_kpa": "raw_cl2_gauge_kpa",
    "chlorine_vel_mps": "raw_cl2_vel_mps",
}

#: Feature-order index of watch channels represented in ``NormalizedCharge.missing_flags``.
_WATCH_FEATURE_INDEX: Mapping[str, int] = {
    name: idx for idx, name in enumerate(FEATURE_ORDER) if name in _WATCH_RAW_ATTR
}


def load_safety_rule_from_file(path: str | Path) -> ReactorSafetyRule:
    """Load sparger safety boundary rules from reactor_rules.json."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    sec = payload.get("sparger_safety", payload)
    rule = merge_rule_patch(ReactorSafetyRule(), sec, next_revision=str(sec.get("rule_revision", "rule-v1")))
    return rule


def merge_rule_patch(
    base: ReactorSafetyRule,
    patch: Mapping[str, Any],
    next_revision: str | None = None,
) -> ReactorSafetyRule:
    """Create an updated ReactorSafetyRule from partial configuration overrides."""
    channels_patch = patch.get("sensor_watch_channels", base.sensor_watch_channels)
    if channels_patch is None:
        channels = tuple(base.sensor_watch_channels)
    else:
        channels = tuple(str(item) for item in channels_patch)
    blackout_min = patch.get("sensor_blackout_min_missing", base.sensor_blackout_min_missing)
    merged = ReactorSafetyRule(
        min_bed_temp_c=float(patch.get("min_bed_temp_c", base.min_bed_temp_c)),
        max_bed_temp_c=float(patch.get("max_bed_temp_c", base.max_bed_temp_c)),
        max_sparger_dp_kpa=float(patch.get("max_sparger_dp_kpa", base.max_sparger_dp_kpa)),
        min_cl2_vel_mps=float(patch.get("min_cl2_vel_mps", base.min_cl2_vel_mps)),
        max_cl2_gauge_kpa=float(patch.get("max_cl2_gauge_kpa", base.max_cl2_gauge_kpa)),
        min_cl2_gauge_kpa=float(patch.get("min_cl2_gauge_kpa", base.min_cl2_gauge_kpa)),
        thermocouple_jump_c=float(patch.get("thermocouple_jump_c", base.thermocouple_jump_c)),
        blockage_damping_weight=float(patch.get("blockage_damping_weight", base.blockage_damping_weight)),
        natural_rutile_min_grade_pct=float(patch.get("natural_rutile_min_grade_pct", base.natural_rutile_min_grade_pct)),
        natural_rutile_max_conversion=float(patch.get("natural_rutile_max_conversion", base.natural_rutile_max_conversion)),
        natural_rutile_min_coke_ratio=float(patch.get("natural_rutile_min_coke_ratio", base.natural_rutile_min_coke_ratio)),
        ordinary_conversion_upper=float(patch.get("ordinary_conversion_upper", base.ordinary_conversion_upper)),
        ordinary_coke_ratio_lower=float(patch.get("ordinary_coke_ratio_lower", base.ordinary_coke_ratio_lower)),
        sensor_blackout_min_missing=int(blackout_min),
        sensor_watch_channels=channels,
        rule_revision=next_revision or str(patch.get("rule_revision", base.rule_revision)),
    )
    merged.validate()
    return merged


def _finite_optional(value: Any) -> float | None:
    """Coerce a raw value to a finite float, returning ``None`` for missing/non-finite."""
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def resolve_watch_channels(
    charge: NormalizedCharge, rule: ReactorSafetyRule
) -> tuple[tuple[str, ...], dict[str, float]]:
    """Resolve absent watch channels and their observed finite values.

    The normalization layer declares sentinel/missing channels in
    ``charge.sensor_missing`` (and, for the six feature axes, in
    ``charge.missing_flags``); hand-built contracts may instead carry ``None``
    or non-finite raw fields. All sources are honored so adjudication never
    trusts an imputed placeholder.
    """
    declared_missing = set(charge.sensor_missing)
    for channel, flag_idx in _WATCH_FEATURE_INDEX.items():
        flags = charge.missing_flags
        if flag_idx < len(flags) and bool(flags[flag_idx]):
            declared_missing.add(channel)
    missing: list[str] = []
    present: dict[str, float] = {}
    for channel in rule.sensor_watch_channels:
        attr = _WATCH_RAW_ATTR.get(channel)
        raw_value = getattr(charge, attr, None) if attr is not None else None
        value = _finite_optional(raw_value)
        if channel in declared_missing or value is None:
            missing.append(channel)
        else:
            present[channel] = value
    return tuple(missing), present


def _is_verified_natural_rutile_long_tail(charge: NormalizedCharge, rule: ReactorSafetyRule) -> bool:
    """Detect legitimate high-grade natural rutile regime outside synthetic-rutile IQR."""
    grade = _finite_optional(charge.raw_tio2_grade_pct)
    coke_ratio = _finite_optional(charge.raw_coke_ratio)
    if grade is None or coke_ratio is None:
        # Missing assay/ratio evidence cannot verify the long-tail exemption.
        return False
    if grade < rule.natural_rutile_min_grade_pct:
        return False
    high_yield = rule.ordinary_conversion_upper < charge.target_conversion <= rule.natural_rutile_max_conversion
    low_coke = rule.natural_rutile_min_coke_ratio <= coke_ratio < rule.ordinary_coke_ratio_lower
    return high_yield or low_coke


def adjudicate_charge(charge: NormalizedCharge, rule: ReactorSafetyRule) -> WatchDecision:
    """Assign an accumulation weight to one normalized charge under physical safety rules."""
    if not charge.active_mask:
        return WatchDecision(charge.canonical_key, charge.furnace_id, "masked_inactive", 0.0, ("inactive_slot",), False)

    missing_channels, observed = resolve_watch_channels(charge, rule)
    blackout_threshold = int(rule.sensor_blackout_min_missing)
    is_sensor_blackout = len(missing_channels) >= blackout_threshold
    missing_codes = tuple(f"missing_channel:{channel}" for channel in missing_channels)

    hard_faults: list[str] = []
    damping_flags: list[str] = []

    # Bed temperature envelope and thermocouple jump are evaluated only when the
    # current bed reading is actually observed. A missing current temperature must
    # never be compared against a nominal imputation (which would fabricate a jump).
    bed_temp = observed.get(WATCH_CHANNEL_BED_TEMP)
    if bed_temp is not None:
        if bed_temp < rule.min_bed_temp_c or bed_temp > rule.max_bed_temp_c:
            hard_faults.append("bed_temp_out_of_bounds")
        prev_temp = _finite_optional(charge.prev_bed_temp_c)
        if prev_temp is not None and abs(bed_temp - prev_temp) >= rule.thermocouple_jump_c:
            hard_faults.append("thermocouple_spike")

    sparger_dp = observed.get(WATCH_CHANNEL_SPARGER_DP)
    if sparger_dp is not None:
        if sparger_dp > rule.max_sparger_dp_kpa:
            hard_faults.append("sparger_severe_blockage")
        elif sparger_dp > rule.max_sparger_dp_kpa * 0.85:
            damping_flags.append("sparger_partial_fouling")

    cl2_vel = observed.get(WATCH_CHANNEL_CL2_VEL)
    if cl2_vel is not None and cl2_vel < rule.min_cl2_vel_mps:
        hard_faults.append("fluidization_stall")

    cl2_gauge = observed.get(WATCH_CHANNEL_CL2_GAUGE)
    if cl2_gauge is not None and (cl2_gauge < rule.min_cl2_gauge_kpa or cl2_gauge > rule.max_cl2_gauge_kpa):
        hard_faults.append("cl2_pressure_violation")

    # Boundary rule: a bundle of simultaneously dark channels means the charge is
    # blind to the safety screen and is excluded from weight accounting entirely.
    if is_sensor_blackout:
        reasons = (REASON_SENSOR_BUNDLE_BLACKOUT, *missing_codes, *tuple(hard_faults))
        return WatchDecision(
            charge.canonical_key, charge.furnace_id, VERDICT_SENSOR_BLACKOUT, 0.0,
            reasons, False, missing_channels,
        )

    if hard_faults:
        return WatchDecision(
            charge.canonical_key, charge.furnace_id, "blocked_fault", 0.0,
            tuple(hard_faults), False, missing_channels,
        )
    if damping_flags:
        return WatchDecision(
            charge.canonical_key, charge.furnace_id, "damped_sparger", rule.blockage_damping_weight,
            tuple(damping_flags), False, missing_channels,
        )
    if _is_verified_natural_rutile_long_tail(charge, rule):
        return WatchDecision(
            charge.canonical_key, charge.furnace_id, "natural_rutile_preserved", 1.0,
            ("high_grade_natural_rutile_regime",), True, missing_channels,
        )
    if charge.target_conversion > rule.natural_rutile_max_conversion or charge.target_conversion < 0.05:
        return WatchDecision(
            charge.canonical_key, charge.furnace_id, "blocked_fault", 0.0,
            ("conversion_physical_bound_violation",), False, missing_channels,
        )
    grade = _finite_optional(charge.raw_tio2_grade_pct)
    if (
        charge.target_conversion > rule.ordinary_conversion_upper
        and grade is not None
        and grade < rule.natural_rutile_min_grade_pct
    ):
        return WatchDecision(
            charge.canonical_key, charge.furnace_id, "damped_outlier", rule.blockage_damping_weight,
            ("low_grade_conversion_anomaly",), False, missing_channels,
        )
    # Zero or one missing channel: every observable check passed. The single
    # absent channel is recorded as evidence but does not discard the sample.
    return WatchDecision(
        charge.canonical_key, charge.furnace_id, "healthy", 1.0, (), False, missing_channels,
    )


def _build_missing_evidence(
    charge: NormalizedCharge, decision: WatchDecision, rule: ReactorSafetyRule
) -> MissingChannelEvidence:
    """Construct the reviewable missing-data credential for one active charge."""
    missing = decision.missing_channels
    threshold = int(rule.sensor_blackout_min_missing)
    if decision.verdict == VERDICT_SENSOR_BLACKOUT or len(missing) >= threshold:
        disposition = DISPOSITION_SENSOR_BLACKOUT
    elif len(missing) == 1:
        disposition = DISPOSITION_SINGLE_CHANNEL_MISSING
    elif len(missing) > 1:
        disposition = DISPOSITION_MULTI_CHANNEL_DEGRADED
    else:
        disposition = DISPOSITION_COMPLETE
    observed = tuple(channel for channel in rule.sensor_watch_channels if channel not in missing)
    return MissingChannelEvidence(
        canonical_key=charge.canonical_key,
        furnace_id=charge.furnace_id,
        disposition=disposition,
        missing_channels=missing,
        observed_channels=observed,
        missing_count=len(missing),
        blackout_threshold=threshold,
        verdict=decision.verdict,
        weight=decision.weight,
        reason_codes=decision.reasons,
        rule_revision=rule.rule_revision,
    )


def evaluate_charge_batch(charges: Sequence[NormalizedCharge], rule: ReactorSafetyRule) -> ShardHealthReport:
    """Evaluate sparger health across a batch in canonical order."""
    rule.validate()
    decisions: list[WatchDecision] = []
    evidence: list[MissingChannelEvidence] = []
    full_cnt = damped_cnt = blocked_cnt = preserved_cnt = blackout_cnt = single_missing_cnt = 0

    for item in sorted(charges, key=lambda elem: elem.sort_tuple):
        decision = adjudicate_charge(item, rule)
        decisions.append(decision)
        if not item.active_mask:
            continue
        if decision.weight == 0.0:
            blocked_cnt += 1
        elif decision.weight < 1.0:
            damped_cnt += 1
        else:
            full_cnt += 1
        if decision.preserved_long_tail:
            preserved_cnt += 1

        credential = _build_missing_evidence(item, decision, rule)
        evidence.append(credential)
        if credential.disposition == DISPOSITION_SENSOR_BLACKOUT:
            blackout_cnt += 1
        elif credential.disposition == DISPOSITION_SINGLE_CHANNEL_MISSING:
            single_missing_cnt += 1

    return ShardHealthReport(
        rule_revision=rule.rule_revision,
        total_evaluated=sum(1 for item in charges if item.active_mask),
        full_weight_count=full_cnt,
        damped_count=damped_cnt,
        blocked_count=blocked_cnt,
        natural_rutile_preserved_count=preserved_cnt,
        decisions=tuple(decisions),
        blackout_count=blackout_cnt,
        single_missing_count=single_missing_cnt,
        missing_data_evidence=tuple(evidence),
        missing_policy={
            "sensor_blackout_min_missing": int(rule.sensor_blackout_min_missing),
            "sensor_watch_channels": tuple(rule.sensor_watch_channels),
        },
    )


def weights_map_from_report(report: ShardHealthReport) -> dict[str, float]:
    """Extract canonical_key -> accumulation weight lookup from a health report."""
    return {item.canonical_key: item.weight for item in report.decisions}
