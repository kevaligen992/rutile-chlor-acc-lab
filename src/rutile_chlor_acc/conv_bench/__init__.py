"""Conversion residual reconciliation, five-mode parity verifier, and O(N) performance benchmark."""

from .contracts import (
    FaultReplayOutcome, FiveModeParityReport, ModeSnapshot, PerfBenchReport, ResidualAudit,
    WeightReconciliation,
)
from .service import (
    audit_conversion_residuals, generate_synthetic_charges,
    reconcile_weight_accounting, run_fault_replay_suite, run_missing_sensor_boundary_checks,
    run_throughput_benchmark, verify_five_mode_parity,
)

__all__ = [
    "FaultReplayOutcome", "FiveModeParityReport", "ModeSnapshot", "PerfBenchReport", "ResidualAudit",
    "WeightReconciliation",
    "audit_conversion_residuals", "generate_synthetic_charges",
    "reconcile_weight_accounting", "run_fault_replay_suite",
    "run_missing_sensor_boundary_checks", "run_throughput_benchmark", "verify_five_mode_parity",
]
