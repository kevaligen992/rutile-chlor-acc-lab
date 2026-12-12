"""Contracts for conversion residual auditing, five-mode parity verification, and benchmarks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ResidualAudit:
    """Pre-step and post-step weighted TiCl4 conversion residual reconciliation."""

    active_count: int
    total_weight: float
    pre_mae: float
    post_mae: float
    pre_rmse: float
    post_rmse: float
    pre_mean_residual: float
    post_mean_residual: float
    rmse_delta: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "active_count": self.active_count, "total_weight": self.total_weight,
            "pre_mae": self.pre_mae, "post_mae": self.post_mae,
            "pre_rmse": self.pre_rmse, "post_rmse": self.post_rmse,
            "pre_mean_residual": self.pre_mean_residual,
            "post_mean_residual": self.post_mean_residual, "rmse_delta": self.rmse_delta,
        }


@dataclass(frozen=True)
class ModeSnapshot:
    """Captured model and moment digest for one execution mode."""

    mode_name: str
    model_digest: str
    fold_digest: str
    weights: tuple[float, ...]
    bias: float
    target_mean: float
    target_variance: float
    active_count: int


@dataclass(frozen=True)
class FiveModeParityReport:
    """Equivalence check across single, micro-batch, merged, shuffled, and sharded modes."""

    parity_passed: bool
    all_digests_identical: bool
    max_weight_diff: float
    max_bias_diff: float
    max_moment_mean_diff: float
    max_moment_var_diff: float
    tolerance: float
    modes: tuple[ModeSnapshot, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "parity_passed": self.parity_passed, "all_digests_identical": self.all_digests_identical,
            "max_weight_diff": self.max_weight_diff, "max_bias_diff": self.max_bias_diff,
            "max_moment_mean_diff": self.max_moment_mean_diff, "max_moment_var_diff": self.max_moment_var_diff,
            "tolerance": self.tolerance,
            "modes": [
                {"mode_name": m.mode_name, "model_digest": m.model_digest, "fold_digest": m.fold_digest,
                 "active_count": m.active_count, "bias": m.bias}
                for m in self.modes
            ],
        }


@dataclass(frozen=True)
class PerfBenchReport:
    """O(N) throughput, P95 latency, and tracemalloc memory telemetry."""

    charges_processed: int
    slice_size: int
    slice_count: int
    total_ms: float
    throughput_charges_per_sec: float
    p95_ms: float
    peak_kb: float
    parity_passed: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "charges_processed": self.charges_processed, "slice_size": self.slice_size,
            "slice_count": self.slice_count, "total_ms": round(self.total_ms, 3),
            "throughput_charges_per_sec": round(self.throughput_charges_per_sec, 2),
            "p95_ms": round(self.p95_ms, 4), "peak_kb": round(self.peak_kb, 2),
            "parity_passed": self.parity_passed,
        }


@dataclass(frozen=True)
class FaultReplayOutcome:
    """Outcome of a single deterministic fault-replay scenario."""

    scenario: str
    passed: bool
    details: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {"scenario": self.scenario, "passed": self.passed, "details": self.details}


@dataclass(frozen=True)
class WeightReconciliation:
    """Cross-book proof that screening weights, fold moments, gradients, and residuals agree.

    The reconciliation closes four independent books for one alignment call:

    1. ``ShardHealthReport.decisions`` weights vs the canonical-key weight map;
    2. the exact ``10^9`` fixed-point weight integer accumulated by ``reactor_fold``;
    3. the weighted residual audit totals (which consume the same weight map);
    4. the micro-batch gradient buffer vs a one-shot whole-batch accumulation, plus
       recipe-version reset closure (discarded segment weights + final buffer weight
       equal the screened weight total after a version cutover).
    """

    decision_weight_sum: float
    wmap_weight_sum: float
    fold_active_count: int
    fold_weight_sum: float
    fold_weight_fp: int
    quantized_decision_weight_fp: int
    residual_active_count: int
    residual_weight_sum: float
    advance_active_count: int
    advance_weight_sum: float
    reset_discarded_weight_sum: float
    micro_whole_buffer_match: bool | None
    screening_books_consistent: bool
    version_reset_closure_consistent: bool
    weight_totals_consistent: bool
    tolerance: float
    notes: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, Any]:
        return {
            "decision_weight_sum": round(self.decision_weight_sum, 12),
            "wmap_weight_sum": round(self.wmap_weight_sum, 12),
            "fold_active_count": self.fold_active_count,
            "fold_weight_sum": round(self.fold_weight_sum, 12),
            "fold_weight_fp": self.fold_weight_fp,
            "quantized_decision_weight_fp": self.quantized_decision_weight_fp,
            "residual_active_count": self.residual_active_count,
            "residual_weight_sum": round(self.residual_weight_sum, 12),
            "advance_active_count": self.advance_active_count,
            "advance_weight_sum": round(self.advance_weight_sum, 12),
            "reset_discarded_weight_sum": round(self.reset_discarded_weight_sum, 12),
            "micro_whole_buffer_match": self.micro_whole_buffer_match,
            "screening_books_consistent": self.screening_books_consistent,
            "version_reset_closure_consistent": self.version_reset_closure_consistent,
            "weight_totals_consistent": self.weight_totals_consistent,
            "tolerance": self.tolerance,
            "notes": list(self.notes),
        }
