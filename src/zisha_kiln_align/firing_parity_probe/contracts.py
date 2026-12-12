"""Contracts for six-mode numerical parity auditing, fault replay, and benchmarks."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModeParityTrace:
    """Deterministic numerical outputs captured from one execution topology."""

    mode: str
    accepted_samples: int
    digest_hash: str
    weights: tuple[str, ...]
    bias: str
    mean_mse: str
    warp_score: str

    def to_dict(self) -> dict[str, object]:
        """Serialize parity trace into JSON-compatible primitives."""
        return {
            "mode": self.mode,
            "accepted_samples": self.accepted_samples,
            "digest_hash": self.digest_hash,
            "weights": list(self.weights),
            "bias": self.bias,
            "mean_mse": self.mean_mse,
            "warp_score": self.warp_score,
        }


@dataclass(frozen=True)
class ParityAuditReport:
    """Comparison summary across single, micro, full, shuffled, sharded, and padded modes."""

    all_match: bool
    baseline_mode: str
    mode_count: int
    traces: tuple[ModeParityTrace, ...]
    mismatches: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize full six-mode parity audit report."""
        return {
            "all_match": self.all_match,
            "baseline_mode": self.baseline_mode,
            "mode_count": self.mode_count,
            "traces": [t.to_dict() for t in self.traces],
            "mismatches": list(self.mismatches),
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """End-to-end fault injection verification across parity, rollback, and ledger fencing."""

    parity_passed: bool
    rollback_fenced: bool
    staged_discarded: int
    retraction_exact: bool
    idempotent_replay_ok: bool
    conflict_rejected: bool
    quarantine_triggered: bool
    epoch_fence_blocked_in_flight: bool = False
    rule_switch_arbitrated: bool = False
    all_passed: bool = False

    def to_dict(self) -> dict[str, object]:
        """Serialize fault-replay verification report."""
        return {
            "parity_passed": self.parity_passed,
            "rollback_fenced": self.rollback_fenced,
            "staged_discarded": self.staged_discarded,
            "retraction_exact": self.retraction_exact,
            "idempotent_replay_ok": self.idempotent_replay_ok,
            "conflict_rejected": self.conflict_rejected,
            "quarantine_triggered": self.quarantine_triggered,
            "epoch_fence_blocked_in_flight": self.epoch_fence_blocked_in_flight,
            "rule_switch_arbitrated": self.rule_switch_arbitrated,
            "all_passed": self.all_passed,
        }


@dataclass(frozen=True)
class BenchmarkReport:
    """Throughput, latency, and tracemalloc memory profile over synthetic batches."""

    total_items: int
    batches: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_memory_kib: float
    memory_per_item_bytes: float

    def to_dict(self) -> dict[str, object]:
        """Serialize benchmark metrics into JSON-compatible primitives."""
        return {
            "total_items": self.total_items,
            "batches": self.batches,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p95_batch_ms": round(self.p95_batch_ms, 3),
            "peak_memory_kib": round(self.peak_memory_kib, 2),
            "memory_per_item_bytes": round(self.memory_per_item_bytes, 2),
        }
