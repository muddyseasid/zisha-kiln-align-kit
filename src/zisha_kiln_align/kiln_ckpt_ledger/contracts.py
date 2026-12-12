"""Contracts for SQLite WAL kiln checkpoint ledger, idempotency, and rollback."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


class OptimisticGenerationConflictError(RuntimeError):
    """Raised when a commit or rollback observes a stale expected generation."""


class EpochFenceError(RuntimeError):
    """Raised when an in-flight commit carries an epoch superseded by rollback/cutover."""


class RuleVersionFenceError(RuntimeError):
    """Raised when a commit's rule version diverges from the ledger head rule version."""


class IdempotencyPayloadConflictError(RuntimeError):
    """Raised when a reused batch_key carries a conflicting payload hash."""


class LedgerNotFoundError(LookupError):
    """Raised when a requested generation snapshot does not exist in the ledger."""


@dataclass(frozen=True)
class LedgerGenerationRecord:
    """Persisted checkpoint snapshot for one kiln firing model generation."""

    generation: int
    rule_version: str
    weights: tuple[Decimal, Decimal, Decimal, Decimal]
    bias: Decimal
    step_index: int
    scaler_means: tuple[Decimal, Decimal, Decimal, Decimal]
    scaler_stds: tuple[Decimal, Decimal, Decimal, Decimal]
    warp_score: Decimal
    parent_generation: int
    created_ts: int

    def to_dict(self) -> dict[str, object]:
        return {
            "generation": self.generation, "rule_version": self.rule_version,
            "weights": [str(w) for w in self.weights], "bias": str(self.bias),
            "step_index": self.step_index, "scaler_means": [str(v) for v in self.scaler_means],
            "scaler_stds": [str(v) for v in self.scaler_stds],
            "warp_score": str(self.warp_score), "parent_generation": self.parent_generation,
            "created_ts": self.created_ts,
        }


@dataclass(frozen=True)
class CommitReceipt:
    """Result of committing or replaying a firing batch against the WAL ledger."""

    batch_key: str
    generation: int
    epoch: int
    payload_hash: str
    status: str
    sample_count: int
    rule_version: str = "kiln-rule-v1"


@dataclass(frozen=True)
class RetractionEntry:
    """Recorded late kiln-car retraction bound to a ledger generation."""

    retraction_id: int
    kiln_car_id: str
    generation: int
    reason: str
    created_ts: int


@dataclass(frozen=True)
class RollbackRecord:
    """Audit summary returned after rolling the ledger back to a prior generation."""

    from_generation: int
    to_generation: int
    epoch: int
    rule_version: str
    restored_record: LedgerGenerationRecord
    fenced_commits: int


@dataclass(frozen=True)
class LedgerStateView:
    """Snapshot of the ledger head, active generation, and audit counts."""

    active_generation: int
    epoch: int
    rule_version: str
    journal_mode: str
    active_record: LedgerGenerationRecord
    committed_batches: int
    retracted_cars: tuple[RetractionEntry, ...]
