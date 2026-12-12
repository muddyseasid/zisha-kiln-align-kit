"""Contracts for micro-batch shrinkage gradient staging, clipping, and fencing."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from ..saggar_shard_fold.contracts import ShardFoldDigest


class GenerationFenceError(RuntimeError):
    """Raised when a stage or commit targets a stale or mismatched generation."""


class EmptyStagedBatchError(ValueError):
    """Raised when attempting to commit with zero staged valid samples."""


@dataclass(frozen=True)
class GradStepConfig:
    """Hyperparameters for linear-shrinkage gradient accumulation and updates."""

    initial_lr: Decimal = Decimal("0.04")
    thermal_lr_decay: Decimal = Decimal("0.05")
    max_grad_norm: Decimal = Decimal("1.5")
    decimal_prec: int = 34
    quantize_scale: Decimal = Decimal("0.000000000001")


@dataclass(frozen=True)
class ShrinkageModelState:
    """Immutable linear-shrinkage model weights bound to a ledger generation."""

    generation: int
    rule_version: str
    weights: tuple[Decimal, Decimal, Decimal, Decimal]
    bias: Decimal
    step_index: int

    def to_dict(self) -> dict[str, object]:
        """Serialize model state to JSON-compatible primitives."""
        return {
            "generation": self.generation,
            "rule_version": self.rule_version,
            "weights": [str(w) for w in self.weights],
            "bias": str(self.bias),
            "step_index": self.step_index,
        }


@dataclass(frozen=True)
class StagedMicroBatch:
    """One micro-batch or shard contribution staged prior to cycle step commit."""

    batch_key: str
    generation: int
    digest: ShardFoldDigest


@dataclass(frozen=True)
class GradCommitResult:
    """Outcome of committing all staged micro-batch gradients for a firing cycle."""

    prev_generation: int
    next_generation: int
    total_samples: int
    mean_mse: Decimal
    raw_grad_norm: Decimal
    clipped_grad_norm: Decimal
    was_clipped: bool
    effective_lr: Decimal
    digest_hash: str
    new_state: ShrinkageModelState
