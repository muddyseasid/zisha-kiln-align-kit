"""Contracts for cross-batch warp drift gating, shard weighting, and quarantine."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


class PolicyVersionMismatchError(RuntimeError):
    """Raised when a warp drift check uses a stale generation or rule version."""


@dataclass(frozen=True)
class DriftGatePolicy:
    """Version-fenced threshold policy governing warp drift evaluation."""

    rule_version: str = "kiln-rule-v1"
    generation: int = 0
    max_warp_threshold: Decimal = Decimal("1.25")
    outlier_z_threshold: Decimal = Decimal("3.0")
    quarantine_residual_limit: Decimal = Decimal("2.40")
    temperature: Decimal = Decimal("1.0")
    decimal_prec: int = 34
    quantize_scale: Decimal = Decimal("0.000000000001")


@dataclass(frozen=True)
class ShardWarpMetrics:
    """Per-kiln-car residual summary and confidence logit for drift gating."""

    kiln_car_id: str
    sample_count: int
    mean_abs_residual: Decimal
    max_residual: Decimal
    confidence_logit: Decimal


@dataclass(frozen=True)
class WarpGateDecision:
    """Deterministic drift-gate outcome with shard weights and quarantined cars."""

    generation: int
    rule_version: str
    passed: bool
    weighted_warp_score: Decimal
    shard_weights: dict[str, Decimal]
    quarantined_cars: tuple[str, ...]
    active_cars: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, object]:
        """Serialize gate decision into JSON-compatible primitives."""
        return {
            "generation": self.generation,
            "rule_version": self.rule_version,
            "passed": self.passed,
            "weighted_warp_score": str(self.weighted_warp_score),
            "shard_weights": {k: str(v) for k, v in self.shard_weights.items()},
            "quarantined_cars": list(self.quarantined_cars),
            "active_cars": list(self.active_cars),
            "reason": self.reason,
        }
