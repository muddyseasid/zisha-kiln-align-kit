"""Contracts for canonical balanced pairwise Decimal(34) shard folding."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from ..kiln_car_intake.contracts import CanonicalKey


@dataclass(frozen=True)
class FoldConfig:
    """Precision and quantization rules for shard tree reduction."""

    decimal_prec: int = 34
    quantize_scale: Decimal = Decimal("0.000000000001")


@dataclass(frozen=True)
class FoldLeaf:
    """Single canonically keyed contribution to a shard reduction tree."""

    canonical_key: CanonicalKey
    kiln_car_id: str
    vector: tuple[Decimal, ...]
    scalar: Decimal
    weight: Decimal = Decimal("1")


@dataclass(frozen=True)
class ShardFoldDigest:
    """Deterministic folded summary of a shard or merged firing cycle."""

    shard_id: str
    generation: int
    rule_version: str
    count: int
    vector_sum: tuple[Decimal, ...]
    scalar_sum: Decimal
    weight_sum: Decimal
    quantized_vector_sum: tuple[Decimal, ...]
    quantized_scalar_sum: Decimal
    quantized_weight_sum: Decimal
    leaf_keys: tuple[CanonicalKey, ...]
    digest_hash: str

    def to_dict(self) -> dict[str, object]:
        """Serialize public quantized fields and verification hash."""
        return {
            "shard_id": self.shard_id,
            "generation": self.generation,
            "rule_version": self.rule_version,
            "count": self.count,
            "vector_sum": [str(v) for v in self.quantized_vector_sum],
            "scalar_sum": str(self.quantized_scalar_sum),
            "weight_sum": str(self.quantized_weight_sum),
            "digest_hash": self.digest_hash,
        }


@dataclass(frozen=True)
class RetractionDelta:
    """Exact reduction delta produced when a late kiln car is retracted."""

    retracted_car_id: str
    removed_count: int
    vector_delta: tuple[Decimal, ...]
    scalar_delta: Decimal
    weight_delta: Decimal
    updated_digest: ShardFoldDigest
