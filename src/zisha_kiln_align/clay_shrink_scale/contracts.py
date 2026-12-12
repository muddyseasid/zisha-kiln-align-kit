"""Contracts for shift-invariant clay telemetry centering and dispersion scaling."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from ..kiln_car_intake.contracts import CanonicalKey

FEATURE_NAMES: tuple[str, str, str, str] = (
    "clay_moisture_pct",
    "iron_oxide_ratio",
    "peak_temp_c",
    "soak_hours",
)
FEATURE_COUNT = len(FEATURE_NAMES)


@dataclass(frozen=True)
class ClayScaleConfig:
    """Numerical precision and safe-guard parameters for feature scaling."""

    decimal_prec: int = 34
    quantize_scale: Decimal = Decimal("0.000000000001")
    zero_var_eps: Decimal = Decimal("0.000000000001")
    rule_version: str = "kiln-rule-v1"


@dataclass(frozen=True)
class FeatureBucketStats:
    """Anchor-shifted first and second moments for one telemetry channel."""

    count: int
    anchor: Decimal
    sum_shifted: Decimal
    sum_sq_shifted: Decimal
    min_key: CanonicalKey | None


@dataclass(frozen=True)
class ClayScaleBucket:
    """Mergeable per-shard or per-micro-batch sufficient statistics."""

    rule_version: str
    generation: int
    sample_count: int
    feature_stats: tuple[FeatureBucketStats, ...]


@dataclass(frozen=True)
class ClayScaleSnapshot:
    """Finalized mean and standard deviation parameters for a firing cycle."""

    rule_version: str
    generation: int
    sample_count: int
    means: tuple[Decimal, ...]
    stds: tuple[Decimal, ...]
    zero_var_flags: tuple[bool, ...]
    empty_bucket: bool

    def to_dict(self) -> dict[str, object]:
        """Serialize snapshot parameters into JSON-compatible primitives."""
        return {
            "rule_version": self.rule_version,
            "generation": self.generation,
            "sample_count": self.sample_count,
            "means": [str(v) for v in self.means],
            "stds": [str(v) for v in self.stds],
            "zero_var_flags": list(self.zero_var_flags),
            "empty_bucket": self.empty_bucket,
        }


@dataclass(frozen=True)
class NormalizedSample:
    """Centered and unit-scaled telemetry sample bound to a canonical key."""

    canonical_key: CanonicalKey
    kiln_car_id: str
    norm_features: tuple[Decimal, ...]
    target: Decimal
