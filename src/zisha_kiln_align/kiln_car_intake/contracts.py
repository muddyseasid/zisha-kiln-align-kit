"""Immutable data contracts for multi-kiln-car firing telemetry intake."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

CanonicalKey = tuple[str, int, str]
NumericInput = float | int | str | Decimal | None


@dataclass(frozen=True)
class IntakeConfig:
    """Configuration boundaries for firing telemetry screening and sharding."""

    sensor_sentinel: Decimal = Decimal("-9999.0")
    min_saggar_pos: int = 0
    max_saggar_pos: int = 10000
    decimal_prec: int = 34


@dataclass(frozen=True)
class KilnSampleRaw:
    """Unvalidated firing telemetry record emitted by a kiln car saggar sensor."""

    kiln_car_id: str
    saggar_pos: int
    sample_id: str
    event_ts: int
    clay_moisture_pct: NumericInput
    iron_oxide_ratio: NumericInput
    peak_temp_c: NumericInput
    soak_hours: NumericInput
    linear_shrinkage_pct: NumericInput
    is_padding: bool = False
    clay_batch_code: str = "zini-01"

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> KilnSampleRaw:
        """Build a raw sample from a JSON-compatible dictionary."""
        return cls(
            kiln_car_id=str(payload.get("kiln_car_id", "")),
            saggar_pos=int(payload.get("saggar_pos", -1)),
            sample_id=str(payload.get("sample_id", "")),
            event_ts=int(payload.get("event_ts", 0)),
            clay_moisture_pct=payload.get("clay_moisture_pct"),
            iron_oxide_ratio=payload.get("iron_oxide_ratio"),
            peak_temp_c=payload.get("peak_temp_c"),
            soak_hours=payload.get("soak_hours"),
            linear_shrinkage_pct=payload.get("linear_shrinkage_pct"),
            is_padding=bool(payload.get("is_padding", False)),
            clay_batch_code=str(payload.get("clay_batch_code", "zini-01")),
        )


@dataclass(frozen=True)
class MaskedSample:
    """Validated, canonically keyed firing sample free of padding and sentinels."""

    canonical_key: CanonicalKey
    kiln_car_id: str
    saggar_pos: int
    sample_id: str
    event_ts: int
    features: tuple[Decimal, Decimal, Decimal, Decimal]
    target: Decimal
    clay_batch_code: str


@dataclass(frozen=True)
class IntakeFilterReport:
    """Detailed audit counts for masked, rejected, and accepted records."""

    total_received: int
    accepted_count: int
    masked_padding: int
    masked_non_finite: int
    masked_future_causal: int
    masked_duplicate_key: int
    cycle_cutoff_ts: int


@dataclass(frozen=True)
class IntakeBatchResult:
    """Canonically sorted accepted samples partitioned into deterministic shards."""

    samples: tuple[MaskedSample, ...]
    shards: dict[str, tuple[MaskedSample, ...]]
    report: IntakeFilterReport
