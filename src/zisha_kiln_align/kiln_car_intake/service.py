"""Causal screening, sentinel masking, and deterministic sharding for kiln car intake."""

from __future__ import annotations

import hashlib
import math
from decimal import Decimal, InvalidOperation, localcontext
from typing import Iterable, Sequence

from .contracts import (
    CanonicalKey,
    IntakeBatchResult,
    IntakeConfig,
    IntakeFilterReport,
    KilnSampleRaw,
    MaskedSample,
    NumericInput,
)


class KilnCarIntakeService:
    """Screens raw firing telemetry into canonically ordered, masked shards."""

    def __init__(self, config: IntakeConfig | None = None) -> None:
        self._config = config or IntakeConfig()

    @property
    def config(self) -> IntakeConfig:
        """Return immutable intake configuration."""
        return self._config

    def _parse_finite_decimal(self, raw_val: NumericInput) -> Decimal | None:
        """Convert raw numeric input into a finite Decimal or return None if invalid."""
        if raw_val is None or isinstance(raw_val, bool):
            return None
        if isinstance(raw_val, float):
            if not math.isfinite(raw_val):
                return None
            text = repr(raw_val)
        elif isinstance(raw_val, Decimal):
            if not raw_val.is_finite():
                return None
            val = raw_val
            if val == self._config.sensor_sentinel:
                return None
            return val
        elif isinstance(raw_val, int):
            text = str(raw_val)
        elif isinstance(raw_val, str):
            text = raw_val.strip()
            if not text:
                return None
        else:
            return None

        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            try:
                parsed = Decimal(text)
            except InvalidOperation:
                return None
            if not parsed.is_finite():
                return None
            if parsed == self._config.sensor_sentinel:
                return None
            return parsed

    def _is_padding_or_empty_slot(self, item: KilnSampleRaw) -> bool:
        """Check whether a record represents an empty saggar slot or padding entry."""
        if item.is_padding:
            return True
        if not item.kiln_car_id or not item.kiln_car_id.strip():
            return True
        if not item.sample_id or not item.sample_id.strip():
            return True
        if item.saggar_pos < self._config.min_saggar_pos:
            return True
        if item.saggar_pos > self._config.max_saggar_pos:
            return True
        return False

    def _validate_sample(
        self,
        item: KilnSampleRaw,
        cycle_cutoff_ts: int,
    ) -> tuple[MaskedSample | None, str]:
        """Validate one raw record and return either MaskedSample or rejection tag."""
        if self._is_padding_or_empty_slot(item):
            return None, "padding"
        if item.event_ts > cycle_cutoff_ts:
            return None, "future"

        moisture = self._parse_finite_decimal(item.clay_moisture_pct)
        iron = self._parse_finite_decimal(item.iron_oxide_ratio)
        temp = self._parse_finite_decimal(item.peak_temp_c)
        soak = self._parse_finite_decimal(item.soak_hours)
        shrinkage = self._parse_finite_decimal(item.linear_shrinkage_pct)
        if None in (moisture, iron, temp, soak, shrinkage):
            return None, "non_finite"

        assert moisture is not None
        assert iron is not None
        assert temp is not None
        assert soak is not None
        assert shrinkage is not None

        car_id = item.kiln_car_id.strip()
        sample_id = item.sample_id.strip()
        key: CanonicalKey = (car_id, int(item.saggar_pos), sample_id)
        masked = MaskedSample(
            canonical_key=key,
            kiln_car_id=car_id,
            saggar_pos=int(item.saggar_pos),
            sample_id=sample_id,
            event_ts=int(item.event_ts),
            features=(moisture, iron, temp, soak),
            target=shrinkage,
            clay_batch_code=item.clay_batch_code.strip() or "zini-01",
        )
        return masked, "accepted"

    def ingest_batch(
        self,
        raw_samples: Iterable[KilnSampleRaw],
        cycle_cutoff_ts: int,
        num_shards: int | None = None,
    ) -> IntakeBatchResult:
        """Screen, deduplicate, canonically sort, and partition raw firing samples."""
        total = 0
        masked_padding = 0
        masked_non_finite = 0
        masked_future = 0
        masked_duplicate = 0
        accepted_by_key: dict[CanonicalKey, MaskedSample] = {}

        for raw in raw_samples:
            total += 1
            sample, status = self._validate_sample(raw, cycle_cutoff_ts)
            if status == "padding":
                masked_padding += 1
                continue
            if status == "future":
                masked_future += 1
                continue
            if status == "non_finite":
                masked_non_finite += 1
                continue
            assert sample is not None
            if sample.canonical_key in accepted_by_key:
                masked_duplicate += 1
                continue
            accepted_by_key[sample.canonical_key] = sample

        sorted_keys = sorted(accepted_by_key.keys())
        ordered = tuple(accepted_by_key[k] for k in sorted_keys)

        if num_shards is not None and num_shards > 0:
            shards = self.slice_into_hash_shards(ordered, num_shards)
        else:
            shards = self.partition_by_kiln_car(ordered)

        report = IntakeFilterReport(
            total_received=total,
            accepted_count=len(ordered),
            masked_padding=masked_padding,
            masked_non_finite=masked_non_finite,
            masked_future_causal=masked_future,
            masked_duplicate_key=masked_duplicate,
            cycle_cutoff_ts=cycle_cutoff_ts,
        )
        return IntakeBatchResult(samples=ordered, shards=shards, report=report)

    def partition_by_kiln_car(
        self,
        samples: Sequence[MaskedSample],
    ) -> dict[str, tuple[MaskedSample, ...]]:
        """Group canonically sorted samples into deterministic per-kiln-car shards."""
        buckets: dict[str, list[MaskedSample]] = {}
        for item in sorted(samples, key=lambda s: s.canonical_key):
            buckets.setdefault(item.kiln_car_id, []).append(item)
        return {
            car_id: tuple(buckets[car_id])
            for car_id in sorted(buckets.keys())
        }

    def slice_into_hash_shards(
        self,
        samples: Sequence[MaskedSample],
        num_shards: int,
    ) -> dict[str, tuple[MaskedSample, ...]]:
        """Assign samples deterministically across fixed shard slots by canonical key."""
        if num_shards <= 0:
            raise ValueError("num_shards must be positive")
        buckets: dict[str, list[MaskedSample]] = {}
        for item in sorted(samples, key=lambda s: s.canonical_key):
            key_text = f"{item.kiln_car_id}|{item.saggar_pos}|{item.sample_id}"
            digest = hashlib.sha256(key_text.encode("utf-8")).digest()
            slot = int.from_bytes(digest[:4], "big") % num_shards
            shard_id = f"shard-{slot:02d}"
            buckets.setdefault(shard_id, []).append(item)
        return {
            shard_id: tuple(buckets[shard_id])
            for shard_id in sorted(buckets.keys())
        }

    def chunk_micro_batches(
        self,
        samples: Sequence[MaskedSample],
        micro_batch_size: int,
    ) -> tuple[tuple[MaskedSample, ...], ...]:
        """Split a sequence into contiguous micro-batches without altering order."""
        if micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be positive")
        if not samples:
            return ()
        chunks: list[tuple[MaskedSample, ...]] = []
        for idx in range(0, len(samples), micro_batch_size):
            chunks.append(tuple(samples[idx : idx + micro_batch_size]))
        return tuple(chunks)
