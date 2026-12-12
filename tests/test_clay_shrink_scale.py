"""Unit tests for clay_shrink_scale large-offset shift invariance and edge guards."""

from __future__ import annotations

import unittest
from decimal import Decimal

from zisha_kiln_align.clay_shrink_scale import ClayShrinkScaleService
from zisha_kiln_align.kiln_car_intake import KilnCarIntakeService, KilnSampleRaw


def _make_samples(temp_base: float, deltas: list[float]) -> list[KilnSampleRaw]:
    rows = []
    for idx, delta in enumerate(deltas):
        rows.append(
            KilnSampleRaw(
                kiln_car_id=f"car-0{(idx % 2) + 1}",
                saggar_pos=idx + 1,
                sample_id=f"s-{idx:02d}",
                event_ts=1700000000 + idx,
                clay_moisture_pct=15.0 + idx * 0.25,
                iron_oxide_ratio=0.085 + idx * 0.002,
                peak_temp_c=Decimal(str(temp_base)) + Decimal(str(delta)),
                soak_hours=8.0 + idx * 0.1,
                linear_shrinkage_pct=9.5 + idx * 0.05,
            )
        )
    return rows


class TestClayShrinkScale(unittest.TestCase):
    """Verify shift-invariant central moments, parallel bucket merges, and zero guards."""

    def setUp(self) -> None:
        self.intake = KilnCarIntakeService()
        self.scaler = ClayShrinkScaleService()

    def test_large_offset_shift_invariance_prevents_cancellation(self) -> None:
        deltas = [0.001, 0.002, 0.004, 0.007, 0.011, 0.014]
        low_ing = self.intake.ingest_batch(_make_samples(0.0, deltas), 1700001000)
        high_ing = self.intake.ingest_batch(_make_samples(1_000_000_000.0, deltas), 1700001000)

        snap_low = self.scaler.finalize_snapshot(self.scaler.build_bucket(low_ing.samples))
        snap_high = self.scaler.finalize_snapshot(self.scaler.build_bucket(high_ing.samples))

        self.assertEqual(snap_low.stds[2], snap_high.stds[2])
        self.assertGreater(snap_high.stds[2], Decimal("0"))
        norm_low = self.scaler.transform_samples(low_ing.samples, snap_low)
        norm_high = self.scaler.transform_samples(high_ing.samples, snap_high)
        self.assertEqual(
            [s.norm_features[2] for s in norm_low],
            [s.norm_features[2] for s in norm_high],
        )

    def test_parallel_bucket_merge_matches_single_full_bucket(self) -> None:
        deltas = [-1.5, -0.4, 0.2, 0.9, 1.3, 2.1, -0.8, 0.5]
        ing = self.intake.ingest_batch(_make_samples(1180.0, deltas), 1700001000)
        full_snap = self.scaler.finalize_snapshot(self.scaler.build_bucket(ing.samples))

        chunks = self.intake.chunk_micro_batches(ing.samples, 2)
        part_buckets = [self.scaler.build_bucket(c) for c in reversed(chunks)]
        merged_snap = self.scaler.finalize_snapshot(self.scaler.merge_buckets(part_buckets))

        self.assertEqual(full_snap.means, merged_snap.means)
        self.assertEqual(full_snap.stds, merged_snap.stds)
        self.assertEqual(full_snap.zero_var_flags, merged_snap.zero_var_flags)

    def test_empty_bucket_guard_avoids_division_by_zero(self) -> None:
        empty_bucket = self.scaler.build_bucket(())
        snap = self.scaler.finalize_snapshot(empty_bucket)
        self.assertTrue(snap.empty_bucket)
        self.assertEqual(snap.sample_count, 0)
        self.assertEqual(snap.stds, (Decimal("1.000000000000"),) * 4)
        self.assertEqual(snap.zero_var_flags, (True, True, True, True))

    def test_zero_variance_feature_guard_maps_to_zero(self) -> None:
        raw = [
            KilnSampleRaw(
                kiln_car_id="car-01",
                saggar_pos=i,
                sample_id=f"c-{i}",
                event_ts=1000 + i,
                clay_moisture_pct=15.0,
                iron_oxide_ratio=0.09,
                peak_temp_c=1180.0 + i,
                soak_hours=8.0,
                linear_shrinkage_pct=9.5,
            )
            for i in range(4)
        ]
        ing = self.intake.ingest_batch(raw, 2000)
        snap = self.scaler.finalize_snapshot(self.scaler.build_bucket(ing.samples))
        self.assertEqual(snap.zero_var_flags, (True, True, False, True))
        norm = self.scaler.transform_samples(ing.samples, snap)
        for item in norm:
            self.assertEqual(item.norm_features[0], Decimal("0.000000000000"))
            self.assertEqual(item.norm_features[1], Decimal("0.000000000000"))
            self.assertEqual(item.norm_features[3], Decimal("0.000000000000"))

    def test_merging_empty_and_non_empty_buckets_preserves_stats(self) -> None:
        ing = self.intake.ingest_batch(_make_samples(1180.0, [0.1, 0.4, 0.9]), 1700001000)
        b_empty = self.scaler.build_bucket(())
        b_real = self.scaler.build_bucket(ing.samples)
        merged = self.scaler.merge_buckets([b_empty, b_real, b_empty])
        self.assertEqual(merged.sample_count, 3)
        self.assertEqual(
            self.scaler.finalize_snapshot(merged).means,
            self.scaler.finalize_snapshot(b_real).means,
        )

    def test_rollback_reset_updates_generation_and_rule_version(self) -> None:
        self.scaler.reset_for_rollback(generation=2, rule_version="kiln-rule-v2")
        self.assertEqual(self.scaler.generation, 2)
        self.assertEqual(self.scaler.rule_version, "kiln-rule-v2")
        self.assertIsNone(self.scaler.active_snapshot)


if __name__ == "__main__":
    unittest.main()
