"""Unit tests for kiln_car_intake causal screening, masking, and sharding."""

from __future__ import annotations

import math
import unittest

from zisha_kiln_align.kiln_car_intake import KilnCarIntakeService, KilnSampleRaw


def _sample(
    car: str = "car-01",
    pos: int = 1,
    sid: str = "s1",
    ts: int = 1700000100,
    moisture: object = 15.2,
    iron: object = 0.091,
    temp: object = 1180.5,
    soak: object = 8.4,
    shrink: object = 9.6,
    is_padding: bool = False,
) -> KilnSampleRaw:
    return KilnSampleRaw(
        kiln_car_id=car,
        saggar_pos=pos,
        sample_id=sid,
        event_ts=ts,
        clay_moisture_pct=moisture,
        iron_oxide_ratio=iron,
        peak_temp_c=temp,
        soak_hours=soak,
        linear_shrinkage_pct=shrink,
        is_padding=is_padding,
    )


class TestKilnCarIntake(unittest.TestCase):
    """Verify causal timestamp cutoffs, padding/sentinel masking, and shard slicing."""

    def setUp(self) -> None:
        self.svc = KilnCarIntakeService()

    def test_causal_cutoff_rejects_future_timestamps(self) -> None:
        raw = [
            _sample(sid="past", ts=1000),
            _sample(sid="exact", ts=1100),
            _sample(sid="future", ts=1101),
        ]
        res = self.svc.ingest_batch(raw, cycle_cutoff_ts=1100)
        self.assertEqual(res.report.accepted_count, 2)
        self.assertEqual(res.report.masked_future_causal, 1)
        self.assertEqual([s.sample_id for s in res.samples], ["exact", "past"])

    def test_padding_and_empty_saggar_slots_are_masked(self) -> None:
        raw = [
            _sample(sid="valid", pos=2),
            _sample(sid="padded", pos=3, is_padding=True),
            _sample(sid="neg-pos", pos=-1),
            _sample(car="   ", sid="blank-car", pos=4),
            _sample(sid="  ", pos=5),
        ]
        res = self.svc.ingest_batch(raw, cycle_cutoff_ts=1700001000)
        self.assertEqual(res.report.accepted_count, 1)
        self.assertEqual(res.report.masked_padding, 4)
        self.assertEqual(res.samples[0].sample_id, "valid")

    def test_non_finite_and_sensor_sentinel_values_masked(self) -> None:
        raw = [
            _sample(sid="good"),
            _sample(sid="nan-val", moisture=math.nan),
            _sample(sid="inf-val", temp=math.inf),
            _sample(sid="ninf-val", shrink=-math.inf),
            _sample(sid="sentinel", temp=-9999.0),
            _sample(sid="none-val", iron=None),
        ]
        res = self.svc.ingest_batch(raw, cycle_cutoff_ts=1700001000)
        self.assertEqual(res.report.accepted_count, 1)
        self.assertEqual(res.report.masked_non_finite, 5)
        self.assertEqual(res.samples[0].sample_id, "good")

    def test_canonical_key_sorting_and_deduplication(self) -> None:
        raw = [
            _sample(car="car-02", pos=2, sid="b"),
            _sample(car="car-01", pos=3, sid="a"),
            _sample(car="car-01", pos=1, sid="z"),
            _sample(car="car-01", pos=1, sid="z", temp=1199.0),
        ]
        res = self.svc.ingest_batch(raw, cycle_cutoff_ts=1700001000)
        self.assertEqual(res.report.accepted_count, 3)
        self.assertEqual(res.report.masked_duplicate_key, 1)
        keys = [s.canonical_key for s in res.samples]
        self.assertEqual(
            keys,
            [("car-01", 1, "z"), ("car-01", 3, "a"), ("car-02", 2, "b")],
        )

    def test_deterministic_hash_sharding_independent_of_input_order(self) -> None:
        raw = [
            _sample(car=f"car-0{(i % 3) + 1}", pos=i, sid=f"s-{i:02d}")
            for i in range(12)
        ]
        res_a = self.svc.ingest_batch(raw, cycle_cutoff_ts=1700001000, num_shards=4)
        res_b = self.svc.ingest_batch(list(reversed(raw)), cycle_cutoff_ts=1700001000, num_shards=4)
        self.assertEqual(res_a.shards, res_b.shards)
        self.assertEqual(sum(len(v) for v in res_a.shards.values()), 12)

    def test_micro_batch_chunking_and_from_dict_parsing(self) -> None:
        raw = [
            KilnSampleRaw.from_dict(
                {
                    "kiln_car_id": "car-01",
                    "saggar_pos": i,
                    "sample_id": f"id-{i}",
                    "event_ts": 1000 + i,
                    "clay_moisture_pct": 15.0 + i * 0.1,
                    "iron_oxide_ratio": 0.09,
                    "peak_temp_c": 1180.0 + i,
                    "soak_hours": 8.0,
                    "linear_shrinkage_pct": 9.5,
                }
            )
            for i in range(7)
        ]
        res = self.svc.ingest_batch(raw, cycle_cutoff_ts=2000)
        chunks = self.svc.chunk_micro_batches(res.samples, 3)
        self.assertEqual([len(c) for c in chunks], [3, 3, 1])
        with self.assertRaises(ValueError):
            self.svc.chunk_micro_batches(res.samples, 0)


if __name__ == "__main__":
    unittest.main()
