"""Unit tests for firing_parity_probe six-mode parity, fault replay, and benchmarks."""

from __future__ import annotations

import unittest

from zisha_kiln_align.firing_parity_probe import FiringParityProbeService


class TestFiringParityProbe(unittest.TestCase):
    """Verify six-mode parity, end-to-end fault replay, and O(N) memory benchmark."""

    def setUp(self) -> None:
        self.probe = FiringParityProbeService()

    def test_six_mode_parity_matches_bit_for_bit(self) -> None:
        samples = self.probe.generate_synthetic_kiln_samples(num_items=24, seed=42)
        report = self.probe.run_six_mode_parity(samples, cycle_cutoff_ts=1700010000)
        self.assertTrue(report.all_match, msg=str(report.mismatches))
        self.assertEqual(report.mode_count, 6)
        modes = {t.mode for t in report.traces}
        self.assertEqual(modes, {"full", "single", "micro", "shuffled", "sharded", "padded"})
        digests = {t.digest_hash for t in report.traces}
        self.assertEqual(len(digests), 1)

    def test_six_mode_parity_holds_under_large_temperature_offset(self) -> None:
        samples = self.probe.generate_synthetic_kiln_samples(
            num_items=18,
            seed=99,
            temp_offset=100_000_000.0,
        )
        report = self.probe.run_six_mode_parity(samples, cycle_cutoff_ts=1700010000)
        self.assertTrue(report.all_match, msg=str(report.mismatches))
        self.assertEqual(len({t.weights for t in report.traces}), 1)

    def test_fault_replay_passes_all_invariants(self) -> None:
        report = self.probe.run_fault_replay(db_path=":memory:")
        self.assertTrue(report.parity_passed)
        self.assertTrue(report.rollback_fenced)
        self.assertEqual(report.staged_discarded, 1)
        self.assertTrue(report.retraction_exact)
        self.assertTrue(report.idempotent_replay_ok)
        self.assertTrue(report.conflict_rejected)
        self.assertTrue(report.quarantine_triggered)
        self.assertTrue(report.all_passed)

    def test_benchmark_reports_positive_throughput_and_bounded_memory(self) -> None:
        report = self.probe.run_benchmark(total_items=120, batches=6)
        self.assertEqual(report.total_items, 120)
        self.assertEqual(report.batches, 6)
        self.assertGreater(report.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(report.p95_batch_ms, 0.0)
        self.assertGreater(report.peak_memory_kib, 0.0)
        self.assertLess(report.peak_memory_kib, 20480.0)

    def test_benchmark_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            self.probe.run_benchmark(total_items=0, batches=4)
        with self.assertRaises(ValueError):
            self.probe.run_benchmark(total_items=20, batches=0)

    def test_synthetic_generator_is_deterministic_for_fixed_seed(self) -> None:
        a = self.probe.generate_synthetic_kiln_samples(num_items=10, seed=7)
        b = self.probe.generate_synthetic_kiln_samples(num_items=10, seed=7)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
