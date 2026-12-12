"""Unit tests for warp_drift_gate overflow-safe weighting, quarantine, and fencing."""

from __future__ import annotations

import unittest
from decimal import Decimal

from zisha_kiln_align.clay_shrink_scale import NormalizedSample
from zisha_kiln_align.firing_grad_step import ShrinkageModelState
from zisha_kiln_align.warp_drift_gate import (
    DriftGatePolicy,
    PolicyVersionMismatchError,
    ShardWarpMetrics,
    WarpDriftGateService,
)


class TestWarpDriftGate(unittest.TestCase):
    """Verify overflow-safe shifted softmax, outlier quarantine, and version fencing."""

    def setUp(self) -> None:
        self.policy = DriftGatePolicy(
            rule_version="kiln-rule-v1",
            generation=1,
            max_warp_threshold=Decimal("1.25"),
            outlier_z_threshold=Decimal("3.0"),
            quarantine_residual_limit=Decimal("2.40"),
            temperature=Decimal("1.0"),
        )
        self.svc = WarpDriftGateService(self.policy)

    def test_shifted_softmax_handles_extreme_positive_and_negative_logits(self) -> None:
        extreme_pos = {
            "car-01": Decimal("100000"),
            "car-02": Decimal("99999"),
            "car-03": Decimal("99998"),
        }
        w_pos = self.svc.shifted_softmax_weights(extreme_pos)
        self.assertEqual(len(w_pos), 3)
        total_pos = sum(w_pos.values(), Decimal("0"))
        self.assertAlmostEqual(float(total_pos), 1.0, places=9)
        self.assertGreater(w_pos["car-01"], w_pos["car-02"])

        extreme_neg = {
            "car-01": Decimal("-100000"),
            "car-02": Decimal("-100000"),
        }
        w_neg = self.svc.shifted_softmax_weights(extreme_neg)
        self.assertEqual(w_neg["car-01"], Decimal("0.500000000000"))
        self.assertEqual(w_neg["car-02"], Decimal("0.500000000000"))

    def test_outlier_kiln_car_is_quarantined_without_corrupting_active_score(self) -> None:
        metrics = [
            ShardWarpMetrics("car-01", 6, Decimal("0.18"), Decimal("0.25"), Decimal("1.6")),
            ShardWarpMetrics("car-02", 6, Decimal("0.20"), Decimal("0.30"), Decimal("1.5")),
            ShardWarpMetrics("car-03", 6, Decimal("0.19"), Decimal("0.28"), Decimal("1.55")),
            ShardWarpMetrics("car-99", 6, Decimal("6.50"), Decimal("9.00"), Decimal("0.2")),
        ]
        decision = self.svc.evaluate_cycle(metrics, 1, "kiln-rule-v1")
        self.assertTrue(decision.passed)
        self.assertEqual(decision.quarantined_cars, ("car-99",))
        self.assertEqual(decision.active_cars, ("car-01", "car-02", "car-03"))
        self.assertLess(decision.weighted_warp_score, Decimal("0.25"))

    def test_all_cars_quarantined_fails_drift_gate_cleanly(self) -> None:
        metrics = [
            ShardWarpMetrics("car-01", 4, Decimal("5.0"), Decimal("6.0"), Decimal("0.1")),
            ShardWarpMetrics("car-02", 4, Decimal("4.5"), Decimal("5.2"), Decimal("0.1")),
        ]
        decision = self.svc.evaluate_cycle(metrics, 1, "kiln-rule-v1")
        self.assertFalse(decision.passed)
        self.assertEqual(decision.reason, "all_kiln_cars_quarantined")
        self.assertEqual(decision.active_cars, ())

    def test_version_and_generation_fence_rejects_stale_policy_eval(self) -> None:
        metrics = [
            ShardWarpMetrics("car-01", 4, Decimal("0.10"), Decimal("0.20"), Decimal("1.0")),
        ]
        with self.assertRaises(PolicyVersionMismatchError):
            self.svc.evaluate_cycle(metrics, 0, "kiln-rule-v1")
        with self.assertRaises(PolicyVersionMismatchError):
            self.svc.evaluate_cycle(metrics, 1, "kiln-rule-v99")

    def test_compute_shard_metrics_from_normalized_samples(self) -> None:
        state = ShrinkageModelState(
            generation=1,
            rule_version="kiln-rule-v1",
            weights=(Decimal("0.35"), Decimal("-0.20"), Decimal("0.45"), Decimal("0.18")),
            bias=Decimal("9.60"),
            step_index=1,
        )
        samples = [
            NormalizedSample(("car-01", 1, "a"), "car-01", (Decimal("0"),) * 4, Decimal("9.70")),
            NormalizedSample(("car-01", 2, "b"), "car-01", (Decimal("0"),) * 4, Decimal("9.50")),
            NormalizedSample(("car-02", 1, "c"), "car-02", (Decimal("0"),) * 4, Decimal("9.90")),
        ]
        metrics = self.svc.compute_shard_metrics(samples, state)
        self.assertEqual([m.kiln_car_id for m in metrics], ["car-01", "car-02"])
        self.assertEqual(metrics[0].mean_abs_residual, Decimal("0.100000000000"))
        self.assertEqual(metrics[1].mean_abs_residual, Decimal("0.300000000000"))

    def test_apply_policy_switches_thresholds_and_rejects_nonpositive_temp(self) -> None:
        strict_policy = DriftGatePolicy(
            rule_version="kiln-rule-v2",
            generation=2,
            max_warp_threshold=Decimal("0.15"),
            temperature=Decimal("0.5"),
        )
        self.svc.apply_policy(strict_policy)
        metrics = [
            ShardWarpMetrics("car-01", 4, Decimal("0.40"), Decimal("0.50"), Decimal("1.0")),
        ]
        decision = self.svc.evaluate_cycle(metrics, 2, "kiln-rule-v2")
        self.assertFalse(decision.passed)
        self.assertEqual(decision.reason, "exceeded_warp_threshold")
        with self.assertRaises(ValueError):
            self.svc.apply_policy(DriftGatePolicy(temperature=Decimal("0")))


if __name__ == "__main__":
    unittest.main()
