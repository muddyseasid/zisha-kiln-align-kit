"""Integration tests for versioned rule cutover, rollback parity, and epoch fencing."""

from __future__ import annotations

import unittest
from decimal import Decimal

from zisha_kiln_align.firing_parity_probe import FiringParityProbeService
from zisha_kiln_align.kiln_ckpt_ledger import (
    EpochFenceError,
    LedgerGenerationRecord,
    RuleVersionFenceError,
)
from zisha_kiln_align.pipeline import ZishaKilnPipeline
from zisha_kiln_align.rule_switch_arbiter import (
    InFlightCycle,
    RuleSwitchRejectedError,
)


def _samples(seed: int, n: int = 24):
    return FiringParityProbeService().generate_synthetic_kiln_samples(num_items=n, seed=seed)


class TestRuleCutoverPipeline(unittest.TestCase):
    """End-to-end behavior of the rule-version switch and rollback contracts."""

    def test_commit_receipt_carries_rule_version_and_epoch(self) -> None:
        pipe = ZishaKilnPipeline(":memory:")
        try:
            res = pipe.submit_firing_cycle("b1", _samples(11), 1700010000, 0, micro_batch_size=4)
            self.assertEqual(res.receipt.rule_version, "kiln-rule-v1")
            self.assertGreaterEqual(res.receipt.epoch, 2)
            self.assertEqual(res.to_dict()["rule_version"], "kiln-rule-v1")
        finally:
            pipe.close()

    def test_cutover_switches_rule_and_subsequent_commit_uses_new_rule(self) -> None:
        pipe = ZishaKilnPipeline(":memory:")
        try:
            pipe.submit_firing_cycle("b1", _samples(11), 1700010000, 0, micro_batch_size=4)
            decision = pipe.evaluate_rule_switch("kiln-rule-v2")
            self.assertEqual(decision.action, "switch_now")

            record = pipe.switch_rule_version("kiln-rule-v2", expected_generation=1)
            self.assertEqual(record.to_rule_version, "kiln-rule-v2")
            state = pipe.get_ledger_state()
            self.assertEqual(state["rule_version"], "kiln-rule-v2")
            self.assertIn("kiln-rule-v2", state["registered_rule_versions"])

            res = pipe.submit_firing_cycle(
                "b2", _samples(22), 1700020000, record.to_generation, shard_by_car=True
            )
            self.assertEqual(res.receipt.rule_version, "kiln-rule-v2")
            self.assertEqual(res.model_state.rule_version, "kiln-rule-v2")
        finally:
            pipe.close()

    def test_rollback_then_recompute_same_payload_matches_original_weights(self) -> None:
        samples = _samples(11)

        # Historical v1 result: payload committed from the genesis baseline via micro-batches.
        baseline = ZishaKilnPipeline(":memory:")
        try:
            original = baseline.submit_firing_cycle(
                "base", samples, 1700010000, 0, micro_batch_size=4
            )
            expected = [str(w) for w in original.model_state.weights]
        finally:
            baseline.close()

        # A pipeline that lived through a v2 cutover, then rolled fully back to v1 genesis.
        rolled_back = ZishaKilnPipeline(":memory:")
        try:
            rolled_back.submit_firing_cycle(
                "v1-first", _samples(7), 1700010000, 0, micro_batch_size=4
            )
            cut = rolled_back.switch_rule_version("kiln-rule-v2", expected_generation=1)
            rolled_back.submit_firing_cycle(
                "v2-cycle", _samples(22), 1700020000, cut.to_generation, micro_batch_size=4
            )
            rb = rolled_back.rollback_version(target_generation=0, expected_generation=3)
            self.assertEqual(rb["rule_version"], "kiln-rule-v1")
            self.assertEqual(rb["to_generation"], 0)

            # Same payload, DIFFERENT shard topology, recomputed on the restored v1 baseline.
            recomputed = rolled_back.submit_firing_cycle(
                "v1-recompute", samples, 1700010000, 0, shard_by_car=True
            )
            self.assertEqual(recomputed.receipt.rule_version, "kiln-rule-v1")
            self.assertEqual(
                [str(w) for w in recomputed.model_state.weights], expected
            )
        finally:
            rolled_back.close()

    def test_v1_and_v2_produce_distinct_weights_on_identical_payload(self) -> None:
        samples = _samples(11)
        v1_pipe = ZishaKilnPipeline(":memory:")
        v2_pipe = ZishaKilnPipeline(":memory:")
        try:
            v1_res = v1_pipe.submit_firing_cycle("x", samples, 1700010000, 0, micro_batch_size=4)
            v2_pipe.switch_rule_version("kiln-rule-v2", expected_generation=0)
            v2_res = v2_pipe.submit_firing_cycle("x2", samples, 1700010000, 1, micro_batch_size=4)
            self.assertNotEqual(
                [str(w) for w in v1_res.model_state.weights],
                [str(w) for w in v2_res.model_state.weights],
            )
        finally:
            v1_pipe.close()
            v2_pipe.close()

    def test_deferred_switch_is_not_forced_and_ledger_unchanged(self) -> None:
        pipe = ZishaKilnPipeline(":memory:")
        try:
            pipe._in_flight["hot"] = InFlightCycle(  # noqa: SLF001
                "hot", "kiln-rule-v1", 0, 1, (Decimal("1221.0"),)
            )
            decision = pipe.evaluate_rule_switch("kiln-rule-v2")
            self.assertEqual(decision.action, "defer")
            with self.assertRaises(RuleSwitchRejectedError):
                pipe.switch_rule_version("kiln-rule-v2", expected_generation=0)
            self.assertEqual(pipe.get_ledger_state()["rule_version"], "kiln-rule-v1")

            # Forced non-executing call echoes the decision without mutating the head.
            record = pipe.switch_rule_version(
                "kiln-rule-v2", expected_generation=0, force=True
            )
            self.assertEqual(record.fenced_commits, 0)
            self.assertEqual(record.to_rule_version, "kiln-rule-v1")
        finally:
            pipe.close()

    def test_epoch_fence_rejects_in_flight_result_after_rollback(self) -> None:
        pipe = ZishaKilnPipeline(":memory:")
        try:
            committed = pipe.submit_firing_cycle("b1", _samples(11), 1700010000, 0)
            pinned_epoch = committed.receipt.epoch
            pipe.rollback_version(target_generation=0, expected_generation=1)

            # Direct ledger attempt mimicking an in-flight request holding the old epoch.
            rec = LedgerGenerationRecord(
                1, "kiln-rule-v1", committed.model_state.weights, committed.model_state.bias,
                1, (Decimal("0"),) * 4, (Decimal("1"),) * 4,
                committed.warp_decision.weighted_warp_score, 0, 1700010000,
            )
            with self.assertRaises(EpochFenceError):
                pipe._ledger.commit_generation(  # noqa: SLF001
                    "stale-in-flight", "stale-hash", 0, rec, 5,
                    expected_epoch=pinned_epoch,
                    expected_rule_version="kiln-rule-v1",
                )
        finally:
            pipe.close()

    def test_rule_version_fence_rejects_cross_rule_commit(self) -> None:
        pipe = ZishaKilnPipeline(":memory:")
        try:
            rec = LedgerGenerationRecord(
                1, "kiln-rule-v2", (Decimal("0.35"),) * 4, Decimal("9.6"), 1,
                (Decimal("0"),) * 4, (Decimal("1"),) * 4, Decimal("0"), 0, 1700010000,
            )
            with self.assertRaises(RuleVersionFenceError):
                pipe._ledger.commit_generation(  # noqa: SLF001
                    "cross-rule", "h", 0, rec, 5,
                    expected_epoch=1, expected_rule_version="kiln-rule-v1",
                )
        finally:
            pipe.close()

    def test_in_flight_scan_tolerates_non_finite_temperatures(self) -> None:
        import math

        samples = list(_samples(6))
        samples[0] = type(samples[0])(
            kiln_car_id=samples[0].kiln_car_id,
            saggar_pos=samples[0].saggar_pos,
            sample_id=samples[0].sample_id,
            event_ts=samples[0].event_ts,
            clay_moisture_pct=samples[0].clay_moisture_pct,
            iron_oxide_ratio=samples[0].iron_oxide_ratio,
            peak_temp_c=math.nan,
            soak_hours=samples[0].soak_hours,
            linear_shrinkage_pct=samples[0].linear_shrinkage_pct,
        )
        pipe = ZishaKilnPipeline(":memory:")
        try:
            # Must not raise while building the in-flight temperature scan.
            pipe.submit_firing_cycle("nan-temp", samples, 1700010000, 0, micro_batch_size=3)
            self.assertEqual(pipe.get_in_flight_snapshot(), [])
        finally:
            pipe.close()


if __name__ == "__main__":
    unittest.main()
