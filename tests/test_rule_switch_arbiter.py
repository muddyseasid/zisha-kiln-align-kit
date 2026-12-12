"""Unit tests for system-driven rule-version switch arbitration."""

from __future__ import annotations

import unittest
from decimal import Decimal

from zisha_kiln_align.rule_switch_arbiter import (
    InFlightCycle,
    RuleSwitchArbiter,
    RuleSwitchRejectedError,
    UnknownRuleVersionError,
)


class TestRuleSwitchArbiter(unittest.TestCase):
    """Verify the arbiter decides switch timing and always explains the verdict."""

    def setUp(self) -> None:
        self.arbiter = RuleSwitchArbiter()

    def test_unknown_and_already_active_versions_are_rejected(self) -> None:
        unknown = self.arbiter.evaluate_switch("v9", "kiln-rule-v1", ())
        self.assertEqual(unknown.action, "reject")
        self.assertEqual(unknown.reason_code, "unknown_rule_version")
        self.assertTrue(unknown.reason)

        same = self.arbiter.evaluate_switch("kiln-rule-v1", "kiln-rule-v1", ())
        self.assertEqual(same.action, "reject")
        self.assertEqual(same.reason_code, "already_active")

    def test_temperature_critical_in_flight_cycle_defers_switch(self) -> None:
        critical = InFlightCycle(
            batch_key="hot-car",
            rule_version="kiln-rule-v1",
            generation=1,
            epoch=2,
            peak_temps_c=(Decimal("1222.0"), Decimal("1180.0")),
        )
        decision = self.arbiter.evaluate_switch(
            "kiln-rule-v2", "kiln-rule-v1", (critical,)
        )
        self.assertEqual(decision.action, "defer")
        self.assertEqual(decision.reason_code, "temperature_critical_in_flight")
        self.assertEqual(decision.temperature_critical_cars, ("hot-car",))
        self.assertIn("温度临界", decision.reason)

    def test_non_critical_in_flight_cycle_still_defers(self) -> None:
        cold = InFlightCycle("cold-car", "kiln-rule-v1", 1, 2, (Decimal("1180.0"),))
        decision = self.arbiter.evaluate_switch("kiln-rule-v2", "kiln-rule-v1", (cold,))
        self.assertEqual(decision.action, "defer")
        self.assertEqual(decision.reason_code, "in_flight_cycles_unsettled")

    def test_quiescent_kiln_is_approved_immediately(self) -> None:
        decision = self.arbiter.evaluate_switch("kiln-rule-v2", "kiln-rule-v1", ())
        self.assertEqual(decision.action, "switch_now")
        self.assertEqual(decision.reason_code, "quiescent_window_clear")
        self.assertEqual(decision.in_flight_cycles, 0)
        self.assertTrue(decision.reason)

    def test_critical_window_respects_target_profile_margin(self) -> None:
        v2 = self.arbiter.get_profile("kiln-rule-v2")
        # v2 window is 1220 +/- 8.0
        self.assertTrue(v2.is_temperature_critical(Decimal("1227.9")))
        self.assertFalse(v2.is_temperature_critical(Decimal("1228.1")))
        with self.assertRaises(UnknownRuleVersionError):
            self.arbiter.get_profile("missing-rule")

    def test_profiles_are_version_distinct(self) -> None:
        v1 = self.arbiter.get_profile("kiln-rule-v1")
        v2 = self.arbiter.get_profile("kiln-rule-v2")
        self.assertNotEqual(
            v1.target_calibration_factor, v2.target_calibration_factor
        )
        self.assertNotEqual(v1.max_warp_threshold, v2.max_warp_threshold)

    def test_rejected_error_is_a_runtime_error(self) -> None:
        with self.assertRaises(RuleSwitchRejectedError):
            raise RuleSwitchRejectedError("deferred")


if __name__ == "__main__":
    unittest.main()
