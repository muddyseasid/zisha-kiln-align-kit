"""HTTP dispatch tests for rule-switch arbitration and cutover endpoints."""

from __future__ import annotations

import unittest

from zisha_kiln_align.firing_parity_probe import FiringParityProbeService
from zisha_kiln_align.http_api import KilnHttpApp
from zisha_kiln_align.pipeline import ZishaKilnPipeline


def _samples(n: int = 16):
    probe = FiringParityProbeService()
    return [
        {
            "kiln_car_id": s.kiln_car_id,
            "saggar_pos": s.saggar_pos,
            "sample_id": s.sample_id,
            "event_ts": s.event_ts,
            "clay_moisture_pct": s.clay_moisture_pct,
            "iron_oxide_ratio": s.iron_oxide_ratio,
            "peak_temp_c": s.peak_temp_c,
            "soak_hours": s.soak_hours,
            "linear_shrinkage_pct": s.linear_shrinkage_pct,
            "is_padding": s.is_padding,
        }
        for s in probe.generate_synthetic_kiln_samples(num_items=n, seed=31)
    ]


class TestRuleSwitchHttp(unittest.TestCase):
    """Verify the evaluate/execute rule-switch routes and their receipt reasons."""

    def test_evaluate_and_execute_switch_routes(self) -> None:
        pipe = ZishaKilnPipeline(":memory:")
        try:
            app = KilnHttpApp(pipe)
            paths = {r["path"] for r in app.registered_routes}
            self.assertIn("/api/v1/rules/switch/evaluate", paths)
            self.assertIn("/api/v1/rules/switch", paths)

            s_eval, b_eval = app.dispatch(
                "POST", "/api/v1/rules/switch/evaluate",
                {"target_rule_version": "kiln-rule-v2"},
            )
            self.assertEqual(s_eval, 200)
            self.assertEqual(b_eval["action"], "switch_now")
            self.assertTrue(b_eval["reason"])

            s_bad, b_bad = app.dispatch(
                "POST", "/api/v1/rules/switch/evaluate", {"target_rule_version": ""}
            )
            self.assertEqual(s_bad, 400)

            s_unknown, b_unknown = app.dispatch(
                "POST", "/api/v1/rules/switch/evaluate",
                {"target_rule_version": "nope"},
            )
            self.assertEqual(s_unknown, 200)
            self.assertEqual(b_unknown["action"], "reject")
            self.assertEqual(b_unknown["reason_code"], "unknown_rule_version")

            s_exec, b_exec = app.dispatch(
                "POST", "/api/v1/rules/switch",
                {"target_rule_version": "kiln-rule-v2", "expected_generation": 0},
            )
            self.assertEqual(s_exec, 200)
            self.assertEqual(b_exec["to_rule_version"], "kiln-rule-v2")
            self.assertEqual(b_exec["decision"]["action"], "switch_now")

            # A post-cutover batch must run and book under v2.
            s_commit, b_commit = app.dispatch(
                "POST", "/api/v1/kiln-batches",
                {
                    "batch_key": "v2-batch",
                    "expected_generation": b_exec["to_generation"],
                    "cycle_cutoff_ts": 1700010000,
                    "micro_batch_size": 4,
                    "samples": _samples(),
                },
            )
            self.assertEqual(s_commit, 200)
            self.assertEqual(b_commit["rule_version"], "kiln-rule-v2")
        finally:
            pipe.close()

    def test_deferred_switch_returns_conflict_with_reason(self) -> None:
        from decimal import Decimal

        from zisha_kiln_align.rule_switch_arbiter import InFlightCycle

        pipe = ZishaKilnPipeline(":memory:")
        try:
            app = KilnHttpApp(pipe)
            pipe._in_flight["hot"] = InFlightCycle(  # noqa: SLF001
                "hot", "kiln-rule-v1", 0, 1, (Decimal("1221.5"),)
            )
            status, body = app.dispatch(
                "POST", "/api/v1/rules/switch",
                {"target_rule_version": "kiln-rule-v2", "expected_generation": 0},
            )
            self.assertEqual(status, 409)
            self.assertIn("temperature_critical_in_flight", body["detail"])
        finally:
            pipe.close()


if __name__ == "__main__":
    unittest.main()
