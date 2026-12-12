"""Unit tests for top-level pipeline, HTTP router dispatch, smoke server, and CLI."""

from __future__ import annotations

import io
import json
import threading
import unittest
import urllib.request
from contextlib import redirect_stdout

from zisha_kiln_align.cli import main as cli_main
from zisha_kiln_align.firing_parity_probe import FiringParityProbeService
from zisha_kiln_align.http_api import KilnHttpApp, build_http_server
from zisha_kiln_align.pipeline import ZishaKilnPipeline


def _sample_dicts(n: int = 8) -> list[dict[str, object]]:
    probe = FiringParityProbeService()
    samples = probe.generate_synthetic_kiln_samples(num_items=n, seed=15)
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
        for s in samples
    ]


class TestApiAndCli(unittest.TestCase):
    """Verify HTTP dispatch, ephemeral HTTP smoke server, rollback propagation, and CLI."""

    def test_direct_http_dispatch_healthz_routes_and_not_found(self) -> None:
        pipeline = ZishaKilnPipeline(db_path=":memory:")
        try:
            app = KilnHttpApp(pipeline)
            s_health, b_health = app.dispatch("GET", "/healthz")
            self.assertEqual(s_health, 200)
            self.assertEqual(b_health["status"], "ok")

            s_routes, b_routes = app.dispatch("GET", "/routes")
            self.assertEqual(s_routes, 200)
            paths = {r["path"] for r in b_routes["routes"]}
            self.assertIn("/api/v1/kiln-batches", paths)
            self.assertIn("/api/v1/ledger/rollback", paths)

            s_404, _ = app.dispatch("GET", "/nonexistent")
            self.assertEqual(s_404, 404)
        finally:
            pipeline.close()

    def test_direct_http_batch_submit_conflict_and_rollback(self) -> None:
        pipeline = ZishaKilnPipeline(db_path=":memory:")
        try:
            app = KilnHttpApp(pipeline)
            payload = {
                "batch_key": "http-b1",
                "expected_generation": 0,
                "cycle_cutoff_ts": 1700010000,
                "micro_batch_size": 3,
                "samples": _sample_dicts(9),
            }
            s1, b1 = app.dispatch("POST", "/api/v1/kiln-batches", payload)
            self.assertEqual(s1, 200)
            self.assertEqual(b1["generation"], 1)

            s_replay, b_replay = app.dispatch("POST", "/api/v1/kiln-batches", payload)
            self.assertEqual(s_replay, 200)
            self.assertEqual(b_replay["status"], "idempotent_replay")

            stale = dict(payload, batch_key="http-b2", expected_generation=0)
            s_conflict, _ = app.dispatch("POST", "/api/v1/kiln-batches", stale)
            self.assertEqual(s_conflict, 409)

            s_rb, b_rb = app.dispatch(
                "POST",
                "/api/v1/ledger/rollback",
                {"target_generation": 0, "expected_generation": 1},
            )
            self.assertEqual(s_rb, 200)
            self.assertEqual(b_rb["to_generation"], 0)

            s_state, b_state = app.dispatch("GET", "/api/v1/ledger/state")
            self.assertEqual(s_state, 200)
            self.assertEqual(b_state["active_generation"], 0)
        finally:
            pipeline.close()

    def test_direct_http_parity_endpoint_and_bad_request_guard(self) -> None:
        pipeline = ZishaKilnPipeline(db_path=":memory:")
        try:
            app = KilnHttpApp(pipeline)
            s_par, b_par = app.dispatch(
                "POST",
                "/api/v1/parity/check",
                {"samples": _sample_dicts(12), "cycle_cutoff_ts": 1700010000},
            )
            self.assertEqual(s_par, 200)
            self.assertTrue(b_par["all_match"])

            s_bad, _ = app.dispatch("POST", "/api/v1/kiln-batches", {"batch_key": ""})
            self.assertEqual(s_bad, 400)
        finally:
            pipeline.close()

    def test_ephemeral_port_http_server_smoke(self) -> None:
        pipeline = ZishaKilnPipeline(db_path=":memory:")
        app = KilnHttpApp(pipeline)
        server = build_http_server(app, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            pipeline.close()

    def test_cli_demo_command_outputs_valid_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["demo", "--items", "12"])
        self.assertEqual(code, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["cycle_1_replay_status"], "idempotent_replay")
        self.assertTrue(parsed["parity_all_match"])
        self.assertEqual(parsed["final_ledger_state"]["active_generation"], 1)

    def test_cli_bench_command_outputs_memory_metrics(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["bench", "--items", "60", "--batches", "5"])
        self.assertEqual(code, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["total_items"], 60)
        self.assertGreater(parsed["peak_memory_kib"], 0.0)

    def test_cli_fault_replay_command_passes(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["fault-replay"])
        self.assertEqual(code, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["all_passed"])


if __name__ == "__main__":
    unittest.main()
