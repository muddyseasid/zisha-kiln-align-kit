"""Command-line interface for demo, bench, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from .firing_parity_probe import FiringParityProbeService
from .http_api import KilnHttpApp, build_http_server
from .pipeline import ZishaKilnPipeline


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser with demo, bench, fault-replay, and serve subcommands."""
    parser = argparse.ArgumentParser(
        prog="zisha_kiln_align",
        description="Yixing Zisha kiln shrinkage micro-batch alignment and checkpoint CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser(
        "demo",
        help="Run end-to-end firing cycle submission, idempotency, and rollback demo",
    )
    demo_p.add_argument(
        "--db",
        default=":memory:",
        help="SQLite ledger path (default: :memory:)",
    )
    demo_p.add_argument(
        "--items",
        type=int,
        default=24,
        help="Number of synthetic kiln car samples per cycle (default: 24)",
    )

    bench_p = sub.add_parser(
        "bench",
        help="Run O(N) memory and micro-batch throughput benchmark",
    )
    bench_p.add_argument(
        "--items",
        type=int,
        default=600,
        help="Total synthetic firing telemetry items (default: 600)",
    )
    bench_p.add_argument(
        "--batches",
        type=int,
        default=20,
        help="Number of micro-batch cycles (default: 20)",
    )

    fault_p = sub.add_parser(
        "fault-replay",
        help="Run six-mode numerical parity and fault-injection replay suite",
    )
    fault_p.add_argument(
        "--db",
        default=":memory:",
        help="SQLite ledger path for fault replay (default: :memory:)",
    )

    serve_p = sub.add_parser(
        "serve",
        help="Start ThreadingHTTPServer exposing alignment and ledger endpoints",
    )
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    serve_p.add_argument(
        "--db",
        default=os.environ.get("ZISHA_DB_PATH", ":memory:"),
        help="SQLite ledger path (default: $ZISHA_DB_PATH or :memory:)",
    )

    switch_p = sub.add_parser(
        "rule-switch",
        help="Run the system-driven rule-version switch arbitration and optional cutover",
    )
    switch_p.add_argument(
        "--target",
        default="kiln-rule-v2",
        help="Target rule version (default: kiln-rule-v2)",
    )
    switch_p.add_argument(
        "--critical-temp",
        type=float,
        default=None,
        help="Inject an in-flight cycle with this peak temperature (C) to demo deferral",
    )
    switch_p.add_argument(
        "--execute",
        action="store_true",
        help="Execute the cutover when the arbiter returns switch_now instead of only evaluating",
    )
    return parser


def run_demo_command(db_path: str = ":memory:", num_items: int = 24) -> dict[str, object]:
    """Execute multi-car firing cycles, idempotent replay, and rollback demonstration."""
    probe = FiringParityProbeService()
    samples_c1 = probe.generate_synthetic_kiln_samples(num_items=num_items, seed=11)
    samples_c2 = probe.generate_synthetic_kiln_samples(num_items=num_items, seed=22)
    pipeline = ZishaKilnPipeline(db_path=db_path)
    try:
        res1 = pipeline.submit_firing_cycle(
            batch_key="kiln-cycle-001",
            raw_samples=samples_c1,
            cycle_cutoff_ts=1700010000,
            expected_generation=0,
            micro_batch_size=4,
        )
        replay = pipeline.submit_firing_cycle(
            batch_key="kiln-cycle-001",
            raw_samples=samples_c1,
            cycle_cutoff_ts=1700010000,
            expected_generation=0,
            micro_batch_size=4,
        )
        res2 = pipeline.submit_firing_cycle(
            batch_key="kiln-cycle-002",
            raw_samples=samples_c2,
            cycle_cutoff_ts=1700020000,
            expected_generation=1,
            shard_by_car=True,
        )
        rollback = pipeline.rollback_version(target_generation=1, expected_generation=2)
        parity = pipeline.run_parity_audit(samples_c1, cycle_cutoff_ts=1700010000)
        final_state = pipeline.get_ledger_state()
        return {
            "cycle_1": res1.to_dict(),
            "cycle_1_replay_status": replay.receipt.status,
            "cycle_2_generation": res2.receipt.generation,
            "rollback": rollback,
            "parity_all_match": parity.all_match,
            "final_ledger_state": final_state,
        }
    finally:
        pipeline.close()


def run_bench_command(items: int = 600, batches: int = 20) -> dict[str, object]:
    """Execute tracemalloc and throughput benchmark and return JSON-serializable report."""
    probe = FiringParityProbeService()
    report = probe.run_benchmark(total_items=items, batches=batches)
    return report.to_dict()


def run_fault_replay_command(db_path: str = ":memory:") -> tuple[int, dict[str, object]]:
    """Run fault replay and return (exit_code, report_dict)."""
    probe = FiringParityProbeService()
    report = probe.run_fault_replay(db_path=db_path)
    return (0 if report.all_passed else 1), report.to_dict()


def run_rule_switch_command(
    target: str = "kiln-rule-v2",
    critical_temp: float | None = None,
    execute: bool = False,
) -> dict[str, object]:
    """Demonstrate system-driven rule switch arbitration, including critical-car deferral."""
    from decimal import Decimal

    from .rule_switch_arbiter import InFlightCycle

    pipeline = ZishaKilnPipeline(db_path=":memory:")
    try:
        if critical_temp is not None:
            # Inject an in-flight cycle so the arbiter can demonstrate why a fast
            # switch near the temperature-critical window must be deferred.
            pipeline._in_flight["demo-critical-cycle"] = InFlightCycle(  # noqa: SLF001
                batch_key="demo-critical-cycle",
                rule_version=pipeline.get_ledger_state()["rule_version"],
                generation=0,
                epoch=1,
                peak_temps_c=(Decimal(str(critical_temp)),),
            )
        decision = pipeline.evaluate_rule_switch(target)
        output: dict[str, object] = {"decision": decision.to_dict()}
        if execute and decision.action == "switch_now":
            head = pipeline.get_ledger_state()
            record = pipeline.switch_rule_version(
                target_rule_version=target,
                expected_generation=int(head["active_generation"]),
            )
            output["cutover"] = {
                "from_generation": record.from_generation,
                "to_generation": record.to_generation,
                "from_rule_version": record.from_rule_version,
                "to_rule_version": record.to_rule_version,
                "epoch": record.epoch,
                "fenced_commits": record.fenced_commits,
            }
        return output
    finally:
        pipeline.close()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint dispatching demo, bench, fault-replay, and serve commands."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        output = run_demo_command(db_path=args.db, num_items=args.items)
        print(json.dumps(output, indent=2, sort_keys=True))
        return 0

    if args.command == "bench":
        output = run_bench_command(items=args.items, batches=args.batches)
        print(json.dumps(output, indent=2, sort_keys=True))
        return 0

    if args.command == "fault-replay":
        code, output = run_fault_replay_command(db_path=args.db)
        print(json.dumps(output, indent=2, sort_keys=True))
        return code

    if args.command == "rule-switch":
        output = run_rule_switch_command(
            target=args.target,
            critical_temp=args.critical_temp,
            execute=args.execute,
        )
        print(json.dumps(output, indent=2, sort_keys=True, ensure_ascii=False))
        return 0

    if args.command == "serve":
        pipeline = ZishaKilnPipeline(db_path=args.db)
        app = KilnHttpApp(pipeline)
        server = build_http_server(app, host=args.host, port=args.port)
        print(
            json.dumps(
                {
                    "event": "server_started",
                    "host": args.host,
                    "port": args.port,
                    "routes": app.registered_routes,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return 0

    print(json.dumps({"error": "unknown_command", "command": args.command}), file=sys.stderr)
    return 2
