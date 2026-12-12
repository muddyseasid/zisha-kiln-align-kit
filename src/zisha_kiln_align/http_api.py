"""HTTP API service with explicit method+path dispatch table and ThreadingHTTPServer."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

from .kiln_car_intake import KilnSampleRaw
from .kiln_ckpt_ledger import (
    EpochFenceError,
    IdempotencyPayloadConflictError,
    LedgerNotFoundError,
    OptimisticGenerationConflictError,
    RuleVersionFenceError,
)
from .pipeline import ZishaKilnPipeline
from .rule_switch_arbiter import RuleSwitchRejectedError, UnknownRuleVersionError

HandlerFn = Callable[[dict[str, Any]], tuple[int, dict[str, Any]]]


class KilnHttpApp:
    """Pure-Python HTTP dispatch router testable directly without sockets."""

    def __init__(self, pipeline: ZishaKilnPipeline) -> None:
        self._pipeline = pipeline
        self._routes: dict[tuple[str, str], HandlerFn] = {
            ("GET", "/healthz"): self._handle_healthz,
            ("GET", "/routes"): self._handle_routes,
            ("POST", "/api/v1/kiln-batches"): self._handle_submit_batch,
            ("GET", "/api/v1/ledger/state"): self._handle_ledger_state,
            ("POST", "/api/v1/ledger/rollback"): self._handle_ledger_rollback,
            ("POST", "/api/v1/parity/check"): self._handle_parity_check,
            ("POST", "/api/v1/rules/switch/evaluate"): self._handle_rule_switch_evaluate,
            ("POST", "/api/v1/rules/switch"): self._handle_rule_switch,
        }

    @property
    def registered_routes(self) -> list[dict[str, str]]:
        """List registered HTTP methods and paths in deterministic order."""
        return [
            {"method": method, "path": path}
            for method, path in sorted(self._routes.keys())
        ]

    def dispatch(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP request via the explicit method+path routing table."""
        clean_path = path.split("?", 1)[0]
        handler = self._routes.get((method.upper(), clean_path))
        if handler is None:
            return int(HTTPStatus.NOT_FOUND), {
                "error": "route_not_found",
                "method": method.upper(),
                "path": clean_path,
            }
        try:
            return handler(payload or {})
        except (
            OptimisticGenerationConflictError,
            IdempotencyPayloadConflictError,
            EpochFenceError,
            RuleVersionFenceError,
            RuleSwitchRejectedError,
        ) as exc:
            return int(HTTPStatus.CONFLICT), {"error": "conflict", "detail": str(exc)}
        except (LedgerNotFoundError, UnknownRuleVersionError) as exc:
            return int(HTTPStatus.NOT_FOUND), {"error": "not_found", "detail": str(exc)}
        except (ValueError, KeyError, TypeError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": "bad_request", "detail": str(exc)}

    def _handle_healthz(self, _payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Return service liveness and current active generation."""
        state = self._pipeline.get_ledger_state()
        return int(HTTPStatus.OK), {
            "status": "ok",
            "service": "zisha_kiln_align",
            "active_generation": state["active_generation"],
            "epoch": state["epoch"],
            "journal_mode": state["journal_mode"],
        }

    def _handle_routes(self, _payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Return registered API endpoints."""
        return int(HTTPStatus.OK), {"routes": self.registered_routes}

    def _handle_submit_batch(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Validate and submit a firing batch through the alignment pipeline."""
        batch_key = str(payload.get("batch_key", "")).strip()
        if not batch_key:
            raise ValueError("Missing required field 'batch_key'")
        raw_list = payload.get("samples")
        if not isinstance(raw_list, list) or not raw_list:
            raise ValueError("Field 'samples' must be a non-empty list")

        expected_gen = int(payload.get("expected_generation", 0))
        cutoff_ts = int(payload.get("cycle_cutoff_ts", 1700010000))
        mb_raw = payload.get("micro_batch_size")
        micro_batch_size = int(mb_raw) if mb_raw is not None else None
        shard_by_car = bool(payload.get("shard_by_car", False))

        samples = [KilnSampleRaw.from_dict(item) for item in raw_list]
        result = self._pipeline.submit_firing_cycle(
            batch_key=batch_key,
            raw_samples=samples,
            cycle_cutoff_ts=cutoff_ts,
            expected_generation=expected_gen,
            micro_batch_size=micro_batch_size,
            shard_by_car=shard_by_car,
        )
        return int(HTTPStatus.OK), result.to_dict()

    def _handle_ledger_state(self, _payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Return current SQLite WAL ledger and active model state."""
        return int(HTTPStatus.OK), self._pipeline.get_ledger_state()

    def _handle_ledger_rollback(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Roll back ledger generation and atomically reset downstream modules."""
        if "target_generation" not in payload or "expected_generation" not in payload:
            raise ValueError("Both 'target_generation' and 'expected_generation' are required")
        result = self._pipeline.rollback_version(
            target_generation=int(payload["target_generation"]),
            expected_generation=int(payload["expected_generation"]),
        )
        return int(HTTPStatus.OK), result

    def _handle_rule_switch_evaluate(
        self, payload: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        """Return the system arbiter verdict without mutating the ledger."""
        target = str(payload.get("target_rule_version", "")).strip()
        if not target:
            raise ValueError("Missing required field 'target_rule_version'")
        decision = self._pipeline.evaluate_rule_switch(target)
        return int(HTTPStatus.OK), decision.to_dict()

    def _handle_rule_switch(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Execute a system-decided rule cutover and echo the reason in the receipt."""
        target = str(payload.get("target_rule_version", "")).strip()
        if not target:
            raise ValueError("Missing required field 'target_rule_version'")
        if "expected_generation" not in payload:
            raise ValueError("Missing required field 'expected_generation'")
        force = bool(payload.get("force", False))
        record = self._pipeline.switch_rule_version(
            target_rule_version=target,
            expected_generation=int(payload["expected_generation"]),
            force=force,
        )
        body = {
            "from_generation": record.from_generation,
            "to_generation": record.to_generation,
            "from_rule_version": record.from_rule_version,
            "to_rule_version": record.to_rule_version,
            "epoch": record.epoch,
            "fenced_commits": record.fenced_commits,
            "decision": record.decision.to_dict(),
        }
        return int(HTTPStatus.OK), body

    def _handle_parity_check(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Run six-mode numerical parity check on provided or synthetic samples."""
        raw_list = payload.get("samples")
        cutoff_ts = int(payload.get("cycle_cutoff_ts", 1700010000))
        samples = (
            [KilnSampleRaw.from_dict(item) for item in raw_list]
            if isinstance(raw_list, list) and raw_list
            else None
        )
        report = self._pipeline.run_parity_audit(
            raw_samples=samples,
            cycle_cutoff_ts=cutoff_ts,
        )
        return int(HTTPStatus.OK), report.to_dict()


def build_http_server(
    app: KilnHttpApp,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to the explicit KilnHttpApp router."""

    class KilnRequestHandler(BaseHTTPRequestHandler):
        """JSON request bridge delegating all methods to KilnHttpApp."""

        def _send_json(self, status_code: int, body: dict[str, Any]) -> None:
            encoded = json.dumps(body, sort_keys=True).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def _read_json_body(self) -> dict[str, Any]:
            raw_len = int(self.headers.get("Content-Length", "0"))
            if raw_len <= 0:
                return {}
            raw_bytes = self.rfile.read(raw_len)
            parsed = json.loads(raw_bytes.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON body must be an object")
            return parsed

        def do_GET(self) -> None:  # noqa: N802
            status, body = app.dispatch("GET", self.path)
            self._send_json(status, body)

        def do_POST(self) -> None:  # noqa: N802
            try:
                payload = self._read_json_body()
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(
                    int(HTTPStatus.BAD_REQUEST),
                    {"error": "invalid_json", "detail": str(exc)},
                )
                return
            status, body = app.dispatch("POST", self.path, payload)
            self._send_json(status, body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            """Suppress noisy default stderr logging during requests."""
            return

    return ThreadingHTTPServer((host, port), KilnRequestHandler)
