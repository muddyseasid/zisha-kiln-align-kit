"""SQLite WAL checkpoint ledger with BEGIN IMMEDIATE optimistic concurrency."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from typing import Iterator

from .contracts import (
    CommitReceipt,
    IdempotencyPayloadConflictError,
    LedgerGenerationRecord,
    LedgerNotFoundError,
    LedgerStateView,
    OptimisticGenerationConflictError,
    RetractionEntry,
    RollbackRecord,
)

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS kiln_generations (generation INTEGER PRIMARY KEY, rule_version TEXT NOT NULL, weights_json TEXT NOT NULL, bias TEXT NOT NULL, step_index INTEGER NOT NULL, scaler_json TEXT NOT NULL, warp_score TEXT NOT NULL, parent_generation INTEGER NOT NULL, is_active INTEGER NOT NULL DEFAULT 1, created_ts INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS firing_commits (batch_key TEXT PRIMARY KEY, generation INTEGER NOT NULL, payload_hash TEXT NOT NULL, status TEXT NOT NULL, sample_count INTEGER NOT NULL, created_ts INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS retracted_cars (retraction_id INTEGER PRIMARY KEY AUTOINCREMENT, kiln_car_id TEXT NOT NULL, generation INTEGER NOT NULL, reason TEXT NOT NULL, created_ts INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS ledger_head (singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1), active_generation INTEGER NOT NULL, epoch INTEGER NOT NULL, rule_version TEXT NOT NULL)",
)


class KilnCkptLedgerService:
    """Persists firing model checkpoints, idempotent commits, retractions, and rollbacks."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        genesis_record: LedgerGenerationRecord | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(db_path), timeout=5.0, isolation_level=None, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        self._journal_mode = self._init_schema()
        self._ensure_genesis(genesis_record)

    @property
    def journal_mode(self) -> str:
        return self._journal_mode

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def _write_tx(self) -> Iterator[None]:
        """Serialize writes inside an explicit SQLite BEGIN IMMEDIATE transaction."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _init_schema(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode=WAL").fetchone()
            mode = str(row[0]).lower() if row else "memory"
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
        with self._write_tx():
            for stmt in _SCHEMA_SQL:
                self._conn.execute(stmt)
        return mode

    def _ensure_genesis(self, genesis: LedgerGenerationRecord | None) -> None:
        seed = genesis or LedgerGenerationRecord(
            0, "kiln-rule-v1", (Decimal("0.35"), Decimal("-0.20"), Decimal("0.45"), Decimal("0.18")),
            Decimal("9.60"), 0, (Decimal("0"),) * 4, (Decimal("1"),) * 4, Decimal("0"), -1, int(time.time()),
        )
        with self._write_tx():
            head = self._conn.execute(
                "SELECT active_generation FROM ledger_head WHERE singleton_id = 1"
            ).fetchone()
            if head is None:
                self._insert_generation_row(seed)
                self._conn.execute(
                    "INSERT INTO ledger_head (singleton_id, active_generation, epoch, rule_version) "
                    "VALUES (1, ?, 1, ?)",
                    (seed.generation, seed.rule_version),
                )

    def _insert_generation_row(self, rec: LedgerGenerationRecord) -> None:
        scaler_json = json.dumps({"means": [str(v) for v in rec.scaler_means], "stds": [str(v) for v in rec.scaler_stds]})
        self._conn.execute(
            "INSERT OR REPLACE INTO kiln_generations (generation, rule_version, weights_json, bias, step_index, scaler_json, warp_score, parent_generation, is_active, created_ts) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)",
            (rec.generation, rec.rule_version, json.dumps([str(w) for w in rec.weights]), str(rec.bias), rec.step_index, scaler_json, str(rec.warp_score), rec.parent_generation, rec.created_ts),
        )

    def _row_to_record(self, row: sqlite3.Row) -> LedgerGenerationRecord:
        w = [Decimal(x) for x in json.loads(row["weights_json"])]
        sc = json.loads(row["scaler_json"])
        m, s = [Decimal(x) for x in sc["means"]], [Decimal(x) for x in sc["stds"]]
        return LedgerGenerationRecord(
            int(row["generation"]), str(row["rule_version"]), (w[0], w[1], w[2], w[3]),
            Decimal(row["bias"]), int(row["step_index"]), (m[0], m[1], m[2], m[3]),
            (s[0], s[1], s[2], s[3]), Decimal(row["warp_score"]),
            int(row["parent_generation"]), int(row["created_ts"]),
        )

    def _read_head(self) -> tuple[int, int, str]:
        head = self._conn.execute(
            "SELECT active_generation, epoch, rule_version FROM ledger_head WHERE singleton_id = 1"
        ).fetchone()
        assert head is not None
        return int(head["active_generation"]), int(head["epoch"]), str(head["rule_version"])

    def get_generation(self, generation: int) -> LedgerGenerationRecord:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM kiln_generations WHERE generation = ?", (generation,)
            ).fetchone()
            if row is None:
                raise LedgerNotFoundError(f"Generation {generation} not found in ledger")
            return self._row_to_record(row)

    def lookup_commit(self, batch_key: str) -> CommitReceipt | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM firing_commits WHERE batch_key = ?", (batch_key,)
            ).fetchone()
            if row is None:
                return None
            _, epoch, _ = self._read_head()
            return CommitReceipt(
                str(row["batch_key"]), int(row["generation"]), epoch,
                str(row["payload_hash"]), str(row["status"]), int(row["sample_count"]),
            )

    def commit_generation(
        self, batch_key: str, payload_hash: str, expected_generation: int, record: LedgerGenerationRecord, sample_count: int
    ) -> CommitReceipt:
        """Atomically persist a generation with idempotency and optimistic locking."""
        with self._write_tx():
            active_gen, epoch, _ = self._read_head()
            existing = self._conn.execute("SELECT * FROM firing_commits WHERE batch_key = ?", (batch_key,)).fetchone()
            if existing is not None:
                if str(existing["payload_hash"]) == payload_hash:
                    return CommitReceipt(batch_key, int(existing["generation"]), epoch, payload_hash, "idempotent_replay", int(existing["sample_count"]))
                raise IdempotencyPayloadConflictError(f"Batch key '{batch_key}' committed with conflicting payload hash")
            if active_gen != expected_generation:
                raise OptimisticGenerationConflictError(f"Expected generation {expected_generation}, active {active_gen}")

            next_epoch = epoch + 1
            self._insert_generation_row(record)
            self._conn.execute(
                "INSERT INTO firing_commits (batch_key, generation, payload_hash, status, sample_count, created_ts) VALUES (?, ?, ?, 'committed', ?, ?)",
                (batch_key, record.generation, payload_hash, sample_count, record.created_ts),
            )
            self._conn.execute(
                "UPDATE ledger_head SET active_generation = ?, epoch = ?, rule_version = ? WHERE singleton_id = 1",
                (record.generation, next_epoch, record.rule_version),
            )
            return CommitReceipt(batch_key, record.generation, next_epoch, payload_hash, "committed", sample_count)

    def retract_kiln_car(
        self, kiln_car_id: str, expected_generation: int, reason: str = "late_car_inspection_retraction", created_ts: int | None = None
    ) -> RetractionEntry:
        """Record a late kiln-car retraction under optimistic generation locking."""
        ts = int(time.time()) if created_ts is None else created_ts
        with self._write_tx():
            active_gen, epoch, _ = self._read_head()
            if active_gen != expected_generation:
                raise OptimisticGenerationConflictError(f"Retraction expected generation {expected_generation}, active {active_gen}")
            cur = self._conn.execute(
                "INSERT INTO retracted_cars (kiln_car_id, generation, reason, created_ts) VALUES (?, ?, ?, ?)",
                (kiln_car_id, active_gen, reason, ts),
            )
            self._conn.execute("UPDATE ledger_head SET epoch = ? WHERE singleton_id = 1", (epoch + 1,))
            return RetractionEntry(int(cur.lastrowid or 0), kiln_car_id, active_gen, reason, ts)

    def rollback_to_generation(self, target_generation: int, expected_generation: int) -> RollbackRecord:
        """Roll the ledger head back to target_generation and fence superseded commits."""
        with self._write_tx():
            active_gen, epoch, _ = self._read_head()
            if active_gen != expected_generation:
                raise OptimisticGenerationConflictError(f"Rollback expected generation {expected_generation}, active {active_gen}")
            target_row = self._conn.execute("SELECT * FROM kiln_generations WHERE generation = ?", (target_generation,)).fetchone()
            if target_row is None:
                raise LedgerNotFoundError(f"Generation {target_generation} does not exist")
            if target_generation > active_gen:
                raise ValueError(f"Cannot roll forward from {active_gen} to {target_generation}")

            self._conn.execute("UPDATE kiln_generations SET is_active = CASE WHEN generation <= ? THEN 1 ELSE 0 END", (target_generation,))
            cur = self._conn.execute("UPDATE firing_commits SET status = 'rolled_back' WHERE generation > ? AND status = 'committed'", (target_generation,))
            restored = self._row_to_record(target_row)
            next_epoch = epoch + 1
            self._conn.execute(
                "UPDATE ledger_head SET active_generation = ?, epoch = ?, rule_version = ? WHERE singleton_id = 1",
                (restored.generation, next_epoch, restored.rule_version),
            )
            return RollbackRecord(active_gen, restored.generation, next_epoch, restored.rule_version, restored, max(0, cur.rowcount))

    def get_state_view(self) -> LedgerStateView:
        """Return a consistent read view of the ledger head and active generation."""
        with self._lock:
            active_gen, epoch, rule_ver = self._read_head()
            active_row = self._conn.execute(
                "SELECT * FROM kiln_generations WHERE generation = ?", (active_gen,)
            ).fetchone()
            assert active_row is not None
            cnt_row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM firing_commits WHERE status = 'committed'"
            ).fetchone()
            retr_rows = self._conn.execute(
                "SELECT * FROM retracted_cars ORDER BY retraction_id ASC"
            ).fetchall()
            retractions = tuple(
                RetractionEntry(
                    int(r["retraction_id"]), str(r["kiln_car_id"]),
                    int(r["generation"]), str(r["reason"]), int(r["created_ts"]),
                )
                for r in retr_rows
            )
            return LedgerStateView(
                active_gen, epoch, rule_ver, self._journal_mode,
                self._row_to_record(active_row), int(cnt_row["cnt"]) if cnt_row else 0, retractions,
            )
