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
    EpochFenceError,
    IdempotencyPayloadConflictError,
    LedgerGenerationRecord,
    LedgerNotFoundError,
    LedgerStateView,
    OptimisticGenerationConflictError,
    RetractionEntry,
    RollbackRecord,
    RuleVersionFenceError,
)

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS kiln_generations (generation INTEGER PRIMARY KEY, rule_version TEXT NOT NULL, weights_json TEXT NOT NULL, bias TEXT NOT NULL, step_index INTEGER NOT NULL, scaler_json TEXT NOT NULL, warp_score TEXT NOT NULL, parent_generation INTEGER NOT NULL, is_active INTEGER NOT NULL DEFAULT 1, created_ts INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS firing_commits (batch_key TEXT PRIMARY KEY, generation INTEGER NOT NULL, payload_hash TEXT NOT NULL, status TEXT NOT NULL, sample_count INTEGER NOT NULL, rule_version TEXT NOT NULL DEFAULT 'kiln-rule-v1', created_ts INTEGER NOT NULL)",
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
            self._migrate_legacy_commit_rule_version()
        return mode

    def _migrate_legacy_commit_rule_version(self) -> None:
        """Backfill rule_version on pre-upgrade ledgers that lack the column."""
        cols = {
            str(r["name"])
            for r in self._conn.execute("PRAGMA table_info(firing_commits)").fetchall()
        }
        if "rule_version" in cols:
            return
        self._conn.execute(
            "ALTER TABLE firing_commits ADD COLUMN rule_version TEXT NOT NULL DEFAULT 'kiln-rule-v1'"
        )
        self._conn.execute(
            "UPDATE firing_commits SET rule_version = ("
            "SELECT g.rule_version FROM kiln_generations g "
            "WHERE g.generation = firing_commits.generation) "
            "WHERE rule_version IS NULL OR rule_version = ''"
        )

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
                str(row["rule_version"]),
            )

    def commit_generation(
        self,
        batch_key: str,
        payload_hash: str,
        expected_generation: int,
        record: LedgerGenerationRecord,
        sample_count: int,
        expected_epoch: int | None = None,
        expected_rule_version: str | None = None,
    ) -> CommitReceipt:
        """Atomically persist a generation with idempotency, epoch, and rule fencing.

        The epoch fence rejects any in-flight result computed before a rollback or
        rule cutover (both of which bump the epoch), and the rule-version fence
        guarantees that quality control and weight bookkeeping post under one rule.
        """
        with self._write_tx():
            active_gen, epoch, active_rule = self._read_head()
            existing = self._conn.execute("SELECT * FROM firing_commits WHERE batch_key = ?", (batch_key,)).fetchone()
            if existing is not None:
                if str(existing["payload_hash"]) == payload_hash:
                    return CommitReceipt(
                        batch_key, int(existing["generation"]), epoch, payload_hash,
                        "idempotent_replay", int(existing["sample_count"]),
                        str(existing["rule_version"]),
                    )
                raise IdempotencyPayloadConflictError(f"Batch key '{batch_key}' committed with conflicting payload hash")
            if expected_epoch is not None and expected_epoch != epoch:
                raise EpochFenceError(
                    f"Epoch fence rejected commit for '{batch_key}': "
                    f"request pinned epoch {expected_epoch}, head epoch {epoch}; "
                    "an in-flight result computed before a rollback/cutover cannot be posted"
                )
            if expected_rule_version is not None and expected_rule_version != active_rule:
                raise RuleVersionFenceError(
                    f"Rule-version fence rejected commit for '{batch_key}': "
                    f"computed under '{expected_rule_version}', head runs '{active_rule}'"
                )
            if record.rule_version != active_rule:
                raise RuleVersionFenceError(
                    f"Rule-version fence rejected commit for '{batch_key}': "
                    f"record rule '{record.rule_version}' diverges from head rule '{active_rule}'"
                )
            if active_gen != expected_generation:
                raise OptimisticGenerationConflictError(f"Expected generation {expected_generation}, active {active_gen}")

            next_epoch = epoch + 1
            self._insert_generation_row(record)
            self._conn.execute(
                "INSERT INTO firing_commits (batch_key, generation, payload_hash, status, sample_count, rule_version, created_ts) VALUES (?, ?, ?, 'committed', ?, ?, ?)",
                (batch_key, record.generation, payload_hash, sample_count, record.rule_version, record.created_ts),
            )
            self._conn.execute(
                "UPDATE ledger_head SET active_generation = ?, epoch = ?, rule_version = ? WHERE singleton_id = 1",
                (record.generation, next_epoch, record.rule_version),
            )
            return CommitReceipt(
                batch_key, record.generation, next_epoch, payload_hash,
                "committed", sample_count, record.rule_version,
            )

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

    def cutover_to_rule_version(
        self,
        target_rule_version: str,
        expected_generation: int,
        expected_epoch: int | None = None,
    ) -> RollbackRecord:
        """Anchor the ledger head onto the latest generation of another rule version.

        This reuses the rollback write path: it fences every commit newer than the
        target anchor and bumps the epoch, so any in-flight result computed under
        the previous rule is rejected by the epoch/rule fences rather than posted.
        """
        with self._write_tx():
            active_gen, epoch, active_rule = self._read_head()
            if active_gen != expected_generation:
                raise OptimisticGenerationConflictError(
                    f"Cutover expected generation {expected_generation}, active {active_gen}"
                )
            if expected_epoch is not None and expected_epoch != epoch:
                raise EpochFenceError(
                    f"Cutover epoch fence: pinned {expected_epoch}, head {epoch}"
                )
            if target_rule_version == active_rule:
                raise RuleVersionFenceError(
                    f"Rule version '{target_rule_version}' is already active"
                )
            target_row = self._conn.execute(
                "SELECT * FROM kiln_generations WHERE rule_version = ? AND is_active = 1 "
                "ORDER BY generation DESC LIMIT 1",
                (target_rule_version,),
            ).fetchone()
            if target_row is None:
                # First activation of this rule: mint an anchor generation that
                # inherits current weights/scaler state but is bound to the new
                # rule version, so quality control and weights share one rule.
                anchor = self._row_to_record(
                    self._conn.execute(
                        "SELECT * FROM kiln_generations WHERE generation = ?",
                        (active_gen,),
                    ).fetchone()
                )
                anchor_generation = active_gen + 1
                anchor_row = LedgerGenerationRecord(
                    generation=anchor_generation,
                    rule_version=target_rule_version,
                    weights=anchor.weights,
                    bias=anchor.bias,
                    step_index=anchor.step_index,
                    scaler_means=anchor.scaler_means,
                    scaler_stds=anchor.scaler_stds,
                    warp_score=anchor.warp_score,
                    parent_generation=active_gen,
                    created_ts=int(time.time()),
                )
                self._insert_generation_row(anchor_row)
                target_row = self._conn.execute(
                    "SELECT * FROM kiln_generations WHERE generation = ?",
                    (anchor_generation,),
                ).fetchone()

            target_generation = int(target_row["generation"])
            self._conn.execute(
                "UPDATE kiln_generations SET is_active = CASE WHEN generation <= ? THEN 1 ELSE 0 END",
                (target_generation,),
            )
            cur = self._conn.execute(
                "UPDATE firing_commits SET status = 'rolled_back' "
                "WHERE generation > ? AND status = 'committed'",
                (target_generation,),
            )
            restored = self._row_to_record(target_row)
            next_epoch = epoch + 1
            self._conn.execute(
                "UPDATE ledger_head SET active_generation = ?, epoch = ?, rule_version = ? WHERE singleton_id = 1",
                (restored.generation, next_epoch, restored.rule_version),
            )
            return RollbackRecord(
                active_gen, restored.generation, next_epoch, restored.rule_version,
                restored, max(0, cur.rowcount),
            )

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
