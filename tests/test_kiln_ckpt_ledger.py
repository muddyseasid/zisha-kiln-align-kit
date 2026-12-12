"""Unit tests for kiln_ckpt_ledger SQLite WAL persistence, idempotency, and rollback."""

from __future__ import annotations

import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from zisha_kiln_align.kiln_ckpt_ledger import (
    IdempotencyPayloadConflictError,
    KilnCkptLedgerService,
    LedgerGenerationRecord,
    LedgerNotFoundError,
    OptimisticGenerationConflictError,
)


def _record(gen: int, parent: int, rule_version: str = "kiln-rule-v1") -> LedgerGenerationRecord:
    return LedgerGenerationRecord(
        generation=gen,
        rule_version=rule_version,
        weights=(
            Decimal("0.35") + Decimal(gen) * Decimal("0.01"),
            Decimal("-0.20"),
            Decimal("0.45"),
            Decimal("0.18"),
        ),
        bias=Decimal("9.60") + Decimal(gen) * Decimal("0.02"),
        step_index=gen,
        scaler_means=(Decimal("15.0"), Decimal("0.09"), Decimal("1180.0"), Decimal("8.5")),
        scaler_stds=(Decimal("0.8"), Decimal("0.01"), Decimal("2.1"), Decimal("0.5")),
        warp_score=Decimal("0.18"),
        parent_generation=parent,
        created_ts=1700000000 + gen * 60,
    )


class TestKilnCkptLedger(unittest.TestCase):
    """Verify SQLite WAL journal, BEGIN IMMEDIATE concurrency, idempotency, and rollback."""

    def test_file_backed_ledger_enables_wal_mode_and_persists_generations(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "kiln_ledger.sqlite3"
            ledger = KilnCkptLedgerService(db_path=db_path)
            try:
                self.assertEqual(ledger.journal_mode, "wal")
                receipt = ledger.commit_generation("b-01", "hash-a", 0, _record(1, 0), 12)
                self.assertEqual(receipt.status, "committed")
                self.assertEqual(receipt.generation, 1)
            finally:
                ledger.close()

            reopened = KilnCkptLedgerService(db_path=db_path)
            try:
                view = reopened.get_state_view()
                self.assertEqual(view.active_generation, 1)
                self.assertEqual(view.committed_batches, 1)
            finally:
                reopened.close()

    def test_idempotent_batch_replay_and_payload_hash_conflict(self) -> None:
        ledger = KilnCkptLedgerService(db_path=":memory:")
        try:
            r1 = ledger.commit_generation("batch-k1", "sha-ok", 0, _record(1, 0), 10)
            r2 = ledger.commit_generation("batch-k1", "sha-ok", 0, _record(1, 0), 10)
            self.assertEqual(r1.status, "committed")
            self.assertEqual(r2.status, "idempotent_replay")
            self.assertEqual(r2.generation, 1)
            self.assertEqual(ledger.get_state_view().active_generation, 1)

            with self.assertRaises(IdempotencyPayloadConflictError):
                ledger.commit_generation("batch-k1", "sha-other", 1, _record(2, 1), 10)
        finally:
            ledger.close()

    def test_optimistic_generation_conflict_rejects_stale_commit(self) -> None:
        ledger = KilnCkptLedgerService(db_path=":memory:")
        try:
            ledger.commit_generation("b1", "h1", 0, _record(1, 0), 8)
            with self.assertRaises(OptimisticGenerationConflictError):
                ledger.commit_generation("b2", "h2", 0, _record(2, 1), 8)
            self.assertEqual(ledger.get_state_view().active_generation, 1)
        finally:
            ledger.close()

    def test_late_kiln_car_retraction_records_entry_and_bumps_epoch(self) -> None:
        ledger = KilnCkptLedgerService(db_path=":memory:")
        try:
            ledger.commit_generation("b1", "h1", 0, _record(1, 0), 12)
            before_epoch = ledger.get_state_view().epoch
            entry = ledger.retract_kiln_car("car-03", expected_generation=1, reason="cracked_saggar")
            self.assertEqual(entry.kiln_car_id, "car-03")
            self.assertEqual(entry.generation, 1)
            view = ledger.get_state_view()
            self.assertEqual(view.epoch, before_epoch + 1)
            self.assertEqual(len(view.retracted_cars), 1)
        finally:
            ledger.close()

    def test_rollback_restores_generation_and_fences_superseded_commits(self) -> None:
        ledger = KilnCkptLedgerService(db_path=":memory:")
        try:
            ledger.commit_generation("b1", "h1", 0, _record(1, 0), 12)
            ledger.commit_generation("b2", "h2", 1, _record(2, 1), 12)
            rb = ledger.rollback_to_generation(target_generation=1, expected_generation=2)
            self.assertEqual(rb.from_generation, 2)
            self.assertEqual(rb.to_generation, 1)
            self.assertEqual(rb.fenced_commits, 1)

            view = ledger.get_state_view()
            self.assertEqual(view.active_generation, 1)
            self.assertEqual(view.committed_batches, 1)
            b2_lookup = ledger.lookup_commit("b2")
            self.assertIsNotNone(b2_lookup)
            assert b2_lookup is not None
            self.assertEqual(b2_lookup.status, "rolled_back")
        finally:
            ledger.close()

    def test_rollback_validation_for_missing_or_stale_generation(self) -> None:
        ledger = KilnCkptLedgerService(db_path=":memory:")
        try:
            with self.assertRaises(LedgerNotFoundError):
                ledger.rollback_to_generation(target_generation=5, expected_generation=0)
            with self.assertRaises(OptimisticGenerationConflictError):
                ledger.rollback_to_generation(target_generation=0, expected_generation=3)
        finally:
            ledger.close()


if __name__ == "__main__":
    unittest.main()
