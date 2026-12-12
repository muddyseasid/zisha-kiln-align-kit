"""Six-mode parity verifier, fault-replay harness, and tracemalloc benchmark probe."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from decimal import Decimal
from typing import Sequence

from ..clay_shrink_scale.contracts import ClayScaleConfig
from ..clay_shrink_scale.service import ClayShrinkScaleService
from ..firing_grad_step.contracts import GenerationFenceError, GradStepConfig, ShrinkageModelState
from ..firing_grad_step.service import FiringGradStepService
from ..kiln_car_intake.contracts import KilnSampleRaw
from ..kiln_car_intake.service import KilnCarIntakeService
from ..kiln_ckpt_ledger.contracts import (
    EpochFenceError,
    IdempotencyPayloadConflictError,
    LedgerGenerationRecord,
    OptimisticGenerationConflictError,
    RuleVersionFenceError,
)
from ..kiln_ckpt_ledger.service import KilnCkptLedgerService
from ..rule_switch_arbiter import InFlightCycle, RuleSwitchArbiter
from ..saggar_shard_fold.contracts import FoldLeaf
from ..saggar_shard_fold.service import SaggarShardFoldService
from ..warp_drift_gate.contracts import DriftGatePolicy
from ..warp_drift_gate.service import WarpDriftGateService
from .contracts import BenchmarkReport, FaultReplayReport, ModeParityTrace, ParityAuditReport


class FiringParityProbeService:
    """Verifies six-mode numerical equivalence, rollback fencing, and O(N) memory scaling."""

    def __init__(self, rule_version: str = "kiln-rule-v1") -> None:
        self._rule_version = rule_version

    def _default_model_state(self) -> ShrinkageModelState:
        return ShrinkageModelState(
            0, self._rule_version,
            (Decimal("0.35"), Decimal("-0.20"), Decimal("0.45"), Decimal("0.18")),
            Decimal("9.60"), 0,
        )

    def generate_synthetic_kiln_samples(
        self,
        num_items: int = 24,
        seed: int = 42,
        temp_offset: float = 1180.0,
        base_ts: int = 1700000000,
    ) -> tuple[KilnSampleRaw, ...]:
        """Generate deterministic multi-kiln-car firing telemetry samples."""
        rng = random.Random(seed)
        cars = ("car-01", "car-02", "car-03", "car-04")
        rows: list[KilnSampleRaw] = []
        for idx in range(num_items):
            m = round(15.0 + rng.uniform(-1.4, 1.4), 4)
            fe = round(0.092 + rng.uniform(-0.015, 0.015), 5)
            td = round(rng.uniform(-4.5, 4.5), 4)
            sk = round(8.5 + rng.uniform(-1.2, 1.2), 4)
            sh = round(
                9.55 + 0.28 * (m - 15.0) - 6.5 * (fe - 0.092)
                + 0.09 * td + 0.14 * (sk - 8.5) + rng.uniform(-0.08, 0.08),
                4,
            )
            rows.append(
                KilnSampleRaw(
                    cars[idx % len(cars)], (idx // len(cars)) + 1, f"zisha-{idx:04d}",
                    base_ts + idx * 15, m, fe, temp_offset + td, sk, sh, False, "zini-huanglong",
                )
            )
        return tuple(rows)

    def _run_mode(
        self, mode: str, raw_samples: Sequence[KilnSampleRaw], cutoff: int
    ) -> ModeParityTrace:
        intake = KilnCarIntakeService()
        scaler = ClayShrinkScaleService(ClayScaleConfig(rule_version=self._rule_version))
        grad = FiringGradStepService(self._default_model_state(), GradStepConfig())
        gate = WarpDriftGateService(DriftGatePolicy(rule_version=self._rule_version, generation=1))

        working = list(raw_samples)
        if mode == "padded":
            working.insert(0, KilnSampleRaw("car-pad", 0, "pad-0", cutoff - 10, 15.0, 0.09, 1180.0, 8.0, 9.5, True))
            working.append(KilnSampleRaw("car-bad", 1, "nan-1", cutoff - 5, math.nan, 0.09, -9999.0, 8.0, math.inf))
            working.append(KilnSampleRaw("car-fut", 2, "fut-2", cutoff + 120, 16.0, 0.10, 1185.0, 9.0, 10.2))
        elif mode == "shuffled":
            random.Random(202611).shuffle(working)

        ing = intake.ingest_batch(working, cycle_cutoff_ts=cutoff)
        mode_map = {
            "single": lambda: intake.chunk_micro_batches(ing.samples, 1),
            "micro": lambda: intake.chunk_micro_batches(ing.samples, 3),
            "shuffled": lambda: intake.chunk_micro_batches(ing.samples, 5),
            "sharded": lambda: tuple(ing.shards.values()),
        }
        groups = mode_map.get(mode, lambda: (ing.samples,))()
        snap = scaler.finalize_snapshot(
            scaler.merge_buckets([scaler.build_bucket(g, generation=0) for g in groups], generation=0)
        )
        all_norm = []
        for idx, group in enumerate(groups):
            norm_g = scaler.transform_samples(group, snap)
            all_norm.extend(norm_g)
            grad.stage_micro_batch(f"{mode}-chunk-{idx}", norm_g, expected_generation=0)

        res = grad.commit_accumulated_step(expected_generation=0)
        dec = gate.evaluate_cycle(
            gate.compute_shard_metrics(all_norm, res.new_state), res.next_generation, self._rule_version
        )
        return ModeParityTrace(
            mode, ing.report.accepted_count, res.digest_hash,
            tuple(str(w) for w in res.new_state.weights), str(res.new_state.bias),
            str(res.mean_mse), str(dec.weighted_warp_score),
        )

    def run_six_mode_parity(
        self,
        raw_samples: Sequence[KilnSampleRaw] | None = None,
        cycle_cutoff_ts: int = 1700010000,
    ) -> ParityAuditReport:
        """Compare single, micro, full, shuffled, sharded, and padded runs bit-for-bit."""
        dataset = (
            tuple(raw_samples)
            if raw_samples is not None
            else self.generate_synthetic_kiln_samples(num_items=24, seed=42)
        )
        traces = tuple(
            self._run_mode(m, dataset, cycle_cutoff_ts)
            for m in ("full", "single", "micro", "shuffled", "sharded", "padded")
        )
        base = traces[0]
        mismatches = tuple(
            f"mode '{t.mode}' diverged from '{base.mode}'"
            for t in traces[1:]
            if (t.digest_hash, t.weights, t.bias, t.mean_mse, t.warp_score)
            != (base.digest_hash, base.weights, base.bias, base.mean_mse, base.warp_score)
        )
        return ParityAuditReport(len(mismatches) == 0, base.mode, len(traces), traces, mismatches)

    def run_fault_replay(self, db_path: str = ":memory:") -> FaultReplayReport:
        """Exercise six-mode parity, rollback fencing, retraction, idempotency, and quarantine."""
        samples = self.generate_synthetic_kiln_samples(num_items=24, seed=77)
        cutoff = 1700010000
        parity = self.run_six_mode_parity(samples, cycle_cutoff_ts=cutoff)
        intake, fold = KilnCarIntakeService(), SaggarShardFoldService()
        scaler = ClayShrinkScaleService(ClayScaleConfig(rule_version=self._rule_version))
        grad = FiringGradStepService(self._default_model_state())
        ledger = KilnCkptLedgerService(db_path=db_path)

        try:
            ing = intake.ingest_batch(samples, cycle_cutoff_ts=cutoff)
            snap = scaler.finalize_snapshot(scaler.build_bucket(ing.samples, generation=0))
            norm = scaler.transform_samples(ing.samples, snap)
            leaves = [FoldLeaf(s.canonical_key, s.kiln_car_id, s.norm_features, s.target) for s in norm]
            full_d = fold.fold_leaves("all", leaves, 0, self._rule_version, vector_dim=4)
            retr = fold.retract_kiln_car(full_d, leaves, "car-02")
            clean = fold.fold_leaves(
                "clean", [lf for lf in leaves if lf.kiln_car_id != "car-02"], 0, self._rule_version, 4
            )
            retraction_exact = retr.updated_digest.digest_hash == clean.digest_hash

            grad.stage_micro_batch("b1", norm, expected_generation=0)
            res1 = grad.commit_accumulated_step(expected_generation=0)
            rec1 = LedgerGenerationRecord(
                res1.next_generation, self._rule_version, res1.new_state.weights, res1.new_state.bias,
                res1.new_state.step_index, snap.means, snap.stds, Decimal("0.15"), 0, cutoff,
            )
            ledger.commit_generation("batch-001", res1.digest_hash, 0, rec1, len(norm))
            replay = ledger.commit_generation("batch-001", res1.digest_hash, 0, rec1, len(norm))
            idempotent_ok = replay.status == "idempotent_replay" and replay.generation == 1

            conflict_rejected = False
            try:
                ledger.commit_generation("batch-001", "tampered-hash", 0, rec1, len(norm))
            except IdempotencyPayloadConflictError:
                conflict_rejected = True

            grad.stage_micro_batch("partial-gen1", norm[:4], expected_generation=1)
            rb = ledger.rollback_to_generation(target_generation=0, expected_generation=1)
            restored = ShrinkageModelState(
                rb.restored_record.generation, rb.restored_record.rule_version,
                rb.restored_record.weights, rb.restored_record.bias, rb.restored_record.step_index,
            )
            discarded = grad.rollback_to_snapshot(restored)
            rollback_fenced = False
            try:
                grad.stage_micro_batch("stale-gen1", norm[:2], expected_generation=1)
            except GenerationFenceError:
                rollback_fenced = True
            try:
                ledger.commit_generation("stale-ledger", "h", 1, rec1, 2)
                rollback_fenced = False
            except OptimisticGenerationConflictError:
                pass

            gate = WarpDriftGateService(DriftGatePolicy(rule_version=self._rule_version, generation=0))
            out_raw = list(samples) + [
                KilnSampleRaw("car-99", 1, "spike-01", cutoff - 1, 15.0, 0.09, 1180.0, 8.5, 22.5)
            ]
            norm_out = scaler.transform_samples(intake.ingest_batch(out_raw, cutoff).samples, snap)
            dec_out = gate.evaluate_cycle(gate.compute_shard_metrics(norm_out, restored), 0, self._rule_version)
            quarantine_ok = "car-99" in dec_out.quarantined_cars

            # Epoch fence: an in-flight result computed before a rollback must be rejected.
            fresh = KilnCkptLedgerService(db_path=":memory:")
            try:
                pinned = fresh.commit_generation(
                    "epoch-b1", "h-e1", 0,
                    LedgerGenerationRecord(
                        1, self._rule_version, restored.weights, restored.bias, 1,
                        snap.means, snap.stds, Decimal("0.10"), 0, cutoff,
                    ),
                    len(norm),
                )
                fresh.rollback_to_generation(target_generation=0, expected_generation=1)
                epoch_blocked = False
                try:
                    fresh.commit_generation(
                        "in-flight-stale", "h-e2", 0,
                        LedgerGenerationRecord(
                            1, self._rule_version, restored.weights, restored.bias, 1,
                            snap.means, snap.stds, Decimal("0.11"), 0, cutoff,
                        ),
                        3,
                        expected_epoch=pinned.epoch,
                        expected_rule_version=self._rule_version,
                    )
                except EpochFenceError:
                    epoch_blocked = True

                rule_blocked = False
                try:
                    fresh.commit_generation(
                        "wrong-rule", "h-e3", 0,
                        LedgerGenerationRecord(
                            1, "kiln-rule-v2", restored.weights, restored.bias, 1,
                            snap.means, snap.stds, Decimal("0.12"), 0, cutoff,
                        ),
                        3,
                        expected_rule_version=self._rule_version,
                    )
                except RuleVersionFenceError:
                    rule_blocked = True
            finally:
                fresh.close()
            epoch_fence_ok = epoch_blocked and rule_blocked

            # Arbiter: temperature-critical in-flight cycles force a deferred switch,
            # while a quiescent kiln is approved immediately with an explicit reason.
            arbiter = RuleSwitchArbiter()
            deferred = arbiter.evaluate_switch(
                "kiln-rule-v2", self._rule_version,
                (InFlightCycle("crit-car", self._rule_version, 0, 1, (Decimal("1221.0"),)),),
            )
            approved = arbiter.evaluate_switch("kiln-rule-v2", self._rule_version, ())
            arbiter_ok = (
                deferred.action == "defer"
                and deferred.reason_code == "temperature_critical_in_flight"
                and approved.action == "switch_now"
                and bool(approved.reason)
            )

            all_ok = all([
                parity.all_match, rollback_fenced, discarded == 1,
                retraction_exact, idempotent_ok, conflict_rejected, quarantine_ok,
                epoch_fence_ok, arbiter_ok,
            ])
            return FaultReplayReport(
                parity.all_match, rollback_fenced, discarded, retraction_exact,
                idempotent_ok, conflict_rejected, quarantine_ok,
                epoch_fence_ok, arbiter_ok, all_ok,
            )
        finally:
            ledger.close()

    def run_benchmark(self, total_items: int = 600, batches: int = 20) -> BenchmarkReport:
        """Measure micro-batch throughput, P95 latency, and tracemalloc peak KiB."""
        if total_items <= 0 or batches <= 0:
            raise ValueError("total_items and batches must be positive")
        per_batch = max(1, total_items // batches)
        actual_items = per_batch * batches
        intake, scaler = KilnCarIntakeService(), ClayShrinkScaleService()
        grad = FiringGradStepService(self._default_model_state())
        latencies: list[float] = []

        tracemalloc.start()
        t0 = time.perf_counter()
        try:
            for b_idx in range(batches):
                b0 = time.perf_counter()
                raw = self.generate_synthetic_kiln_samples(num_items=per_batch, seed=100 + b_idx)
                ing = intake.ingest_batch(raw, cycle_cutoff_ts=1700500000)
                snap = scaler.finalize_snapshot(scaler.build_bucket(ing.samples, generation=b_idx))
                norm = scaler.transform_samples(ing.samples, snap)
                grad.stage_micro_batch(f"bench-{b_idx}", norm, expected_generation=b_idx)
                grad.commit_accumulated_step(expected_generation=b_idx)
                latencies.append((time.perf_counter() - b0) * 1000.0)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        latencies.sort()
        p95_idx = min(len(latencies) - 1, int(math.ceil(0.95 * len(latencies))) - 1)
        return BenchmarkReport(
            actual_items, batches, elapsed_ms, actual_items / max(elapsed_ms / 1000.0, 1e-6),
            latencies[p95_idx], peak_bytes / 1024.0, peak_bytes / float(actual_items),
        )
