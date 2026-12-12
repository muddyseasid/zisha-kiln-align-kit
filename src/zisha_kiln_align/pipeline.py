"""End-to-end orchestration pipeline propagating version, commits, and rollbacks."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Sequence

from .clay_shrink_scale import ClayScaleConfig, ClayScaleSnapshot, ClayShrinkScaleService
from .firing_grad_step import FiringGradStepService, GradStepConfig, ShrinkageModelState
from .firing_parity_probe import FiringParityProbeService, ParityAuditReport
from .kiln_car_intake import IntakeConfig, KilnCarIntakeService, KilnSampleRaw
from .kiln_ckpt_ledger import (
    CommitReceipt,
    KilnCkptLedgerService,
    LedgerGenerationRecord,
    RollbackRecord,
)
from .saggar_shard_fold import FoldConfig, FoldLeaf, RetractionDelta, SaggarShardFoldService
from .warp_drift_gate import DriftGatePolicy, WarpDriftGateService, WarpGateDecision


def load_default_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load default JSON configuration from config/defaults.json or fallback values."""
    candidate = config_path or (Path(__file__).resolve().parents[2] / "config" / "defaults.json")
    if candidate.is_file():
        return json.loads(candidate.read_text(encoding="utf-8"))
    return {
        "rule_version": "kiln-rule-v1",
        "decimal_precision": 34,
        "quantize_scale": "0.000000000001",
        "initial_learning_rate": "0.04",
        "thermal_lr_decay": "0.05",
        "max_grad_norm": "1.5",
        "initial_weights": ["0.35", "-0.20", "0.45", "0.18"],
        "initial_bias": "9.60",
        "drift_gate": {
            "max_warp_threshold": "1.25",
            "outlier_z_threshold": "3.0",
            "quarantine_residual_limit": "2.40",
            "temperature": "1.0",
        },
        "sensor_sentinel_value": "-9999.0",
    }


@dataclass(frozen=True)
class CycleExecutionResult:
    """Combined output of submitting one kiln firing cycle through all pipeline stages."""

    receipt: CommitReceipt
    accepted_samples: int
    masked_samples: int
    digest_hash: str
    mean_mse: str
    warp_decision: WarpGateDecision
    model_state: ShrinkageModelState

    def to_dict(self) -> dict[str, object]:
        return {
            "batch_key": self.receipt.batch_key,
            "status": self.receipt.status,
            "generation": self.receipt.generation,
            "epoch": self.receipt.epoch,
            "payload_hash": self.receipt.payload_hash,
            "accepted_samples": self.accepted_samples,
            "masked_samples": self.masked_samples,
            "digest_hash": self.digest_hash,
            "mean_mse": self.mean_mse,
            "warp_decision": self.warp_decision.to_dict(),
            "model_state": self.model_state.to_dict(),
        }


class ZishaKilnPipeline:
    """Coordinates intake, scaling, folding, gradient steps, drift gating, and WAL ledger."""

    def __init__(self, db_path: str | Path = ":memory:", config: dict[str, Any] | None = None) -> None:
        cfg = config or load_default_config()
        self._rule_version = str(cfg["rule_version"])
        self._prec = int(cfg["decimal_precision"])
        self._q_scale = Decimal(str(cfg["quantize_scale"]))
        self._base_gate_cfg = cfg["drift_gate"]
        w = [Decimal(str(x)) for x in cfg["initial_weights"]]

        self._intake = KilnCarIntakeService(
            IntakeConfig(Decimal(str(cfg["sensor_sentinel_value"])), decimal_prec=self._prec)
        )
        self._scaler = ClayShrinkScaleService(
            ClayScaleConfig(self._prec, self._q_scale, rule_version=self._rule_version)
        )
        self._fold = SaggarShardFoldService(FoldConfig(self._prec, self._q_scale))
        genesis = LedgerGenerationRecord(
            0, self._rule_version, (w[0], w[1], w[2], w[3]), Decimal(str(cfg["initial_bias"])),
            0, (Decimal("0"),) * 4, (Decimal("1"),) * 4, Decimal("0"), -1, int(time.time()),
        )
        self._ledger = KilnCkptLedgerService(db_path=db_path, genesis_record=genesis)
        active = self._ledger.get_state_view().active_record
        self._grad = FiringGradStepService(
            ShrinkageModelState(
                active.generation, active.rule_version, active.weights, active.bias, active.step_index
            ),
            GradStepConfig(
                Decimal(str(cfg["initial_learning_rate"])), Decimal(str(cfg["thermal_lr_decay"])),
                Decimal(str(cfg["max_grad_norm"])), self._prec, self._q_scale,
            ),
            fold_service=self._fold,
        )
        self._gate = WarpDriftGateService(self._build_gate_policy(active.generation, active.rule_version))
        self._probe = FiringParityProbeService(rule_version=self._rule_version)

    def close(self) -> None:
        self._ledger.close()

    def _build_gate_policy(self, generation: int, rule_version: str) -> DriftGatePolicy:
        g = self._base_gate_cfg
        return DriftGatePolicy(
            rule_version, generation, Decimal(str(g["max_warp_threshold"])),
            Decimal(str(g["outlier_z_threshold"])), Decimal(str(g["quarantine_residual_limit"])),
            Decimal(str(g["temperature"])), self._prec, self._q_scale,
        )

    def _compute_payload_hash(self, raw_samples: Sequence[KilnSampleRaw], cutoff_ts: int) -> str:
        rows = sorted(
            [
                [
                    s.kiln_car_id, s.saggar_pos, s.sample_id, s.event_ts,
                    str(s.clay_moisture_pct), str(s.iron_oxide_ratio),
                    str(s.peak_temp_c), str(s.soak_hours), str(s.linear_shrinkage_pct), s.is_padding,
                ]
                for s in raw_samples
            ],
            key=lambda r: (r[0], r[1], r[2], r[3]),
        )
        raw = json.dumps({"cutoff": cutoff_ts, "rows": rows}, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _sync_modules_to_record(self, rec: LedgerGenerationRecord) -> int:
        snap = ClayScaleSnapshot(
            rec.rule_version, rec.generation, 0, rec.scaler_means, rec.scaler_stds, (False,) * 4, False
        )
        self._scaler.reset_for_rollback(rec.generation, rec.rule_version, snap)
        model = ShrinkageModelState(
            rec.generation, rec.rule_version, rec.weights, rec.bias, rec.step_index
        )
        discarded = self._grad.rollback_to_snapshot(model)
        self._gate.apply_policy(self._build_gate_policy(rec.generation, rec.rule_version))
        return discarded

    def submit_firing_cycle(
        self,
        batch_key: str,
        raw_samples: Sequence[KilnSampleRaw],
        cycle_cutoff_ts: int,
        expected_generation: int,
        micro_batch_size: int | None = None,
        shard_by_car: bool = False,
    ) -> CycleExecutionResult:
        """Run intake, shift scaling, micro-batch folding, drift gate, and WAL commit."""
        if not batch_key.strip():
            raise ValueError("batch_key must be non-empty")
        payload_hash = self._compute_payload_hash(raw_samples, cycle_cutoff_ts)
        ing = self._intake.ingest_batch(raw_samples, cycle_cutoff_ts=cycle_cutoff_ts)
        if ing.report.accepted_count == 0:
            raise ValueError("No valid firing samples remained after causal/sentinel screening")

        prev_head = self._ledger.get_state_view()
        if shard_by_car:
            groups = tuple(ing.shards.values())
        elif micro_batch_size is not None and micro_batch_size > 0:
            groups = self._intake.chunk_micro_batches(ing.samples, micro_batch_size)
        else:
            groups = (ing.samples,)

        merged_bucket = self._scaler.merge_buckets(
            [self._scaler.build_bucket(g, generation=prev_head.active_generation) for g in groups],
            generation=prev_head.active_generation,
        )
        snapshot = self._scaler.finalize_snapshot(merged_bucket)

        self._sync_modules_to_record(prev_head.active_record)
        all_norm = []
        try:
            for idx, group in enumerate(groups):
                norm_g = self._scaler.transform_samples(group, snapshot)
                all_norm.extend(norm_g)
                self._grad.stage_micro_batch(f"{batch_key}-mb-{idx}", norm_g, prev_head.active_generation)
            grad_res = self._grad.commit_accumulated_step(prev_head.active_generation)
            self._gate.apply_policy(self._build_gate_policy(grad_res.next_generation, self._rule_version))
            warp = self._gate.evaluate_cycle(
                self._gate.compute_shard_metrics(all_norm, grad_res.new_state),
                grad_res.next_generation,
                self._rule_version,
            )
            new_rec = LedgerGenerationRecord(
                grad_res.next_generation, self._rule_version, grad_res.new_state.weights,
                grad_res.new_state.bias, grad_res.new_state.step_index, snapshot.means, snapshot.stds,
                warp.weighted_warp_score, prev_head.active_generation, cycle_cutoff_ts,
            )
            receipt = self._ledger.commit_generation(
                batch_key, payload_hash, expected_generation, new_rec, ing.report.accepted_count
            )
        except Exception:
            self._sync_modules_to_record(prev_head.active_record)
            raise

        if receipt.status == "idempotent_replay":
            self._sync_modules_to_record(prev_head.active_record)
            rec = self._ledger.get_generation(receipt.generation)
            model_state = ShrinkageModelState(
                rec.generation, rec.rule_version, rec.weights, rec.bias, rec.step_index
            )
        else:
            model_state = grad_res.new_state

        return CycleExecutionResult(
            receipt, ing.report.accepted_count, ing.report.total_received - ing.report.accepted_count,
            grad_res.digest_hash, str(grad_res.mean_mse), warp, model_state,
        )

    def rollback_version(self, target_generation: int, expected_generation: int) -> dict[str, object]:
        """Roll back ledger and atomically reset scaler, gradient, and drift-gate modules."""
        rb: RollbackRecord = self._ledger.rollback_to_generation(target_generation, expected_generation)
        discarded = self._sync_modules_to_record(rb.restored_record)
        return {
            "from_generation": rb.from_generation,
            "to_generation": rb.to_generation,
            "epoch": rb.epoch,
            "rule_version": rb.rule_version,
            "fenced_commits": rb.fenced_commits,
            "discarded_staged_batches": discarded,
            "restored_record": rb.restored_record.to_dict(),
        }

    def retract_kiln_car(
        self,
        kiln_car_id: str,
        raw_samples: Sequence[KilnSampleRaw],
        cycle_cutoff_ts: int,
        expected_generation: int,
        reason: str = "late_car_retraction",
    ) -> tuple[RetractionDelta, int]:
        """Compute exact shard retraction delta and record retraction in WAL ledger."""
        ing = self._intake.ingest_batch(raw_samples, cycle_cutoff_ts=cycle_cutoff_ts)
        snap = self._scaler.finalize_snapshot(self._scaler.build_bucket(ing.samples, expected_generation))
        leaves = [
            FoldLeaf(s.canonical_key, s.kiln_car_id, s.norm_features, s.target)
            for s in self._scaler.transform_samples(ing.samples, snap)
        ]
        full_d = self._fold.fold_leaves("retract-base", leaves, expected_generation, self._rule_version, 4)
        delta = self._fold.retract_kiln_car(full_d, leaves, kiln_car_id)
        entry = self._ledger.retract_kiln_car(kiln_car_id, expected_generation, reason, cycle_cutoff_ts)
        return delta, entry.retraction_id

    def get_ledger_state(self) -> dict[str, object]:
        view = self._ledger.get_state_view()
        return {
            "active_generation": view.active_generation,
            "epoch": view.epoch,
            "rule_version": view.rule_version,
            "journal_mode": view.journal_mode,
            "committed_batches": view.committed_batches,
            "active_record": view.active_record.to_dict(),
            "retracted_cars": [
                {
                    "retraction_id": r.retraction_id, "kiln_car_id": r.kiln_car_id,
                    "generation": r.generation, "reason": r.reason, "created_ts": r.created_ts,
                }
                for r in view.retracted_cars
            ],
        }

    def run_parity_audit(
        self, raw_samples: Sequence[KilnSampleRaw] | None = None, cycle_cutoff_ts: int = 1700010000
    ) -> ParityAuditReport:
        return self._probe.run_six_mode_parity(raw_samples=raw_samples, cycle_cutoff_ts=cycle_cutoff_ts)
