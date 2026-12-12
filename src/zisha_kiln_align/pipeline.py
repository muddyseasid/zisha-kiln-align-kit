"""End-to-end orchestration pipeline propagating version, commits, and rollbacks."""

from __future__ import annotations

import hashlib
import json
import math
import threading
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
from .rule_switch_arbiter import (
    InFlightCycle,
    RuleCutoverRecord,
    RuleProfile,
    RuleSwitchArbiter,
    RuleSwitchDecision,
    RuleSwitchRejectedError,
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
            "rule_version": self.receipt.rule_version,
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

        self._arbiter = RuleSwitchArbiter()
        self._profiles = self._arbiter.profiles
        self._state_lock = threading.RLock()
        self._in_flight: dict[str, InFlightCycle] = {}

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
        self._gate = WarpDriftGateService(
            self._build_gate_policy(active.generation, active.rule_version)
        )
        self._probe = FiringParityProbeService(rule_version=self._rule_version)

    def close(self) -> None:
        with self._state_lock:
            self._in_flight.clear()
            self._ledger.close()

    def _profile_for(self, rule_version: str) -> RuleProfile:
        """Resolve a versioned rule profile, falling back to v1 semantics for safety."""
        return self._profiles.get(rule_version) or self._arbiter.get_profile(rule_version)

    def _build_gate_policy(self, generation: int, rule_version: str) -> DriftGatePolicy:
        profile = self._profiles.get(rule_version)
        if profile is None:
            g = self._base_gate_cfg
            return DriftGatePolicy(
                rule_version, generation, Decimal(str(g["max_warp_threshold"])),
                Decimal(str(g["outlier_z_threshold"])), Decimal(str(g["quarantine_residual_limit"])),
                Decimal(str(g["temperature"])), self._prec, self._q_scale,
            )
        return DriftGatePolicy(
            rule_version, generation, profile.max_warp_threshold,
            profile.outlier_z_threshold, profile.quarantine_residual_limit,
            profile.gate_temperature, profile.decimal_prec, profile.quantize_scale,
        )

    def _apply_calibration(
        self,
        normalized: Sequence[Any],
        rule_version: str,
    ) -> tuple[Any, ...]:
        """Apply the version-bound shrinkage target calibration deterministically."""
        profile = self._profile_for(rule_version)
        if profile.target_calibration_factor == Decimal("1"):
            return tuple(normalized)
        calibrated = []
        for sample in normalized:
            scaled = self._quantize_profile(sample.target * profile.target_calibration_factor, profile)
            calibrated.append(
                type(sample)(
                    canonical_key=sample.canonical_key,
                    kiln_car_id=sample.kiln_car_id,
                    norm_features=sample.norm_features,
                    target=scaled,
                )
            )
        return tuple(calibrated)

    @staticmethod
    def _quantize_profile(value: Decimal, profile: RuleProfile) -> Decimal:
        out = value.quantize(profile.quantize_scale)
        return Decimal("0.000000000000") if out == 0 else out

    @staticmethod
    def _is_finite_temperature(raw: Any) -> bool:
        """Guard the arbiter's critical-window scan against NaN/Inf/None readings."""
        if raw is None or isinstance(raw, bool):
            return False
        if isinstance(raw, float):
            return math.isfinite(raw)
        if isinstance(raw, Decimal):
            return raw.is_finite()
        try:
            return Decimal(str(raw)).is_finite()
        except Exception:  # pragma: no cover - defensive parsing guard
            return False

    def _compute_payload_hash(
        self,
        raw_samples: Sequence[KilnSampleRaw],
        cutoff_ts: int,
        rule_version: str,
    ) -> str:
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
        raw = json.dumps(
            {"rule_version": rule_version, "cutoff": cutoff_ts, "rows": rows},
            separators=(",", ":"),
        ).encode("utf-8")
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
        """Run intake, shift scaling, micro-batch folding, drift gate, and WAL commit.

        The whole cycle is serialized under the pipeline lock and pins the ledger
        head ``(generation, epoch, rule_version)`` at entry. Every downstream
        module (scaler, gradient step, drift gate) and the final ledger commit are
        fenced against that pin, so a concurrent rollback or rule cutover can never
        let an in-flight result computed under another rule reach the ledger.
        """
        if not batch_key.strip():
            raise ValueError("batch_key must be non-empty")
        with self._state_lock:
            prev_head = self._ledger.get_state_view()
            pinned_generation = prev_head.active_generation
            pinned_epoch = prev_head.epoch
            pinned_rule = prev_head.rule_version
            peak_temps = tuple(
                sorted(
                    Decimal(str(s.peak_temp_c))
                    for s in raw_samples
                    if self._is_finite_temperature(s.peak_temp_c)
                )
            )
            self._in_flight[batch_key] = InFlightCycle(
                batch_key=batch_key,
                rule_version=pinned_rule,
                generation=pinned_generation,
                epoch=pinned_epoch,
                peak_temps_c=peak_temps,
            )
            try:
                return self._run_pinned_cycle(
                    batch_key, raw_samples, cycle_cutoff_ts, expected_generation,
                    micro_batch_size, shard_by_car,
                    pinned_generation, pinned_epoch, pinned_rule, prev_head,
                )
            finally:
                self._in_flight.pop(batch_key, None)

    def _run_pinned_cycle(
        self,
        batch_key: str,
        raw_samples: Sequence[KilnSampleRaw],
        cycle_cutoff_ts: int,
        expected_generation: int,
        micro_batch_size: int | None,
        shard_by_car: bool,
        pinned_generation: int,
        pinned_epoch: int,
        pinned_rule: str,
        prev_head: Any,
    ) -> CycleExecutionResult:
        """Execute one rule-pinned firing cycle; all stages share one rule version."""
        payload_hash = self._compute_payload_hash(raw_samples, cycle_cutoff_ts, pinned_rule)
        ing = self._intake.ingest_batch(raw_samples, cycle_cutoff_ts=cycle_cutoff_ts)
        if ing.report.accepted_count == 0:
            raise ValueError("No valid firing samples remained after causal/sentinel screening")

        if shard_by_car:
            groups = tuple(ing.shards.values())
        elif micro_batch_size is not None and micro_batch_size > 0:
            groups = self._intake.chunk_micro_batches(ing.samples, micro_batch_size)
        else:
            groups = (ing.samples,)

        merged_bucket = self._scaler.merge_buckets(
            [
                self._scaler.build_bucket(g, generation=pinned_generation, rule_version=pinned_rule)
                for g in groups
            ],
            generation=pinned_generation,
            rule_version=pinned_rule,
        )
        snapshot = self._scaler.finalize_snapshot(merged_bucket)

        self._sync_modules_to_record(prev_head.active_record)
        all_norm = []
        try:
            for idx, group in enumerate(groups):
                norm_g = self._scaler.transform_samples(group, snapshot)
                norm_g = self._apply_calibration(norm_g, pinned_rule)
                all_norm.extend(norm_g)
                self._grad.stage_micro_batch(
                    f"{batch_key}-mb-{idx}", norm_g, pinned_generation
                )
            grad_res = self._grad.commit_accumulated_step(pinned_generation)
            self._gate.apply_policy(
                self._build_gate_policy(grad_res.next_generation, pinned_rule)
            )
            warp = self._gate.evaluate_cycle(
                self._gate.compute_shard_metrics(all_norm, grad_res.new_state),
                grad_res.next_generation,
                pinned_rule,
            )
            new_rec = LedgerGenerationRecord(
                grad_res.next_generation, pinned_rule, grad_res.new_state.weights,
                grad_res.new_state.bias, grad_res.new_state.step_index, snapshot.means, snapshot.stds,
                warp.weighted_warp_score, pinned_generation, cycle_cutoff_ts,
            )
            receipt = self._ledger.commit_generation(
                batch_key, payload_hash, expected_generation, new_rec, ing.report.accepted_count,
                expected_epoch=pinned_epoch, expected_rule_version=pinned_rule,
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
        with self._state_lock:
            rb: RollbackRecord = self._ledger.rollback_to_generation(
                target_generation, expected_generation
            )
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

    def evaluate_rule_switch(self, target_rule_version: str) -> RuleSwitchDecision:
        """Return the system arbiter verdict for a requested rule-version cutover."""
        with self._state_lock:
            active = self._ledger.get_state_view()
            return self._arbiter.evaluate_switch(
                target_rule_version, active.rule_version, tuple(self._in_flight.values())
            )

    def switch_rule_version(
        self,
        target_rule_version: str,
        expected_generation: int,
        force: bool = False,
    ) -> RuleCutoverRecord:
        """System-decided rule cutover reusing the ledger rollback write path.

        The arbiter decides whether the kiln is quiescent enough to switch. On a
        ``switch_now`` verdict the ledger head is re-anchored to the latest active
        generation of the target rule, which fences newer commits and bumps the
        epoch; downstream scaler/gradient/gate modules are then re-bound under the
        pipeline lock. Deferred or rejected verdicts raise unless ``force`` is set,
        and the full decision (with reason) is always echoed on the record.
        """
        with self._state_lock:
            head = self._ledger.get_state_view()
            decision = self._arbiter.evaluate_switch(
                target_rule_version, head.rule_version, tuple(self._in_flight.values())
            )
            if decision.action != "switch_now":
                if not force:
                    raise RuleSwitchRejectedError(
                        f"[{decision.reason_code}] {decision.reason}"
                    )
                return RuleCutoverRecord(
                    from_generation=head.active_generation,
                    to_generation=head.active_generation,
                    from_rule_version=head.rule_version,
                    to_rule_version=head.rule_version,
                    epoch=head.epoch,
                    fenced_commits=0,
                    decision=decision,
                )

            rb = self._ledger.cutover_to_rule_version(
                target_rule_version,
                expected_generation=expected_generation,
                expected_epoch=head.epoch,
            )
            self._sync_modules_to_record(rb.restored_record)
            return RuleCutoverRecord(
                from_generation=rb.from_generation,
                to_generation=rb.to_generation,
                from_rule_version=head.rule_version,
                to_rule_version=rb.rule_version,
                epoch=rb.epoch,
                fenced_commits=rb.fenced_commits,
                decision=decision,
            )

    def get_in_flight_snapshot(self) -> list[dict[str, object]]:
        """Return an audit snapshot of cycles currently running but uncommitted."""
        with self._state_lock:
            return [
                {
                    "batch_key": cyc.batch_key,
                    "rule_version": cyc.rule_version,
                    "generation": cyc.generation,
                    "epoch": cyc.epoch,
                    "peak_temps_c": [str(t) for t in cyc.peak_temps_c],
                }
                for cyc in sorted(self._in_flight.values(), key=lambda c: c.batch_key)
            ]

    def retract_kiln_car(
        self,
        kiln_car_id: str,
        raw_samples: Sequence[KilnSampleRaw],
        cycle_cutoff_ts: int,
        expected_generation: int,
        reason: str = "late_car_retraction",
    ) -> tuple[RetractionDelta, int]:
        """Compute exact shard retraction delta and record retraction in WAL ledger."""
        with self._state_lock:
            ing = self._intake.ingest_batch(raw_samples, cycle_cutoff_ts=cycle_cutoff_ts)
            snap = self._scaler.finalize_snapshot(
                self._scaler.build_bucket(ing.samples, expected_generation)
            )
            leaves = [
                FoldLeaf(s.canonical_key, s.kiln_car_id, s.norm_features, s.target)
                for s in self._scaler.transform_samples(ing.samples, snap)
            ]
            full_d = self._fold.fold_leaves(
                "retract-base", leaves, expected_generation, self._rule_version, 4
            )
            delta = self._fold.retract_kiln_car(full_d, leaves, kiln_car_id)
            entry = self._ledger.retract_kiln_car(
                kiln_car_id, expected_generation, reason, cycle_cutoff_ts
            )
            return delta, entry.retraction_id

    def get_ledger_state(self) -> dict[str, object]:
        with self._state_lock:
            view = self._ledger.get_state_view()
            return {
                "active_generation": view.active_generation,
                "epoch": view.epoch,
                "rule_version": view.rule_version,
                "journal_mode": view.journal_mode,
                "committed_batches": view.committed_batches,
                "active_record": view.active_record.to_dict(),
                "in_flight_cycles": self.get_in_flight_snapshot(),
                "registered_rule_versions": sorted(self._profiles.keys()),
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
