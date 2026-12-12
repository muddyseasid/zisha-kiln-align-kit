"""Unit tests for firing_grad_step micro-batch accumulation, clipping, and rollback fencing."""

from __future__ import annotations

import unittest
from decimal import Decimal

from zisha_kiln_align.clay_shrink_scale import NormalizedSample
from zisha_kiln_align.firing_grad_step import (
    EmptyStagedBatchError,
    FiringGradStepService,
    GenerationFenceError,
    GradStepConfig,
    ShrinkageModelState,
)


def _initial_state(gen: int = 0) -> ShrinkageModelState:
    return ShrinkageModelState(
        generation=gen,
        rule_version="kiln-rule-v1",
        weights=(Decimal("0.35"), Decimal("-0.20"), Decimal("0.45"), Decimal("0.18")),
        bias=Decimal("9.60"),
        step_index=gen,
    )


def _norm_samples(count: int = 8, target_shift: Decimal = Decimal("0")) -> list[NormalizedSample]:
    items = []
    for i in range(count):
        base = Decimal(i - count // 2) * Decimal("0.35")
        items.append(
            NormalizedSample(
                canonical_key=(f"car-0{(i % 2) + 1}", i + 1, f"n-{i:02d}"),
                kiln_car_id=f"car-0{(i % 2) + 1}",
                norm_features=(base, -base * Decimal("0.5"), base * Decimal("0.8"), Decimal("0.25")),
                target=Decimal("9.80") + target_shift + base * Decimal("0.4"),
            )
        )
    return items


class TestFiringGradStep(unittest.TestCase):
    """Verify micro-batch equivalence, L2 clipping, thermal LR decay, and rollback fencing."""

    def test_micro_batch_staging_matches_full_batch_step_exactly(self) -> None:
        samples = _norm_samples(8)
        svc_full = FiringGradStepService(_initial_state(), GradStepConfig())
        svc_full.stage_micro_batch("full", samples, expected_generation=0)
        res_full = svc_full.commit_accumulated_step(expected_generation=0)

        svc_micro = FiringGradStepService(_initial_state(), GradStepConfig())
        for idx in range(0, len(samples), 2):
            svc_micro.stage_micro_batch(f"mb-{idx}", samples[idx : idx + 2], expected_generation=0)
        res_micro = svc_micro.commit_accumulated_step(expected_generation=0)

        self.assertEqual(res_full.digest_hash, res_micro.digest_hash)
        self.assertEqual(res_full.new_state.weights, res_micro.new_state.weights)
        self.assertEqual(res_full.new_state.bias, res_micro.new_state.bias)
        self.assertEqual(res_full.mean_mse, res_micro.mean_mse)

    def test_l2_gradient_clipping_triggers_on_large_residuals(self) -> None:
        samples = _norm_samples(6, target_shift=Decimal("12.0"))
        cfg = GradStepConfig(max_grad_norm=Decimal("0.50"))
        svc = FiringGradStepService(_initial_state(), cfg)
        svc.stage_micro_batch("spike", samples, expected_generation=0)
        res = svc.commit_accumulated_step(expected_generation=0)
        self.assertTrue(res.was_clipped)
        self.assertGreater(res.raw_grad_norm, Decimal("0.50"))
        self.assertEqual(res.clipped_grad_norm, Decimal("0.500000000000"))

    def test_thermal_decay_lr_decreases_monotonically_with_step_index(self) -> None:
        svc = FiringGradStepService(_initial_state(), GradStepConfig())
        lr0 = svc.compute_thermal_lr(0)
        lr1 = svc.compute_thermal_lr(1)
        lr5 = svc.compute_thermal_lr(5)
        self.assertGreater(lr0, lr1)
        self.assertGreater(lr1, lr5)

    def test_generation_fence_rejects_stale_stage_and_commit(self) -> None:
        samples = _norm_samples(4)
        svc = FiringGradStepService(_initial_state(gen=2))
        with self.assertRaises(GenerationFenceError):
            svc.stage_micro_batch("stale", samples, expected_generation=1)
        svc.stage_micro_batch("ok", samples, expected_generation=2)
        with self.assertRaises(GenerationFenceError):
            svc.commit_accumulated_step(expected_generation=1)

    def test_rollback_atomically_discards_uncommitted_staged_gradients(self) -> None:
        samples = _norm_samples(6)
        snap0 = _initial_state(gen=0)
        svc = FiringGradStepService(snap0)
        svc.stage_micro_batch("c1", samples, expected_generation=0)
        svc.commit_accumulated_step(expected_generation=0)

        svc.stage_micro_batch("partial-a", samples[:2], expected_generation=1)
        svc.stage_micro_batch("partial-b", samples[2:4], expected_generation=1)
        self.assertEqual(svc.staged_count, 2)

        discarded = svc.rollback_to_snapshot(snap0)
        self.assertEqual(discarded, 2)
        self.assertEqual(svc.staged_count, 0)
        self.assertEqual(svc.state, snap0)

    def test_commit_without_staged_samples_raises_error(self) -> None:
        svc = FiringGradStepService(_initial_state())
        with self.assertRaises(EmptyStagedBatchError):
            svc.commit_accumulated_step(expected_generation=0)


if __name__ == "__main__":
    unittest.main()
