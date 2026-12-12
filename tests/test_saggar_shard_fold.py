"""Unit tests for saggar_shard_fold balanced pairwise Decimal(34) reduction."""

from __future__ import annotations

import random
import unittest
from decimal import Decimal

from zisha_kiln_align.saggar_shard_fold import FoldLeaf, SaggarShardFoldService


def _build_leaves(n: int = 15) -> list[FoldLeaf]:
    rng = random.Random(101)
    leaves = []
    for idx in range(n):
        car = f"car-0{(idx % 3) + 1}"
        vec = tuple(Decimal(f"{rng.uniform(-3.0, 3.0):.9f}") for _ in range(4))
        scalar = Decimal(f"{rng.uniform(0.1, 2.5):.9f}")
        leaves.append(
            FoldLeaf(
                canonical_key=(car, idx, f"leaf-{idx:02d}"),
                kiln_car_id=car,
                vector=vec,
                scalar=scalar,
                weight=Decimal("1"),
            )
        )
    return leaves


class TestSaggarShardFold(unittest.TestCase):
    """Verify bit-identical canonical tree reduction across batching, shuffling, and retraction."""

    def setUp(self) -> None:
        self.svc = SaggarShardFoldService()

    def test_permutation_invariance_produces_identical_digest_hash(self) -> None:
        leaves = _build_leaves(16)
        shuffled = list(leaves)
        random.Random(999).shuffle(shuffled)
        d_orig = self.svc.fold_leaves("orig", leaves, 1, "kiln-rule-v1")
        d_shuf = self.svc.fold_leaves("shuf", shuffled, 1, "kiln-rule-v1")
        self.assertEqual(d_orig.digest_hash, d_shuf.digest_hash)
        self.assertEqual(d_orig.quantized_vector_sum, d_shuf.quantized_vector_sum)
        self.assertEqual(d_orig.quantized_scalar_sum, d_shuf.quantized_scalar_sum)

    def test_single_micro_full_and_sharded_merge_parity(self) -> None:
        leaves = _build_leaves(15)
        full = self.svc.fold_leaves("full", leaves, 0, "kiln-rule-v1")

        single_digests = [
            self.svc.fold_leaves(f"s-{i}", [lf], 0, "kiln-rule-v1")
            for i, lf in enumerate(leaves)
        ]
        merged_single = self.svc.merge_digests(single_digests, 0, "kiln-rule-v1")

        micro_digests = [
            self.svc.fold_leaves(f"m-{i}", leaves[i : i + 4], 0, "kiln-rule-v1")
            for i in range(0, len(leaves), 4)
        ]
        merged_micro = self.svc.merge_digests(list(reversed(micro_digests)), 0, "kiln-rule-v1")

        by_car: dict[str, list[FoldLeaf]] = {}
        for lf in leaves:
            by_car.setdefault(lf.kiln_car_id, []).append(lf)
        shard_digests = [
            self.svc.fold_leaves(car, items, 0, "kiln-rule-v1")
            for car, items in by_car.items()
        ]
        merged_sharded = self.svc.merge_digests(shard_digests, 0, "kiln-rule-v1")

        self.assertEqual(full.digest_hash, merged_single.digest_hash)
        self.assertEqual(full.digest_hash, merged_micro.digest_hash)
        self.assertEqual(full.digest_hash, merged_sharded.digest_hash)

    def test_late_kiln_car_retraction_delta_matches_clean_refold(self) -> None:
        leaves = _build_leaves(15)
        full = self.svc.fold_leaves("full", leaves, 2, "kiln-rule-v1")
        delta = self.svc.retract_kiln_car(full, leaves, "car-02")

        remaining = [lf for lf in leaves if lf.kiln_car_id != "car-02"]
        clean = self.svc.fold_leaves("clean", remaining, 2, "kiln-rule-v1")

        self.assertEqual(delta.removed_count, 5)
        self.assertEqual(delta.updated_digest.count, 10)
        self.assertEqual(delta.updated_digest.digest_hash, clean.digest_hash)
        self.assertEqual(delta.updated_digest.quantized_vector_sum, clean.quantized_vector_sum)

    def test_empty_fold_and_empty_merge_safe(self) -> None:
        empty = self.svc.fold_leaves("empty", (), 0, "kiln-rule-v1", vector_dim=4)
        merged = self.svc.merge_digests([empty], 0, "kiln-rule-v1", vector_dim=4)
        self.assertEqual(empty.count, 0)
        self.assertEqual(merged.count, 0)
        self.assertEqual(empty.digest_hash, merged.digest_hash)

    def test_high_precision_canceling_extremes_sum_exactly(self) -> None:
        vals = [
            Decimal("10000000000000000"),
            Decimal("0.000000000125"),
            Decimal("-10000000000000000"),
            Decimal("0.000000000375"),
        ]
        total = self.svc.pairwise_decimal_sum(vals)
        self.assertEqual(self.svc.quantize(total), Decimal("0.000000000500"))

    def test_vector_dimension_mismatch_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.svc.pairwise_vector_sum([(Decimal("1"), Decimal("2"))], dim=4)


if __name__ == "__main__":
    unittest.main()
