"""Balanced pairwise binary-tree Decimal(34) shard folding and retraction deltas."""

from __future__ import annotations

import hashlib
import json
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from typing import Sequence

from ..kiln_car_intake.contracts import CanonicalKey
from .contracts import FoldConfig, FoldLeaf, RetractionDelta, ShardFoldDigest


class SaggarShardFoldService:
    """Folds sorted canonical leaves via balanced pairwise Decimal(34) trees."""

    def __init__(self, config: FoldConfig | None = None) -> None:
        self._config = config or FoldConfig()

    @property
    def config(self) -> FoldConfig:
        return self._config

    def quantize(self, value: Decimal) -> Decimal:
        """Quantize a 34-digit Decimal onto the canonical 1e-12 comparison grid."""
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            ctx.rounding = ROUND_HALF_EVEN
            out = value.quantize(self._config.quantize_scale)
            return Decimal("0.000000000000") if out == 0 else out

    def pairwise_decimal_sum(self, values: Sequence[Decimal]) -> Decimal:
        """Reduce a sequence of Decimals via a balanced pairwise binary tree."""
        if not values:
            return Decimal("0")
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            ctx.rounding = ROUND_HALF_EVEN
            nodes = list(values)
            while len(nodes) > 1:
                nodes = [
                    nodes[i] + nodes[i + 1] if i + 1 < len(nodes) else nodes[i]
                    for i in range(0, len(nodes), 2)
                ]
            return nodes[0]

    def pairwise_vector_sum(
        self, vectors: Sequence[tuple[Decimal, ...]], dim: int
    ) -> tuple[Decimal, ...]:
        """Reduce equal-length Decimal vectors component-wise via pairwise binary tree."""
        if dim <= 0:
            return ()
        if not vectors:
            return tuple(Decimal("0") for _ in range(dim))
        for vec in vectors:
            if len(vec) != dim:
                raise ValueError(f"Vector dimension mismatch: expected {dim}, got {len(vec)}")

        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            ctx.rounding = ROUND_HALF_EVEN
            nodes = list(vectors)
            while len(nodes) > 1:
                nodes = [
                    tuple(nodes[i][d] + nodes[i + 1][d] for d in range(dim))
                    if i + 1 < len(nodes)
                    else nodes[i]
                    for i in range(0, len(nodes), 2)
                ]
            return nodes[0]

    def _build_digest(
        self,
        shard_id: str,
        generation: int,
        rule_version: str,
        count: int,
        vec_sum: tuple[Decimal, ...],
        scalar_sum: Decimal,
        weight_sum: Decimal,
        leaf_keys: tuple[CanonicalKey, ...],
    ) -> ShardFoldDigest:
        q_vec = tuple(self.quantize(v) for v in vec_sum)
        q_scalar = self.quantize(scalar_sum)
        q_weight = self.quantize(weight_sum)
        payload = {
            "generation": generation,
            "rule_version": rule_version,
            "count": count,
            "vector_sum": [str(v) for v in q_vec],
            "scalar_sum": str(q_scalar),
            "weight_sum": str(q_weight),
            "leaf_keys": [[k[0], k[1], k[2]] for k in leaf_keys],
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        digest_hash = hashlib.sha256(encoded).hexdigest()
        return ShardFoldDigest(
            shard_id, generation, rule_version, count, vec_sum, scalar_sum, weight_sum,
            q_vec, q_scalar, q_weight, leaf_keys, digest_hash,
        )

    def fold_leaves(
        self,
        shard_id: str,
        leaves: Sequence[FoldLeaf],
        generation: int,
        rule_version: str,
        vector_dim: int | None = None,
    ) -> ShardFoldDigest:
        """Sort leaves by canonical key and fold via balanced pairwise binary tree."""
        if not leaves:
            dim = vector_dim or 0
            return self._build_digest(
                shard_id, generation, rule_version, 0,
                tuple(Decimal("0") for _ in range(dim)), Decimal("0"), Decimal("0"), (),
            )

        ordered = sorted(leaves, key=lambda leaf: leaf.canonical_key)
        dim = len(ordered[0].vector) if vector_dim is None else vector_dim
        vec_sum = self.pairwise_vector_sum([leaf.vector for leaf in ordered], dim)
        scalar_sum = self.pairwise_decimal_sum([leaf.scalar for leaf in ordered])
        weight_sum = self.pairwise_decimal_sum([leaf.weight for leaf in ordered])
        keys = tuple(leaf.canonical_key for leaf in ordered)
        return self._build_digest(
            shard_id, generation, rule_version, len(ordered), vec_sum, scalar_sum, weight_sum, keys
        )

    def merge_digests(
        self,
        digests: Sequence[ShardFoldDigest],
        generation: int,
        rule_version: str,
        merged_shard_id: str = "cycle-merged",
        vector_dim: int | None = None,
    ) -> ShardFoldDigest:
        """Merge multiple shard digests deterministically regardless of input order."""
        non_empty = [d for d in digests if d.count > 0]
        if not non_empty:
            dim = vector_dim or (len(digests[0].vector_sum) if digests else 0)
            return self.fold_leaves(merged_shard_id, (), generation, rule_version, vector_dim=dim)

        non_empty.sort(key=lambda d: d.leaf_keys[0] if d.leaf_keys else ("", -1, ""))
        dim = len(non_empty[0].vector_sum) if vector_dim is None else vector_dim
        vec_sum = self.pairwise_vector_sum([d.vector_sum for d in non_empty], dim)
        scalar_sum = self.pairwise_decimal_sum([d.scalar_sum for d in non_empty])
        weight_sum = self.pairwise_decimal_sum([d.weight_sum for d in non_empty])
        sorted_keys = tuple(sorted(k for d in non_empty for k in d.leaf_keys))
        total_count = sum(d.count for d in non_empty)
        return self._build_digest(
            merged_shard_id, generation, rule_version, total_count,
            vec_sum, scalar_sum, weight_sum, sorted_keys,
        )

    def retract_kiln_car(
        self,
        current_digest: ShardFoldDigest,
        retracted_leaves: Sequence[FoldLeaf],
        retracted_car_id: str,
    ) -> RetractionDelta:
        """Compute exact retraction delta when a late kiln car is removed from a cycle."""
        car_leaves = [lf for lf in retracted_leaves if lf.kiln_car_id == retracted_car_id]
        dim = len(current_digest.vector_sum)
        car_d = self.fold_leaves(
            f"retract-{retracted_car_id}", car_leaves,
            current_digest.generation, current_digest.rule_version, vector_dim=dim,
        )
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            ctx.rounding = ROUND_HALF_EVEN
            new_vec = tuple(current_digest.vector_sum[d] - car_d.vector_sum[d] for d in range(dim))
            new_scalar = current_digest.scalar_sum - car_d.scalar_sum
            new_weight = current_digest.weight_sum - car_d.weight_sum

        removed_keys = set(car_d.leaf_keys)
        remaining_keys = tuple(k for k in current_digest.leaf_keys if k not in removed_keys)
        updated = self._build_digest(
            f"{current_digest.shard_id}-retracted",
            current_digest.generation,
            current_digest.rule_version,
            max(0, current_digest.count - car_d.count),
            new_vec,
            new_scalar,
            new_weight,
            remaining_keys,
        )
        return RetractionDelta(
            retracted_car_id, car_d.count, car_d.quantized_vector_sum,
            car_d.quantized_scalar_sum, car_d.quantized_weight_sum, updated,
        )
