"""Shift-invariant centering, dispersion scaling, and parallel bucket merging."""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from typing import Sequence

from ..kiln_car_intake.contracts import MaskedSample
from .contracts import (
    FEATURE_COUNT,
    ClayScaleBucket,
    ClayScaleConfig,
    ClayScaleSnapshot,
    FeatureBucketStats,
    NormalizedSample,
)


class ClayShrinkScaleService:
    """Computes large-offset shift-invariant feature moments and normalized vectors."""

    def __init__(self, config: ClayScaleConfig | None = None, initial_generation: int = 0) -> None:
        self._config = config or ClayScaleConfig()
        self._rule_version = self._config.rule_version
        self._generation = initial_generation
        self._active_snapshot: ClayScaleSnapshot | None = None

    @property
    def rule_version(self) -> str:
        return self._rule_version

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def active_snapshot(self) -> ClayScaleSnapshot | None:
        return self._active_snapshot

    def _quantize(self, value: Decimal) -> Decimal:
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            ctx.rounding = ROUND_HALF_EVEN
            out = value.quantize(self._config.quantize_scale)
            return Decimal("0.000000000000") if out == 0 else out

    def _pairwise_sum(self, values: Sequence[Decimal]) -> Decimal:
        if not values:
            return Decimal("0")
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            ctx.rounding = ROUND_HALF_EVEN
            level = list(values)
            while len(level) > 1:
                level = [
                    level[i] + level[i + 1] if i + 1 < len(level) else level[i]
                    for i in range(0, len(level), 2)
                ]
            return level[0]

    def build_bucket(
        self,
        samples: Sequence[MaskedSample],
        generation: int | None = None,
        rule_version: str | None = None,
    ) -> ClayScaleBucket:
        """Build anchor-shifted central moment sums for one batch or shard."""
        gen = self._generation if generation is None else generation
        ver = self._rule_version if rule_version is None else rule_version
        if not samples:
            empty = tuple(
                FeatureBucketStats(0, Decimal("0"), Decimal("0"), Decimal("0"), None)
                for _ in range(FEATURE_COUNT)
            )
            return ClayScaleBucket(ver, gen, 0, empty)

        ordered = sorted(samples, key=lambda s: s.canonical_key)
        first = ordered[0]
        stats: list[FeatureBucketStats] = []
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            ctx.rounding = ROUND_HALF_EVEN
            for dim in range(FEATURE_COUNT):
                anchor = first.features[dim]
                deltas = [item.features[dim] - anchor for item in ordered]
                stats.append(
                    FeatureBucketStats(
                        len(ordered),
                        anchor,
                        self._pairwise_sum(deltas),
                        self._pairwise_sum([d * d for d in deltas]),
                        first.canonical_key,
                    )
                )
        return ClayScaleBucket(ver, gen, len(ordered), tuple(stats))

    def merge_buckets(
        self,
        buckets: Sequence[ClayScaleBucket],
        generation: int | None = None,
        rule_version: str | None = None,
    ) -> ClayScaleBucket:
        """Merge arbitrary buckets by rebasing shifted moments onto the global minimum anchor."""
        gen = self._generation if generation is None else generation
        ver = self._rule_version if rule_version is None else rule_version
        non_empty = [b for b in buckets if b.sample_count > 0]
        if not non_empty:
            return self.build_bucket((), generation=gen, rule_version=ver)

        non_empty.sort(key=lambda b: b.feature_stats[0].min_key or ("", -1, ""))
        ref = non_empty[0]
        merged: list[FeatureBucketStats] = []
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            ctx.rounding = ROUND_HALF_EVEN
            for dim in range(FEATURE_COUNT):
                ref_anchor = ref.feature_stats[dim].anchor
                ref_key = ref.feature_stats[dim].min_key
                rebased_s1: list[Decimal] = []
                rebased_s2: list[Decimal] = []
                total_n = 0
                for bucket in non_empty:
                    st = bucket.feature_stats[dim]
                    n_b = Decimal(st.count)
                    delta = st.anchor - ref_anchor
                    rebased_s1.append(st.sum_shifted + n_b * delta)
                    rebased_s2.append(
                        st.sum_sq_shifted + Decimal(2) * delta * st.sum_shifted + n_b * delta * delta
                    )
                    total_n += st.count
                merged.append(
                    FeatureBucketStats(
                        total_n, ref_anchor, self._pairwise_sum(rebased_s1),
                        self._pairwise_sum(rebased_s2), ref_key,
                    )
                )
        return ClayScaleBucket(ver, gen, sum(b.sample_count for b in non_empty), tuple(merged))

    def finalize_snapshot(self, bucket: ClayScaleBucket) -> ClayScaleSnapshot:
        """Compute guarded mean and dispersion parameters from a merged bucket."""
        if bucket.sample_count <= 0:
            snapshot = ClayScaleSnapshot(
                bucket.rule_version, bucket.generation, 0,
                tuple(self._quantize(Decimal("0")) for _ in range(FEATURE_COUNT)),
                tuple(self._quantize(Decimal("1")) for _ in range(FEATURE_COUNT)),
                (True,) * FEATURE_COUNT, True,
            )
            self._active_snapshot = snapshot
            return snapshot

        means, stds, zero_flags = [], [], []
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            ctx.rounding = ROUND_HALF_EVEN
            n_dec = Decimal(bucket.sample_count)
            for dim in range(FEATURE_COUNT):
                st = bucket.feature_stats[dim]
                mean_shift = st.sum_shifted / n_dec
                raw_var = (st.sum_sq_shifted / n_dec) - (mean_shift * mean_shift)
                std_val = Decimal("0") if raw_var <= 0 else raw_var.sqrt()
                is_zero = std_val <= self._config.zero_var_eps
                zero_flags.append(is_zero)
                stds.append(self._quantize(Decimal("1") if is_zero else std_val))
                means.append(self._quantize(st.anchor + mean_shift))

        snapshot = ClayScaleSnapshot(
            bucket.rule_version, bucket.generation, bucket.sample_count,
            tuple(means), tuple(stds), tuple(zero_flags), False,
        )
        self._active_snapshot = snapshot
        return snapshot

    def transform_samples(
        self, samples: Sequence[MaskedSample], snapshot: ClayScaleSnapshot
    ) -> tuple[NormalizedSample, ...]:
        """Normalize samples deterministically using the finalized scaling snapshot."""
        ordered = sorted(samples, key=lambda s: s.canonical_key)
        output: list[NormalizedSample] = []
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            ctx.rounding = ROUND_HALF_EVEN
            for item in ordered:
                norm_vals = tuple(
                    self._quantize(Decimal("0"))
                    if (snapshot.empty_bucket or snapshot.zero_var_flags[dim])
                    else self._quantize((item.features[dim] - snapshot.means[dim]) / snapshot.stds[dim])
                    for dim in range(FEATURE_COUNT)
                )
                output.append(
                    NormalizedSample(
                        item.canonical_key, item.kiln_car_id, norm_vals, self._quantize(item.target)
                    )
                )
        return tuple(output)

    def reset_for_rollback(
        self,
        generation: int,
        rule_version: str,
        restored_snapshot: ClayScaleSnapshot | None = None,
    ) -> None:
        """Reset active scaling generation, version, and cached snapshot on rollback."""
        self._generation = generation
        self._rule_version = rule_version
        self._active_snapshot = restored_snapshot
