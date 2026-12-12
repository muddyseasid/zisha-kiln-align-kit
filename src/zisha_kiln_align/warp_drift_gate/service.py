"""Overflow-safe shifted shard weighting, outlier quarantine, and drift gating."""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from typing import Mapping, Sequence

from ..clay_shrink_scale.contracts import FEATURE_COUNT, NormalizedSample
from ..firing_grad_step.contracts import ShrinkageModelState
from .contracts import (
    DriftGatePolicy,
    PolicyVersionMismatchError,
    ShardWarpMetrics,
    WarpGateDecision,
)


class WarpDriftGateService:
    """Evaluates kiln-car shrinkage warp drift with safe weighting and quarantine."""

    _EXP_FLOOR = Decimal("-70")

    def __init__(self, policy: DriftGatePolicy | None = None) -> None:
        self._policy = policy or DriftGatePolicy()

    @property
    def policy(self) -> DriftGatePolicy:
        """Return currently active version-fenced drift gate policy."""
        return self._policy

    def apply_policy(self, policy: DriftGatePolicy) -> None:
        """Bind a new version-fenced drift policy (used on updates and rollbacks)."""
        if policy.temperature <= Decimal("0"):
            raise ValueError("Drift gate temperature must be strictly positive")
        self._policy = policy

    def _quantize(self, value: Decimal) -> Decimal:
        """Quantize a Decimal value onto the canonical 1e-12 grid."""
        with localcontext() as ctx:
            ctx.prec = self._policy.decimal_prec
            ctx.rounding = ROUND_HALF_EVEN
            out = value.quantize(self._policy.quantize_scale)
            return Decimal("0.000000000000") if out == 0 else out

    def _pairwise_sum(self, values: Sequence[Decimal]) -> Decimal:
        """Reduce decimals pairwise in high precision."""
        if not values:
            return Decimal("0")
        with localcontext() as ctx:
            ctx.prec = self._policy.decimal_prec
            ctx.rounding = ROUND_HALF_EVEN
            nodes = list(values)
            while len(nodes) > 1:
                nxt: list[Decimal] = []
                idx = 0
                total = len(nodes)
                while idx < total:
                    if idx + 1 < total:
                        nxt.append(nodes[idx] + nodes[idx + 1])
                    else:
                        nxt.append(nodes[idx])
                    idx += 2
                nodes = nxt
            return nodes[0]

    def shifted_softmax_weights(
        self,
        logits_by_car: Mapping[str, Decimal],
        temperature: Decimal | None = None,
    ) -> dict[str, Decimal]:
        """Compute overflow/underflow-safe normalized weights across kiln cars."""
        if not logits_by_car:
            return {}
        temp = self._policy.temperature if temperature is None else temperature
        if temp <= Decimal("0"):
            raise ValueError("Temperature must be positive")

        keys = sorted(logits_by_car.keys())
        with localcontext() as ctx:
            ctx.prec = self._policy.decimal_prec
            ctx.rounding = ROUND_HALF_EVEN
            scaled = {k: logits_by_car[k] / temp for k in keys}
            max_logit = max(scaled.values())

            exps: dict[str, Decimal] = {}
            for k in keys:
                shifted = scaled[k] - max_logit
                if shifted < self._EXP_FLOOR:
                    exps[k] = Decimal("0")
                else:
                    exps[k] = shifted.exp()

            denom = self._pairwise_sum([exps[k] for k in keys])
            if denom <= Decimal("0"):
                uniform = self._quantize(Decimal("1") / Decimal(len(keys)))
                return {k: uniform for k in keys}

            return {k: self._quantize(exps[k] / denom) for k in keys}

    def compute_shard_metrics(
        self,
        normalized_samples: Sequence[NormalizedSample],
        model_state: ShrinkageModelState,
    ) -> tuple[ShardWarpMetrics, ...]:
        """Aggregate per-kiln-car absolute residuals and confidence logits."""
        grouped: dict[str, list[NormalizedSample]] = {}
        for item in sorted(normalized_samples, key=lambda s: s.canonical_key):
            grouped.setdefault(item.kiln_car_id, []).append(item)

        metrics: list[ShardWarpMetrics] = []
        with localcontext() as ctx:
            ctx.prec = self._policy.decimal_prec
            ctx.rounding = ROUND_HALF_EVEN
            for car_id in sorted(grouped.keys()):
                car_items = grouped[car_id]
                abs_res: list[Decimal] = []
                for sample in car_items:
                    dot_terms = [
                        model_state.weights[i] * sample.norm_features[i]
                        for i in range(FEATURE_COUNT)
                    ]
                    dot_terms.append(model_state.bias)
                    pred = self._pairwise_sum(dot_terms)
                    abs_res.append(abs(pred - sample.target))

                sum_res = self._pairwise_sum(abs_res)
                mean_res = self._quantize(sum_res / Decimal(len(car_items)))
                max_res = self._quantize(max(abs_res))
                confidence = self._quantize(
                    Decimal(len(car_items)).ln() - mean_res
                )
                metrics.append(
                    ShardWarpMetrics(
                        kiln_car_id=car_id,
                        sample_count=len(car_items),
                        mean_abs_residual=mean_res,
                        max_residual=max_res,
                        confidence_logit=confidence,
                    )
                )
        return tuple(metrics)

    def _median(self, sorted_values: Sequence[Decimal]) -> Decimal:
        """Compute exact median of a sorted non-empty Decimal sequence."""
        n = len(sorted_values)
        mid = n // 2
        if n % 2 == 1:
            return sorted_values[mid]
        with localcontext() as ctx:
            ctx.prec = self._policy.decimal_prec
            ctx.rounding = ROUND_HALF_EVEN
            return (sorted_values[mid - 1] + sorted_values[mid]) / Decimal("2")

    def _identify_outliers(
        self,
        metrics: Sequence[ShardWarpMetrics],
    ) -> set[str]:
        """Quarantine kiln cars exceeding hard residual limits or robust dispersion bounds."""
        quarantined: set[str] = set()
        for m in metrics:
            if m.mean_abs_residual > self._policy.quarantine_residual_limit:
                quarantined.add(m.kiln_car_id)

        if len(metrics) < 3:
            return quarantined

        with localcontext() as ctx:
            ctx.prec = self._policy.decimal_prec
            ctx.rounding = ROUND_HALF_EVEN
            residuals = sorted(m.mean_abs_residual for m in metrics)
            med = self._median(residuals)
            abs_devs = sorted(abs(r - med) for r in residuals)
            mad = self._median(abs_devs)
            scale = mad * Decimal("1.4826")
            if scale <= Decimal("0.000001"):
                scale = Decimal("0.10")
            for m in metrics:
                z_score = (m.mean_abs_residual - med) / scale
                if (
                    z_score > self._policy.outlier_z_threshold
                    and m.mean_abs_residual > Decimal("0.50")
                ):
                    quarantined.add(m.kiln_car_id)
        return quarantined

    def evaluate_cycle(
        self,
        metrics: Sequence[ShardWarpMetrics],
        expected_generation: int,
        expected_rule_version: str,
    ) -> WarpGateDecision:
        """Score active kiln cars, quarantine outliers, and enforce version-fenced limits."""
        if (
            expected_generation != self._policy.generation
            or expected_rule_version != self._policy.rule_version
        ):
            raise PolicyVersionMismatchError(
                f"Drift gate fence mismatch: got (gen={expected_generation}, "
                f"ver={expected_rule_version}), policy expects "
                f"(gen={self._policy.generation}, ver={self._policy.rule_version})"
            )

        if not metrics:
            return WarpGateDecision(
                generation=self._policy.generation,
                rule_version=self._policy.rule_version,
                passed=True,
                weighted_warp_score=self._quantize(Decimal("0")),
                shard_weights={},
                quarantined_cars=(),
                active_cars=(),
                reason="empty_cycle_passed",
            )

        ordered = sorted(metrics, key=lambda m: m.kiln_car_id)
        quarantined_set = self._identify_outliers(ordered)
        active = [m for m in ordered if m.kiln_car_id not in quarantined_set]
        quarantined_ids = tuple(sorted(quarantined_set))

        if not active:
            worst = max(m.mean_abs_residual for m in ordered)
            return WarpGateDecision(
                generation=self._policy.generation,
                rule_version=self._policy.rule_version,
                passed=False,
                weighted_warp_score=self._quantize(worst),
                shard_weights={},
                quarantined_cars=quarantined_ids,
                active_cars=(),
                reason="all_kiln_cars_quarantined",
            )

        logits = {m.kiln_car_id: m.confidence_logit for m in active}
        weights = self.shifted_softmax_weights(logits, self._policy.temperature)

        with localcontext() as ctx:
            ctx.prec = self._policy.decimal_prec
            ctx.rounding = ROUND_HALF_EVEN
            weighted_terms = [
                weights[m.kiln_car_id] * m.mean_abs_residual for m in active
            ]
            score = self._quantize(self._pairwise_sum(weighted_terms))

        passed = score <= self._policy.max_warp_threshold
        if passed and quarantined_ids:
            reason = "passed_with_quarantined_outliers"
        elif passed:
            reason = "within_warp_threshold"
        else:
            reason = "exceeded_warp_threshold"

        return WarpGateDecision(
            generation=self._policy.generation,
            rule_version=self._policy.rule_version,
            passed=passed,
            weighted_warp_score=score,
            shard_weights=weights,
            quarantined_cars=quarantined_ids,
            active_cars=tuple(m.kiln_car_id for m in active),
            reason=reason,
        )
