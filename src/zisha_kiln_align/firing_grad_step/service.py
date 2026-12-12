"""Micro-batch gradient staging, L2 clipping, thermal decay, and rollback fencing."""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from typing import Sequence

from ..clay_shrink_scale.contracts import FEATURE_COUNT, NormalizedSample
from ..saggar_shard_fold.contracts import FoldConfig, FoldLeaf
from ..saggar_shard_fold.service import SaggarShardFoldService
from .contracts import (
    EmptyStagedBatchError,
    GenerationFenceError,
    GradCommitResult,
    GradStepConfig,
    ShrinkageModelState,
    StagedMicroBatch,
)


class FiringGradStepService:
    """Accumulates micro-batch shrinkage gradients with strict generation fencing."""

    def __init__(
        self,
        initial_state: ShrinkageModelState,
        config: GradStepConfig | None = None,
        fold_service: SaggarShardFoldService | None = None,
    ) -> None:
        self._state = initial_state
        self._config = config or GradStepConfig()
        self._fold = fold_service or SaggarShardFoldService(
            FoldConfig(
                decimal_prec=self._config.decimal_prec,
                quantize_scale=self._config.quantize_scale,
            )
        )
        self._staged: list[StagedMicroBatch] = []

    @property
    def state(self) -> ShrinkageModelState:
        """Return currently active immutable model state."""
        return self._state

    @property
    def config(self) -> GradStepConfig:
        """Return gradient accumulation configuration."""
        return self._config

    @property
    def staged_count(self) -> int:
        """Return number of uncommitted staged micro-batches."""
        return len(self._staged)

    @property
    def staged_sample_count(self) -> int:
        """Return total valid samples currently buffered in staged micro-batches."""
        return sum(item.digest.count for item in self._staged)

    def _quantize(self, value: Decimal) -> Decimal:
        """Quantize a Decimal onto the canonical 1e-12 grid."""
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            ctx.rounding = ROUND_HALF_EVEN
            out = value.quantize(self._config.quantize_scale)
            return Decimal("0.000000000000") if out == 0 else out

    def predict(
        self,
        norm_features: tuple[Decimal, ...],
        state: ShrinkageModelState | None = None,
    ) -> Decimal:
        """Predict firing linear shrinkage percentage from normalized clay features."""
        active = state or self._state
        if len(norm_features) != FEATURE_COUNT:
            raise ValueError(f"Expected {FEATURE_COUNT} features, got {len(norm_features)}")
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            ctx.rounding = ROUND_HALF_EVEN
            terms = [active.weights[i] * norm_features[i] for i in range(FEATURE_COUNT)]
            terms.append(active.bias)
            return self._fold.pairwise_decimal_sum(terms)

    def compute_thermal_lr(self, step_index: int) -> Decimal:
        """Compute thermal-decay learning rate for the given firing optimization step."""
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            ctx.rounding = ROUND_HALF_EVEN
            denom = Decimal("1") + self._config.thermal_lr_decay * Decimal(step_index)
            return self._quantize(self._config.initial_lr / denom)

    def stage_micro_batch(
        self,
        batch_key: str,
        normalized_samples: Sequence[NormalizedSample],
        expected_generation: int,
    ) -> StagedMicroBatch:
        """Fold per-sample gradients for a micro-batch and stage them under generation fence."""
        if expected_generation != self._state.generation:
            raise GenerationFenceError(
                f"Generation fence rejected stage for '{batch_key}': "
                f"expected {expected_generation}, active {self._state.generation}"
            )

        leaves: list[FoldLeaf] = []
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            ctx.rounding = ROUND_HALF_EVEN
            half = Decimal("0.5")
            for sample in normalized_samples:
                pred = self.predict(sample.norm_features, self._state)
                residual = pred - sample.target
                grad_w = tuple(
                    residual * sample.norm_features[i] for i in range(FEATURE_COUNT)
                )
                grad_vec = grad_w + (residual,)
                sq_err = half * residual * residual
                leaves.append(
                    FoldLeaf(
                        canonical_key=sample.canonical_key,
                        kiln_car_id=sample.kiln_car_id,
                        vector=grad_vec,
                        scalar=sq_err,
                        weight=Decimal("1"),
                    )
                )

        digest = self._fold.fold_leaves(
            shard_id=batch_key,
            leaves=leaves,
            generation=self._state.generation,
            rule_version=self._state.rule_version,
            vector_dim=FEATURE_COUNT + 1,
        )
        staged = StagedMicroBatch(
            batch_key=batch_key,
            generation=self._state.generation,
            digest=digest,
        )
        self._staged.append(staged)
        return staged

    def commit_accumulated_step(
        self,
        expected_generation: int,
    ) -> GradCommitResult:
        """Merge staged micro-batch digests, apply L2 clip and LR decay, and step weights."""
        if expected_generation != self._state.generation:
            raise GenerationFenceError(
                f"Generation fence rejected commit: "
                f"expected {expected_generation}, active {self._state.generation}"
            )
        if not self._staged:
            raise EmptyStagedBatchError("No staged micro-batches available to commit")

        merged = self._fold.merge_digests(
            digests=[item.digest for item in self._staged],
            generation=self._state.generation,
            rule_version=self._state.rule_version,
            merged_shard_id=f"gen-{self._state.generation}-step",
            vector_dim=FEATURE_COUNT + 1,
        )
        if merged.count <= 0:
            raise EmptyStagedBatchError("Staged micro-batches contain zero valid samples")

        with localcontext() as ctx:
            ctx.prec = self._config.decimal_prec
            ctx.rounding = ROUND_HALF_EVEN
            n_dec = Decimal(merged.count)
            mean_grads = [
                self._quantize(merged.quantized_vector_sum[i] / n_dec)
                for i in range(FEATURE_COUNT + 1)
            ]
            mean_mse = self._quantize(
                (Decimal("2") * merged.quantized_scalar_sum) / n_dec
            )

            sq_norm = self._fold.pairwise_decimal_sum([g * g for g in mean_grads])
            raw_norm = self._quantize(sq_norm.sqrt())
            was_clipped = raw_norm > self._config.max_grad_norm

            if was_clipped and raw_norm > Decimal("0"):
                clip_scale = self._config.max_grad_norm / raw_norm
                applied_grads = [self._quantize(g * clip_scale) for g in mean_grads]
                clipped_norm = self._quantize(self._config.max_grad_norm)
            else:
                applied_grads = mean_grads
                clipped_norm = raw_norm

            eff_lr = self.compute_thermal_lr(self._state.step_index)
            new_weights = (
                self._quantize(self._state.weights[0] - eff_lr * applied_grads[0]),
                self._quantize(self._state.weights[1] - eff_lr * applied_grads[1]),
                self._quantize(self._state.weights[2] - eff_lr * applied_grads[2]),
                self._quantize(self._state.weights[3] - eff_lr * applied_grads[3]),
            )
            new_bias = self._quantize(
                self._state.bias - eff_lr * applied_grads[FEATURE_COUNT]
            )

        prev_gen = self._state.generation
        next_gen = prev_gen + 1
        next_state = ShrinkageModelState(
            generation=next_gen,
            rule_version=self._state.rule_version,
            weights=new_weights,
            bias=new_bias,
            step_index=self._state.step_index + 1,
        )
        self._state = next_state
        self._staged.clear()

        return GradCommitResult(
            prev_generation=prev_gen,
            next_generation=next_gen,
            total_samples=merged.count,
            mean_mse=mean_mse,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            effective_lr=eff_lr,
            digest_hash=merged.digest_hash,
            new_state=next_state,
        )

    def discard_staged(self) -> int:
        """Discard uncommitted staged micro-batches without mutating model weights."""
        discarded = len(self._staged)
        self._staged.clear()
        return discarded

    def rollback_to_snapshot(self, snapshot_state: ShrinkageModelState) -> int:
        """Atomically discard all staged micro-batches and restore snapshot weights."""
        discarded = len(self._staged)
        self._staged.clear()
        self._state = snapshot_state
        return discarded
