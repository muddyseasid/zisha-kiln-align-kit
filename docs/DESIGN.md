# Design Document: zisha_kiln_align

## 1. Problem Context

During tunnel-kiln vitrification of Yixing Zisha clay ware, greenware loaded across multiple kiln cars and saggar tiers experiences linear firing shrinkage driven by clay moisture, iron-oxide ratio, peak firing temperature, and soak duration. Telemetry arrives asynchronously per kiln car and saggar position, often out of order, padded with empty saggar slots, contaminated by open-circuit thermocouple sentinels, or delayed by late-arriving car inspections.

If feature statistics and shrinkage model gradients depend on micro-batch size, shard partitioning, arrival permutation, or padding density, offline batch calibration and online micro-batch updates diverge. `zisha_kiln_align` enforces strict batch-order, shard-topology, and padding invariance alongside transactional checkpoint versioning.

## 2. Module Topology (Strict DAG)

```text
kiln_car_intake
   ├── clay_shrink_scale
   │       └── saggar_shard_fold
   │               └── firing_grad_step
   │                       ├── warp_drift_gate
   │                       └── kiln_ckpt_ledger
   └───────────────────────────────────────┴── firing_parity_probe
                                                       └── pipeline / http_api / cli
```

Cross-module references are restricted to public package exports (`__init__.py`), immutable dataclasses (`contracts.py`), and service interfaces (`service.py`). No cyclic imports exist.

## 3. Core Numerical Guarantees

### 3.1 Causal Intake and Sentinel Isolation (`kiln_car_intake`)
Every telemetry record carries `(kiln_car_id, saggar_pos, sample_id)` and an integer `event_ts`. Intake rejects records with `event_ts > cycle_cutoff_ts` to prevent future firing-cycle leakage. Empty saggar padding (`is_padding=True`), negative saggar slots, non-finite values (`NaN`, `Inf`), and explicit open-circuit sensor sentinels (`-9999.0`) are masked out prior to canonical sorting.

### 3.2 Anchor-Shifted Moment Normalization (`clay_shrink_scale`)
Peak firing temperatures cluster tightly around high baselines (such as `1180.0 C` or elevated sensor offsets such as `1e9 + delta`). Computing raw squares directly suffers severe precision loss. Each bucket selects the first valid sample in canonical key order as its local shift anchor, accumulates shifted first and second moments inside `Decimal(prec=34)`, and rebases buckets cleanly onto the global minimum-key anchor during parallel merges. Empty buckets and near-zero variance features fall back to safe unit scale and zero centered offset.

### 3.3 Balanced Pairwise High-Precision Tree Reduction (`saggar_shard_fold`)
Canonical leaves are sorted by `(kiln_car_id, saggar_pos, sample_id)` and reduced pairwise in a balanced binary tree under 34-digit decimal arithmetic before quantizing exported digests to `1e-12` (retaining 22 guard digits). Single-item, micro-batch, full-batch, shuffled, sharded, and padded executions emit identical folded vectors, scalar losses, and SHA-256 digest hashes. Late kiln-car retractions compute exact delta subtractions verified against clean refolds.

### 3.4 Deferred Micro-Batch Gradient Commit and Rollback Fencing (`firing_grad_step`)
Micro-batches stage exact folded gradient sums without premature division or clipping. Only `commit_accumulated_step` combines staged sums, divides by the total valid sample count, applies L2 norm clipping and thermal-decay learning rate scaling, and advances the model generation. Every stage and commit checks `expected_generation`. On rollback, uncommitted staged micro-batches are discarded atomically before restoring snapshot weights.

### 3.5 Overflow-Safe Shard Weighting and Quarantine (`warp_drift_gate`)
Shard warp residuals are weighted by confidence logits using a max-shifted exponent transformation with lower-tail floor clamping so extreme positive or negative logits never overflow or collapse to division by zero. Kiln cars exceeding residual or robust dispersion limits are quarantined out of the active weight simplex. Policy thresholds are strictly bound to `(generation, rule_version)`.

### 3.6 Transactional SQLite WAL Ledger (`kiln_ckpt_ledger`)
State transitions execute inside `BEGIN IMMEDIATE` transactions with `PRAGMA journal_mode=WAL`:
- `kiln_generations`: immutable generation snapshots (weights, bias, scaler moments, warp score, rule version).
- `firing_commits`: idempotent batch registry keyed by `batch_key` with `payload_hash` conflict detection.
- `retracted_cars`: audit log of late kiln-car retractions bound to active generations.
- `ledger_head`: singleton row tracking `(active_generation, epoch, rule_version)` for optimistic concurrency.

## 4. Cross-Module Rollback Propagation

`ZishaKilnPipeline.rollback_version` coordinates rollback atomically:
1. Executes `kiln_ckpt_ledger.rollback_to_generation`, fencing superseded generations and commits.
2. Resets `clay_shrink_scale` active generation and rule version.
3. Restores `firing_grad_step` snapshot weights and discards all uncommitted staged gradients.
4. Re-binds `warp_drift_gate` policy to the restored generation and rule version.

## 5. Phase-2 Evolution Hooks

- **Mineralogy-aware feature expansion**: Extend `FEATURE_NAMES` via versioned schema descriptors in `clay_shrink_scale` while preserving canonical leaf hashing.
- **Distributed checkpoint replication**: Attach a post-commit WAL log shipper onto `KilnCkptLedgerService` receipts without modifying `BEGIN IMMEDIATE` local concurrency.
- **Non-linear firing curve models**: Introduce pluggable shrinkage residual estimators behind the `FiringGradStepService` gradient staging interface.
