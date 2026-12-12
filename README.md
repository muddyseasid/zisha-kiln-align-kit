> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# zisha_kiln_align

Deterministic micro-batch sharded feature reduction, linear-shrinkage gradient accumulation, warp drift gating, and transactional checkpoint ledger for Yixing Zisha clay kiln firing telemetry.

Built strictly on the Python 3.11 standard library with zero external runtime dependencies.

## Quickstart (Pure Python 3.11)

Run the full unit test suite directly from the repository root:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

If `pytest` is installed in your local environment, you can also run:

```bash
PYTHONPATH=src pytest -q
```

Run the built-in CLI workflows:

```bash
# Execute a deterministic multi-car firing cycle and rollback verification
PYTHONPATH=src python3 -m zisha_kiln_align demo

# Run O(N) memory and throughput benchmark across micro-batches
PYTHONPATH=src python3 -m zisha_kiln_align bench --items 600 --batches 20

# Execute six-mode numerical parity and fault-replay audit
PYTHONPATH=src python3 -m zisha_kiln_align fault-replay

# Inspect the system-driven rule-switch verdict (add --execute to cut over)
PYTHONPATH=src python3 -m zisha_kiln_align rule-switch --target kiln-rule-v2
# Demonstrate deferral when a temperature-critical kiln car is still in flight
PYTHONPATH=src python3 -m zisha_kiln_align rule-switch --target kiln-rule-v2 --critical-temp 1221.0

# Start the local HTTP API server
PYTHONPATH=src python3 -m zisha_kiln_align serve --host 127.0.0.1 --port 8000
```

## Architecture and Modules

The package `src/zisha_kiln_align/` is structured as eight physically isolated subpackages arranged in a strict acyclic dependency graph, plus top-level pipeline, HTTP, and CLI entrypoints:

| Subpackage | Responsibility |
| --- | --- |
| `kiln_car_intake` | Firing telemetry ingestion, causal cycle timestamp cutoff, padding and sensor-sentinel masking, canonical key sorting, and deterministic shard slicing. |
| `clay_shrink_scale` | Large-offset anchor-shifted feature centering and dispersion estimation for moisture, iron-oxide ratio, peak kiln temperature, and soak duration with zero-variance and empty-bucket guards. |
| `saggar_shard_fold` | Balanced pairwise high-precision `Decimal(prec=34)` binary-tree reduction over sorted canonical keys and exact late-car retraction deltas. |
| `firing_grad_step` | Micro-batch linear-shrinkage gradient staging, unified step reduction, L2 norm clipping, thermal-decay learning rate schedule, generation fencing, and atomic staged-gradient discard on rollback. |
| `warp_drift_gate` | Cross-batch warp residual evaluation, overflow-safe shifted exponent shard weighting, outlier kiln-car quarantine, and version-fenced gate policies. |
| `kiln_ckpt_ledger` | SQLite WAL checkpoint ledger (`kiln_generations`, `firing_commits`, `retracted_cars`) with `BEGIN IMMEDIATE` optimistic generation, epoch, and rule-version concurrency fences, idempotent batch replay/conflict checks, retraction, rollback, and rule cutover anchoring. |
| `rule_switch_arbiter` | Versioned `RuleProfile` registry (v1/v2 calibration and gate parameters) and the system-driven switch arbiter that defers cutovers while in-flight or temperature-critical kiln cars are unresolved and explains every verdict. |
| `firing_parity_probe` | Six-mode parity verifier (single, micro, full, shuffled, sharded, padded), fault-replay harness, and `tracemalloc` benchmark probe. |

Detailed design notes and contracts are documented in `docs/DESIGN.md` and `docs/SPEC.md`.

## HTTP API Endpoints

Start the HTTP service with `python3 -m zisha_kiln_align serve --host 127.0.0.1 --port 8000`. The service uses `ThreadingHTTPServer` with an explicit method and path dispatch table:

- `GET /healthz`: Liveness probe returning service identity and active ledger generation.
- `GET /routes`: Lists registered HTTP methods and endpoint paths.
- `POST /api/v1/kiln-batches`: Submits a kiln firing telemetry batch with `batch_key`, `expected_generation`, `cycle_cutoff_ts`, and `samples`. The whole cycle is pinned to the ledger head `(generation, epoch, rule_version)`; quality control and weight bookkeeping therefore always run one rule. Returns `200` on commit or idempotent replay, `409` on generation, epoch, or rule-version conflict.
- `GET /api/v1/ledger/state`: Returns active ledger generation, epoch, rule version, registered rule versions, in-flight cycles, model weights, scaler snapshot, and recent commit history.
- `POST /api/v1/ledger/rollback`: Rolls back the ledger to `target_generation` while atomically resetting downstream scaler, gradient, and drift-gate state and bump the epoch so any in-flight result computed beforehand is fenced out.
- `POST /api/v1/rules/switch/evaluate`: Returns the system arbiter verdict (`switch_now` / `defer` / `reject`) for a `target_rule_version` without mutating the ledger, including a machine `reason_code` and a human-readable reason.
- `POST /api/v1/rules/switch`: Executes a system-decided rule cutover reusing the rollback write path. A deferred or rejected verdict returns `409`; an approved cutover anchors the head to the target rule, fences newer commits, and echoes the decision reason in the receipt.
- `POST /api/v1/parity/check`: Runs the six-mode numerical parity check against supplied or synthetic kiln car samples.

## Configuration and Phase-2 Roadmap

Default numerical precision, gradient clipping limits, initial shrinkage weights, and warp drift thresholds live in `config/defaults.json`.

Planned Phase-2 extensions (intentionally scoped outside the current release):

1. Multi-mineral clay body embeddings (Zini, Zhuni, Duanni) layered onto the canonical feature vector without altering core shard reduction contracts.
2. Asynchronous multi-kiln ledger replication hooks for cross-plant checkpoint synchronization on top of the local SQLite WAL journal.
3. Piecewise thermal-curve spline residual modeling for non-linear vitrification regimes above 1220 C.

## Optional Container Deployment

To run the HTTP API inside a lightweight Python 3.11 container mapping host port `18570` to container port `8000`:

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18570/healthz
docker compose down
```
