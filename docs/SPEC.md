# Engineering Specification: zisha_kiln_align

## 1. Runtime and Dependency Constraints

- Runtime: Python 3.11+ standard library only (`sqlite3`, `decimal`, `dataclasses`, `hashlib`, `http.server`, `json`, `argparse`, `tracemalloc`, `unittest`, `math`, `time`, `random`, `pathlib`, `threading`).
- External packages: none (`dependencies = []` in `pyproject.toml`, comment-only `requirements.txt`).
- Default configuration path: `config/defaults.json`.

## 2. Canonical Data Schema

Each raw firing telemetry sample contains:

| Field | Type | Constraints |
| --- | --- | --- |
| `kiln_car_id` | `str` | Non-empty kiln car identifier (e.g. `car-01`). |
| `saggar_pos` | `int` | Non-negative saggar stack position (`>= 0`). |
| `sample_id` | `str` | Non-empty sample identifier unique within `(kiln_car_id, saggar_pos)`. |
| `event_ts` | `int` | Unix epoch seconds; rejected if `event_ts > cycle_cutoff_ts`. |
| `clay_moisture_pct` | `float \| str \| Decimal` | Finite numeric value, not equal to `-9999.0`. |
| `iron_oxide_ratio` | `float \| str \| Decimal` | Finite numeric value, not equal to `-9999.0`. |
| `peak_temp_c` | `float \| str \| Decimal` | Finite numeric value (supports large baseline offsets), not `-9999.0`. |
| `soak_hours` | `float \| str \| Decimal` | Finite numeric value, not equal to `-9999.0`. |
| `linear_shrinkage_pct` | `float \| str \| Decimal` | Measured vitrification linear shrinkage target, finite, not `-9999.0`. |
| `is_padding` | `bool` | Optional flag (`false` by default); `true` records are masked out. |

Canonical sort key: `(kiln_car_id, saggar_pos, sample_id)`.

## 3. Numerical Precision and Invariance Contract

- Internal accumulation precision: `Decimal` with `prec = 34`, `ROUND_HALF_EVEN`.
- Public scalar quantization: `Decimal("0.000000000001")` (`1e-12`).
- Parity requirement: Executing identical valid samples in `single`, `micro`, `full`, `shuffled`, `sharded`, and `padded` modes must yield identical `digest_hash`, `weights`, `bias`, `mean_mse`, and `warp_score`.
- Shift invariance: Adding a large constant offset (e.g. `1_000_000_000`) to `peak_temp_c` across all samples in a cycle must preserve normalized feature values and central standard deviation within `1e-12`.
- Edge guards: Empty buckets return unit standard deviations and zero means without division errors; zero-variance features normalize to `0`.

## 4. Concurrency, Idempotency, Rule-Version, and Rollback Contract

- SQLite connection uses `PRAGMA journal_mode=WAL` and `BEGIN IMMEDIATE` write locks; the pipeline additionally serializes all state-changing cycles under one re-entrant lock and tracks uncommitted in-flight cycles.
- A firing cycle pins the ledger head triple `(active_generation, epoch, rule_version)` on entry. Scaler buckets, gradient staging/commits, drift-gate evaluation, and the ledger commit are all fenced against that pin, so one kiln cycle can never mix two rule versions.
- Submitting an existing `batch_key` with an identical `payload_hash` returns `status = "idempotent_replay"` without incrementing `generation`. The payload hash binds `rule_version`, so the same payload under another rule is never silently replayed.
- Submitting an existing `batch_key` with a different `payload_hash` fails with `IdempotencyPayloadConflictError` (HTTP `409`).
- Submitting a new `batch_key` with `expected_generation != active_generation` fails with `OptimisticGenerationConflictError` (HTTP `409`) and leaves in-memory module states unchanged.
- A commit whose pinned `epoch` no longer matches the head epoch fails with `EpochFenceError` (HTTP `409`). Rollback and rule cutover both bump the epoch, so an in-flight result computed before either operation can never be posted.
- A commit whose record or pinned rule version diverges from the head rule version fails with `RuleVersionFenceError` (HTTP `409`), guaranteeing quality control and weight bookkeeping use one rule.
- Rolling back to `target_generation` marks higher generations inactive, marks higher commits `rolled_back`, increments `epoch`, discards staged gradients, and re-synchronizes scaler and drift-gate versions.
- Rule cutover is decided by `rule_switch_arbiter`: it rejects unknown or already-active targets, defers while in-flight cycles or temperature-critical kiln cars are unresolved, and approves an immediate switch only in a quiescent window. Every verdict carries a `reason_code` and explanatory `reason`. On approval the ledger anchors a generation bound to the target rule via the rollback write path.
- Pre-upgrade ledgers are migrated lazily: the `firing_commits.rule_version` column is added and backfilled from the corresponding generation row.

## 5. CLI and HTTP Interface Specification

### CLI (`python3 -m zisha_kiln_align`)
- `demo`: Runs a multi-car cycle, verifies idempotent replay and rollback propagation, prints JSON summary.
- `bench [--items N] [--batches B]`: Measures throughput (`items/s`), P95 batch latency (`ms`), and `tracemalloc` peak memory (`KiB`).
- `fault-replay`: Runs six-mode parity, optimistic conflict, idempotency, late-car retraction, outlier quarantine, rollback fencing, epoch/rule fences, and switch arbitration; exits `0` only if `all_passed` is `true`.
- `rule-switch [--target V] [--critical-temp T] [--execute]`: Evaluates the system switch verdict (optionally injecting a temperature-critical in-flight cycle) and executes the cutover only when the arbiter approves.
- `serve [--host H] [--port P] [--db PATH]`: Launches `ThreadingHTTPServer`.

### HTTP Endpoints
- `GET /healthz`: `200 OK`
- `GET /routes`: `200 OK`
- `POST /api/v1/kiln-batches`: `200 OK`, `400 Bad Request`, or `409 Conflict`
- `GET /api/v1/ledger/state`: `200 OK`
- `POST /api/v1/ledger/rollback`: `200 OK`, `400 Bad Request`, `404 Not Found`, or `409 Conflict`
- `POST /api/v1/rules/switch/evaluate`: `200 OK` (verdict may be `reject`/`defer`/`switch_now`) or `400 Bad Request`
- `POST /api/v1/rules/switch`: `200 OK`, `400 Bad Request`, `404 Not Found`, or `409 Conflict`
- `POST /api/v1/parity/check`: `200 OK` or `400 Bad Request`

## 6. Deferred Phase-2 Capabilities

1. Multi-kiln federated checkpoint replication protocol.
2. Dynamic mineral-class schema migration tooling.
3. Streaming kiln-car thermocouple anomaly pre-filters.
