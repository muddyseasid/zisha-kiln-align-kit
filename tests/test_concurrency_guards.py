"""Concurrency guards: serialized state changes, in-flight rollback fencing, and resource bounds."""

from __future__ import annotations

import threading
import time
import tracemalloc
import unittest

from zisha_kiln_align.firing_parity_probe import FiringParityProbeService
from zisha_kiln_align.kiln_ckpt_ledger import OptimisticGenerationConflictError
from zisha_kiln_align.pipeline import ZishaKilnPipeline


def _samples(seed: int, n: int = 48):
    return FiringParityProbeService().generate_synthetic_kiln_samples(num_items=n, seed=seed)


class TestConcurrencyGuards(unittest.TestCase):
    """Verify the pipeline lock, epoch fencing, and old-version resource envelope."""

    def test_concurrent_submissions_never_corrupt_ledger_or_post_stale_results(self) -> None:
        pipe = ZishaKilnPipeline(":memory:")
        barrier = threading.Barrier(6)  # 5 workers + rollback thread
        outcomes: list[str] = []
        outcomes_lock = threading.Lock()

        def worker(worker_id: int) -> None:
            barrier.wait()
            try:
                # Each worker optimistically expects generation 0; only one can win.
                pipe.submit_firing_cycle(
                    f"conc-{worker_id}",
                    _samples(100 + worker_id),
                    1700010000 + worker_id,
                    expected_generation=0,
                    micro_batch_size=6,
                )
                with outcomes_lock:
                    outcomes.append("committed")
            except OptimisticGenerationConflictError:
                with outcomes_lock:
                    outcomes.append("conflict")
            except Exception as exc:  # pragma: no cover - defensive, fails the test
                with outcomes_lock:
                    outcomes.append(f"error:{type(exc).__name__}")

        def rollback_after_barrier() -> None:
            barrier.wait()
            # Give workers a moment to enter the serialized section, then roll back.
            time.sleep(0.02)
            try:
                pipe.rollback_version(target_generation=0, expected_generation=1)
                with outcomes_lock:
                    outcomes.append("rolled_back")
            except OptimisticGenerationConflictError:
                with outcomes_lock:
                    outcomes.append("rollback_conflict")

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(5)]
        threads.append(threading.Thread(target=rollback_after_barrier))
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)

        try:
            self.assertTrue(all(not t.is_alive() for t in threads))
            self.assertNotIn("error", " ".join(outcomes))
            # Exactly one commit may land; everything else is fenced, never double-posted.
            self.assertEqual(outcomes.count("committed"), 1)
            state = pipe.get_ledger_state()
            # Head must rest on a single coherent generation/rule; no mixed-rule tail.
            self.assertEqual(state["active_record"]["rule_version"], state["rule_version"])
            self.assertEqual(len(state["in_flight_cycles"]), 0)
        finally:
            pipe.close()

    def test_concurrent_run_respects_serial_latency_and_memory_envelope(self) -> None:
        samples = [_samples(200 + i, n=64) for i in range(8)]

        def serial_run() -> tuple[float, int]:
            pipe = ZishaKilnPipeline(":memory:")
            tracemalloc.start()
            t0 = time.perf_counter()
            try:
                for i, payload in enumerate(samples):
                    pipe.submit_firing_cycle(
                        f"ser-{i}", payload, 1700010000 + i,
                        expected_generation=i, micro_batch_size=8,
                    )
                elapsed = time.perf_counter() - t0
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
                pipe.close()
            return elapsed, peak

        def concurrent_run() -> tuple[float, int]:
            pipe = ZishaKilnPipeline(":memory:")
            barrier = threading.Barrier(len(samples))
            tracemalloc.start()
            t0 = time.perf_counter()
            try:
                def task(i: int) -> None:
                    barrier.wait()
                    # Retry against the live head generation: worker scheduling order
                    # is nondeterministic, so a stale expectation must be re-read.
                    for _attempt in range(len(samples) + 1):
                        expected = pipe.get_ledger_state()["active_generation"]
                        try:
                            pipe.submit_firing_cycle(
                                f"par-{i}", samples[i], 1700020000 + i,
                                expected_generation=expected, micro_batch_size=8,
                            )
                            return
                        except OptimisticGenerationConflictError:
                            continue

                threads = [threading.Thread(target=task, args=(i,)) for i in range(len(samples))]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=20)
                elapsed = time.perf_counter() - t0
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
                pipe.close()
            return elapsed, peak

        serial_elapsed, serial_peak = serial_run()
        concurrent_elapsed, concurrent_peak = concurrent_run()

        # The lock serializes state changes: concurrency must not blow the latency
        # budget (generous CI margin) and must not exceed the old-version memory peak.
        self.assertLessEqual(concurrent_elapsed, max(serial_elapsed * 3.0, 1.0))
        self.assertLessEqual(concurrent_peak, serial_peak * 2)
        self.assertGreater(serial_peak, 0)


if __name__ == "__main__":
    unittest.main()
