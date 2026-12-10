"""Concurrency regression tests: sharded isolated compute + serialized durable boundary.

These tests pin the guarantees required for multi-cell vertical-well batch commits:

* a failed/conflicting commit must never leave tampered weights in the shared runtime
  state that later gas-yield estimates read from;
* concurrent batches must only fail on the genuine ledger optimistic lock (never on a
  shared in-process accumulator), and bounded retries make every batch converge;
* concurrent readers always observe a coherent, already-committed ledger snapshot;
* rollback/retraction fence the runtime mirrors and reject stale in-flight work;
* distinct cells committing concurrently never cross-contaminate each other's folds.
"""

from __future__ import annotations

import threading
import unittest

from landfill_biogas_well.biogas_wal_ledger import LedgerConflictError
from landfill_biogas_well.intrusion_guard import GuardFenceError
from landfill_biogas_well.methane_grad_acc import StaleEpochError
from landfill_biogas_well.pipeline import BiogasWellPipeline


def _clean_readings(pipeline: BiogasWellPipeline, count: int, cell_id: str) -> list[dict]:
    """Build mask-free, canonical-key-unique telemetry dicts scoped to one cell."""
    generated = pipeline.reconcile.generate_synthetic_readings(count, cutoff_day=120)
    out: list[dict] = []
    for idx, reading in enumerate(generated):
        payload = reading.to_dict()
        payload["cell_id"] = cell_id
        payload["well_id"] = f"{cell_id}-W{idx:05d}"
        payload["sample_seq"] = 100_000 + idx
        out.append(payload)
    return out


def _cache_matches_ledger(pipeline: BiogasWellPipeline) -> bool:
    epoch_v, fence_g, weights = pipeline.ledger.current_head()
    shared = pipeline.grad_acc.weights
    return (
        shared.epoch_version == epoch_v
        and shared.fence_generation == fence_g
        and all(abs(shared.weight_tuple()[i] - weights.weight_tuple()[i]) < 1e-15 for i in range(4))
    )


class TestPipelineConcurrencyIsolation(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = BiogasWellPipeline(":memory:")

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_failed_commit_leaves_no_shared_weight_pollution(self) -> None:
        readings = _clean_readings(self.pipeline, 12, "cell-north-01")
        _, _, before = self.pipeline.ledger.current_head()

        original_commit = self.pipeline.ledger.commit_epoch

        def raise_conflict(*args, **kwargs):  # simulate conflict right at the durable boundary
            raise LedgerConflictError("simulated optimistic conflict")

        self.pipeline.ledger.commit_epoch = raise_conflict  # type: ignore[method-assign]
        with self.assertRaises(LedgerConflictError):
            self.pipeline.commit_batch(readings, batch_key="doomed-batch", micro_batch_size=3)
        self.pipeline.ledger.commit_epoch = original_commit  # type: ignore[method-assign]

        epoch_v, fence_g, ledger_weights = self.pipeline.ledger.current_head()
        self.assertEqual((epoch_v, fence_g), (0, 0))
        for idx in range(4):
            self.assertEqual(ledger_weights.weight_tuple()[idx], before.weight_tuple()[idx])
        # The shared runtime mirror must be byte-for-byte the untouched ledger baseline.
        self.assertTrue(_cache_matches_ledger(self.pipeline))

    def test_concurrent_conflicting_commits_only_raise_ledger_conflict(self) -> None:
        thread_count = 16
        barrier = threading.Barrier(thread_count)
        non_ledger_errors: list[str] = []
        error_lock = threading.Lock()

        def worker(worker_id: int) -> None:
            barrier.wait()
            for _ in range(200):  # bounded optimistic-concurrency retry with fresh snapshot
                try:
                    self.pipeline.commit_batch(
                        _clean_readings(self.pipeline, 24, f"cell-{worker_id:03d}"),
                        batch_key=f"concurrent-{worker_id}",
                        micro_batch_size=8,
                    )
                    return
                except LedgerConflictError:
                    continue
                except (StaleEpochError, GuardFenceError) as exc:  # must never happen post-fix
                    with error_lock:
                        non_ledger_errors.append(type(exc).__name__)
                    return

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(thread_count)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(non_ledger_errors, [])
        # Genesis + one epoch per worker, and every worker's wells durably present.
        epoch_versions = [record.epoch_version for record in self.pipeline.ledger.list_epochs()]
        self.assertEqual(epoch_versions, list(range(thread_count + 1)))
        self.assertEqual(len(self.pipeline.ledger.get_active_contributions()), thread_count * 24)
        self.assertTrue(_cache_matches_ledger(self.pipeline))

    def test_concurrent_readers_never_observe_torn_state(self) -> None:
        stop = threading.Event()
        torn: list[tuple[str, int]] = []

        def reader() -> None:
            while not stop.is_set():
                snapshot = self.pipeline.list_epochs()
                if snapshot["active_weights"]["epoch_version"] != snapshot["active_epoch_version"]:
                    torn.append(("epoch_mismatch", snapshot["active_epoch_version"]))
                for record in snapshot["epochs"]:
                    if record["weights"]["epoch_version"] != record["epoch_version"]:
                        torn.append(("record_mismatch", record["epoch_version"]))

        reader_thread = threading.Thread(target=reader)
        reader_thread.start()
        writer_threads = [
            threading.Thread(
                target=lambda idx=i: self.pipeline.commit_batch(
                    _clean_readings(self.pipeline, 10, f"cell-w{i:03d}"),
                    batch_key=f"writer-{i}",
                    micro_batch_size=4,
                )
            )
            for i in range(12)
        ]
        for thread in writer_threads:
            thread.start()
        for thread in writer_threads:
            thread.join()
        stop.set()
        reader_thread.join()

        self.assertEqual(torn, [])
        self.assertTrue(_cache_matches_ledger(self.pipeline))

    def test_rollback_fences_runtime_mirror_and_keeps_cache_authoritative(self) -> None:
        north = _clean_readings(self.pipeline, 16, "cell-north-01")
        south = _clean_readings(self.pipeline, 16, "cell-south-02")
        self.pipeline.commit_batch(north, batch_key="north-batch", micro_batch_size=4)
        self.pipeline.commit_batch(south, batch_key="south-batch", micro_batch_size=4)
        head_epoch, _, _ = self.pipeline.ledger.current_head()
        self.assertEqual(head_epoch, 2)

        rollback = self.pipeline.rollback_epoch(0, reason="test_rollback")
        self.assertEqual(rollback["target_epoch_version"], 0)
        self.assertEqual(rollback["new_fence_generation"], 1)

        epoch_v, fence_g, weights = self.pipeline.ledger.current_head()
        self.assertEqual((epoch_v, fence_g), (0, 1))
        self.assertEqual(self.pipeline.grad_acc.active_fence_generation, 1)
        self.assertEqual(self.pipeline.guard.active_fence_generation, 1)
        self.assertTrue(_cache_matches_ledger(self.pipeline))

        # A request still presenting the pre-rollback fence is rejected as a 409-class
        # conflict and performs no shared-state mutation.
        with self.assertRaises((LedgerConflictError, StaleEpochError, GuardFenceError)):
            self.pipeline.commit_batch(
                _clean_readings(self.pipeline, 8, "cell-east-03"),
                batch_key="stale-after-rollback",
                expected_epoch_version=0,
                expected_fence_generation=0,
                micro_batch_size=4,
            )
        self.assertTrue(_cache_matches_ledger(self.pipeline))

    def test_cross_cell_concurrent_folds_remain_independent(self) -> None:
        north = _clean_readings(self.pipeline, 20, "cell-north-01")
        south = _clean_readings(self.pipeline, 20, "cell-south-02")
        concurrent: dict[str, str] = {}
        result_lock = threading.Lock()

        def commit(cell_id: str, batch_key: str, readings: list[dict]) -> None:
            for _ in range(200):  # bounded OCC retry: one thread legitimately loses the first race
                try:
                    result = self.pipeline.commit_batch(readings, batch_key=batch_key, micro_batch_size=5)
                    with result_lock:
                        concurrent[batch_key] = result["fold_state"]["fold_digest"]
                    return
                except LedgerConflictError:
                    continue

        reference_pipeline = BiogasWellPipeline(":memory:")
        try:
            reference = reference_pipeline.commit_batch(
                [dict(item) for item in north], batch_key="north", micro_batch_size=5
            )
            expected_north_digest = reference["fold_state"]["fold_digest"]
        finally:
            reference_pipeline.close()

        t_north = threading.Thread(target=commit, args=("cell-north-01", "north", north))
        t_south = threading.Thread(target=commit, args=("cell-south-02", "south", south))
        t_north.start()
        t_south.start()
        t_north.join()
        t_south.join()

        self.assertEqual(concurrent["north"], expected_north_digest)
        active = self.pipeline.ledger.get_active_contributions()
        self.assertEqual(len(active), 40)
        self.assertEqual(len([c for c in active if c.cell_id == "cell-north-01"]), 20)
        self.assertEqual(len([c for c in active if c.cell_id == "cell-south-02"]), 20)
        self.assertTrue(_cache_matches_ledger(self.pipeline))

    def test_idempotent_replay_under_concurrency_does_not_duplicate(self) -> None:
        readings = _clean_readings(self.pipeline, 12, "cell-north-01")
        barrier = threading.Barrier(2)
        receipts: list[dict] = []
        receipt_lock = threading.Lock()

        def replay() -> None:
            barrier.wait()
            result = self.pipeline.commit_batch(
                [dict(item) for item in readings], batch_key="same-batch-key", micro_batch_size=4
            )
            with receipt_lock:
                receipts.append(result["receipt"])

        threads = [threading.Thread(target=replay) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        # One real commit plus one idempotent replay, both resolving to the same epoch.
        self.assertEqual(len(receipts), 2)
        self.assertEqual({receipt["epoch_version"] for receipt in receipts}, {1})
        self.assertEqual(len(self.pipeline.ledger.list_epochs()), 2)
        self.assertEqual(sum(1 for receipt in receipts if receipt["idempotent_replay"]), 1)
        self.assertTrue(_cache_matches_ledger(self.pipeline))


if __name__ == "__main__":
    unittest.main()
