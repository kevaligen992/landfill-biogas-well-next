"""End-to-end orchestration pipeline for landfill vertical gas-well micro-batch alignment.

Concurrency model (hybrid sharded compute + serialized durable boundary):

* Compute is *sharded per request*: every :meth:`commit_batch` call runs its heavy
  normalization / intrusion gating / fold / gradient work on request-private service
  instances snapshotted from the durable ledger. Those instances never touch shared
  mutable state and are reclaimed with the call frame, so two partitions (cells) can be
  computed fully in parallel and cannot cross-contaminate each other.
* Only the durable boundary is *unified/serialized*: the WAL ledger's ``BEGIN IMMEDIATE``
  transaction plus its own lock enforce the optimistic epoch/fence check. On success the
  shared downstream caches are refreshed once, inside :attr:`_state_lock`, from the
  authoritative ledger head.
* A losing/conflicting/failed commit therefore performs **zero** shared-state writes:
  its tampered candidate weights live only in the discarded private accumulator, so no
  failed batch can pollute later gas-yield estimation.
* Read paths always query the ledger directly; the in-process caches are mirrors used
  only by the single-threaded CLI/rollback helpers, never as a source of truth.
"""

from __future__ import annotations

import json
import threading
import time
import tracemalloc
from pathlib import Path
from typing import Any, Sequence

from .biogas_wal_ledger import BiogasWalLedgerService
from .cell_reconcile import CellReconcileService
from .flare_shard_fold import CellFoldState, FlareShardFoldService
from .intrusion_guard import IntrusionGuardService, QuarantineHold
from .leachate_gas_norm import LeachateGasNormService
from .methane_grad_acc import EpochUpdateResult, GradAccConfig, MethaneGradAccService, YieldModelWeights
from .well_cell_intake import CellSliceConfig, IntakeSlice, WellCellIntakeService, WellReading


class BiogasWellPipeline:
    """Coordinates intake, normalization, intrusion gating, folding, gradient step, and WAL ledger."""

    def __init__(self, db_path: str | Path = ":memory:", grad_config: GradAccConfig | None = None) -> None:
        self.intake = WellCellIntakeService()
        self.norm = LeachateGasNormService()
        self.folder = FlareShardFoldService()
        self.ledger = BiogasWalLedgerService(db_path=db_path)
        # Guards the in-process downstream mirror caches only; never held during compute.
        self._state_lock = threading.RLock()
        epoch_v, fence_g, weights = self.ledger.current_head()
        self.grad_acc = MethaneGradAccService(config=grad_config, initial_weights=weights)
        self.guard = IntrusionGuardService(epoch_version=epoch_v, fence_generation=fence_g)
        self.reconcile = CellReconcileService(self.intake, self.norm, self.folder, self.grad_acc.config)

    def close(self) -> None:
        with self._state_lock:
            self.ledger.close()

    def _refresh_caches_from_ledger(self) -> tuple[int, int]:
        """Re-point the downstream mirror caches at the authoritative ledger head.

        Must run inside ``_state_lock``. The ledger remains the single source of truth,
        so a refresh can never resurrect a fence that a rollback/retraction already
        advanced (the head fence is monotone), and no failed in-flight compute ever
        reaches these mirrors.
        """
        epoch_v, fence_g, weights = self.ledger.current_head()
        self.grad_acc.sync_state(weights, fence_g)
        self.guard.sync_fence(epoch_v, fence_g)
        return epoch_v, fence_g

    def load_sample_readings(self, sample_dir: Path | None = None) -> tuple[WellReading, ...]:
        """Load north and south cell telemetry JSON files from sample_data/ or synthesize fallback."""
        base = sample_dir or (Path(__file__).resolve().parents[2] / "sample_data")
        readings: list[WellReading] = []
        if base.is_dir():
            for fname in ("cell_north_wells.json", "cell_south_wells.json"):
                fpath = base / fname
                if fpath.is_file():
                    data = json.loads(fpath.read_text(encoding="utf-8"))
                    readings.extend(self.intake.parse_many(data.get("readings", ())))
        return tuple(readings) if readings else self.reconcile.generate_synthetic_readings(16, cutoff_day=120)

    def _compute_batch_isolated(
        self,
        parsed: Sequence[WellReading],
        batch_key: str,
        cutoff_day: int,
        lookback_days: int,
        micro_batch_size: int,
        exp_epoch: int,
        exp_fence: int,
        snapshot_weights: YieldModelWeights,
    ) -> tuple[CellFoldState, EpochUpdateResult, tuple[QuarantineHold, ...], IntakeSlice, dict[str, int]]:
        """Run the full alignment on request-private, ledger-snapshotted services.

        Nothing here mutates pipeline-shared state: all services and the accumulator are
        local to this call, so concurrent batches (including different cells) are fully
        isolated and any later failure simply discards these objects.
        """
        local_norm = LeachateGasNormService()
        local_guard = IntrusionGuardService(epoch_version=exp_epoch, fence_generation=exp_fence)
        local_grad = MethaneGradAccService(config=self.grad_acc.config, initial_weights=snapshot_weights)

        slice_cfg = CellSliceConfig(cutoff_day=cutoff_day, lookback_days=lookback_days)
        intake_slice = self.intake.slice_window(parsed, slice_cfg)
        micro_batches = self.intake.build_micro_batches(intake_slice, max(1, micro_batch_size))

        ref_summary = None
        for idx, mb in enumerate(micro_batches):
            part = local_norm.summarize_readings(mb, cell_scope=f"mb-{idx}")
            ref_summary = part if ref_summary is None else local_norm.merge_summaries(ref_summary, part)
        if ref_summary is None:
            ref_summary = local_norm.summarize_readings((), cell_scope="empty")

        base_weights = local_grad.weights
        acc = local_grad.begin_epoch(expected_epoch_version=exp_epoch)
        sub_folds: list[Any] = []
        all_holds: list[Any] = []
        accepted = attenuated = quarantined = 0

        for idx, mb in enumerate(micro_batches):
            sub_slice = self.intake.slice_window(mb, slice_cfg)
            vectors, _ = local_norm.normalize_slice(sub_slice, reference=ref_summary)
            dec = local_guard.evaluate_batch(vectors, epoch_version=exp_epoch, fence_generation=exp_fence)
            accepted += dec.accepted_count
            attenuated += dec.attenuated_count
            quarantined += dec.quarantined_count
            all_holds.extend(dec.quarantine_holds)
            sub_fold = self.folder.fold_vectors(
                vectors, base_weights.weight_tuple(), base_weights.bias,
                dec.attenuation_by_token, f"{batch_key}-mb{idx}",
            )
            sub_folds.append(sub_fold)
            local_grad.accumulate_fold(acc, sub_fold)

        merged_fold = self.folder.merge_states(sub_folds, scope_id=batch_key)
        update = local_grad.finalize_epoch(acc)
        counts = {"accepted": accepted, "attenuated": attenuated, "quarantined": quarantined}
        return merged_fold, update, tuple(all_holds), intake_slice, counts

    def commit_batch(
        self,
        raw_readings: Sequence[WellReading] | Sequence[dict[str, Any]],
        batch_key: str,
        cutoff_day: int = 120,
        lookback_days: int = 30,
        micro_batch_size: int = 4,
        expected_epoch_version: int | None = None,
        expected_fence_generation: int | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        """Run guarded micro-batch alignment on isolated state, then atomically commit.

        Heavy compute uses request-private services so concurrent calls never share
        mutable weights. The optimistic epoch/fence decision happens exclusively inside
        the serialized ledger transaction; on any conflict the private candidate state is
        discarded and the shared caches are left untouched (no residual pollution).
        """
        parsed = [item if isinstance(item, WellReading) else self.intake.parse_reading(item) for item in raw_readings]

        # Single authoritative snapshot for this attempt; resolve caller expectations here.
        cur_epoch, cur_fence, snapshot_weights = self.ledger.current_head()
        exp_epoch = cur_epoch if expected_epoch_version is None else int(expected_epoch_version)
        exp_fence = cur_fence if expected_fence_generation is None else int(expected_fence_generation)

        # Isolated compute: parallel-safe, zero shared mutation, bounded to this call's data.
        merged_fold, update, all_holds, intake_slice, guard_counts = self._compute_batch_isolated(
            parsed, batch_key, cutoff_day, lookback_days, micro_batch_size,
            exp_epoch, exp_fence, snapshot_weights,
        )

        # Serialized durable boundary. On LedgerConflictError the transaction is rolled
        # back by the ledger and we return without touching any shared mirror cache.
        receipt = self.ledger.commit_epoch(
            batch_key, exp_epoch, exp_fence, merged_fold,
            update.updated_weights, all_holds, note,
        )

        # Commit (or idempotent replay) succeeded: publish the authoritative head to the
        # mirror caches atomically. Reads still go straight to the ledger.
        with self._state_lock:
            self._refresh_caches_from_ledger()

        return {
            "receipt": receipt.to_dict(), "mask_audit": intake_slice.audit.to_dict(),
            "fold_state": merged_fold.to_dict(), "gradient_update": update.to_dict(),
            "intrusion_summary": {
                "accepted": guard_counts["accepted"],
                "attenuated": guard_counts["attenuated"],
                "quarantined": guard_counts["quarantined"],
                "holds": [h.to_dict() for h in all_holds],
            },
        }

    def list_epochs(self, include_rolled_back: bool = True) -> dict[str, Any]:
        """Return active ledger head, persisted epochs, and active quarantine holds.

        All values are read directly from the durable ledger under its lock, so concurrent
        writers cannot expose a torn or in-memory-only intermediate to readers.
        """
        epoch_v, fence_g, weights = self.ledger.current_head()
        return {
            "active_epoch_version": epoch_v, "fence_generation": fence_g,
            "active_weights": weights.to_dict(), "journal_mode": self.ledger.journal_mode,
            "epochs": [e.to_dict() for e in self.ledger.list_epochs(include_rolled_back=include_rolled_back)],
            "active_intrusion_holds": self.ledger.list_intrusion_holds(active_only=True),
        }

    def rollback_epoch(self, target_epoch_version: int, reason: str = "operator_rollback") -> dict[str, Any]:
        """Roll back ledger to target_epoch_version and fence-isolate downstream accumulators."""
        res = self.ledger.rollback_to_epoch(target_epoch_version, reason=reason)
        with self._state_lock:
            self.grad_acc.invalidate_on_rollback(res.restored_weights, res.new_fence_generation)
            self.guard.sync_fence(res.target_epoch_version, res.new_fence_generation)
        return res.to_dict()

    def retract_wells(self, well_tokens: Sequence[str], reason: str = "late_well_retraction") -> dict[str, Any]:
        """Retract committed wells and synchronize downstream fence generation."""
        res = self.ledger.retract_wells(well_tokens=well_tokens, reason=reason)
        with self._state_lock:
            self._refresh_caches_from_ledger()
        return res.to_dict()

    def run_demo(self) -> dict[str, Any]:
        """Execute sample telemetry commit, six-regime parity check, and memory probe."""
        readings = self.load_sample_readings()
        commit_res = self.commit_batch(readings, "demo-cells-d120", cutoff_day=120, micro_batch_size=2, note="cli demo")
        parity = self.reconcile.verify_six_regimes(readings, CellSliceConfig(cutoff_day=120, lookback_days=30), micro_batch_size=2)
        mem_probe = self.reconcile.probe_linear_memory(small_items=80, large_items=320)
        ep, fg, _ = self.ledger.current_head()
        return {"status": "ok", "commit": commit_res, "parity": parity.to_dict(), "memory_probe": mem_probe.to_dict(), "ledger_head": {"epoch_version": ep, "fence_generation": fg}}

    def run_bench(self, items: int = 400, batches: int = 5) -> dict[str, Any]:
        """Benchmark end-to-end well alignment throughput, p95 latency, and peak memory."""
        items, batches = max(10, int(items)), max(1, int(batches))
        per_batch = max(1, items // batches)
        all_readings = self.reconcile.generate_synthetic_readings(items, cutoff_day=120)
        was_tracing = tracemalloc.is_tracing()
        tracemalloc.reset_peak() if was_tracing else tracemalloc.start()
        latencies_ms: list[float] = []
        t_start = time.perf_counter()
        try:
            for idx in range(batches):
                start_i = idx * per_batch
                end_i = items if idx == batches - 1 else min(items, start_i + per_batch)
                chunk = all_readings[start_i:end_i]
                if not chunk:
                    continue
                t0 = time.perf_counter()
                self.commit_batch(chunk, f"bench-b{idx:03d}-{len(chunk)}", cutoff_day=120, micro_batch_size=max(1, len(chunk) // 4), note="bench")
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            total_sec = max(1e-6, time.perf_counter() - t_start)
            peak_kb = tracemalloc.get_traced_memory()[1] / 1024.0
        finally:
            if not was_tracing:
                tracemalloc.stop()
        sorted_lat = sorted(latencies_ms)
        p95_idx = min(len(sorted_lat) - 1, int(round(0.95 * (len(sorted_lat) - 1)))) if sorted_lat else 0
        return {
            "status": "ok", "items": items, "batches": len(latencies_ms),
            "elapsed_ms": round(total_sec * 1000.0, 3),
            "throughput_items_per_sec": round(items / total_sec, 2),
            "p95_ms": round(sorted_lat[p95_idx] if sorted_lat else 0.0, 3),
            "peak_memory_kb": round(peak_kb, 2),
        }

    def run_fault_replay(self) -> dict[str, Any]:
        """Run full six-regime parity and rollback/retraction/idempotency fault replay."""
        readings = self.load_sample_readings()
        return self.reconcile.run_fault_replay(readings, CellSliceConfig(cutoff_day=120, lookback_days=30)).to_dict()
