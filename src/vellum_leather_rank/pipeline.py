"""End-to-end orchestration pipeline unifying all seven vellum ranking modules."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Mapping

from .acid_skin_guard.contracts import AcidGuardConfig, StaleShardVersionError
from .acid_skin_guard.service import AcidSkinGuardService
from .archive_shard_sum.contracts import ReducedPoolSummary, ShardPartial
from .archive_shard_sum.service import ArchiveShardSumService
from .binding_rank_acc.contracts import RankerConfig, StaleRankerVersionError
from .binding_rank_acc.service import BindingRankAccService
from .curate_ckpt_store.contracts import (
    CommitRequest,
    CurateStoreError,
    OptimisticConcurrencyError,
)
from .curate_ckpt_store.service import CurateCkptStoreService
from .folio_parity_bench.service import FolioParityBenchService, generate_synthetic_pool
from .folio_query_batch.contracts import BatchSliceSpec
from .folio_query_batch.service import FolioQueryBatchService
from .tannage_feat_norm.contracts import TannageNormConfig
from .tannage_feat_norm.service import TannageFeatNormService


class VellumLeatherRankPipeline:
    """Thread-safe coordinator for archival leather ranking, guarding, and checkpoints."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        norm_config: TannageNormConfig | None = None,
        ranker_config: RankerConfig | None = None,
        guard_config: AcidGuardConfig | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._batcher = FolioQueryBatchService()
        self._norm = TannageFeatNormService(norm_config)
        self._reducer = ArchiveShardSumService()
        self._store = CurateCkptStoreService(db_path)
        active = self._store.get_active_checkpoint()
        self._ranker = BindingRankAccService(config=ranker_config)
        self._ranker.sync_from_checkpoint(
            active.version_id, active.generation, active.epoch, active.weights, active.bias
        )
        self._guard = AcidSkinGuardService(
            config=guard_config, active_version=active.version_id, active_generation=active.generation
        )
        self._parity = FolioParityBenchService()
        self._batch_partials: dict[str, dict[str, ShardPartial]] = {}
        self._batch_summaries: dict[str, ReducedPoolSummary] = {}

    @property
    def store(self) -> CurateCkptStoreService:
        return self._store

    @property
    def ranker(self) -> BindingRankAccService:
        return self._ranker

    @property
    def guard(self) -> AcidSkinGuardService:
        return self._guard

    def close(self) -> None:
        with self._lock:
            self._store.close()

    def _sync_downstream(self) -> None:
        active = self._store.get_active_checkpoint()
        self._ranker.sync_from_checkpoint(
            active.version_id, active.generation, active.epoch, active.weights, active.bias
        )
        self._guard.sync_version(active.version_id, active.generation)

    def submit_rank_commit(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Run full causal batching, normalization, guarding, reduction, update, and commit."""
        with self._lock:
            batch_key = str(payload.get("batch_key", "")).strip()
            query_id = str(payload.get("query_id", "")).strip()
            if not batch_key or not query_id:
                raise CurateStoreError("batch_key and query_id are required")

            cutoff_ts = int(payload["window_cutoff_ts"])
            micro_size = int(payload.get("micro_batch_size", 4))
            target = self._batcher.parse_target_profile(payload["target_profile"])
            parsed = [self._batcher.parse_candidate(item) for item in payload.get("candidates", [])]

            active_ckpt = self._store.get_active_checkpoint()
            exp_ver = int(payload.get("expected_version", active_ckpt.version_id))
            exp_gen = int(payload.get("expected_generation", active_ckpt.generation))
            self._guard.verify_ranker_version(exp_ver, exp_gen)

            prepared = self._batcher.prepare_batch(
                parsed, BatchSliceSpec(query_id, cutoff_ts, micro_size)
            )
            cohort_stats, normalized = self._norm.normalize_cohort(prepared.active_candidates, target)
            decisions = self._guard.evaluate_depot_shards(prepared.depot_shards, exp_ver, exp_gen)
            attenuations = {d_id: dec.attenuation_factor for d_id, dec in decisions.items()}

            cur = self._ranker.state
            partials, summary = self._reducer.reduce_by_depots(
                normalized, weights=cur.weights, bias=cur.bias, attenuations=attenuations
            )
            distribution = self._guard.normalize_ranked_candidates(
                summary.ranked_candidates, exp_ver, exp_gen
            )
            clean_feats = [f for f in normalized if f.active and attenuations.get(f.depot_id, 1.0) > 0.0]
            pkt = self._ranker.compute_micro_grad(f"pkt:{batch_key}", clean_feats, state_override=cur)
            shadow = BindingRankAccService(config=self._ranker.config, initial_state=cur)
            update_receipt = shadow.apply_packets([pkt])

            commit_res = self._store.commit_batch(CommitRequest(
                batch_key=batch_key, query_id=query_id, expected_version=exp_ver,
                expected_generation=exp_gen, next_state=update_receipt.updated_state,
                summary=summary, guard_decisions=tuple(decisions.values()),
                note=str(payload.get("note", f"rank-commit:{query_id}")),
            ))
            self._sync_downstream()
            if not commit_res.idempotent_replay:
                self._batch_partials[batch_key] = partials
                self._batch_summaries[batch_key] = summary

            return {
                "commit": commit_res.to_dict(), "batch": prepared.summary(),
                "cohort_active": cohort_stats.active_count, "summary": summary.to_dict(),
                "distribution": distribution.to_dict(),
                "guard_decisions": {k: v.to_dict() for k, v in decisions.items()},
                "ranker_update": update_receipt.to_dict(),
            }

    def retract_late_depot(self, batch_key: str, depot_id: str) -> dict[str, Any]:
        """Retract a late or defective depot shard with exact rational subtraction."""
        with self._lock:
            partials = self._batch_partials.get(batch_key)
            if partials is None or batch_key not in self._batch_summaries:
                raise CurateStoreError(f"No active shard map cached for batch_key={batch_key}")
            if depot_id not in partials:
                raise CurateStoreError(f"Depot {depot_id} not found in batch {batch_key}")
            active = self._store.get_active_checkpoint()
            target_part = partials[depot_id]
            revised = self._reducer.retract_shard(self._batch_summaries[batch_key], target_part)
            res = self._store.retract_depot_shard(
                batch_key, target_part.shard_id, revised, active.version_id, active.generation
            )
            self._batch_summaries[batch_key] = revised
            self._sync_downstream()
            return {"retraction": res.to_dict(), "revised_summary": revised.to_dict()}

    def rollback_version(
        self, target_version_id: int, expected_version: int | None = None,
    ) -> dict[str, Any]:
        """Roll back checkpoint version and isolate stale downstream accumulators."""
        with self._lock:
            rb = self._store.rollback_to_version(target_version_id, expected_version)
            self._sync_downstream()
            return {
                "rollback": rb.to_dict(),
                "active_ranker": self._ranker.state.to_dict(),
                "guard_fence": {
                    "active_version": self._guard.active_version,
                    "active_generation": self._guard.active_generation,
                },
            }

    def get_versions_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active": self._store.get_active_checkpoint().to_dict(),
                "versions": [v.to_dict() for v in self._store.list_versions()],
                "acid_holds": [h.to_dict() for h in self._store.list_acid_holds()],
            }

    def run_demo_diagnostics(self, sample_dir: Path | None = None) -> dict[str, Any]:
        """Run an end-to-end demonstration over sample codex leather pools."""
        pools: list[dict[str, Any]] = []
        if sample_dir is not None and sample_dir.exists():
            pools = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(sample_dir.glob("*.json"))]
        if not pools:
            target, synth = generate_synthetic_pool(12, seed=9818)
            pools.append({
                "query_id": "synth-codex-01", "window_cutoff_ts": 1735689600,
                "target_profile": target.to_dict(), "candidates": [c.to_dict() for c in synth],
            })
        commits = [
            self.submit_rank_commit({**pool, "batch_key": f"demo-batch-{idx:02d}"})
            for idx, pool in enumerate(pools, 1)
        ]
        return {"status": "ok", "commits": commits, "versions": self.get_versions_snapshot()}

    def run_fault_replay(self) -> dict[str, Any]:
        """Execute 6-mode parity check plus stale-version, rollback, and retraction replay."""
        target, pool = generate_synthetic_pool(20, seed=9818)
        cutoff = 1735689600
        parity_report = self._parity.verify_parity(pool, target, cutoff_ts=cutoff)
        memory_probe = self._parity.run_memory_probe(small_n=40, large_n=160)

        replay = VellumLeatherRankPipeline(":memory:")
        try:
            payload = {
                "batch_key": "fault-replay-01", "query_id": "codex-replay-01",
                "window_cutoff_ts": cutoff, "target_profile": target.to_dict(),
                "candidates": [c.to_dict() for c in pool[:12]],
            }
            c1 = replay.submit_rank_commit(payload)
            stale_pkt = replay.ranker.compute_micro_grad("stale-pre-rollback", ())
            retract_out = replay.retract_late_depot("fault-replay-01", "depot-milan")
            rb_out = replay.rollback_version(target_version_id=1)

            stale_ranker_blocked = stale_guard_blocked = conflict_blocked = False
            try:
                replay.ranker.stage_packet(stale_pkt)
            except StaleRankerVersionError:
                stale_ranker_blocked = True
            try:
                replay.guard.verify_ranker_version(stale_pkt.ranker_version, stale_pkt.generation)
            except StaleShardVersionError:
                stale_guard_blocked = True
            try:
                replay.submit_rank_commit({
                    **payload, "batch_key": "fault-replay-conflict",
                    "expected_version": 999, "expected_generation": 1,
                })
            except (StaleShardVersionError, OptimisticConcurrencyError):
                conflict_blocked = True

            return {
                "status": "ok", "parity": parity_report.to_dict(),
                "memory_probe": memory_probe.to_dict(),
                "fault_checks": {
                    "initial_version": c1["commit"]["checkpoint"]["version_id"],
                    "retracted_depot": "depot-milan",
                    "post_retract_active_count": retract_out["revised_summary"]["active_count"],
                    "rollback_new_generation": rb_out["rollback"]["new_generation"],
                    "stale_ranker_blocked": stale_ranker_blocked,
                    "stale_guard_blocked": stale_guard_blocked,
                    "stale_commit_blocked": conflict_blocked,
                },
            }
        finally:
            replay.close()
