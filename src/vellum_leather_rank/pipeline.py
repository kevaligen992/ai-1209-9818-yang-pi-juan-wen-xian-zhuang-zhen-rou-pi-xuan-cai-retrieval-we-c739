"""End-to-end orchestration pipeline unifying all seven vellum ranking modules."""

from __future__ import annotations

import json
import random
import threading
from pathlib import Path
from typing import Any, Mapping

from .acid_skin_guard.contracts import (
    QUARANTINE_POLICY_HARD_EXCLUDE,
    AcidGuardConfig,
    StaleShardVersionError,
)
from .acid_skin_guard.service import AcidSkinGuardService, quarantined_depot_ids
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
from .folio_parity_bench.service import (
    FolioParityBenchService,
    generate_acid_quarantine_pool,
    generate_synthetic_pool,
)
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

            # Guard arbiter runs first on the canonical depot shards so its
            # verdicts decide both the feature baseline cohort and the listing.
            decisions = self._guard.evaluate_depot_shards(
                prepared.depot_shards, exp_ver, exp_gen
            )
            attenuations = {d_id: dec.attenuation_factor for d_id, dec in decisions.items()}
            quarantine_depots = quarantined_depot_ids(decisions)
            quarantine_set = set(quarantine_depots)

            # System policy adjudication: a red-rot quarantine depot is hard
            # stripped from the recommendation board AND from the good-hide
            # feature-moment baseline (zero-score rows would still enter the
            # softmax and distort both ordering and cohort statistics).  The
            # quarantine verdict remains persisted in ``acid_holds``.
            clean_candidates = tuple(
                item for item in prepared.active_candidates
                if item.depot_id not in quarantine_set
            )
            excluded_candidates = tuple(
                item for item in prepared.active_candidates
                if item.depot_id in quarantine_set
            )
            cohort_stats, normalized = self._norm.normalize_cohort(clean_candidates, target)

            cur = self._ranker.state
            partials, summary = self._reducer.reduce_by_depots(
                normalized, weights=cur.weights, bias=cur.bias, attenuations=attenuations
            )
            distribution = self._guard.normalize_ranked_candidates(
                summary.ranked_candidates, exp_ver, exp_gen
            )
            pkt = self._ranker.compute_micro_grad(f"pkt:{batch_key}", normalized, state_override=cur)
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

            excluded_payload = [
                {
                    "lot_id": item.lot_id,
                    "depot_id": item.depot_id,
                    "tannage": item.tannage,
                    "ph": item.ph,
                    "shrinkage_c": item.shrinkage_c,
                    "thickness_mm": item.thickness_mm,
                    "humidity_compat": item.humidity_compat,
                    "status": decisions[item.depot_id].status,
                    "attenuation_factor": decisions[item.depot_id].attenuation_factor,
                    "reason": decisions[item.depot_id].reason,
                }
                for item in excluded_candidates
            ]
            return {
                "commit": commit_res.to_dict(), "batch": prepared.summary(),
                "cohort_active": cohort_stats.active_count,
                "cohort_stats": cohort_stats.to_dict(),
                "quarantine_policy": QUARANTINE_POLICY_HARD_EXCLUDE,
                "quarantined_depot_ids": list(quarantine_depots),
                "excluded_lot_ids": [item["lot_id"] for item in excluded_payload],
                "excluded_candidates": excluded_payload,
                "summary": summary.to_dict(),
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

    def _run_acid_schedule_consistency(
        self,
        target: Any,
        pool: list[Any],
        cutoff_ts: int,
        acid_parity_report: Any | None = None,
    ) -> dict[str, Any]:
        """Prove red-rot exclusion and ranking invariance across schedules and rollback."""
        probe = VellumLeatherRankPipeline(":memory:")
        try:
            base_payload: dict[str, Any] = {
                "batch_key": "acid-consistency-base",
                "query_id": "codex-acid-consistency",
                "window_cutoff_ts": cutoff_ts,
                "micro_batch_size": 4,
                "target_profile": target.to_dict(),
                "candidates": [c.to_dict() for c in pool],
            }
            first = probe.submit_rank_commit(base_payload)
            order_first = tuple(first["summary"]["ranked_lot_ids"])
            digest_first = first["summary"]["digest_hex"]
            excluded_first = tuple(first["excluded_lot_ids"])

            rollback = probe.rollback_version(target_version_id=1)

            shuffled = list(pool)
            random.Random(20261210).shuffle(shuffled)
            second = probe.submit_rank_commit({
                **base_payload,
                "batch_key": "acid-consistency-shuffled",
                "micro_batch_size": 1,
                "candidates": [c.to_dict() for c in shuffled],
            })
            order_second = tuple(second["summary"]["ranked_lot_ids"])
            digest_second = second["summary"]["digest_hex"]
            excluded_second = tuple(second["excluded_lot_ids"])

            probe.rollback_version(target_version_id=1)
            third = probe.submit_rank_commit({
                **base_payload,
                "batch_key": "acid-consistency-micro3",
                "micro_batch_size": 3,
            })
            order_third = tuple(third["summary"]["ranked_lot_ids"])
            digest_third = third["summary"]["digest_hex"]

            quarantined_depots = set(first["quarantined_depot_ids"])
            redrot_ids = tuple(c.lot_id for c in pool if c.depot_id in quarantined_depots)
            drift_depots = [
                depot_id
                for depot_id, decision in first["guard_decisions"].items()
                if decision["status"] == "attenuate"
            ]
            drift_lot_ids = tuple(c.lot_id for c in pool if c.depot_id in set(drift_depots))

            orders_match = order_first == order_second == order_third
            digests_match = digest_first == digest_second == digest_third
            exclusion_stable = excluded_first == excluded_second == tuple(redrot_ids)
            redrot_absent = all(
                lot not in order_first and lot not in order_second and lot not in order_third
                for lot in redrot_ids
            )
            distribution_clean = list(first["distribution"]["lot_ids"]) == list(order_first)
            drift_retained = all(lot in order_first for lot in drift_lot_ids)

            parity_matches_pipeline = True
            parity_digest = digest_first
            if acid_parity_report is not None and acid_parity_report.modes:
                full_mode = acid_parity_report.modes[0]
                parity_digest = full_mode.digest_hex
                parity_matches_pipeline = (
                    acid_parity_report.all_modes_match
                    and full_mode.digest_hex == digest_first
                    and list(full_mode.ranked_lot_ids) == list(order_first)
                )

            consistent = bool(
                orders_match
                and digests_match
                and exclusion_stable
                and redrot_absent
                and distribution_clean
                and drift_retained
                and parity_matches_pipeline
                and first["quarantine_policy"] == QUARANTINE_POLICY_HARD_EXCLUDE
            )
            return {
                "consistent": consistent,
                "quarantine_policy": first["quarantine_policy"],
                "quarantined_depot_ids": list(first["quarantined_depot_ids"]),
                "redrot_lot_ids": list(redrot_ids),
                "excluded_lot_ids": list(excluded_first),
                "drift_depot_ids": drift_depots,
                "drift_lot_ids": list(drift_lot_ids),
                "order_first": list(order_first),
                "order_after_shuffle_micro1": list(order_second),
                "order_after_rollback_micro3": list(order_third),
                "digest_first": digest_first,
                "digest_after_shuffle": digest_second,
                "digest_after_rollback": digest_third,
                "parity_full_digest": parity_digest,
                "orders_match": orders_match,
                "digests_match": digests_match,
                "exclusion_stable": exclusion_stable,
                "redrot_absent_from_rankings": redrot_absent,
                "distribution_matches_list": distribution_clean,
                "drift_retained": drift_retained,
                "parity_matches_pipeline": parity_matches_pipeline,
                "first_rollback_new_generation": rollback["rollback"]["new_generation"],
            }
        finally:
            probe.close()

    def run_fault_replay(self) -> dict[str, Any]:
        """Execute 6-mode parity check plus stale-version, rollback, and retraction replay."""
        target, pool = generate_synthetic_pool(20, seed=9818)
        cutoff = 1735689600
        parity_report = self._parity.verify_parity(pool, target, cutoff_ts=cutoff)
        memory_probe = self._parity.run_memory_probe(small_n=40, large_n=160)

        acid_target, acid_pool = generate_acid_quarantine_pool(cutoff_ts=cutoff)
        acid_parity_report = self._parity.verify_acid_parity(
            acid_pool, acid_target, cutoff_ts=cutoff, seed=9818
        )
        acid_consistency = self._run_acid_schedule_consistency(
            acid_target, acid_pool, cutoff, acid_parity_report
        )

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
                "acid_parity": acid_parity_report.to_dict(),
                "acid_consistency": acid_consistency,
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
