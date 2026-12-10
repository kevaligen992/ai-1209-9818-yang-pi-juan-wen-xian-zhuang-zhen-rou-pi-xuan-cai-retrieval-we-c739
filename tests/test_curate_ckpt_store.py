"""Unit tests for curate_ckpt_store SQLite WAL ledger, dedupe, retraction, and rollback."""

from __future__ import annotations

import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from vellum_leather_rank.acid_skin_guard.contracts import ShardGuardDecision
from vellum_leather_rank.archive_shard_sum.contracts import ReducedPoolSummary
from vellum_leather_rank.binding_rank_acc.contracts import RankerState
from vellum_leather_rank.curate_ckpt_store import (
    CommitRequest,
    CurateCkptStoreService,
    CurateStoreError,
    OptimisticConcurrencyError,
)


def _summary(score_num: int, active: int, digest: str, shards: tuple[str, ...] = ("shard:a", "shard:b")) -> ReducedPoolSummary:
    z = Fraction(0, 1)
    s = Fraction(score_num, 100)
    return ReducedPoolSummary(
        active_count=active,
        shard_ids=shards,
        feature_sums=(z, z, z, z),
        feature_means=(z, z, z, z),
        score_sum=s,
        score_mean=s / Fraction(max(1, active), 1),
        affinity_sum=z,
        confidence_sum=z,
        ranked_candidates=(),
        digest_hex=digest,
    )


class TestCurateCkptStore(unittest.TestCase):
    def setUp(self) -> None:
        self.store = CurateCkptStoreService(":memory:")

    def tearDown(self) -> None:
        self.store.close()

    def test_genesis_checkpoint_seeded_on_init(self) -> None:
        active = self.store.get_active_checkpoint()
        self.assertEqual(active.version_id, 1)
        self.assertEqual(active.generation, 1)
        self.assertTrue(active.is_active)

    def test_wal_mode_enabled_for_file_backed_database(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "curate.sqlite"
            file_store = CurateCkptStoreService(db_file)
            try:
                self.assertEqual(file_store.journal_mode(), "wal")
            finally:
                file_store.close()

    def test_commit_and_idempotent_batch_key_replay(self) -> None:
        hold = ShardGuardDecision(
            depot_id="depot-acid",
            status="quarantine",
            attenuation_factor=0.0,
            reason="severe-red-rot-acidity",
            sample_count=2,
            min_ph=2.5,
            mean_ph=2.6,
            min_shrinkage_c=52.0,
            red_rot_ratio=1.0,
            ranker_version=1,
            generation=1,
        )
        req = CommitRequest(
            batch_key="batch-idem-01",
            query_id="q-01",
            expected_version=1,
            expected_generation=1,
            next_state=RankerState(2, 1, 1, (0.36, 0.24, 0.20, 0.20), 0.02),
            summary=_summary(250, 4, "dig-v2"),
            guard_decisions=(hold,),
        )
        first = self.store.commit_batch(req)
        second = self.store.commit_batch(req)
        self.assertFalse(first.idempotent_replay)
        self.assertTrue(second.idempotent_replay)
        self.assertEqual(first.checkpoint.version_id, second.checkpoint.version_id)
        self.assertEqual(first.holds_recorded, 1)
        self.assertEqual(len(self.store.list_acid_holds("batch-idem-01")), 1)

    def test_optimistic_concurrency_conflict_rejected(self) -> None:
        req = CommitRequest(
            batch_key="batch-conflict",
            query_id="q-conf",
            expected_version=99,
            expected_generation=1,
            next_state=RankerState(100, 1, 1, (0.35, 0.25, 0.20, 0.20), 0.0),
            summary=_summary(100, 2, "dig-bad"),
        )
        with self.assertRaises(OptimisticConcurrencyError):
            self.store.commit_batch(req)

    def test_late_depot_retraction_bumps_generation_and_updates_score(self) -> None:
        req = CommitRequest(
            batch_key="batch-ret-01",
            query_id="q-ret",
            expected_version=1,
            expected_generation=1,
            next_state=RankerState(2, 1, 1, (0.34, 0.26, 0.20, 0.20), 0.01),
            summary=_summary(400, 4, "dig-full"),
        )
        c1 = self.store.commit_batch(req)
        revised = _summary(250, 2, "dig-retracted", shards=("shard:a",))
        ret = self.store.retract_depot_shard(
            batch_key="batch-ret-01",
            retracted_shard_id="shard:b",
            revised_summary=revised,
            expected_version=c1.checkpoint.version_id,
            expected_generation=c1.checkpoint.generation,
        )
        self.assertEqual(ret.new_checkpoint.generation, 2)
        self.assertEqual(ret.new_checkpoint.score_sum, Fraction(250, 100))
        self.assertEqual(ret.new_checkpoint.active_count, 2)

    def test_rollback_restores_weights_and_increments_generation(self) -> None:
        req = CommitRequest(
            batch_key="batch-rb-01",
            query_id="q-rb",
            expected_version=1,
            expected_generation=1,
            next_state=RankerState(2, 1, 1, (0.50, 0.10, 0.10, 0.30), 0.15),
            summary=_summary(310, 3, "dig-rb"),
        )
        self.store.commit_batch(req)
        rb = self.store.rollback_to_version(target_version_id=1, expected_version=2)
        self.assertEqual(rb.from_version, 2)
        self.assertEqual(rb.to_version, 1)
        self.assertEqual(rb.new_generation, 2)
        active = self.store.get_active_checkpoint()
        self.assertEqual(active.version_id, 1)
        self.assertEqual(active.generation, 2)
        self.assertEqual(active.weights, (0.35, 0.25, 0.20, 0.20))

    def test_unknown_version_or_batch_raises_store_error(self) -> None:
        with self.assertRaises(CurateStoreError):
            self.store.get_checkpoint(404)
        with self.assertRaises(CurateStoreError):
            self.store.rollback_to_version(404)


if __name__ == "__main__":
    unittest.main()
