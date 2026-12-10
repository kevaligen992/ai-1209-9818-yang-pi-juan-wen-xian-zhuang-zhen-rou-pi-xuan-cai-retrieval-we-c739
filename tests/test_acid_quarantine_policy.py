"""Regression tests for hard red-rot quarantine exclusion and schedule/rollback parity.

Covers the incident described by the conservation retrieval runbook:

* Quarantined strong-acid red-rot depots must leave BOTH the recommendation
  board (``ranked_lot_ids`` and the probability distribution) and the
  good-hide feature-moment baseline (cohort count/moments).
* Borderline acid-drift depots stay ranked under soft attenuation.
* Ranking and digest are identical across canonical, single-item, micro-slice,
  shuffled, depot-shard, and padded schedules, and remain identical after a
  checkpoint rollback and re-commit.
* The per-depot attenuation map keeps mixed-depot micro partitions equivalent
  to canonical depot grouping.
* Large guarded batches stay linear and fast.
"""

from __future__ import annotations

import json
import threading
import time
import unittest
from pathlib import Path
from urllib.request import Request, urlopen

from vellum_leather_rank.acid_skin_guard import QUARANTINE_POLICY_HARD_EXCLUDE
from vellum_leather_rank.archive_shard_sum.service import ArchiveShardSumService
from vellum_leather_rank.folio_parity_bench import (
    FolioParityBenchService,
    generate_acid_quarantine_pool,
)
from vellum_leather_rank.folio_query_batch.contracts import HideCandidate, TargetProfile
from vellum_leather_rank.http_api import VellumHttpApp, create_http_server
from vellum_leather_rank.pipeline import VellumLeatherRankPipeline
from vellum_leather_rank.tannage_feat_norm.service import TannageFeatNormService

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "sample_data"
CUTOFF = 1735689600


def _acid_fixture() -> tuple[TargetProfile, list[HideCandidate]]:
    """Small pool with safe weak-alkali, attenuated drift, and red-rot depots."""
    target = TargetProfile(ph=5.35, shrinkage_c=74.0, thickness_mm=1.12, humidity_compat=0.85)

    def hide(
        lot_id: str,
        depot_id: str,
        ph: float,
        shrinkage_c: float = 74.0,
        thickness_mm: float = 1.12,
        humidity_compat: float = 0.85,
        relevance: float = 0.85,
    ) -> HideCandidate:
        return HideCandidate(
            lot_id=lot_id,
            depot_id=depot_id,
            tannage="vegetable-calf",
            ph=ph,
            shrinkage_c=shrinkage_c,
            thickness_mm=thickness_mm,
            humidity_compat=humidity_compat,
            relevance_label=relevance,
            acquisition_ts=CUTOFF - 86400 * 12,
        )

    pool = [
        hide("GOOD-BASEL-01", "depot-basel", 5.35, 74.2, 1.14, 0.86, 0.94),
        hide("GOOD-BASEL-02", "depot-basel", 5.18, 75.6, 1.16, 0.83, 0.88),
        hide("GOOD-VIENNA-01", "depot-vienna", 5.28, 76.1, 1.14, 0.84, 0.90),
        hide("WEAK-ALKALI-01", "depot-weakalk", 4.72, 73.6, 1.10, 0.82, 0.72),
        hide("WEAK-ALKALI-02", "depot-weakalk", 4.86, 74.8, 1.13, 0.84, 0.74),
        hide("DRIFT-01", "depot-drift", 4.08, 71.8, 1.03, 0.78, 0.55),
        hide("DRIFT-02", "depot-drift", 4.19, 72.9, 1.06, 0.76, 0.50),
        hide("REDROT-01", "depot-redrot", 2.31, 51.2, 0.72, 0.22, 0.10),
        hide("REDROT-02", "depot-redrot", 2.84, 54.6, 0.80, 0.30, 0.12),
        hide("REDROT-03", "depot-redrot", 3.32, 57.8, 0.85, 0.35, 0.15),
    ]
    return target, pool


def _payload(batch_key: str, target: TargetProfile, pool: list[HideCandidate], **overrides: object) -> dict:
    payload: dict = {
        "batch_key": batch_key,
        "query_id": "codex-redrot-policy",
        "window_cutoff_ts": CUTOFF,
        "micro_batch_size": 4,
        "target_profile": target.to_dict(),
        "candidates": [c.to_dict() for c in pool],
    }
    payload.update(overrides)
    return payload


class TestRedRotHardExclusion(unittest.TestCase):
    def setUp(self) -> None:
        self.target, self.pool = _acid_fixture()
        self.redrot_ids = ["REDROT-01", "REDROT-02", "REDROT-03"]
        self.drift_ids = ["DRIFT-01", "DRIFT-02"]
        self.clean_ids = [c.lot_id for c in self.pool if c.depot_id != "depot-redrot"]
        self.pipeline = VellumLeatherRankPipeline(":memory:")

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_quarantined_redrot_exits_board_distribution_and_baseline(self) -> None:
        result = self.pipeline.submit_rank_commit(_payload("acid-policy-01", self.target, self.pool))

        ranked = result["summary"]["ranked_lot_ids"]
        dist_ids = result["distribution"]["lot_ids"]
        self.assertFalse(any(lot in ranked for lot in self.redrot_ids))
        self.assertFalse(any(lot in dist_ids for lot in self.redrot_ids))
        self.assertEqual(set(dist_ids), set(ranked))
        self.assertAlmostEqual(sum(result["distribution"]["probabilities"]), 1.0, places=12)
        self.assertTrue(all(p > 0.0 for p in result["distribution"]["probabilities"]))

        # The feature baseline is fit only on the non-quarantined cohort.
        self.assertEqual(result["cohort_active"], len(self.clean_ids))
        ph_moment = result["cohort_stats"]["moments"]["ph"]
        self.assertEqual(ph_moment["count"], len(self.clean_ids))
        direct_stats = TannageFeatNormService().fit_cohort_stats(
            [c for c in self.pool if c.depot_id != "depot-redrot"]
        )
        self.assertAlmostEqual(ph_moment["mean"], direct_stats.moments["ph"].mean, places=12)
        self.assertAlmostEqual(ph_moment["variance"], direct_stats.moments["ph"].variance, places=12)

        # Explicit exclusion ledger and system-adjudicated policy.
        self.assertEqual(result["quarantine_policy"], QUARANTINE_POLICY_HARD_EXCLUDE)
        self.assertEqual(result["quarantined_depot_ids"], ["depot-redrot"])
        self.assertEqual(sorted(result["excluded_lot_ids"]), sorted(self.redrot_ids))
        excluded_depots = {item["depot_id"] for item in result["excluded_candidates"]}
        self.assertEqual(excluded_depots, {"depot-redrot"})
        self.assertTrue(all(item["status"] == "quarantine" for item in result["excluded_candidates"]))

        # The arbiter verdict and SQLite audit trail survive the hard strip.
        decision = result["guard_decisions"]["depot-redrot"]
        self.assertEqual(decision["status"], "quarantine")
        self.assertEqual(decision["attenuation_factor"], 0.0)
        versions = self.pipeline.get_versions_snapshot()
        holds = [h for h in versions["acid_holds"] if h["depot_id"] == "depot-redrot"]
        self.assertEqual(len(holds), 1)
        self.assertEqual(holds[0]["status"], "quarantine")
        self.assertEqual(result["commit"]["checkpoint"]["active_count"], len(self.clean_ids))
        # One audit row per non-accept depot: red-rot quarantine + acid drift attenuation.
        self.assertEqual(result["commit"]["holds_recorded"], 2)
        drift_holds = [h for h in versions["acid_holds"] if h["depot_id"] == "depot-drift"]
        self.assertEqual(len(drift_holds), 1)
        self.assertEqual(drift_holds[0]["status"], "attenuate")

    def test_acid_drift_depot_remains_ranked_with_soft_attenuation(self) -> None:
        result = self.pipeline.submit_rank_commit(_payload("acid-policy-drift", self.target, self.pool))
        ranked = result["summary"]["ranked_lot_ids"]
        for lot in self.drift_ids:
            self.assertIn(lot, ranked)
        drift_decision = result["guard_decisions"]["depot-drift"]
        self.assertEqual(drift_decision["status"], "attenuate")
        self.assertAlmostEqual(drift_decision["attenuation_factor"], 0.35, places=6)
        # Drift lots sit after the conservation-safe hides in this fixture but
        # remain real board entries with positive probability.
        dist = dict(zip(result["distribution"]["lot_ids"], result["distribution"]["probabilities"]))
        for lot in self.drift_ids:
            self.assertIn(lot, dist)
            self.assertGreater(dist[lot], 0.0)

    def test_sample_pool_b_redrot_lot_is_stripped_from_shipped_demo_data(self) -> None:
        raw = json.loads((SAMPLE_DIR / "codex_binding_pool_b.json").read_text(encoding="utf-8"))
        raw["batch_key"] = "sample-b-policy"
        result = self.pipeline.submit_rank_commit(raw)
        self.assertNotIn("REDROT-ACID-103", result["summary"]["ranked_lot_ids"])
        self.assertNotIn("REDROT-ACID-103", result["distribution"]["lot_ids"])
        self.assertEqual(result["cohort_active"], 3)
        self.assertEqual(result["excluded_lot_ids"], ["REDROT-ACID-103"])
        self.assertEqual(
            result["summary"]["ranked_lot_ids"],
            ["WHITE-ALUM-102", "LEVANT-GOAT-101", "CHESTNUT-CALF-104"],
        )

    def test_idempotent_replay_keeps_single_hold_and_committed_checkpoint(self) -> None:
        payload = _payload("acid-idem-01", self.target, self.pool)
        first = self.pipeline.submit_rank_commit(payload)
        second = self.pipeline.submit_rank_commit(payload)
        self.assertFalse(first["commit"]["idempotent_replay"])
        self.assertTrue(second["commit"]["idempotent_replay"])
        # The duplicate batch_key replays the exact committed checkpoint.
        self.assertEqual(
            first["commit"]["checkpoint"]["version_id"],
            second["commit"]["checkpoint"]["version_id"],
        )
        self.assertEqual(
            first["commit"]["checkpoint"]["digest_hex"],
            second["commit"]["checkpoint"]["digest_hex"],
        )
        self.assertEqual(
            first["summary"]["digest_hex"],
            first["commit"]["checkpoint"]["digest_hex"],
        )
        holds = self.pipeline.store.list_acid_holds("acid-idem-01")
        self.assertEqual(len(holds), 2)
        self.assertEqual({h.depot_id for h in holds}, {"depot-redrot", "depot-drift"})

    def test_all_redrot_quarantined_pool_returns_empty_board_safely(self) -> None:
        only_redrot = [c for c in self.pool if c.depot_id == "depot-redrot"]
        result = self.pipeline.submit_rank_commit(_payload("acid-all-redrot", self.target, only_redrot))
        self.assertEqual(result["summary"]["active_count"], 0)
        self.assertEqual(result["summary"]["ranked_lot_ids"], [])
        self.assertEqual(result["distribution"]["lot_ids"], [])
        self.assertIsNone(result["distribution"]["top_lot_id"])
        self.assertEqual(result["cohort_active"], 0)
        self.assertEqual(len(result["excluded_lot_ids"]), 3)


class TestScheduleAndRollbackParity(unittest.TestCase):
    def test_acid_six_mode_parity_exact(self) -> None:
        bench = FolioParityBenchService()
        target, pool = generate_acid_quarantine_pool()
        report = bench.verify_acid_parity(pool, target, cutoff_ts=CUTOFF, seed=20261210)
        self.assertTrue(report.all_modes_match, msg=str(report.mismatches))
        self.assertEqual(report.mismatches, ())
        self.assertEqual([m.mode for m in report.modes],
                         ["full", "single", "micro", "shuffled", "multi_depot", "padded"])
        self.assertEqual(len({m.digest_hex for m in report.modes}), 1)
        self.assertEqual(report.max_weight_delta, 0.0)
        # The canonical guarded board must never contain red-rot lots.
        base_order = report.modes[0].ranked_lot_ids
        self.assertFalse(any(lot.startswith("REDROT-") for lot in base_order))
        self.assertTrue(any(lot.startswith("DRIFT-") for lot in base_order))

    def test_pipeline_order_invariant_to_input_order_and_micro_schedule(self) -> None:
        target, pool = _acid_fixture()
        baseline = VellumLeatherRankPipeline(":memory:")
        try:
            base = baseline.submit_rank_commit(_payload("sched-base", target, pool, micro_batch_size=4))
            base_order = base["summary"]["ranked_lot_ids"]
            base_digest = base["summary"]["digest_hex"]
        finally:
            baseline.close()

        schedules = [
            ("forward-micro1", list(pool), 1),
            ("reverse-micro2", list(reversed(pool)), 2),
            ("shuffled-micro3", _shuffled(pool, seed=11), 3),
            ("shuffled-micro8", _shuffled(pool, seed=23), 8),
        ]
        for name, candidates, micro_size in schedules:
            pipeline = VellumLeatherRankPipeline(":memory:")
            try:
                result = pipeline.submit_rank_commit(
                    _payload(f"sched-{name}", target, candidates, micro_batch_size=micro_size)
                )
                self.assertEqual(result["summary"]["ranked_lot_ids"], base_order, msg=name)
                self.assertEqual(result["summary"]["digest_hex"], base_digest, msg=name)
                self.assertEqual(result["excluded_lot_ids"], ["REDROT-01", "REDROT-02", "REDROT-03"])
            finally:
                pipeline.close()

    def test_order_survives_rollback_and_reshuffle_recommit(self) -> None:
        target, pool = _acid_fixture()
        pipeline = VellumLeatherRankPipeline(":memory:")
        try:
            first = pipeline.submit_rank_commit(_payload("rb-acid-01", target, pool, micro_batch_size=4))
            order = first["summary"]["ranked_lot_ids"]
            digest = first["summary"]["digest_hex"]
            self.assertNotIn("REDROT-01", order)

            rollback = pipeline.rollback_version(target_version_id=1)
            self.assertEqual(rollback["rollback"]["to_version"], 1)
            self.assertEqual(rollback["rollback"]["new_generation"], 2)
            self.assertEqual(pipeline.guard.active_version, 1)
            self.assertEqual(pipeline.guard.active_generation, 2)

            shuffled = _shuffled(pool, seed=99)
            second = pipeline.submit_rank_commit(
                _payload("rb-acid-02", target, shuffled, micro_batch_size=1)
            )
            self.assertEqual(second["summary"]["ranked_lot_ids"], order)
            self.assertEqual(second["summary"]["digest_hex"], digest)
            self.assertEqual(second["excluded_lot_ids"], ["REDROT-01", "REDROT-02", "REDROT-03"])
        finally:
            pipeline.close()

    def test_fault_replay_reports_acid_consistency(self) -> None:
        pipeline = VellumLeatherRankPipeline(":memory:")
        try:
            report = pipeline.run_fault_replay()
            self.assertTrue(report["acid_parity"]["all_modes_match"])
            consistency = report["acid_consistency"]
            for flag in (
                "consistent",
                "orders_match",
                "digests_match",
                "exclusion_stable",
                "redrot_absent_from_rankings",
                "distribution_matches_list",
                "drift_retained",
                "parity_matches_pipeline",
            ):
                self.assertTrue(consistency[flag], msg=f"{flag}={consistency[flag]}")
            self.assertEqual(consistency["quarantine_policy"], QUARANTINE_POLICY_HARD_EXCLUDE)
        finally:
            pipeline.close()


class TestPerDepotAttenuationScheduleEquivalence(unittest.TestCase):
    def test_mixed_micro_chunks_with_depot_map_match_depot_grouping(self) -> None:
        from vellum_leather_rank.tannage_feat_norm.contracts import NormalizedHideFeature

        reducer = ArchiveShardSumService()

        def feat(lot: str, depot: str, z: tuple[float, float, float, float], aff: float) -> NormalizedHideFeature:
            return NormalizedHideFeature(
                lot_id=lot, depot_id=depot, tannage="t", active=True,
                z_ph=z[0], z_shrinkage_c=z[1], z_thickness_mm=z[2], z_humidity_compat=z[3],
                target_affinity=aff, mismatch_confidence=(aff + 1.0) / 2.0, relevance_label=0.8,
            )

        features = [
            feat("SAFE-1", "depot-basel", (0.2, -0.1, 0.05, 0.1), 0.7),
            feat("SAFE-2", "depot-basel", (-0.3, 0.2, -0.1, 0.2), 0.5),
            feat("DRIFT-1", "depot-drift", (1.1, -0.8, 0.4, -0.3), 0.1),
            feat("DRIFT-2", "depot-drift", (0.9, -0.6, 0.2, -0.2), 0.0),
            feat("RED-1", "depot-redrot", (3.0, -3.0, 2.0, -2.0), -0.9),
        ]
        attenuations = {"depot-basel": 1.0, "depot-drift": 0.35, "depot-redrot": 0.0}

        depot_parts, depot_summary = reducer.reduce_by_depots(
            [f for f in features if f.depot_id != "depot-redrot"],
            attenuations=attenuations,
        )

        # Schedule A: one mixed chunk containing every remaining depot.
        mixed_full = reducer.build_shard_partial(
            "mixed-full", "mixed",
            [f for f in features if f.depot_id != "depot-redrot"],
            attenuation_by_depot=attenuations,
        )
        mixed_summary = reducer.merge_partials([mixed_full])
        self.assertEqual(mixed_summary.score_sum, depot_summary.score_sum)
        self.assertEqual(mixed_summary.feature_sums, depot_summary.feature_sums)
        self.assertEqual(mixed_summary.digest_hex, depot_summary.digest_hex)
        self.assertEqual(
            [c.lot_id for c in mixed_summary.ranked_candidates],
            [c.lot_id for c in depot_summary.ranked_candidates],
        )

        # Schedule B: interleaved single-item micro chunks.
        single_parts = [
            reducer.build_shard_partial(f"micro-{i}", "mixed", [f], attenuation_by_depot=attenuations)
            for i, f in enumerate([f for f in features if f.depot_id != "depot-redrot"])
        ]
        single_summary = reducer.merge_partials(single_parts)
        self.assertEqual(single_summary.digest_hex, depot_summary.digest_hex)
        self.assertEqual(
            [c.lot_id for c in single_summary.ranked_candidates],
            [c.lot_id for c in depot_summary.ranked_candidates],
        )
        # The quarantine depot factor map must not resurrect its lots.
        self.assertNotIn("RED-1", [c.lot_id for c in mixed_summary.ranked_candidates])
        self.assertIn("depot-basel", depot_parts)

    def test_invalid_attenuation_map_factor_rejected(self) -> None:
        from vellum_leather_rank.archive_shard_sum.contracts import ArchiveShardSumError
        from vellum_leather_rank.tannage_feat_norm.contracts import NormalizedHideFeature

        reducer = ArchiveShardSumService()
        feature = NormalizedHideFeature(
            lot_id="L1", depot_id="depot-a", tannage="t", active=True,
            z_ph=0.0, z_shrinkage_c=0.0, z_thickness_mm=0.0, z_humidity_compat=0.0,
            target_affinity=0.0, mismatch_confidence=0.5, relevance_label=0.8,
        )
        with self.assertRaises(ArchiveShardSumError):
            reducer.build_shard_partial(
                "bad", "depot-a", [feature], attenuation_by_depot={"depot-a": -0.1}
            )
        with self.assertRaises(ArchiveShardSumError):
            reducer.build_shard_partial(
                "bad", "depot-a", [feature], attenuation_by_depot={"depot-a": float("nan")}
            )


class TestHttpAcidPolicy(unittest.TestCase):
    def test_rank_commit_http_response_strips_redrot(self) -> None:
        pipeline = VellumLeatherRankPipeline(":memory:")
        app = VellumHttpApp(pipeline)
        try:
            target, pool = _acid_fixture()
            status, body = app.handle_request(
                "POST",
                "/api/v1/vellum/rank-commit",
                json.dumps(_payload("http-acid-01", target, pool)).encode("utf-8"),
            )
            self.assertEqual(status, 200)
            self.assertNotIn("REDROT-01", body["summary"]["ranked_lot_ids"])
            self.assertNotIn("REDROT-01", body["distribution"]["lot_ids"])
            self.assertEqual(body["quarantine_policy"], QUARANTINE_POLICY_HARD_EXCLUDE)
            self.assertEqual(body["cohort_active"], 7)
        finally:
            pipeline.close()

    def test_ephemeral_server_acid_commit_smoke(self) -> None:
        pipeline = VellumLeatherRankPipeline(":memory:")
        server = create_http_server("127.0.0.1", 0, pipeline)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        try:
            target, pool = _acid_fixture()
            request = _payload("http-smoke-acid", target, pool)
            req = Request(
                f"http://127.0.0.1:{port}/api/v1/vellum/rank-commit",
                data=json.dumps(request).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=5.0) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
            self.assertNotIn("REDROT-02", body["summary"]["ranked_lot_ids"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
            pipeline.close()


class TestLargeBatchGuardedPerformance(unittest.TestCase):
    def test_large_guarded_batch_is_fast_and_linear_count(self) -> None:
        import random as _random

        rng = _random.Random(20261210)
        target = TargetProfile(ph=5.35, shrinkage_c=74.0, thickness_mm=1.12, humidity_compat=0.85)
        depots = ("depot-basel", "depot-vienna", "depot-florence", "depot-milan",
                  "depot-drift", "depot-redrot")
        total = 1200
        pool: list[HideCandidate] = []
        for idx in range(total):
            depot = depots[idx % len(depots)]
            if depot == "depot-redrot":
                ph, shrink = rng.uniform(2.1, 3.4), rng.uniform(50.0, 57.0)
            elif depot == "depot-drift":
                ph, shrink = rng.uniform(3.9, 4.29), rng.uniform(69.0, 76.0)
            else:
                ph, shrink = rng.uniform(4.95, 5.6), rng.uniform(70.0, 79.0)
            pool.append(HideCandidate(
                lot_id=f"BIG-{idx:06d}", depot_id=depot, tannage="vegetable-calf",
                ph=round(ph, 4), shrinkage_c=round(shrink, 4),
                thickness_mm=round(rng.uniform(0.95, 1.25), 4),
                humidity_compat=round(rng.uniform(0.72, 0.9), 4),
                relevance_label=round(rng.uniform(0.5, 0.95), 4),
                acquisition_ts=CUTOFF - 86400 * ((idx % 120) + 1),
            ))

        pipeline = VellumLeatherRankPipeline(":memory:")
        try:
            started = time.perf_counter()
            result = pipeline.submit_rank_commit(
                _payload("large-acid-batch", target, pool, micro_batch_size=32)
            )
            elapsed = time.perf_counter() - started
            quarantine_count = sum(1 for c in pool if c.depot_id == "depot-redrot")
            self.assertEqual(result["summary"]["active_count"], total - quarantine_count)
            self.assertEqual(result["cohort_active"], total - quarantine_count)
            self.assertEqual(len(result["excluded_lot_ids"]), quarantine_count)
            ranked = set(result["summary"]["ranked_lot_ids"])
            self.assertTrue(ranked.isdisjoint(result["excluded_lot_ids"]))
            # Generous CI bound; the stdlib implementation sustains >1k items/s.
            self.assertLess(elapsed, 20.0, msg=f"large batch took {elapsed:.2f}s")
        finally:
            pipeline.close()


def _shuffled(items: list[HideCandidate], seed: int) -> list[HideCandidate]:
    import random

    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)
    return shuffled


if __name__ == "__main__":
    unittest.main()
