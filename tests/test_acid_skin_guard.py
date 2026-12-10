"""Unit tests for acid_skin_guard red-rot quarantine and extreme logit normalization."""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

from vellum_leather_rank.acid_skin_guard import (
    AcidGuardConfig,
    AcidSkinGuardError,
    AcidSkinGuardService,
    StaleShardVersionError,
    safe_logit_normalize,
)
from vellum_leather_rank.archive_shard_sum.contracts import QuantizedCandidateScore
from vellum_leather_rank.folio_query_batch.contracts import HideCandidate


def _hide(lot_id: str, depot_id: str, ph: float, shrink: float = 74.0) -> HideCandidate:
    return HideCandidate(
        lot_id=lot_id,
        depot_id=depot_id,
        tannage="vegetable-calf",
        ph=ph,
        shrinkage_c=shrink,
        thickness_mm=1.1,
        humidity_compat=0.84,
        relevance_label=0.8,
        acquisition_ts=1735000000,
    )


class TestAcidSkinGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = AcidSkinGuardService(active_version=2, active_generation=1)

    def test_red_rot_severe_acidity_shard_is_quarantined(self) -> None:
        shards = {
            "depot-basel": [_hide("L1", "depot-basel", ph=5.4), _hide("L2", "depot-basel", ph=5.3)],
            "depot-vienna": [_hide("L3", "depot-vienna", ph=5.2)],
            "depot-acid": [_hide("L4", "depot-acid", ph=2.4, shrink=51.0)],
        }
        decisions = self.svc.evaluate_depot_shards(shards, ranker_version=2, generation=1)
        self.assertEqual(decisions["depot-basel"].status, "accept")
        self.assertEqual(decisions["depot-basel"].attenuation_factor, 1.0)
        self.assertEqual(decisions["depot-acid"].status, "quarantine")
        self.assertEqual(decisions["depot-acid"].attenuation_factor, 0.0)

    def test_borderline_acid_drift_shard_is_attenuated(self) -> None:
        shards = {
            "depot-a": [_hide("A1", "depot-a", ph=5.4)],
            "depot-b": [_hide("B1", "depot-b", ph=5.3)],
            "depot-c": [_hide("C1", "depot-c", ph=4.0)],
        }
        decisions = self.svc.evaluate_depot_shards(shards, ranker_version=2, generation=1)
        self.assertEqual(decisions["depot-c"].status, "attenuate")
        self.assertAlmostEqual(decisions["depot-c"].attenuation_factor, 0.35, places=6)

    def test_extreme_positive_and_negative_logits_normalize_without_overflow(self) -> None:
        pos_dist = safe_logit_normalize(["A", "B", "C"], [1500.0, 1499.0, 1498.0])
        self.assertAlmostEqual(sum(pos_dist.probabilities), 1.0, places=12)
        self.assertTrue(math.isfinite(pos_dist.log_partition))
        self.assertEqual(pos_dist.top_lot_id, "A")

        neg_dist = safe_logit_normalize(["X", "Y"], [-5000.0, -5001.0])
        self.assertAlmostEqual(sum(neg_dist.probabilities), 1.0, places=12)
        self.assertTrue(math.isfinite(neg_dist.log_partition))
        self.assertEqual(neg_dist.top_lot_id, "X")

    def test_shift_invariance_of_logit_normalization(self) -> None:
        d1 = safe_logit_normalize(["L1", "L2", "L3"], [0.5, 1.2, -0.3])
        d2 = safe_logit_normalize(["L1", "L2", "L3"], [10000.5, 10001.2, 9999.7])
        for p1, p2 in zip(d1.probabilities, d2.probabilities):
            self.assertAlmostEqual(p1, p2, places=12)

    def test_stale_ranker_version_or_generation_is_rejected(self) -> None:
        shards = {"depot-basel": [_hide("L1", "depot-basel", ph=5.4)]}
        with self.assertRaises(StaleShardVersionError):
            self.svc.evaluate_depot_shards(shards, ranker_version=1, generation=1)
        with self.assertRaises(StaleShardVersionError):
            self.svc.evaluate_depot_shards(shards, ranker_version=2, generation=9)

    def test_normalize_ranked_candidates_enforces_version_fence(self) -> None:
        scored = [
            QuantizedCandidateScore(
                lot_id="L1",
                depot_id="depot-basel",
                tannage="alum",
                raw_score=Fraction(1200, 1),
                affinity_q=Fraction(1, 2),
                confidence_q=Fraction(3, 4),
                relevance_q=Fraction(9, 10),
            ),
            QuantizedCandidateScore(
                lot_id="L2",
                depot_id="depot-basel",
                tannage="alum",
                raw_score=Fraction(1199, 1),
                affinity_q=Fraction(1, 2),
                confidence_q=Fraction(3, 4),
                relevance_q=Fraction(8, 10),
            ),
        ]
        dist = self.svc.normalize_ranked_candidates(scored, ranker_version=2, generation=1)
        self.assertEqual(dist.top_lot_id, "L1")
        self.assertAlmostEqual(sum(dist.probabilities), 1.0, places=12)
        with self.assertRaises(StaleShardVersionError):
            self.svc.normalize_ranked_candidates(scored, ranker_version=1, generation=1)

    def test_invalid_guard_config_and_non_finite_logits_raise(self) -> None:
        with self.assertRaises(AcidSkinGuardError):
            AcidSkinGuardService(AcidGuardConfig(quarantine_ph_below=4.5, attenuate_ph_below=4.0))
        with self.assertRaises(AcidSkinGuardError):
            safe_logit_normalize(["A"], [float("nan")])


if __name__ == "__main__":
    unittest.main()
