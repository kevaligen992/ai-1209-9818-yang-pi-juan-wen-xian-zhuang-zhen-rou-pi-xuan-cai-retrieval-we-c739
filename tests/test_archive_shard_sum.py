"""Unit tests for archive_shard_sum exact rational reduction and late retraction."""

from __future__ import annotations

import random
import unittest
from fractions import Fraction

from vellum_leather_rank.archive_shard_sum import (
    ArchiveShardSumError,
    ArchiveShardSumService,
    quantize_fraction,
)
from vellum_leather_rank.tannage_feat_norm.contracts import NormalizedHideFeature


def _feat(
    lot_id: str,
    depot_id: str,
    z: tuple[float, float, float, float],
    affinity: float,
    active: bool = True,
) -> NormalizedHideFeature:
    return NormalizedHideFeature(
        lot_id=lot_id,
        depot_id=depot_id,
        tannage="sumac-goat",
        active=active,
        z_ph=z[0],
        z_shrinkage_c=z[1],
        z_thickness_mm=z[2],
        z_humidity_compat=z[3],
        target_affinity=affinity,
        mismatch_confidence=(affinity + 1.0) / 2.0,
        relevance_label=0.88,
    )


class TestArchiveShardSum(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = ArchiveShardSumService()
        self.features = [
            _feat("LOT-01", "depot-basel", (0.1234567, -0.4567891, 0.21, 0.33), 0.72),
            _feat("LOT-02", "depot-basel", (-0.9876543, 0.6543219, -0.11, 0.19), 0.45),
            _feat("LOT-03", "depot-vienna", (0.5555555, 0.1111111, 0.82, -0.41), 0.91),
            _feat("LOT-04", "depot-vienna", (-0.3141592, -0.2718281, 0.05, 0.64), 0.22),
            _feat("LOT-05", "depot-milan", (0.7777777, -0.8888888, -0.44, 0.51), 0.63),
            _feat("LOT-06", "depot-milan", (-0.1010101, 0.2020202, 0.30, -0.12), 0.58),
        ]

    def test_exact_invariance_across_single_micro_full_shuffled_depot(self) -> None:
        full_part = self.svc.build_shard_partial("full", "all", self.features)
        full_sum = self.svc.merge_partials([full_part])

        single_parts = [
            self.svc.build_shard_partial(f"s-{i}", f.depot_id, [f])
            for i, f in enumerate(self.features)
        ]
        single_sum = self.svc.merge_partials(single_parts)

        shuffled = list(self.features)
        random.Random(42).shuffle(shuffled)
        micro_parts = [
            self.svc.build_shard_partial(f"m-{i}", "mix", shuffled[i : i + 2])
            for i in range(0, len(shuffled), 2)
        ]
        micro_sum = self.svc.merge_partials(micro_parts)

        _, depot_sum = self.svc.reduce_by_depots(self.features)

        for other in (single_sum, micro_sum, depot_sum):
            self.assertEqual(full_sum.score_sum, other.score_sum)
            self.assertEqual(full_sum.feature_sums, other.feature_sums)
            self.assertEqual(full_sum.digest_hex, other.digest_hex)
            self.assertEqual(
                [c.lot_id for c in full_sum.ranked_candidates],
                [c.lot_id for c in other.ranked_candidates],
            )

    def test_inactive_padding_features_contribute_zero(self) -> None:
        padded = list(self.features) + [
            _feat("PAD_1", "depot-pad", (999.0, -999.0, 500.0, -500.0), 1.0, active=False)
        ]
        clean_sum = self.svc.merge_partials([self.svc.build_shard_partial("c", "all", self.features)])
        pad_sum = self.svc.merge_partials([self.svc.build_shard_partial("p", "all", padded)])
        self.assertEqual(clean_sum.active_count, pad_sum.active_count)
        self.assertEqual(clean_sum.score_sum, pad_sum.score_sum)
        self.assertEqual(clean_sum.digest_hex, pad_sum.digest_hex)

    def test_exact_late_shard_retraction_matches_direct_exclusion(self) -> None:
        partials, merged_all = self.svc.reduce_by_depots(self.features)
        retracted = self.svc.retract_shard(merged_all, partials["depot-milan"])

        without_milan = [f for f in self.features if f.depot_id != "depot-milan"]
        _, direct = self.svc.reduce_by_depots(without_milan)

        self.assertEqual(retracted.active_count, direct.active_count)
        self.assertEqual(retracted.score_sum, direct.score_sum)
        self.assertEqual(retracted.feature_sums, direct.feature_sums)
        self.assertEqual(retracted.digest_hex, direct.digest_hex)
        self.assertEqual(
            [c.lot_id for c in retracted.ranked_candidates],
            [c.lot_id for c in direct.ranked_candidates],
        )
        self.assertIn("shard:depot-milan", retracted.retracted_shards)

    def test_retract_unknown_shard_raises(self) -> None:
        partials, merged = self.svc.reduce_by_depots(self.features[:2])
        ghost = self.svc.build_shard_partial("shard:depot-ghost", "depot-ghost", self.features[2:3])
        with self.assertRaises(ArchiveShardSumError):
            self.svc.retract_shard(merged, ghost)
        self.assertIn("depot-basel", partials)

    def test_shard_attenuation_scales_rational_scores_cleanly(self) -> None:
        p_full = self.svc.build_shard_partial("s1", "depot-basel", self.features[:2], shard_attenuation=1.0)
        p_half = self.svc.build_shard_partial("s1", "depot-basel", self.features[:2], shard_attenuation=0.5)
        self.assertEqual(p_half.score_sum, p_full.score_sum * Fraction(1, 2))

    def test_canonical_tie_break_by_lot_id(self) -> None:
        tied = [
            _feat("LOT-Z", "depot-a", (0.0, 0.0, 0.0, 0.0), 0.5),
            _feat("LOT-A", "depot-a", (0.0, 0.0, 0.0, 0.0), 0.5),
        ]
        summary = self.svc.merge_partials([self.svc.build_shard_partial("t", "a", tied)])
        self.assertEqual([c.lot_id for c in summary.ranked_candidates], ["LOT-A", "LOT-Z"])

    def test_quantize_rejects_non_finite_and_invalid_weights(self) -> None:
        with self.assertRaises(ArchiveShardSumError):
            quantize_fraction(float("inf"))
        with self.assertRaises(ArchiveShardSumError):
            self.svc.score_feature(self.features[0], weights=(0.5, 0.5))


if __name__ == "__main__":
    unittest.main()
