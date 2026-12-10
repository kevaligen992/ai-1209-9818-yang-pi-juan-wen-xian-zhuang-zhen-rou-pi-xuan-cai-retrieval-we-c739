"""Unit tests for tannage_feat_norm centered alignment and numerical guards."""

from __future__ import annotations

import math
import unittest

from vellum_leather_rank.folio_query_batch.contracts import HideCandidate, TargetProfile
from vellum_leather_rank.tannage_feat_norm import (
    TannageFeatNormService,
    TannageNormConfig,
    TannageNormError,
    safe_mismatch_confidence,
)


def _cand(
    lot_id: str,
    ph: float,
    shrink: float = 74.0,
    thick: float = 1.15,
    hum: float = 0.85,
    active: bool = True,
) -> HideCandidate:
    return HideCandidate(
        lot_id=lot_id,
        depot_id="depot-basel",
        tannage="alum-tawed-calf",
        ph=ph,
        shrinkage_c=shrink,
        thickness_mm=thick,
        humidity_compat=hum,
        relevance_label=0.85,
        acquisition_ts=1735000000,
        in_stock=active,
        conservation_hold=not active,
        is_padding=not active,
        mask_weight=1.0 if active else 0.0,
    )


class TestTannageFeatNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = TannageFeatNormService()
        self.target = TargetProfile(ph=5.4, shrinkage_c=74.0, thickness_mm=1.15, humidity_compat=0.85)

    def test_shift_invariance_under_large_offset_no_cancellation(self) -> None:
        base_vals = [1.0, 2.0, 3.0, 4.0]
        offset = 1e9
        c_base = [_cand(f"B{i}", ph=v) for i, v in enumerate(base_vals)]
        c_shifted = [_cand(f"S{i}", ph=offset + v) for i, v in enumerate(base_vals)]

        stats_base = self.svc.fit_cohort_stats(c_base)
        stats_shifted = self.svc.fit_cohort_stats(c_shifted)

        self.assertAlmostEqual(
            stats_base.moments["ph"].variance,
            stats_shifted.moments["ph"].variance,
            places=10,
        )
        self.assertAlmostEqual(stats_shifted.moments["ph"].variance, 1.25, places=10)
        _, norm_base = self.svc.normalize_cohort(c_base, self.target, stats_base)
        _, norm_shifted = self.svc.normalize_cohort(c_shifted, self.target, stats_shifted)
        for nb, ns in zip(norm_base, norm_shifted):
            self.assertAlmostEqual(nb.z_ph, ns.z_ph, places=9)

    def test_zero_variance_cohort_guards_without_nan(self) -> None:
        items = [_cand(f"C{i}", ph=5.4, shrink=74.0, thick=1.15, hum=0.85) for i in range(4)]
        stats, feats = self.svc.normalize_cohort(items, self.target)
        self.assertTrue(stats.moments["ph"].zero_variance_guarded)
        self.assertEqual(stats.moments["ph"].std, 0.0)
        for feat in feats:
            self.assertEqual(feat.z_vector(), (0.0, 0.0, 0.0, 0.0))
            self.assertTrue(all(math.isfinite(x) for x in feat.z_vector()))

    def test_empty_or_all_masked_cohort_guard(self) -> None:
        masked = [_cand("PAD_1", ph=999.0, active=False), _cand("PAD_2", ph=-999.0, active=False)]
        stats, feats = self.svc.normalize_cohort(masked, self.target)
        self.assertTrue(stats.empty_cohort)
        self.assertEqual(stats.active_count, 0)
        self.assertTrue(all(not f.active and f.target_affinity == 0.0 for f in feats))

    def test_masked_outliers_do_not_perturb_active_moments(self) -> None:
        clean = [_cand("A1", ph=5.1), _cand("A2", ph=5.5), _cand("A3", ph=5.7)]
        with_pad = clean + [_cand("PAD_X", ph=1e7, shrink=-1e7, active=False)]
        s1, f1 = self.svc.normalize_cohort(clean, self.target)
        s2, f2 = self.svc.normalize_cohort(with_pad, self.target)
        self.assertEqual(s1.moments["ph"].mean, s2.moments["ph"].mean)
        self.assertEqual(s1.moments["ph"].variance, s2.moments["ph"].variance)
        self.assertEqual([x.z_ph for x in f1], [x.z_ph for x in f2 if x.active])

    def test_extreme_mismatch_confidence_never_overflows(self) -> None:
        self.assertEqual(safe_mismatch_confidence(0.0), 1.0)
        self.assertEqual(safe_mismatch_confidence(1e12), 0.0)
        self.assertEqual(safe_mismatch_confidence(float("inf")), 0.0)
        mid = safe_mismatch_confidence(1.5, scale=1.5)
        self.assertTrue(0.0 < mid < 1.0)

        extreme = [_cand("EXT", ph=1e8, shrink=-1e8, thick=1e5, hum=-1e5)]
        _, feats = self.svc.normalize_cohort(extreme, self.target)
        self.assertTrue(math.isfinite(feats[0].mismatch_confidence))
        self.assertEqual(feats[0].mismatch_confidence, 0.0)

    def test_order_invariance_of_fitted_moments(self) -> None:
        items = [_cand(f"L{i}", ph=4.9 + 0.17 * i, shrink=70.0 + i) for i in range(6)]
        s_fwd = self.svc.fit_cohort_stats(items)
        s_rev = self.svc.fit_cohort_stats(list(reversed(items)))
        for name in ("ph", "shrinkage_c", "thickness_mm", "humidity_compat"):
            self.assertEqual(s_fwd.moments[name].mean, s_rev.moments[name].mean)
            self.assertEqual(s_fwd.moments[name].variance, s_rev.moments[name].variance)

    def test_invalid_config_raises_error(self) -> None:
        with self.assertRaises(TannageNormError):
            TannageFeatNormService(TannageNormConfig(mismatch_scale=0.0))
        with self.assertRaises(TannageNormError):
            safe_mismatch_confidence(1.0, scale=-2.0)


if __name__ == "__main__":
    unittest.main()
