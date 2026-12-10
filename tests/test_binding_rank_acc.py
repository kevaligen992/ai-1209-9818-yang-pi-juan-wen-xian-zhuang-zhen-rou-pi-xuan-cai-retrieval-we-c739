"""Unit tests for binding_rank_acc micro-batch gradient accumulation and fencing."""

from __future__ import annotations

import unittest

from vellum_leather_rank.binding_rank_acc import (
    BindingRankAccError,
    BindingRankAccService,
    RankerConfig,
    StaleRankerVersionError,
)
from vellum_leather_rank.tannage_feat_norm.contracts import NormalizedHideFeature


def _nf(lot_id: str, z: tuple[float, float, float, float], rel: float, active: bool = True) -> NormalizedHideFeature:
    return NormalizedHideFeature(
        lot_id=lot_id,
        depot_id="depot-basel",
        tannage="alum-calf",
        active=active,
        z_ph=z[0],
        z_shrinkage_c=z[1],
        z_thickness_mm=z[2],
        z_humidity_compat=z[3],
        target_affinity=0.5,
        mismatch_confidence=0.75,
        relevance_label=rel,
    )


class TestBindingRankAcc(unittest.TestCase):
    def setUp(self) -> None:
        self.features = [
            _nf("L1", (0.8, -0.4, 0.3, 0.2), 0.95),
            _nf("L2", (-0.5, 0.7, -0.2, 0.4), 0.75),
            _nf("L3", (0.2, 0.1, 0.9, -0.6), 0.60),
            _nf("L4", (-0.9, -0.3, -0.5, 0.8), 0.40),
        ]

    def test_micro_batch_accumulation_equals_full_batch_update(self) -> None:
        cfg = RankerConfig(base_lr=0.1, epoch_decay=0.9, max_l2_norm=5.0)
        full_acc = BindingRankAccService(cfg)
        micro_acc = BindingRankAccService(cfg)

        full_pkt = full_acc.compute_micro_grad("full", self.features)
        full_rcpt = full_acc.apply_packets([full_pkt])

        for idx, feat in enumerate(self.features):
            micro_acc.stage_packet(micro_acc.compute_micro_grad(f"m-{idx}", [feat]))
        micro_rcpt = micro_acc.apply_staged()

        self.assertEqual(full_rcpt.updated_state.weights, micro_rcpt.updated_state.weights)
        self.assertEqual(full_rcpt.updated_state.bias, micro_rcpt.updated_state.bias)
        self.assertEqual(full_rcpt.raw_l2_norm, micro_rcpt.raw_l2_norm)

    def test_l2_gradient_norm_clipping_enforces_cap(self) -> None:
        cfg = RankerConfig(base_lr=0.1, max_l2_norm=0.25)
        acc = BindingRankAccService(cfg)
        extreme = [_nf("BIG", (10.0, -10.0, 8.0, -8.0), 0.0)]
        pkt = acc.compute_micro_grad("big", extreme)
        rcpt = acc.apply_packets([pkt])
        self.assertTrue(rcpt.was_clipped)
        self.assertGreater(rcpt.raw_l2_norm, 0.25)
        self.assertAlmostEqual(rcpt.clipped_l2_norm, 0.25, places=9)

    def test_epoch_decay_schedule_reduces_learning_rate(self) -> None:
        cfg = RankerConfig(base_lr=0.1, epoch_decay=0.5)
        acc = BindingRankAccService(cfg)
        self.assertAlmostEqual(acc.effective_learning_rate(0), 0.1, places=9)
        self.assertAlmostEqual(acc.effective_learning_rate(2), 0.025, places=9)
        r1 = acc.apply_packets([acc.compute_micro_grad("e0", self.features)])
        r2 = acc.apply_packets([acc.compute_micro_grad("e1", self.features)])
        self.assertAlmostEqual(r2.effective_lr, r1.effective_lr * 0.5, places=9)

    def test_stale_ranker_version_packet_is_rejected(self) -> None:
        acc = BindingRankAccService()
        stale_pkt = acc.compute_micro_grad("stale", self.features)
        acc.apply_packets([stale_pkt])
        with self.assertRaises(StaleRankerVersionError):
            acc.stage_packet(stale_pkt)
        with self.assertRaises(StaleRankerVersionError):
            acc.apply_packets([stale_pkt])

    def test_sync_from_checkpoint_advances_generation_and_clears_pending(self) -> None:
        acc = BindingRankAccService()
        old_pkt = acc.compute_micro_grad("pre-rb", self.features)
        acc.stage_packet(old_pkt)
        self.assertEqual(acc.pending_count, 1)

        acc.sync_from_checkpoint(
            ranker_version=1,
            generation=2,
            epoch=0,
            weights=(0.35, 0.25, 0.20, 0.20),
            bias=0.0,
        )
        self.assertEqual(acc.pending_count, 0)
        with self.assertRaises(StaleRankerVersionError):
            acc.stage_packet(old_pkt)

    def test_inactive_padding_entries_contribute_zero_gradient(self) -> None:
        cfg = RankerConfig()
        a1 = BindingRankAccService(cfg)
        a2 = BindingRankAccService(cfg)
        padded = list(self.features) + [_nf("PAD", (100.0, 100.0, 100.0, 100.0), 50.0, active=False)]
        r1 = a1.apply_packets([a1.compute_micro_grad("c", self.features)])
        r2 = a2.apply_packets([a2.compute_micro_grad("p", padded)])
        self.assertEqual(r1.updated_state.weights, r2.updated_state.weights)
        self.assertEqual(r1.active_samples, r2.active_samples)

    def test_invalid_hyperparameters_raise(self) -> None:
        with self.assertRaises(BindingRankAccError):
            BindingRankAccService(RankerConfig(base_lr=0.0))
        with self.assertRaises(BindingRankAccError):
            BindingRankAccService(RankerConfig(max_l2_norm=-1.0))


if __name__ == "__main__":
    unittest.main()
