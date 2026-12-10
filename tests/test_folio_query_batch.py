"""Unit tests for folio_query_batch causal filtering, mask isolation, and slicing."""

from __future__ import annotations

import unittest

from vellum_leather_rank.folio_query_batch import (
    BatchSliceSpec,
    FolioQueryBatchError,
    FolioQueryBatchService,
    HideCandidate,
    is_masked_candidate,
)


def _make_lot(
    lot_id: str,
    depot_id: str = "depot-basel",
    acquisition_ts: int = 1735000000,
    in_stock: bool = True,
    conservation_hold: bool = False,
    is_padding: bool = False,
    mask_weight: float = 1.0,
) -> HideCandidate:
    return HideCandidate(
        lot_id=lot_id,
        depot_id=depot_id,
        tannage="alum-tawed-calf",
        ph=5.4,
        shrinkage_c=74.0,
        thickness_mm=1.12,
        humidity_compat=0.86,
        relevance_label=0.9,
        acquisition_ts=acquisition_ts,
        in_stock=in_stock,
        conservation_hold=conservation_hold,
        is_padding=is_padding,
        mask_weight=mask_weight,
    )


class TestFolioQueryBatch(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = FolioQueryBatchService()

    def test_causal_cutoff_excludes_future_acquisitions(self) -> None:
        cutoff = 1735500000
        items = [
            _make_lot("LOT-PAST", acquisition_ts=cutoff - 10),
            _make_lot("LOT-EXACT", acquisition_ts=cutoff),
            _make_lot("LOT-FUTURE", acquisition_ts=cutoff + 1),
        ]
        res = self.svc.prepare_batch(items, BatchSliceSpec("q-causal", cutoff, 2))
        self.assertEqual([c.lot_id for c in res.active_candidates], ["LOT-EXACT", "LOT-PAST"])
        self.assertEqual(res.causal_excluded_ids, ("LOT-FUTURE",))

    def test_mask_isolation_for_out_of_stock_hold_and_padding(self) -> None:
        cutoff = 1735500000
        items = [
            _make_lot("LOT-ACTIVE"),
            _make_lot("LOT-OOS", in_stock=False),
            _make_lot("LOT-HOLD", conservation_hold=True),
            _make_lot("PAD_001", is_padding=True),
            _make_lot("SENTINEL_002"),
        ]
        res = self.svc.prepare_batch(items, BatchSliceSpec("q-mask", cutoff, 4))
        self.assertEqual(res.active_count, 1)
        self.assertEqual(res.masked_count, 4)
        self.assertTrue(all(m.mask_weight == 0.0 for m in res.masked_candidates))
        self.assertTrue(is_masked_candidate(items[4]))

    def test_canonical_ordering_is_permutation_invariant(self) -> None:
        cutoff = 1735500000
        a = _make_lot("LOT-C", depot_id="depot-vienna", acquisition_ts=1735100000)
        b = _make_lot("LOT-A", depot_id="depot-basel", acquisition_ts=1735300000)
        c = _make_lot("LOT-B", depot_id="depot-basel", acquisition_ts=1735200000)
        r1 = self.svc.prepare_batch([a, b, c], BatchSliceSpec("q-ord", cutoff, 2))
        r2 = self.svc.prepare_batch([c, a, b], BatchSliceSpec("q-ord", cutoff, 2))
        self.assertEqual(
            [x.lot_id for x in r1.active_candidates],
            [x.lot_id for x in r2.active_candidates],
        )
        self.assertEqual([x.lot_id for x in r1.active_candidates], ["LOT-A", "LOT-B", "LOT-C"])

    def test_pad_to_multiple_appends_zero_weight_slots(self) -> None:
        cutoff = 1735500000
        items = [_make_lot(f"LOT-{i}") for i in range(5)]
        res = self.svc.prepare_batch(
            items, BatchSliceSpec("q-pad", cutoff, micro_batch_size=4, pad_to_multiple=4)
        )
        self.assertEqual(res.active_count, 5)
        self.assertEqual(len(res.micro_slices), 2)
        self.assertEqual(len(res.micro_slices[1]), 4)
        padded_tail = res.micro_slices[1][1:]
        self.assertTrue(all(p.is_padding and p.mask_weight == 0.0 for p in padded_tail))

    def test_duplicate_active_lot_deduplication(self) -> None:
        cutoff = 1735500000
        items = [
            _make_lot("LOT-DUP", depot_id="depot-basel", acquisition_ts=1735100000),
            _make_lot("LOT-DUP", depot_id="depot-vienna", acquisition_ts=1735200000),
        ]
        res = self.svc.prepare_batch(items, BatchSliceSpec("q-dup", cutoff, 2))
        self.assertEqual(res.active_count, 1)
        self.assertEqual(res.duplicate_dropped_ids, ("LOT-DUP",))

    def test_partition_by_depot_and_validation_errors(self) -> None:
        cutoff = 1735500000
        items = [
            _make_lot("LOT-1", depot_id="depot-vienna"),
            _make_lot("LOT-2", depot_id="depot-basel"),
            _make_lot("LOT-3", depot_id="depot-basel", in_stock=False),
        ]
        shards = self.svc.partition_by_depot(items)
        self.assertEqual(list(shards.keys()), ["depot-basel", "depot-vienna"])
        self.assertEqual(len(shards["depot-basel"]), 1)
        with self.assertRaises(FolioQueryBatchError):
            self.svc.prepare_batch(items, BatchSliceSpec("q-bad", cutoff, micro_batch_size=0))

    def test_parse_rejects_non_finite_active_candidate(self) -> None:
        with self.assertRaises(FolioQueryBatchError):
            self.svc.parse_candidate(
                {
                    "lot_id": "LOT-NAN",
                    "depot_id": "depot-basel",
                    "ph": float("nan"),
                    "shrinkage_c": 74.0,
                    "thickness_mm": 1.1,
                    "humidity_compat": 0.85,
                    "acquisition_ts": 1735000000,
                }
            )


if __name__ == "__main__":
    unittest.main()
