"""Unit tests for folio_parity_bench 6-mode invariance and tracemalloc memory baseline."""

from __future__ import annotations

import unittest

from vellum_leather_rank.folio_parity_bench import (
    FolioParityBenchService,
    FolioParityError,
    generate_synthetic_pool,
)


class TestFolioParityBench(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = FolioParityBenchService()
        self.target, self.pool = generate_synthetic_pool(20, seed=9818)
        self.cutoff = 1735689600

    def test_six_mode_parity_exact_match(self) -> None:
        report = self.svc.verify_parity(self.pool, self.target, cutoff_ts=self.cutoff)
        self.assertTrue(report.all_modes_match)
        self.assertEqual(report.mismatches, ())
        self.assertEqual(len(report.modes), 6)
        self.assertEqual(report.max_weight_delta, 0.0)
        digests = {m.digest_hex for m in report.modes}
        self.assertEqual(len(digests), 1)

    def test_parity_report_covers_all_required_partition_modes(self) -> None:
        report = self.svc.verify_parity(self.pool, self.target, cutoff_ts=self.cutoff)
        mode_names = [m.mode for m in report.modes]
        self.assertEqual(
            mode_names,
            ["full", "single", "micro", "shuffled", "multi_depot", "padded"],
        )

    def test_tracemalloc_memory_probe_scales_linearly(self) -> None:
        probe = self.svc.run_memory_probe(small_n=40, large_n=160, seed=9818)
        self.assertTrue(probe.is_linear_bounded)
        self.assertGreater(probe.large_peak_kb, 0.0)
        self.assertEqual(probe.scale_factor, 4.0)

    def test_throughput_bench_returns_valid_metrics(self) -> None:
        metrics = self.svc.run_throughput_bench(items_per_batch=32, batch_count=4, seed=9818)
        self.assertEqual(metrics.total_items, 128)
        self.assertGreater(metrics.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(metrics.p95_ms, 0.0)
        self.assertGreater(metrics.peak_memory_kb, 0.0)

    def test_synthetic_pool_is_deterministic_for_seed(self) -> None:
        t1, p1 = generate_synthetic_pool(10, seed=77)
        t2, p2 = generate_synthetic_pool(10, seed=77)
        self.assertEqual(t1, t2)
        self.assertEqual(p1, p2)

    def test_invalid_arguments_raise_parity_error(self) -> None:
        with self.assertRaises(FolioParityError):
            generate_synthetic_pool(0)
        with self.assertRaises(FolioParityError):
            self.svc.verify_parity([], self.target, cutoff_ts=self.cutoff)
        with self.assertRaises(FolioParityError):
            self.svc.run_memory_probe(small_n=100, large_n=50)


if __name__ == "__main__":
    unittest.main()
