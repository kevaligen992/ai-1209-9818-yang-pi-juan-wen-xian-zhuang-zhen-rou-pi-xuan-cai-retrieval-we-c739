"""Multi-mode parity verification and tracemalloc linear-memory benchmark service."""

from __future__ import annotations

import random
import time
import tracemalloc
from typing import Sequence

from ..archive_shard_sum.service import ArchiveShardSumService
from ..acid_skin_guard.service import AcidSkinGuardService, quarantined_depot_ids
from ..binding_rank_acc.contracts import RankerConfig, RankerState
from ..binding_rank_acc.service import BindingRankAccService
from ..folio_query_batch.contracts import BatchSliceSpec, HideCandidate, TargetProfile
from ..folio_query_batch.service import FolioQueryBatchService
from ..tannage_feat_norm.service import TannageFeatNormService
from .contracts import (
    BenchMetrics,
    FolioParityError,
    MemoryProbeReport,
    ParityModeResult,
    ParityVerificationReport,
)

DEPOT_NAMES = ("depot-basel", "depot-vienna", "depot-florence", "depot-milan")
TANNAGE_NAMES = ("alum-tawed-calf", "sumac-vegetable-goat", "oak-bark-calf", "chestnut-vegetable-calf")


def generate_synthetic_pool(
    count: int, seed: int = 9818, cutoff_ts: int = 1735689600,
) -> tuple[TargetProfile, list[HideCandidate]]:
    """Generate a deterministic realistic pool of archival leather binding lots."""
    if count <= 0:
        raise FolioParityError("count must be positive")
    rng = random.Random(seed)
    target = TargetProfile(ph=5.35, shrinkage_c=74.5, thickness_mm=1.12, humidity_compat=0.85)
    candidates = [
        HideCandidate(
            lot_id=f"LOT-{idx:05d}", depot_id=DEPOT_NAMES[idx % len(DEPOT_NAMES)],
            tannage=TANNAGE_NAMES[idx % len(TANNAGE_NAMES)],
            ph=round(4.85 + rng.random() * 0.95, 4),
            shrinkage_c=round(69.5 + rng.random() * 9.5, 4),
            thickness_mm=round(0.95 + rng.random() * 0.35, 4),
            humidity_compat=round(0.72 + rng.random() * 0.22, 4),
            relevance_label=round(0.55 + rng.random() * 0.43, 4),
            acquisition_ts=cutoff_ts - 86400 * ((idx % 120) + 1),
        )
        for idx in range(count)
    ]
    return target, candidates


def generate_acid_quarantine_pool(
    cutoff_ts: int = 1735689600,
) -> tuple[TargetProfile, list[HideCandidate]]:
    """Deterministic pool containing safe weak-alkali, acid-drift, and red-rot depots.

    The ``depot-redrot`` shard mixes severely acidic pH with collapsed
    shrinkage temperature and must be hard-excluded from both the ranking list
    and the feature baseline.  ``depot-drift`` sits in the borderline acid
    band and must remain ranked under the soft attenuation factor.
    """
    target = TargetProfile(ph=5.35, shrinkage_c=74.0, thickness_mm=1.12, humidity_compat=0.85)

    def _hide(
        lot_id: str, depot_id: str, ph: float, shrinkage_c: float,
        thickness_mm: float, humidity_compat: float, relevance: float,
        age_days: int, **extra: object,
    ) -> HideCandidate:
        return HideCandidate(
            lot_id=lot_id, depot_id=depot_id,
            tannage=str(extra.pop("tannage", "vegetable-calf")),
            ph=ph, shrinkage_c=shrinkage_c, thickness_mm=thickness_mm,
            humidity_compat=humidity_compat, relevance_label=relevance,
            acquisition_ts=cutoff_ts - 86400 * age_days, **extra,
        )

    candidates: list[HideCandidate] = [
        # Conservation-safe weak-alkali hides clustered around the target.
        _hide("GOOD-BASEL-01", "depot-basel", 5.35, 74.2, 1.12, 0.86, 0.92, 12),
        _hide("GOOD-BASEL-02", "depot-basel", 5.18, 75.6, 1.16, 0.83, 0.88, 23),
        _hide("GOOD-BASEL-03", "depot-basel", 5.48, 72.8, 1.09, 0.88, 0.85, 31),
        _hide("GOOD-VIENNA-01", "depot-vienna", 5.28, 76.1, 1.14, 0.84, 0.90, 44),
        _hide("GOOD-VIENNA-02", "depot-vienna", 5.42, 73.5, 1.10, 0.87, 0.83, 52),
        # Borderline acid drift: attenuated but still selectable.
        _hide("DRIFT-ALPINE-01", "depot-drift", 4.12, 71.5, 1.02, 0.78, 0.55, 61),
        _hide("DRIFT-ALPINE-02", "depot-drift", 4.02, 72.8, 1.05, 0.76, 0.50, 67),
        _hide("DRIFT-ALPINE-03", "depot-drift", 4.21, 70.2, 1.00, 0.79, 0.58, 73),
        _hide("DRIFT-ALPINE-04", "depot-drift", 3.98, 73.4, 1.07, 0.75, 0.48, 79),
        # Strong-acid red-rot quarantine depot.
        _hide("REDROT-VAULT-01", "depot-redrot", 2.31, 51.2, 0.72, 0.22, 0.10, 88,
              tannage="sulfuric-aged-sheep"),
        _hide("REDROT-VAULT-02", "depot-redrot", 2.84, 54.6, 0.80, 0.30, 0.12, 94,
              tannage="sulfuric-aged-sheep"),
        _hide("REDROT-VAULT-03", "depot-redrot", 3.32, 57.8, 0.85, 0.35, 0.15, 101,
              tannage="sulfuric-aged-sheep"),
        # Masked and causally excluded rows that must never move the baseline.
        _hide("GOOD-BASEL-OUT", "depot-basel", 5.31, 74.4, 1.13, 0.85, 0.91, 110,
              in_stock=False),
        _hide("GOOD-VIENNA-FUTURE", "depot-vienna", 5.33, 74.1, 1.12, 0.86, 0.90, -5),
    ]
    return target, candidates


class FolioParityBenchService:
    """Verifies exact parity across partitioning modes and tracks O(N) memory scaling."""

    def __init__(self) -> None:
        self._batcher = FolioQueryBatchService()
        self._norm = TannageFeatNormService()
        self._reducer = ArchiveShardSumService()

    def _run_mode(
        self, mode: str, candidates: Sequence[HideCandidate], target: TargetProfile,
        cutoff_ts: int, micro_size: int, pad_multiple: int = 0, group_by_depot: bool = False,
    ) -> ParityModeResult:
        prepared = self._batcher.prepare_batch(
            candidates, BatchSliceSpec(f"parity-{mode}", cutoff_ts, micro_size, pad_multiple)
        )
        init_state = RankerState(1, 1, 0, (0.35, 0.25, 0.20, 0.20), 0.0)
        stats = self._norm.fit_cohort_stats([item for sl in prepared.micro_slices for item in sl])
        ranker = BindingRankAccService(config=RankerConfig(), initial_state=init_state)

        groups = (
            [(f"{mode}:{d}", d, prepared.depot_shards[d]) for d in sorted(prepared.depot_shards)]
            if group_by_depot
            else [(f"{mode}:s{i}", "mixed", sl) for i, sl in enumerate(prepared.micro_slices)]
        )
        partials, packets = [], []
        for sid, depot, chunk in groups:
            _, norm_feats = self._norm.normalize_cohort(chunk, target, stats=stats)
            partials.append(
                self._reducer.build_shard_partial(sid, depot, norm_feats, init_state.weights, init_state.bias)
            )
            packets.append(ranker.compute_micro_grad(f"grad:{sid}", norm_feats))

        summary = self._reducer.merge_partials(partials)
        receipt = ranker.apply_packets(packets)
        return ParityModeResult(
            mode=mode, active_count=summary.active_count,
            score_sum_exact=f"{summary.score_sum.numerator}/{summary.score_sum.denominator}",
            digest_hex=summary.digest_hex,
            ranked_lot_ids=tuple(c.lot_id for c in summary.ranked_candidates),
            updated_weights=receipt.updated_state.weights, updated_bias=receipt.updated_state.bias,
        )

    def verify_parity(
        self, candidates: Sequence[HideCandidate], target: TargetProfile,
        cutoff_ts: int, seed: int = 9818,
    ) -> ParityVerificationReport:
        """Compare single, micro, full, shuffled, multi-depot, and padded regimes."""
        if not candidates:
            raise FolioParityError("candidates cannot be empty for parity verification")
        shuffled = list(candidates)
        random.Random(seed).shuffle(shuffled)
        padded = self._batcher.inject_padding(candidates, pad_count=5, cutoff_ts=cutoff_ts)
        full_size = max(1, len(candidates))

        modes = (
            self._run_mode("full", candidates, target, cutoff_ts, micro_size=full_size),
            self._run_mode("single", candidates, target, cutoff_ts, micro_size=1),
            self._run_mode("micro", candidates, target, cutoff_ts, micro_size=3),
            self._run_mode("shuffled", shuffled, target, cutoff_ts, micro_size=4),
            self._run_mode("multi_depot", candidates, target, cutoff_ts, full_size, group_by_depot=True),
            self._run_mode("padded", padded, target, cutoff_ts, micro_size=4, pad_multiple=4),
        )
        base = modes[0]
        mismatches: list[str] = []
        max_delta = 0.0
        for res in modes[1:]:
            if res.digest_hex != base.digest_hex:
                mismatches.append(f"{res.mode}:digest_mismatch")
            if res.score_sum_exact != base.score_sum_exact:
                mismatches.append(f"{res.mode}:score_sum_mismatch")
            if res.ranked_lot_ids != base.ranked_lot_ids:
                mismatches.append(f"{res.mode}:ranking_order_mismatch")
            for lw, rw in zip(base.updated_weights, res.updated_weights):
                max_delta = max(max_delta, abs(lw - rw))
            max_delta = max(max_delta, abs(base.updated_bias - res.updated_bias))
            if max_delta > 1e-12:
                mismatches.append(f"{res.mode}:weight_delta={max_delta:.3e}")

        return ParityVerificationReport(
            all_modes_match=(len(mismatches) == 0), baseline_mode=base.mode,
            baseline_digest=base.digest_hex, baseline_score_sum=base.score_sum_exact,
            max_weight_delta=max_delta, modes=modes, mismatches=tuple(mismatches),
        )

    def _run_guarded_mode(
        self,
        mode: str,
        candidates: Sequence[HideCandidate],
        target: TargetProfile,
        cutoff_ts: int,
        micro_size: int,
        guard: AcidSkinGuardService,
        pad_multiple: int = 0,
        group_by_depot: bool = False,
    ) -> ParityModeResult:
        """Run one scheduling regime through the guarded hard-exclusion pipeline.

        Quarantine depots are removed before moment fitting and scoring; the
        remaining cohort shares one clean baseline across regimes.  Acid-drift
        attenuation is resolved per candidate depot inside every partition so
        mixed micro-slices and pure depot shards reduce identically.
        """
        prepared = self._batcher.prepare_batch(
            candidates, BatchSliceSpec(f"acid-{mode}", cutoff_ts, micro_size, pad_multiple)
        )
        decisions = guard.evaluate_depot_shards(prepared.depot_shards, 1, 1)
        attenuations = {depot_id: dec.attenuation_factor for depot_id, dec in decisions.items()}
        quarantined = set(quarantined_depot_ids(decisions))

        clean_candidates = [
            item for item in prepared.active_candidates if item.depot_id not in quarantined
        ]
        stats = self._norm.fit_cohort_stats(clean_candidates)
        init_state = RankerState(1, 1, 0, (0.35, 0.25, 0.20, 0.20), 0.0)
        ranker = BindingRankAccService(config=RankerConfig(), initial_state=init_state)

        if group_by_depot:
            groups = [
                (
                    f"{mode}:{depot}",
                    depot,
                    [item for item in prepared.depot_shards[depot] if depot not in quarantined],
                )
                for depot in sorted(prepared.depot_shards)
                if depot not in quarantined
            ]
        else:
            groups = [
                (
                    f"{mode}:s{i}",
                    "mixed",
                    [item for item in slice_items if item.depot_id not in quarantined],
                )
                for i, slice_items in enumerate(prepared.micro_slices)
            ]

        partials, packets = [], []
        for sid, depot, chunk in groups:
            _, norm_feats = self._norm.normalize_cohort(chunk, target, stats=stats)
            partials.append(
                self._reducer.build_shard_partial(
                    sid, depot, norm_feats, init_state.weights, init_state.bias,
                    attenuation_by_depot=attenuations,
                )
            )
            packets.append(ranker.compute_micro_grad(f"grad:{sid}", norm_feats))

        summary = self._reducer.merge_partials(partials)
        receipt = ranker.apply_packets(packets)
        return ParityModeResult(
            mode=mode, active_count=summary.active_count,
            score_sum_exact=f"{summary.score_sum.numerator}/{summary.score_sum.denominator}",
            digest_hex=summary.digest_hex,
            ranked_lot_ids=tuple(c.lot_id for c in summary.ranked_candidates),
            updated_weights=receipt.updated_state.weights, updated_bias=receipt.updated_state.bias,
        )

    def verify_acid_parity(
        self,
        candidates: Sequence[HideCandidate],
        target: TargetProfile,
        cutoff_ts: int,
        seed: int = 9818,
    ) -> ParityVerificationReport:
        """Verify guarded red-rot exclusion and acid-drift ordering across six schedules."""
        if not candidates:
            raise FolioParityError("candidates cannot be empty for acid parity verification")
        guard = AcidSkinGuardService(active_version=1, active_generation=1)
        shuffled = list(candidates)
        random.Random(seed).shuffle(shuffled)
        padded = self._batcher.inject_padding(candidates, pad_count=5, cutoff_ts=cutoff_ts)
        full_size = max(1, len(candidates))

        modes = (
            self._run_guarded_mode("full", candidates, target, cutoff_ts, full_size, guard),
            self._run_guarded_mode("single", candidates, target, cutoff_ts, 1, guard),
            self._run_guarded_mode("micro", candidates, target, cutoff_ts, 3, guard),
            self._run_guarded_mode("shuffled", shuffled, target, cutoff_ts, 4, guard),
            self._run_guarded_mode(
                "multi_depot", candidates, target, cutoff_ts, full_size, guard,
                group_by_depot=True,
            ),
            self._run_guarded_mode(
                "padded", padded, target, cutoff_ts, 4, guard, pad_multiple=4
            ),
        )
        base = modes[0]
        mismatches: list[str] = []
        max_delta = 0.0
        for res in modes[1:]:
            if res.digest_hex != base.digest_hex:
                mismatches.append(f"{res.mode}:digest_mismatch")
            if res.score_sum_exact != base.score_sum_exact:
                mismatches.append(f"{res.mode}:score_sum_mismatch")
            if res.ranked_lot_ids != base.ranked_lot_ids:
                mismatches.append(f"{res.mode}:ranking_order_mismatch")
            for lw, rw in zip(base.updated_weights, res.updated_weights):
                max_delta = max(max_delta, abs(lw - rw))
            max_delta = max(max_delta, abs(base.updated_bias - res.updated_bias))
            if max_delta > 1e-12:
                mismatches.append(f"{res.mode}:weight_delta={max_delta:.3e}")

        return ParityVerificationReport(
            all_modes_match=(len(mismatches) == 0), baseline_mode=base.mode,
            baseline_digest=base.digest_hex, baseline_score_sum=base.score_sum_exact,
            max_weight_delta=max_delta, modes=modes, mismatches=tuple(mismatches),
        )

    def _measure_peak_kb(self, n_items: int, seed: int) -> float:
        target, pool = generate_synthetic_pool(n_items, seed=seed)
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
        self._run_mode("probe", pool, target, 1735689600, micro_size=16)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        return peak_bytes / 1024.0

    def run_memory_probe(
        self, small_n: int = 40, large_n: int = 160, seed: int = 9818,
    ) -> MemoryProbeReport:
        """Verify peak memory scales linearly O(N) without quadratic blowup."""
        if small_n <= 0 or large_n <= small_n:
            raise FolioParityError("Require 0 < small_n < large_n for memory probe")
        small_kb = self._measure_peak_kb(small_n, seed=seed)
        large_kb = self._measure_peak_kb(large_n, seed=seed + 1)
        scale = large_n / small_n
        ratio = (large_kb / small_kb) if small_kb > 0.0 else 1.0
        return MemoryProbeReport(
            small_n, large_n, small_kb, large_kb, scale, ratio, ratio <= (scale * 2.2 + 1.0)
        )

    def run_throughput_bench(
        self, items_per_batch: int = 64, batch_count: int = 6, seed: int = 9818,
    ) -> BenchMetrics:
        """Run repeatable throughput, p95 latency, and peak-memory benchmark."""
        if items_per_batch <= 0 or batch_count <= 0:
            raise FolioParityError("items_per_batch and batch_count must be positive")
        target, pool = generate_synthetic_pool(items_per_batch, seed=seed)
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
        latencies_ms: list[float] = []
        t0 = time.perf_counter()
        for step in range(batch_count):
            b0 = time.perf_counter()
            self._run_mode(f"bench-{step}", pool, target, 1735689600, max(1, items_per_batch // 4))
            latencies_ms.append((time.perf_counter() - b0) * 1000.0)
        elapsed = max(time.perf_counter() - t0, 1e-9)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        sorted_lat = sorted(latencies_ms)
        p95_idx = min(len(sorted_lat) - 1, max(0, int(len(sorted_lat) * 0.95)))
        total_items = items_per_batch * batch_count
        return BenchMetrics(
            items_per_batch, batch_count, total_items, elapsed,
            total_items / elapsed, sorted_lat[p95_idx], peak_bytes / 1024.0,
        )
