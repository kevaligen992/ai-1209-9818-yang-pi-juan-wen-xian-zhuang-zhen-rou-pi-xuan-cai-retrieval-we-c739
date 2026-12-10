"""Contracts for multi-regime ranking parity checks and memory probes."""

from __future__ import annotations

from dataclasses import dataclass


class FolioParityError(ValueError):
    """Raised when parity probe or benchmark arguments are invalid."""


@dataclass(frozen=True)
class ParityModeResult:
    """Exact reduction and gradient fingerprint for one execution partitioning mode."""

    mode: str
    active_count: int
    score_sum_exact: str
    digest_hex: str
    ranked_lot_ids: tuple[str, ...]
    updated_weights: tuple[float, float, float, float]
    updated_bias: float

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "active_count": self.active_count,
            "score_sum_exact": self.score_sum_exact,
            "digest_hex": self.digest_hex,
            "ranked_lot_ids": list(self.ranked_lot_ids),
            "updated_weights": list(self.updated_weights),
            "updated_bias": self.updated_bias,
        }


@dataclass(frozen=True)
class ParityVerificationReport:
    """Cross-regime parity verification outcome across single/micro/full/shuffled/depot/padded."""

    all_modes_match: bool
    baseline_mode: str
    baseline_digest: str
    baseline_score_sum: str
    max_weight_delta: float
    modes: tuple[ParityModeResult, ...]
    mismatches: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "all_modes_match": self.all_modes_match,
            "baseline_mode": self.baseline_mode,
            "baseline_digest": self.baseline_digest,
            "baseline_score_sum": self.baseline_score_sum,
            "max_weight_delta": self.max_weight_delta,
            "modes": [m.to_dict() for m in self.modes],
            "mismatches": list(self.mismatches),
        }


@dataclass(frozen=True)
class MemoryProbeReport:
    """Linear-scaling memory verification captured via stdlib tracemalloc."""

    small_n: int
    large_n: int
    small_peak_kb: float
    large_peak_kb: float
    scale_factor: float
    memory_ratio: float
    is_linear_bounded: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "small_n": self.small_n,
            "large_n": self.large_n,
            "small_peak_kb": round(self.small_peak_kb, 2),
            "large_peak_kb": round(self.large_peak_kb, 2),
            "scale_factor": round(self.scale_factor, 3),
            "memory_ratio": round(self.memory_ratio, 3),
            "is_linear_bounded": self.is_linear_bounded,
        }


@dataclass(frozen=True)
class BenchMetrics:
    """Throughput, latency p95, and peak memory metrics for CLI bench reporting."""

    items_per_batch: int
    batch_count: int
    total_items: int
    elapsed_seconds: float
    throughput_items_per_sec: float
    p95_ms: float
    peak_memory_kb: float

    def to_dict(self) -> dict[str, object]:
        return {
            "items_per_batch": self.items_per_batch,
            "batch_count": self.batch_count,
            "total_items": self.total_items,
            "elapsed_seconds": round(self.elapsed_seconds, 6),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p95_ms": round(self.p95_ms, 4),
            "peak_memory_kb": round(self.peak_memory_kb, 2),
        }
