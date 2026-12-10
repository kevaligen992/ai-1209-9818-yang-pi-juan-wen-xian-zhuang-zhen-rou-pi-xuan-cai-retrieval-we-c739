"""Parity verifier across partition regimes and tracemalloc linear-memory bench."""

from .contracts import (
    BenchMetrics,
    FolioParityError,
    MemoryProbeReport,
    ParityModeResult,
    ParityVerificationReport,
)
from .service import (
    FolioParityBenchService,
    generate_acid_quarantine_pool,
    generate_synthetic_pool,
)

__all__ = [
    "BenchMetrics",
    "FolioParityBenchService",
    "FolioParityError",
    "MemoryProbeReport",
    "ParityModeResult",
    "ParityVerificationReport",
    "generate_acid_quarantine_pool",
    "generate_synthetic_pool",
]
