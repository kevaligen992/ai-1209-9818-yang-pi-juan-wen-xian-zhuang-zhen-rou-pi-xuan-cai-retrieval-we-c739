"""Exact rational quantized shard reducer for archival depot ranking aggregation."""

from .contracts import (
    ArchiveShardSumError,
    QuantizedCandidateScore,
    ReducedPoolSummary,
    ShardPartial,
)
from .service import (
    QUANT_SCALE,
    ArchiveShardSumService,
    quantize_fraction,
)

__all__ = [
    "ArchiveShardSumError",
    "ArchiveShardSumService",
    "QUANT_SCALE",
    "QuantizedCandidateScore",
    "ReducedPoolSummary",
    "ShardPartial",
    "quantize_fraction",
]
