"""Archival vellum binding candidate-query batch slicing and causal filtering."""

from .contracts import (
    BatchSliceSpec,
    FolioBatchResult,
    FolioQueryBatchError,
    HideCandidate,
    TargetProfile,
)
from .service import (
    FolioQueryBatchService,
    canonical_lot_key,
    is_masked_candidate,
)

__all__ = [
    "BatchSliceSpec",
    "FolioBatchResult",
    "FolioQueryBatchError",
    "FolioQueryBatchService",
    "HideCandidate",
    "TargetProfile",
    "canonical_lot_key",
    "is_masked_candidate",
]
