"""Offset-shifted centered feature alignment and mismatch confidence scaling."""

from .contracts import (
    CohortStats,
    FeatureMoment,
    NormalizedHideFeature,
    TannageNormConfig,
    TannageNormError,
)
from .service import (
    TannageFeatNormService,
    safe_mismatch_confidence,
)

__all__ = [
    "CohortStats",
    "FeatureMoment",
    "NormalizedHideFeature",
    "TannageFeatNormService",
    "TannageNormConfig",
    "TannageNormError",
    "safe_mismatch_confidence",
]
