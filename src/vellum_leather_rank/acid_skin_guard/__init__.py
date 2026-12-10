"""Red-rot acidity shard quarantine arbiter and overflow-safe logit normalization."""

from .contracts import (
    AcidGuardConfig,
    AcidSkinGuardError,
    NormalizedRankDistribution,
    ShardGuardDecision,
    StaleShardVersionError,
)
from .service import (
    AcidSkinGuardService,
    safe_logit_normalize,
)

__all__ = [
    "AcidGuardConfig",
    "AcidSkinGuardError",
    "AcidSkinGuardService",
    "NormalizedRankDistribution",
    "ShardGuardDecision",
    "StaleShardVersionError",
    "safe_logit_normalize",
]
