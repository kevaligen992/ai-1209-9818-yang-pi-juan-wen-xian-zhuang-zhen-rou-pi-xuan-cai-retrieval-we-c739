"""Red-rot acidity shard quarantine arbiter and overflow-safe logit normalization."""

from .contracts import (
    QUARANTINE_POLICY_HARD_EXCLUDE,
    AcidGuardConfig,
    AcidSkinGuardError,
    NormalizedRankDistribution,
    ShardGuardDecision,
    StaleShardVersionError,
)
from .service import (
    AcidSkinGuardService,
    quarantined_depot_ids,
    safe_logit_normalize,
)

__all__ = [
    "QUARANTINE_POLICY_HARD_EXCLUDE",
    "AcidGuardConfig",
    "AcidSkinGuardError",
    "AcidSkinGuardService",
    "NormalizedRankDistribution",
    "ShardGuardDecision",
    "StaleShardVersionError",
    "quarantined_depot_ids",
    "safe_logit_normalize",
]
