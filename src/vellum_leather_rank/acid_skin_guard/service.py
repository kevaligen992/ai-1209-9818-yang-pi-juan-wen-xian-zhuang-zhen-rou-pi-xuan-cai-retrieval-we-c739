"""Red-rot acidity outlier shard arbiter, version fence, and stable logit normalizer."""

from __future__ import annotations

import math
import statistics
from typing import Iterable, Mapping, Sequence

from ..archive_shard_sum.contracts import QuantizedCandidateScore
from ..folio_query_batch.contracts import HideCandidate
from .contracts import (
    AcidGuardConfig,
    AcidSkinGuardError,
    NormalizedRankDistribution,
    ShardGuardDecision,
    StaleShardVersionError,
)


def safe_logit_normalize(
    lot_ids: Sequence[str],
    logits: Sequence[float],
    temperature: float = 1.0,
) -> NormalizedRankDistribution:
    """Convert arbitrary finite logits into normalized probabilities without overflow."""
    if len(lot_ids) != len(logits):
        raise AcidSkinGuardError("lot_ids and logits must have identical length")
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise AcidSkinGuardError("temperature must be finite and positive")
    if not lot_ids:
        return NormalizedRankDistribution(
            lot_ids=(),
            probabilities=(),
            log_probabilities=(),
            log_partition=float("-inf"),
            entropy=0.0,
            top_lot_id=None,
        )

    scaled: list[float] = []
    for idx, raw in enumerate(logits):
        if not math.isfinite(raw):
            raise AcidSkinGuardError(f"Non-finite logit at index {idx}: {raw}")
        scaled.append(raw / temperature)

    # Shift every scaled score by the maximum element so exponents stay <= 0.0
    # and the largest term equals 1.0, preventing both overflow and all-zero underflow.
    peak = max(scaled)
    shifted_exps = [math.exp(val - peak) if (val - peak) > -745.0 else 0.0 for val in scaled]
    denom = math.fsum(shifted_exps)
    log_z = peak + math.log(denom)

    log_probs = tuple(val - log_z for val in scaled)
    probs = tuple(math.exp(lp) if lp > -745.0 else 0.0 for lp in log_probs)

    # Re-normalize tiny rounding residual so probability sum stays tight at 1.0.
    prob_total = math.fsum(probs)
    if prob_total > 0.0:
        probs = tuple(p / prob_total for p in probs)

    entropy = -math.fsum(p * lp for p, lp in zip(probs, log_probs) if p > 0.0)
    top_idx = max(range(len(probs)), key=lambda i: (probs[i], -i))
    return NormalizedRankDistribution(
        lot_ids=tuple(lot_ids),
        probabilities=probs,
        log_probabilities=log_probs,
        log_partition=log_z,
        entropy=max(0.0, entropy),
        top_lot_id=lot_ids[top_idx],
    )


def quarantined_depot_ids(
    decisions: Mapping[str, ShardGuardDecision],
) -> tuple[str, ...]:
    """Return canonically sorted depots under hard red-rot quarantine.

    A depot is excluded from ranking and feature baselines when its verdict is
    ``quarantine`` (equivalently its attenuation factor is exactly ``0.0``).
    """
    return tuple(
        sorted(
            depot_id
            for depot_id, decision in decisions.items()
            if decision.status == "quarantine" or decision.attenuation_factor <= 0.0
        )
    )


class AcidSkinGuardService:
    """Evaluates archival depot shards for red-rot acidity and enforces version fencing."""

    def __init__(
        self,
        config: AcidGuardConfig | None = None,
        active_version: int = 1,
        active_generation: int = 1,
    ) -> None:
        self._config = config or AcidGuardConfig()
        if self._config.quarantine_ph_below >= self._config.attenuate_ph_below:
            raise AcidSkinGuardError("quarantine_ph_below must be < attenuate_ph_below")
        if not (0.0 < self._config.soft_attenuation <= 1.0):
            raise AcidSkinGuardError("soft_attenuation must lie in (0, 1]")
        if self._config.temperature <= 0.0:
            raise AcidSkinGuardError("temperature must be positive")
        if active_version <= 0 or active_generation <= 0:
            raise AcidSkinGuardError("active_version and active_generation must be positive")
        self._active_version = active_version
        self._active_generation = active_generation

    @property
    def active_version(self) -> int:
        return self._active_version

    @property
    def active_generation(self) -> int:
        return self._active_generation

    def sync_version(self, active_version: int, active_generation: int) -> None:
        """Advance or restore the guard's fenced ranker version and generation."""
        if active_version <= 0 or active_generation <= 0:
            raise AcidSkinGuardError("active_version and active_generation must be positive")
        self._active_version = active_version
        self._active_generation = active_generation

    def verify_ranker_version(self, ranker_version: int, generation: int) -> None:
        """Reject shard outputs produced under stale ranker versions or rolled-back generations."""
        if ranker_version != self._active_version or generation != self._active_generation:
            raise StaleShardVersionError(
                f"Stale shard version rejected: got=(v{ranker_version}/g{generation}), "
                f"expected=(v{self._active_version}/g{self._active_generation})"
            )

    def evaluate_depot_shards(
        self,
        depot_shards: Mapping[str, Sequence[HideCandidate]],
        ranker_version: int,
        generation: int,
    ) -> dict[str, ShardGuardDecision]:
        """Classify each depot shard as accept, attenuate, or quarantine."""
        self.verify_ranker_version(ranker_version, generation)
        if not depot_shards:
            return {}

        depot_means: dict[str, float] = {}
        active_map: dict[str, list[HideCandidate]] = {}
        for depot_id in sorted(depot_shards):
            active = [
                c
                for c in depot_shards[depot_id]
                if c.mask_weight > 0.0
                and c.in_stock
                and not c.conservation_hold
                and not c.is_padding
            ]
            active_map[depot_id] = active
            if active:
                depot_means[depot_id] = statistics.fmean(c.ph for c in active)

        med_ph = statistics.median(depot_means.values()) if depot_means else 5.3
        abs_devs = [abs(m - med_ph) for m in depot_means.values()]
        mad_ph = statistics.median(abs_devs) if abs_devs else 0.0
        robust_sigma = max(1.4826 * mad_ph, 0.25)

        decisions: dict[str, ShardGuardDecision] = {}
        for depot_id in sorted(depot_shards):
            active = active_map[depot_id]
            if not active:
                decisions[depot_id] = ShardGuardDecision(
                    depot_id=depot_id,
                    status="accept",
                    attenuation_factor=1.0,
                    reason="empty-active-shard",
                    sample_count=0,
                    min_ph=0.0,
                    mean_ph=0.0,
                    min_shrinkage_c=0.0,
                    red_rot_ratio=0.0,
                    ranker_version=ranker_version,
                    generation=generation,
                )
                continue

            min_ph = min(c.ph for c in active)
            mean_ph = depot_means[depot_id]
            min_shrink = min(c.shrinkage_c for c in active)
            red_rot_hits = sum(
                1
                for c in active
                if c.ph < self._config.quarantine_ph_below
                or c.shrinkage_c < self._config.min_shrinkage_c
            )
            red_rot_ratio = red_rot_hits / len(active)
            robust_z = (med_ph - mean_ph) / robust_sigma

            if (
                min_ph < self._config.quarantine_ph_below
                or min_shrink < self._config.min_shrinkage_c
                or red_rot_ratio >= 0.5
            ):
                status = "quarantine"
                factor = 0.0
                reason = "severe-red-rot-acidity"
            elif (
                min_ph < self._config.attenuate_ph_below
                or (len(depot_means) >= 3 and robust_z >= self._config.mad_outlier_sigma)
            ):
                status = "attenuate"
                factor = self._config.soft_attenuation
                reason = "elevated-acid-drift"
            else:
                status = "accept"
                factor = 1.0
                reason = "conservation-safe"

            decisions[depot_id] = ShardGuardDecision(
                depot_id=depot_id,
                status=status,
                attenuation_factor=factor,
                reason=reason,
                sample_count=len(active),
                min_ph=min_ph,
                mean_ph=mean_ph,
                min_shrinkage_c=min_shrink,
                red_rot_ratio=red_rot_ratio,
                ranker_version=ranker_version,
                generation=generation,
            )
        return decisions

    def normalize_ranked_candidates(
        self,
        ranked_candidates: Iterable[QuantizedCandidateScore],
        ranker_version: int,
        generation: int,
        temperature: float | None = None,
    ) -> NormalizedRankDistribution:
        """Compute overflow-safe ranking probabilities for fenced candidate scores."""
        self.verify_ranker_version(ranker_version, generation)
        items = list(ranked_candidates)
        temp = self._config.temperature if temperature is None else temperature
        return safe_logit_normalize(
            lot_ids=[c.lot_id for c in items],
            logits=[float(c.raw_score) for c in items],
            temperature=temp,
        )
