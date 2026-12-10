"""Data contracts for Fraction-backed quantized shard reduction and reranking."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction


class ArchiveShardSumError(ValueError):
    """Raised when shard reduction inputs or retractions are inconsistent."""


@dataclass(frozen=True)
class QuantizedCandidateScore:
    """Exact quantized score record for a single active archival hide lot."""

    lot_id: str
    depot_id: str
    tannage: str
    raw_score: Fraction
    affinity_q: Fraction
    confidence_q: Fraction
    relevance_q: Fraction

    def to_dict(self) -> dict[str, object]:
        return {
            "lot_id": self.lot_id,
            "depot_id": self.depot_id,
            "tannage": self.tannage,
            "score": float(self.raw_score),
            "score_exact": f"{self.raw_score.numerator}/{self.raw_score.denominator}",
            "affinity": float(self.affinity_q),
            "confidence": float(self.confidence_q),
            "relevance": float(self.relevance_q),
        }


@dataclass(frozen=True)
class ShardPartial:
    """Exact additive accumulator for one depot shard or micro-slice."""

    shard_id: str
    depot_id: str
    active_count: int
    feature_sums: tuple[Fraction, Fraction, Fraction, Fraction]
    score_sum: Fraction
    affinity_sum: Fraction
    confidence_sum: Fraction
    candidate_scores: tuple[QuantizedCandidateScore, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "shard_id": self.shard_id,
            "depot_id": self.depot_id,
            "active_count": self.active_count,
            "feature_sums": [float(v) for v in self.feature_sums],
            "score_sum": float(self.score_sum),
            "score_sum_exact": f"{self.score_sum.numerator}/{self.score_sum.denominator}",
            "affinity_sum": float(self.affinity_sum),
            "confidence_sum": float(self.confidence_sum),
            "candidate_count": len(self.candidate_scores),
        }


@dataclass(frozen=True)
class ReducedPoolSummary:
    """Merged exact summary and canonical reranked candidate listing across shards."""

    active_count: int
    shard_ids: tuple[str, ...]
    feature_sums: tuple[Fraction, Fraction, Fraction, Fraction]
    feature_means: tuple[Fraction, Fraction, Fraction, Fraction]
    score_sum: Fraction
    score_mean: Fraction
    affinity_sum: Fraction
    confidence_sum: Fraction
    ranked_candidates: tuple[QuantizedCandidateScore, ...]
    digest_hex: str
    retracted_shards: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        return {
            "active_count": self.active_count,
            "shard_ids": list(self.shard_ids),
            "feature_sums": [float(v) for v in self.feature_sums],
            "feature_means": [float(v) for v in self.feature_means],
            "score_sum": float(self.score_sum),
            "score_sum_exact": f"{self.score_sum.numerator}/{self.score_sum.denominator}",
            "score_mean": float(self.score_mean),
            "affinity_sum": float(self.affinity_sum),
            "confidence_sum": float(self.confidence_sum),
            "ranked_lot_ids": [c.lot_id for c in self.ranked_candidates],
            "digest_hex": self.digest_hex,
            "retracted_shards": list(self.retracted_shards),
        }
