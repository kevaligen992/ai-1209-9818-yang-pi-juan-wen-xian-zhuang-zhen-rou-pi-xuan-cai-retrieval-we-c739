"""Fraction-backed quantized shard reducer guaranteeing order & partition invariance."""

from __future__ import annotations

import hashlib
import math
from fractions import Fraction
from typing import Iterable, Mapping, Sequence

from ..tannage_feat_norm.contracts import NormalizedHideFeature
from .contracts import (
    ArchiveShardSumError,
    QuantizedCandidateScore,
    ReducedPoolSummary,
    ShardPartial,
)

QUANT_SCALE = 1_000_000_000
DEFAULT_WEIGHTS = (0.35, 0.25, 0.20, 0.20)
AFFINITY_COEFF = Fraction(6, 10)
ZERO_VEC = (Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1))


def quantize_fraction(value: float, scale: int = QUANT_SCALE) -> Fraction:
    """Convert a finite float into an exact fixed-denominator rational value."""
    if not math.isfinite(value):
        raise ArchiveShardSumError(f"Cannot quantize non-finite value: {value}")
    if scale <= 0:
        raise ArchiveShardSumError("Quantization scale must be positive")
    return Fraction(round(value * scale), scale)


def _combine_vec(
    left: tuple[Fraction, Fraction, Fraction, Fraction],
    right: tuple[Fraction, Fraction, Fraction, Fraction],
    sign: int = 1,
) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    return (
        left[0] + sign * right[0], left[1] + sign * right[1],
        left[2] + sign * right[2], left[3] + sign * right[3],
    )


def _mean_vec(
    sums: tuple[Fraction, Fraction, Fraction, Fraction], count: int
) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    if count <= 0:
        return ZERO_VEC
    d = Fraction(count, 1)
    return (sums[0] / d, sums[1] / d, sums[2] / d, sums[3] / d)


def _compute_digest(
    active_count: int,
    feature_sums: tuple[Fraction, Fraction, Fraction, Fraction],
    score_sum: Fraction,
    ranked: Sequence[QuantizedCandidateScore],
) -> str:
    h = hashlib.sha256()
    h.update(f"n={active_count}|".encode("utf-8"))
    for comp in feature_sums:
        h.update(f"{comp.numerator}/{comp.denominator};".encode("utf-8"))
    h.update(f"s={score_sum.numerator}/{score_sum.denominator}|".encode("utf-8"))
    for c in ranked:
        h.update(f"{c.lot_id}:{c.raw_score.numerator}/{c.raw_score.denominator};".encode("utf-8"))
    return h.hexdigest()[:24]


class ArchiveShardSumService:
    """Exact quantized reducer for archival depot shards and micro-batches."""

    def __init__(self, scale: int = QUANT_SCALE) -> None:
        if scale <= 0:
            raise ArchiveShardSumError("Quantization scale must be positive")
        self._scale = scale

    @property
    def scale(self) -> int:
        return self._scale

    def score_feature(
        self,
        feature: NormalizedHideFeature,
        weights: Sequence[float] = DEFAULT_WEIGHTS,
        bias: float = 0.0,
    ) -> QuantizedCandidateScore:
        """Compute exact rational linear-plus-affinity ranking score for one hide."""
        if len(weights) != 4:
            raise ArchiveShardSumError("Ranking weight vector must have length 4")
        w_q = tuple(quantize_fraction(w, self._scale) for w in weights)
        z_q = tuple(quantize_fraction(z, self._scale) for z in feature.z_vector())
        bias_q = quantize_fraction(bias, self._scale)
        aff_q = quantize_fraction(feature.target_affinity, self._scale)
        conf_q = quantize_fraction(feature.mismatch_confidence, self._scale)
        rel_q = quantize_fraction(feature.relevance_label, self._scale)
        linear = w_q[0] * z_q[0] + w_q[1] * z_q[1] + w_q[2] * z_q[2] + w_q[3] * z_q[3] + bias_q
        return QuantizedCandidateScore(
            lot_id=feature.lot_id, depot_id=feature.depot_id, tannage=feature.tannage,
            raw_score=linear + AFFINITY_COEFF * aff_q,
            affinity_q=aff_q, confidence_q=conf_q, relevance_q=rel_q,
        )

    def build_shard_partial(
        self,
        shard_id: str,
        depot_id: str,
        features: Iterable[NormalizedHideFeature],
        weights: Sequence[float] = DEFAULT_WEIGHTS,
        bias: float = 0.0,
        shard_attenuation: float = 1.0,
        attenuation_by_depot: Mapping[str, float] | None = None,
    ) -> ShardPartial:
        """Reduce a slice or depot shard into an exact rational partial accumulator.

        ``shard_attenuation`` applies one factor to every feature in the slice
        (the canonical depot-shard path).  ``attenuation_by_depot`` instead
        resolves the factor from each feature's own ``depot_id``; this keeps
        acid-drift attenuation identical when a scheduling partition mixes
        several depots inside one micro-slice, so every schedule converges to
        the same canonical fingerprint and ordering.
        """
        if not shard_id.strip():
            raise ArchiveShardSumError("shard_id must be non-empty")
        if shard_attenuation < 0.0 or not math.isfinite(shard_attenuation):
            raise ArchiveShardSumError("shard_attenuation must be finite and non-negative")
        depot_att_q: Mapping[str, Fraction] | None = None
        if attenuation_by_depot is not None:
            depot_att_q = {}
            for dep, factor in attenuation_by_depot.items():
                if factor < 0.0 or not math.isfinite(factor):
                    raise ArchiveShardSumError(
                        f"attenuation for depot {dep!r} must be finite and non-negative"
                    )
                depot_att_q[dep] = quantize_fraction(float(factor), self._scale)
        scalar_att_q = quantize_fraction(shard_attenuation, self._scale)
        feat_acc = ZERO_VEC
        score_acc = aff_acc = conf_acc = Fraction(0, 1)
        scored_items: list[QuantizedCandidateScore] = []
        active_count = 0

        for feat in features:
            if not feat.active:
                continue
            if depot_att_q is not None:
                atten_q = depot_att_q.get(feat.depot_id, Fraction(1, 1))
            else:
                atten_q = scalar_att_q
            scored = self.score_feature(feat, weights=weights, bias=bias)
            if atten_q != Fraction(1, 1):
                scored = QuantizedCandidateScore(
                    scored.lot_id, scored.depot_id, scored.tannage,
                    scored.raw_score * atten_q, scored.affinity_q * atten_q,
                    scored.confidence_q * atten_q, scored.relevance_q,
                )
            z_q = tuple(quantize_fraction(v, self._scale) * atten_q for v in feat.z_vector())
            feat_acc = _combine_vec(feat_acc, (z_q[0], z_q[1], z_q[2], z_q[3]), 1)
            score_acc += scored.raw_score
            aff_acc += scored.affinity_q
            conf_acc += scored.confidence_q
            scored_items.append(scored)
            active_count += 1

        ranked = tuple(sorted(scored_items, key=lambda c: (-c.raw_score, c.lot_id, c.depot_id)))
        return ShardPartial(
            shard_id=shard_id, depot_id=depot_id, active_count=active_count,
            feature_sums=feat_acc, score_sum=score_acc, affinity_sum=aff_acc,
            confidence_sum=conf_acc, candidate_scores=ranked,
        )

    def merge_partials(
        self, partials: Iterable[ShardPartial], retracted_shards: Iterable[str] = (),
    ) -> ReducedPoolSummary:
        """Merge arbitrary shard partials in any order with exact invariance."""
        total_count = 0
        feat_sum = ZERO_VEC
        score_sum = aff_sum = conf_sum = Fraction(0, 1)
        shard_ids: list[str] = []
        all_cands: list[QuantizedCandidateScore] = []

        for part in partials:
            shard_ids.append(part.shard_id)
            total_count += part.active_count
            feat_sum = _combine_vec(feat_sum, part.feature_sums, 1)
            score_sum += part.score_sum
            aff_sum += part.affinity_sum
            conf_sum += part.confidence_sum
            all_cands.extend(part.candidate_scores)

        ranked = tuple(sorted(all_cands, key=lambda c: (-c.raw_score, c.lot_id, c.depot_id)))
        score_mean = score_sum / Fraction(total_count, 1) if total_count > 0 else Fraction(0, 1)
        return ReducedPoolSummary(
            active_count=total_count, shard_ids=tuple(sorted(shard_ids)),
            feature_sums=feat_sum, feature_means=_mean_vec(feat_sum, total_count),
            score_sum=score_sum, score_mean=score_mean, affinity_sum=aff_sum,
            confidence_sum=conf_sum, ranked_candidates=ranked,
            digest_hex=_compute_digest(total_count, feat_sum, score_sum, ranked),
            retracted_shards=tuple(sorted(set(retracted_shards))),
        )

    def retract_shard(
        self, summary: ReducedPoolSummary, retracted: ShardPartial
    ) -> ReducedPoolSummary:
        """Exactly subtract a previously merged late or quarantined depot shard."""
        if retracted.shard_id not in summary.shard_ids:
            raise ArchiveShardSumError(f"Shard {retracted.shard_id} is not present in merged summary")
        if retracted.active_count > summary.active_count:
            raise ArchiveShardSumError("Retracted count exceeds merged active count")

        new_count = summary.active_count - retracted.active_count
        new_feat_sum = _combine_vec(summary.feature_sums, retracted.feature_sums, -1)
        new_score_sum = summary.score_sum - retracted.score_sum
        retracted_keys = {(c.lot_id, c.depot_id) for c in retracted.candidate_scores}
        remaining = tuple(sorted(
            (c for c in summary.ranked_candidates if (c.lot_id, c.depot_id) not in retracted_keys),
            key=lambda c: (-c.raw_score, c.lot_id, c.depot_id),
        ))
        score_mean = new_score_sum / Fraction(new_count, 1) if new_count > 0 else Fraction(0, 1)
        return ReducedPoolSummary(
            active_count=new_count,
            shard_ids=tuple(s for s in summary.shard_ids if s != retracted.shard_id),
            feature_sums=new_feat_sum, feature_means=_mean_vec(new_feat_sum, new_count),
            score_sum=new_score_sum, score_mean=score_mean,
            affinity_sum=summary.affinity_sum - retracted.affinity_sum,
            confidence_sum=summary.confidence_sum - retracted.confidence_sum,
            ranked_candidates=remaining,
            digest_hex=_compute_digest(new_count, new_feat_sum, new_score_sum, remaining),
            retracted_shards=tuple(sorted(set(summary.retracted_shards) | {retracted.shard_id})),
        )

    def reduce_by_depots(
        self,
        features: Iterable[NormalizedHideFeature],
        weights: Sequence[float] = DEFAULT_WEIGHTS,
        bias: float = 0.0,
        attenuations: Mapping[str, float] | None = None,
    ) -> tuple[dict[str, ShardPartial], ReducedPoolSummary]:
        """Partition features by depot, build exact shard partials, and merge."""
        grouped: dict[str, list[NormalizedHideFeature]] = {}
        for feat in features:
            if feat.active:
                grouped.setdefault(feat.depot_id, []).append(feat)
        att_map = attenuations or {}
        partials = {
            depot_id: self.build_shard_partial(
                f"shard:{depot_id}", depot_id, grouped[depot_id],
                weights=weights, bias=bias, shard_attenuation=float(att_map.get(depot_id, 1.0)),
            )
            for depot_id in sorted(grouped)
        }
        return partials, self.merge_partials(partials.values())
