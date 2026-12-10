"""Offset-shifted centered moment estimator and bounded mismatch scaling."""

from __future__ import annotations

import math
from decimal import Decimal, getcontext
from typing import Iterable, Sequence

from ..folio_query_batch.contracts import HideCandidate, TargetProfile
from .contracts import (
    CohortStats,
    FeatureMoment,
    NormalizedHideFeature,
    TannageNormConfig,
    TannageNormError,
)

FEATURE_NAMES = ("ph", "shrinkage_c", "thickness_mm", "humidity_compat")
FEATURE_TOLERANCES = {
    "ph": 0.45,
    "shrinkage_c": 4.0,
    "thickness_mm": 0.15,
    "humidity_compat": 0.12,
}


def safe_mismatch_confidence(distance: float, scale: float = 1.5) -> float:
    """Map an arbitrary non-negative mismatch distance to (0.0, 1.0] without overflow."""
    if not math.isfinite(distance):
        return 0.0
    if scale <= 0.0 or not math.isfinite(scale):
        raise TannageNormError("mismatch_scale must be finite and positive")
    clamped_dist = max(0.0, distance)
    ratio = clamped_dist / scale
    if ratio >= 60.0:
        return 0.0
    # Smooth two-branch logistic decay avoids exp() overflow for huge distances
    # while preserving sensitivity near zero mismatch.
    if ratio <= 0.0:
        return 1.0
    exp_neg = math.exp(-ratio)
    return (2.0 * exp_neg) / (1.0 + exp_neg)


def _is_candidate_active(candidate: HideCandidate) -> bool:
    return (
        candidate.mask_weight > 0.0
        and candidate.in_stock
        and not candidate.conservation_hold
        and not candidate.is_padding
    )


def _compute_shifted_moment(
    feature_name: str,
    values: Sequence[float],
    config: TannageNormConfig,
) -> FeatureMoment:
    """Compute anchor-shifted mean and variance immune to catastrophic cancellation."""
    count = len(values)
    if count == 0:
        return FeatureMoment(
            feature_name=feature_name,
            count=0,
            anchor=0.0,
            mean=0.0,
            variance=0.0,
            std=0.0,
            zero_variance_guarded=True,
        )

    # Sort values before anchoring so mean and variance are invariant to input order.
    ordered = sorted(values)
    anchor_float = ordered[0]
    anchor_dec = Decimal(repr(anchor_float))

    # High-precision Decimal accumulation of shifted residuals eliminates
    # large-offset cancellation while remaining deterministic across partitions.
    getcontext().prec = 42
    shifted_decs = [Decimal(repr(v)) - anchor_dec for v in ordered]
    count_dec = Decimal(count)
    shifted_mean = sum(shifted_decs, Decimal(0)) / count_dec
    centered_sq = sum(
        (delta - shifted_mean) * (delta - shifted_mean) for delta in shifted_decs
    )

    denom = count - 1 if (config.use_sample_variance and count > 1) else count
    variance_dec = centered_sq / Decimal(denom) if denom > 0 else Decimal(0)

    mean_val = float(anchor_dec + shifted_mean)
    var_val = max(0.0, float(variance_dec))

    if var_val <= config.variance_floor:
        return FeatureMoment(
            feature_name=feature_name,
            count=count,
            anchor=anchor_float,
            mean=mean_val,
            variance=0.0,
            std=0.0,
            zero_variance_guarded=True,
        )
    return FeatureMoment(
        feature_name=feature_name,
        count=count,
        anchor=anchor_float,
        mean=mean_val,
        variance=var_val,
        std=math.sqrt(var_val),
        zero_variance_guarded=False,
    )


class TannageFeatNormService:
    """Aligns archival leather hide cohorts using shift-invariant centered scaling."""

    def __init__(self, config: TannageNormConfig | None = None) -> None:
        self._config = config or TannageNormConfig()
        if self._config.variance_floor < 0.0:
            raise TannageNormError("variance_floor cannot be negative")
        if self._config.mismatch_scale <= 0.0:
            raise TannageNormError("mismatch_scale must be positive")
        if self._config.max_z_abs <= 0.0:
            raise TannageNormError("max_z_abs must be positive")

    @property
    def config(self) -> TannageNormConfig:
        return self._config

    def fit_cohort_stats(self, candidates: Iterable[HideCandidate]) -> CohortStats:
        """Estimate shift-invariant moments strictly over active unmasked candidates."""
        active_items = [c for c in candidates if _is_candidate_active(c)]
        if not active_items:
            empty_moments = {
                name: _compute_shifted_moment(name, (), self._config)
                for name in FEATURE_NAMES
            }
            return CohortStats(
                active_count=0,
                empty_cohort=True,
                moments=empty_moments,
            )

        columns: dict[str, list[float]] = {name: [] for name in FEATURE_NAMES}
        for item in active_items:
            columns["ph"].append(item.ph)
            columns["shrinkage_c"].append(item.shrinkage_c)
            columns["thickness_mm"].append(item.thickness_mm)
            columns["humidity_compat"].append(item.humidity_compat)

        moments = {
            name: _compute_shifted_moment(name, columns[name], self._config)
            for name in FEATURE_NAMES
        }
        return CohortStats(
            active_count=len(active_items),
            empty_cohort=False,
            moments=moments,
        )

    def _standardize_scalar(self, value: float, moment: FeatureMoment) -> float:
        if moment.zero_variance_guarded or moment.std <= 0.0:
            return 0.0
        # Compute residual relative to anchor first to preserve low-order digits.
        delta_anchor = Decimal(repr(value)) - Decimal(repr(moment.anchor))
        mean_anchor = Decimal(repr(moment.mean)) - Decimal(repr(moment.anchor))
        z_raw = float(delta_anchor - mean_anchor) / moment.std
        bound = self._config.max_z_abs
        return max(-bound, min(bound, z_raw))

    def _compute_target_distance(
        self,
        candidate: HideCandidate,
        target: TargetProfile,
    ) -> float:
        weighted_sq = 0.0
        pairs = (
            ("ph", candidate.ph, target.ph),
            ("shrinkage_c", candidate.shrinkage_c, target.shrinkage_c),
            ("thickness_mm", candidate.thickness_mm, target.thickness_mm),
            ("humidity_compat", candidate.humidity_compat, target.humidity_compat),
        )
        for name, obs, tgt in pairs:
            tol = FEATURE_TOLERANCES[name]
            diff = abs(obs - tgt) / tol
            # Cap single-axis squared term to avoid float overflow on extreme mismatches.
            capped = min(diff, 1e6)
            weighted_sq += capped * capped
        return math.sqrt(weighted_sq)

    def normalize_cohort(
        self,
        candidates: Iterable[HideCandidate],
        target: TargetProfile,
        stats: CohortStats | None = None,
    ) -> tuple[CohortStats, tuple[NormalizedHideFeature, ...]]:
        """Normalize active candidates and assign zeroed vectors to masked entries."""
        cand_list = list(candidates)
        cohort_stats = stats if stats is not None else self.fit_cohort_stats(cand_list)

        normalized: list[NormalizedHideFeature] = []
        for item in cand_list:
            if not _is_candidate_active(item):
                normalized.append(
                    NormalizedHideFeature(
                        lot_id=item.lot_id,
                        depot_id=item.depot_id,
                        tannage=item.tannage,
                        active=False,
                        z_ph=0.0,
                        z_shrinkage_c=0.0,
                        z_thickness_mm=0.0,
                        z_humidity_compat=0.0,
                        target_affinity=0.0,
                        mismatch_confidence=0.0,
                        relevance_label=0.0,
                    )
                )
                continue

            z_ph = self._standardize_scalar(item.ph, cohort_stats.moments["ph"])
            z_shrink = self._standardize_scalar(
                item.shrinkage_c, cohort_stats.moments["shrinkage_c"]
            )
            z_thick = self._standardize_scalar(
                item.thickness_mm, cohort_stats.moments["thickness_mm"]
            )
            z_hum = self._standardize_scalar(
                item.humidity_compat, cohort_stats.moments["humidity_compat"]
            )

            distance = self._compute_target_distance(item, target)
            confidence = safe_mismatch_confidence(distance, self._config.mismatch_scale)
            affinity = max(-1.0, min(1.0, 2.0 * confidence - 1.0))

            normalized.append(
                NormalizedHideFeature(
                    lot_id=item.lot_id,
                    depot_id=item.depot_id,
                    tannage=item.tannage,
                    active=True,
                    z_ph=z_ph,
                    z_shrinkage_c=z_shrink,
                    z_thickness_mm=z_thick,
                    z_humidity_compat=z_hum,
                    target_affinity=affinity,
                    mismatch_confidence=confidence,
                    relevance_label=item.relevance_label,
                )
            )
        return cohort_stats, tuple(normalized)
