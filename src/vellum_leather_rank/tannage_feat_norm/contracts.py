"""Contracts for centered physicochemical feature alignment of archival hides."""

from __future__ import annotations

from dataclasses import dataclass


class TannageNormError(ValueError):
    """Raised when normalization parameters or feature matrices are invalid."""


@dataclass(frozen=True)
class TannageNormConfig:
    """Numerical safety thresholds for centered cohort scaling."""

    variance_floor: float = 1e-12
    mismatch_scale: float = 1.5
    max_z_abs: float = 12.0
    use_sample_variance: bool = False


@dataclass(frozen=True)
class FeatureMoment:
    """Shift-anchored centered statistics for one physicochemical dimension."""

    feature_name: str
    count: int
    anchor: float
    mean: float
    variance: float
    std: float
    zero_variance_guarded: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "feature_name": self.feature_name,
            "count": self.count,
            "anchor": self.anchor,
            "mean": self.mean,
            "variance": self.variance,
            "std": self.std,
            "zero_variance_guarded": self.zero_variance_guarded,
        }


@dataclass(frozen=True)
class CohortStats:
    """Per-dimension centered moments for an active hide cohort."""

    active_count: int
    empty_cohort: bool
    moments: dict[str, FeatureMoment]

    def to_dict(self) -> dict[str, object]:
        return {
            "active_count": self.active_count,
            "empty_cohort": self.empty_cohort,
            "moments": {name: m.to_dict() for name, m in self.moments.items()},
        }


@dataclass(frozen=True)
class NormalizedHideFeature:
    """Aligned feature vector and target compatibility scores for one hide lot."""

    lot_id: str
    depot_id: str
    tannage: str
    active: bool
    z_ph: float
    z_shrinkage_c: float
    z_thickness_mm: float
    z_humidity_compat: float
    target_affinity: float
    mismatch_confidence: float
    relevance_label: float

    def z_vector(self) -> tuple[float, float, float, float]:
        return (
            self.z_ph,
            self.z_shrinkage_c,
            self.z_thickness_mm,
            self.z_humidity_compat,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "lot_id": self.lot_id,
            "depot_id": self.depot_id,
            "tannage": self.tannage,
            "active": self.active,
            "z_ph": self.z_ph,
            "z_shrinkage_c": self.z_shrinkage_c,
            "z_thickness_mm": self.z_thickness_mm,
            "z_humidity_compat": self.z_humidity_compat,
            "target_affinity": self.target_affinity,
            "mismatch_confidence": self.mismatch_confidence,
            "relevance_label": self.relevance_label,
        }
