"""Data contracts for archival vellum leather candidate batching."""

from __future__ import annotations

from dataclasses import dataclass, field


class FolioQueryBatchError(ValueError):
    """Raised when candidate query inputs or slice specifications are invalid."""


@dataclass(frozen=True)
class TargetProfile:
    """Desired physicochemical leather profile for a manuscript binding folio."""

    ph: float
    shrinkage_c: float
    thickness_mm: float
    humidity_compat: float

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.ph, self.shrinkage_c, self.thickness_mm, self.humidity_compat)

    def to_dict(self) -> dict[str, float]:
        return {
            "ph": self.ph,
            "shrinkage_c": self.shrinkage_c,
            "thickness_mm": self.thickness_mm,
            "humidity_compat": self.humidity_compat,
        }


@dataclass(frozen=True)
class HideCandidate:
    """Single archival tanned leather hide lot evaluated for codex binding."""

    lot_id: str
    depot_id: str
    tannage: str
    ph: float
    shrinkage_c: float
    thickness_mm: float
    humidity_compat: float
    relevance_label: float
    acquisition_ts: int
    in_stock: bool = True
    conservation_hold: bool = False
    is_padding: bool = False
    mask_weight: float = 1.0

    def feature_vector(self) -> tuple[float, float, float, float]:
        return (self.ph, self.shrinkage_c, self.thickness_mm, self.humidity_compat)

    def to_dict(self) -> dict[str, object]:
        return {
            "lot_id": self.lot_id,
            "depot_id": self.depot_id,
            "tannage": self.tannage,
            "ph": self.ph,
            "shrinkage_c": self.shrinkage_c,
            "thickness_mm": self.thickness_mm,
            "humidity_compat": self.humidity_compat,
            "relevance_label": self.relevance_label,
            "acquisition_ts": self.acquisition_ts,
            "in_stock": self.in_stock,
            "conservation_hold": self.conservation_hold,
            "is_padding": self.is_padding,
            "mask_weight": self.mask_weight,
        }


@dataclass(frozen=True)
class BatchSliceSpec:
    """Configuration controlling causal cutoff and deterministic micro-slicing."""

    query_id: str
    window_cutoff_ts: int
    micro_batch_size: int = 4
    pad_to_multiple: int = 0
    deduplicate_lots: bool = True


@dataclass(frozen=True)
class FolioBatchResult:
    """Result of causal filtering, mask isolation, and micro-slice preparation."""

    query_id: str
    window_cutoff_ts: int
    active_candidates: tuple[HideCandidate, ...]
    masked_candidates: tuple[HideCandidate, ...]
    causal_excluded_ids: tuple[str, ...]
    duplicate_dropped_ids: tuple[str, ...]
    micro_slices: tuple[tuple[HideCandidate, ...], ...]
    depot_shards: dict[str, tuple[HideCandidate, ...]] = field(default_factory=dict)

    @property
    def active_count(self) -> int:
        return len(self.active_candidates)

    @property
    def masked_count(self) -> int:
        return len(self.masked_candidates)

    def summary(self) -> dict[str, object]:
        return {
            "query_id": self.query_id,
            "window_cutoff_ts": self.window_cutoff_ts,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "causal_excluded": len(self.causal_excluded_ids),
            "duplicate_dropped": len(self.duplicate_dropped_ids),
            "slice_count": len(self.micro_slices),
            "depot_count": len(self.depot_shards),
        }
