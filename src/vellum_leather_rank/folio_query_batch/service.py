"""Service for causal candidate filtering, mask isolation, and canonical slicing."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Iterable, Mapping

from .contracts import (
    BatchSliceSpec,
    FolioBatchResult,
    FolioQueryBatchError,
    HideCandidate,
    TargetProfile,
)

SENTINEL_PREFIXES = ("PAD_", "SENTINEL_", "VOID_")


def canonical_lot_key(candidate: HideCandidate) -> tuple[str, str, int]:
    """Return a stable canonical ordering key across shuffles and shards."""
    return (candidate.lot_id, candidate.depot_id, int(candidate.acquisition_ts))


def is_masked_candidate(candidate: HideCandidate) -> bool:
    """Return True when a lot must carry zero contribution in downstream math."""
    upper_id = candidate.lot_id.strip().upper()
    if candidate.is_padding or not candidate.in_stock or candidate.conservation_hold:
        return True
    if candidate.mask_weight <= 0.0:
        return True
    if any(upper_id.startswith(prefix) for prefix in SENTINEL_PREFIXES):
        return True
    return False


def _validate_finite_features(candidate: HideCandidate) -> None:
    for name, value in (
        ("ph", candidate.ph),
        ("shrinkage_c", candidate.shrinkage_c),
        ("thickness_mm", candidate.thickness_mm),
        ("humidity_compat", candidate.humidity_compat),
        ("relevance_label", candidate.relevance_label),
    ):
        if not math.isfinite(value):
            raise FolioQueryBatchError(
                f"Candidate {candidate.lot_id} has non-finite {name}: {value}"
            )


class FolioQueryBatchService:
    """Prepares causally fenced, mask-isolated, canonically ordered hide batches."""

    def parse_target_profile(self, payload: Mapping[str, object]) -> TargetProfile:
        """Build a validated TargetProfile from raw JSON-like mapping."""
        try:
            profile = TargetProfile(
                ph=float(payload["ph"]),
                shrinkage_c=float(payload["shrinkage_c"]),
                thickness_mm=float(payload["thickness_mm"]),
                humidity_compat=float(payload["humidity_compat"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise FolioQueryBatchError(f"Invalid target profile payload: {exc}") from exc
        for val in profile.as_tuple():
            if not math.isfinite(val):
                raise FolioQueryBatchError("Target profile contains non-finite value")
        return profile

    def parse_candidate(self, payload: Mapping[str, object]) -> HideCandidate:
        """Parse and validate a single archival hide candidate dictionary."""
        try:
            lot_id = str(payload["lot_id"]).strip()
            depot_id = str(payload["depot_id"]).strip()
            if not lot_id or not depot_id:
                raise FolioQueryBatchError("lot_id and depot_id must be non-empty")
            candidate = HideCandidate(
                lot_id=lot_id,
                depot_id=depot_id,
                tannage=str(payload.get("tannage", "unknown-tannage")).strip(),
                ph=float(payload["ph"]),
                shrinkage_c=float(payload["shrinkage_c"]),
                thickness_mm=float(payload["thickness_mm"]),
                humidity_compat=float(payload["humidity_compat"]),
                relevance_label=float(payload.get("relevance_label", 0.0)),
                acquisition_ts=int(payload["acquisition_ts"]),
                in_stock=bool(payload.get("in_stock", True)),
                conservation_hold=bool(payload.get("conservation_hold", False)),
                is_padding=bool(payload.get("is_padding", False)),
                mask_weight=float(payload.get("mask_weight", 1.0)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise FolioQueryBatchError(f"Invalid candidate record: {exc}") from exc
        if not is_masked_candidate(candidate):
            _validate_finite_features(candidate)
        return candidate

    def prepare_batch(
        self,
        candidates: Iterable[HideCandidate],
        spec: BatchSliceSpec,
    ) -> FolioBatchResult:
        """Apply causal cutoff, mask isolation, canonical ordering, and slicing."""
        if not spec.query_id.strip():
            raise FolioQueryBatchError("query_id must be non-empty")
        if spec.micro_batch_size <= 0:
            raise FolioQueryBatchError("micro_batch_size must be positive")
        if spec.pad_to_multiple < 0:
            raise FolioQueryBatchError("pad_to_multiple cannot be negative")

        raw_list = list(candidates)
        sorted_raw = sorted(raw_list, key=canonical_lot_key)

        causal_excluded: list[str] = []
        duplicate_dropped: list[str] = []
        active: list[HideCandidate] = []
        masked: list[HideCandidate] = []
        seen_active_lots: set[str] = set()

        for item in sorted_raw:
            if item.acquisition_ts > spec.window_cutoff_ts:
                causal_excluded.append(item.lot_id)
                continue

            if is_masked_candidate(item):
                zeroed = replace(
                    item,
                    mask_weight=0.0,
                    is_padding=True if item.is_padding else False,
                )
                masked.append(zeroed)
                continue

            _validate_finite_features(item)
            if spec.deduplicate_lots and item.lot_id in seen_active_lots:
                duplicate_dropped.append(item.lot_id)
                continue
            seen_active_lots.add(item.lot_id)
            active.append(replace(item, mask_weight=1.0))

        padded_stream = list(active)
        if spec.pad_to_multiple > 0 and padded_stream:
            remainder = len(padded_stream) % spec.pad_to_multiple
            if remainder != 0:
                pad_needed = spec.pad_to_multiple - remainder
                for idx in range(pad_needed):
                    pad_item = HideCandidate(
                        lot_id=f"PAD_{spec.query_id}_{idx:03d}",
                        depot_id="depot-pad",
                        tannage="padding",
                        ph=0.0,
                        shrinkage_c=0.0,
                        thickness_mm=0.0,
                        humidity_compat=0.0,
                        relevance_label=0.0,
                        acquisition_ts=spec.window_cutoff_ts,
                        in_stock=False,
                        conservation_hold=True,
                        is_padding=True,
                        mask_weight=0.0,
                    )
                    padded_stream.append(pad_item)
                    masked.append(pad_item)

        slices = self.slice_stream(padded_stream, spec.micro_batch_size)
        shards = self.partition_by_depot(active)

        return FolioBatchResult(
            query_id=spec.query_id,
            window_cutoff_ts=spec.window_cutoff_ts,
            active_candidates=tuple(active),
            masked_candidates=tuple(masked),
            causal_excluded_ids=tuple(causal_excluded),
            duplicate_dropped_ids=tuple(duplicate_dropped),
            micro_slices=slices,
            depot_shards=shards,
        )

    def slice_stream(
        self,
        stream: Iterable[HideCandidate],
        micro_batch_size: int,
    ) -> tuple[tuple[HideCandidate, ...], ...]:
        """Split a candidate sequence into contiguous micro-batches."""
        if micro_batch_size <= 0:
            raise FolioQueryBatchError("micro_batch_size must be positive")
        items = list(stream)
        if not items:
            return ()
        return tuple(
            tuple(items[offset : offset + micro_batch_size])
            for offset in range(0, len(items), micro_batch_size)
        )

    def partition_by_depot(
        self,
        candidates: Iterable[HideCandidate],
    ) -> dict[str, tuple[HideCandidate, ...]]:
        """Group active candidates deterministically by archival depot shard."""
        buckets: dict[str, list[HideCandidate]] = {}
        for item in sorted(candidates, key=canonical_lot_key):
            if is_masked_candidate(item):
                continue
            buckets.setdefault(item.depot_id, []).append(item)
        return {depot: tuple(buckets[depot]) for depot in sorted(buckets)}

    def inject_padding(
        self,
        candidates: Iterable[HideCandidate],
        pad_count: int,
        cutoff_ts: int,
    ) -> list[HideCandidate]:
        """Append explicit zero-weight padding rows to test mask isolation."""
        if pad_count < 0:
            raise FolioQueryBatchError("pad_count cannot be negative")
        enriched = list(candidates)
        for idx in range(pad_count):
            enriched.append(
                HideCandidate(
                    lot_id=f"PAD_INJECT_{idx:03d}",
                    depot_id="depot-pad",
                    tannage="padding",
                    ph=9999.0,
                    shrinkage_c=-5000.0,
                    thickness_mm=420.0,
                    humidity_compat=-99.0,
                    relevance_label=999.0,
                    acquisition_ts=cutoff_ts,
                    in_stock=False,
                    conservation_hold=True,
                    is_padding=True,
                    mask_weight=0.0,
                )
            )
        return enriched
