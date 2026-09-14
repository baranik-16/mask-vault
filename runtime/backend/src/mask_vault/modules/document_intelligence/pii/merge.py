"""Deduplicate evidence emitted by structured and Presidio recognizers."""

from __future__ import annotations

from mask_vault.modules.document_intelligence.extraction.types import NormalizedBoundingBox
from mask_vault.modules.document_intelligence.pii.types import DetectionCandidate


def merge_detection_candidates(candidates: list[DetectionCandidate]) -> list[DetectionCandidate]:
    """Merge same-type overlapping findings while preserving detector provenance."""

    ordered = sorted(
        candidates,
        key=lambda item: (item.page_number, item.start, item.end, item.entity_type.value),
    )
    merged: list[DetectionCandidate] = []
    for candidate in ordered:
        existing_index = next(
            (
                index
                for index, existing in enumerate(merged)
                if existing.page_number == candidate.page_number
                and existing.entity_type == candidate.entity_type
                and _ranges_overlap(existing.start, existing.end, candidate.start, candidate.end)
            ),
            None,
        )
        if existing_index is None:
            merged.append(candidate)
            continue

        existing = merged[existing_index]
        preferred = candidate if candidate.confidence > existing.confidence else existing
        merged[existing_index] = DetectionCandidate(
            entity_type=existing.entity_type,
            page_number=existing.page_number,
            text=preferred.text,
            start=min(existing.start, candidate.start),
            end=max(existing.end, candidate.end),
            bbox=_union_bbox(existing.bbox, candidate.bbox),
            confidence=max(existing.confidence, candidate.confidence),
            sources=sorted(set(existing.sources + candidate.sources), key=lambda item: item.value),
        )
    return merged


def _ranges_overlap(first_start: int, first_end: int, second_start: int, second_end: int) -> bool:
    return first_end > second_start and second_end > first_start


def _union_bbox(
    first: NormalizedBoundingBox,
    second: NormalizedBoundingBox,
) -> NormalizedBoundingBox:
    return NormalizedBoundingBox(
        x0=min(first.x0, second.x0),
        y0=min(first.y0, second.y0),
        x1=max(first.x1, second.x1),
        y1=max(first.y1, second.y1),
    )
