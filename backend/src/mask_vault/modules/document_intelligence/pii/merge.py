"""Deduplicate and reconcile evidence emitted by structured and Presidio recognizers."""

from __future__ import annotations

from mask_vault.modules.document_intelligence.extraction.types import (
    NormalizedBoundingBox,
)
from mask_vault.modules.document_intelligence.pii.types import DetectionCandidate

_DATE_TIME_TYPE = "date_time"
_DATE_OF_BIRTH_TYPE = "date_of_birth"
_PERSON_NAME_TYPE = "person_name"
_SECONDARY_PERSON_NAME_TYPE = "secondary_person_name"
_STRUCTURED_SOURCE = "structured_pattern"
_LAYOUT_RELATION_SOURCE = "layout_relation"
_PERSON_CONTEXT_CONFLICT_TYPES = frozenset(
    {
        "location",
        "organization",
    }
)

_DATE_CONFLICT_ENTITY_TYPES = frozenset(
    {
        "date_of_birth",
        "account_number",
        "sort_code",
        "iban",
        "customer_id",
        "payment_reference",
        "phone_number",
        "aadhaar_number",
        "pan_number",
        "driving_licence_number",
        "passport_number",
    }
)

_DATE_CONFLICT_OVERLAP_THRESHOLD = 0.80


def merge_detection_candidates(
    candidates: list[DetectionCandidate],
) -> list[DetectionCandidate]:
    """Merge duplicate evidence and resolve high-confidence cross-type conflicts."""

    ordered = sorted(
        candidates,
        key=lambda item: (
            item.page_number,
            item.start,
            item.end,
            item.entity_type.value,
        ),
    )

    merged = _merge_same_type_candidates(ordered)

    merged = _suppress_primary_person_name_conflicts(merged)

    merged = _suppress_contextual_conflicts_with_labeled_person(merged)

    return _suppress_conflicting_date_candidates(merged)


def _merge_same_type_candidates(
    candidates: list[DetectionCandidate],
) -> list[DetectionCandidate]:
    """Merge overlapping findings of the same entity type."""

    merged: list[DetectionCandidate] = []

    for candidate in candidates:
        existing_index = next(
            (
                index
                for index, existing in enumerate(merged)
                if existing.page_number == candidate.page_number
                and existing.entity_type == candidate.entity_type
                and _ranges_overlap(
                    existing.start,
                    existing.end,
                    candidate.start,
                    candidate.end,
                )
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
            sources=sorted(
                set(existing.sources + candidate.sources),
                key=lambda item: item.value,
            ),
        )

    return merged


def _suppress_primary_person_name_conflicts(
    candidates: list[DetectionCandidate],
) -> list[DetectionCandidate]:
    """Prefer a labelled related-person role over generic PERSON evidence."""

    filtered: list[DetectionCandidate] = []

    for candidate in candidates:
        if candidate.entity_type.value != _PERSON_NAME_TYPE:
            filtered.append(candidate)
            continue

        conflict = any(
            _is_secondary_person_name_conflict(
                candidate,
                other,
            )
            for other in candidates
            if other is not candidate
        )

        if not conflict:
            filtered.append(candidate)

    return filtered


def _is_secondary_person_name_conflict(
    primary: DetectionCandidate,
    secondary: DetectionCandidate,
) -> bool:
    if secondary.page_number != primary.page_number:
        return False

    if secondary.entity_type.value != _SECONDARY_PERSON_NAME_TYPE:
        return False

    if secondary.confidence < primary.confidence:
        return False

    overlap_fraction = _range_overlap_fraction(
        primary.start,
        primary.end,
        secondary.start,
        secondary.end,
    )

    return overlap_fraction >= _DATE_CONFLICT_OVERLAP_THRESHOLD


def _suppress_contextual_conflicts_with_labeled_person(
    candidates: list[DetectionCandidate],
) -> list[DetectionCandidate]:
    """Prefer labelled person evidence over same-range contextual noise."""

    filtered: list[DetectionCandidate] = []

    for candidate in candidates:
        if candidate.entity_type.value not in _PERSON_CONTEXT_CONFLICT_TYPES:
            filtered.append(candidate)
            continue

        conflict = any(
            _is_labeled_person_context_conflict(
                candidate,
                other,
            )
            for other in candidates
            if other is not candidate
        )

        if not conflict:
            filtered.append(candidate)

    return filtered


def _is_labeled_person_context_conflict(
    contextual_candidate: DetectionCandidate,
    person_candidate: DetectionCandidate,
) -> bool:
    if contextual_candidate.page_number != person_candidate.page_number:
        return False

    if person_candidate.entity_type.value != _PERSON_NAME_TYPE:
        return False

    if not _has_source(
        person_candidate,
        _LAYOUT_RELATION_SOURCE,
    ):
        return False

    if person_candidate.confidence < contextual_candidate.confidence:
        return False

    overlap_fraction = _range_overlap_fraction(
        contextual_candidate.start,
        contextual_candidate.end,
        person_candidate.start,
        person_candidate.end,
    )

    return overlap_fraction >= _DATE_CONFLICT_OVERLAP_THRESHOLD


def _suppress_conflicting_date_candidates(
    candidates: list[DetectionCandidate],
) -> list[DetectionCandidate]:
    """Suppress date findings substantially contained within structured identifiers.

    Presidio may interpret numeric fragments of account numbers, sort codes, IBANs,
    payment references, or phone numbers as dates. Deterministic structured findings
    take precedence when they cover most of the date candidate and have at least the
    same confidence.
    """

    filtered: list[DetectionCandidate] = []

    for candidate in candidates:
        if candidate.entity_type.value != _DATE_TIME_TYPE:
            filtered.append(candidate)
            continue

        has_conflict = any(
            _is_structured_date_conflict(candidate, other)
            for other in candidates
            if other is not candidate
        )

        if not has_conflict:
            filtered.append(candidate)

    return filtered


def _is_structured_date_conflict(
    date_candidate: DetectionCandidate,
    other: DetectionCandidate,
) -> bool:
    """Return whether a structured identifier should override a date candidate."""

    if other.page_number != date_candidate.page_number:
        return False

    if other.entity_type.value not in _DATE_CONFLICT_ENTITY_TYPES:
        return False

    if not _has_source(other, _STRUCTURED_SOURCE):
        return False

    if other.confidence < date_candidate.confidence:
        return False

    overlap_fraction = _range_overlap_fraction(
        date_candidate.start,
        date_candidate.end,
        other.start,
        other.end,
    )

    return overlap_fraction >= _DATE_CONFLICT_OVERLAP_THRESHOLD


def _has_source(candidate: DetectionCandidate, source_value: str) -> bool:
    return any(source.value == source_value for source in candidate.sources)


def _ranges_overlap(
    first_start: int,
    first_end: int,
    second_start: int,
    second_end: int,
) -> bool:
    return first_end > second_start and second_end > first_start


def _range_overlap_fraction(
    first_start: int,
    first_end: int,
    second_start: int,
    second_end: int,
) -> float:
    """Return how much of the first character range is covered by the second."""

    first_length = first_end - first_start

    if first_length <= 0:
        return 0.0

    overlap = max(
        0,
        min(first_end, second_end) - max(first_start, second_start),
    )

    return overlap / first_length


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
