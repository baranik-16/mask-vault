"""Contextual reconciliation for local NER evidence."""

from __future__ import annotations

import re

from mask_vault.modules.document_intelligence.pii.text_index import PageTextIndex
from mask_vault.modules.document_intelligence.pii.types import (
    DetectionCandidate,
    EntityType,
)

_CONTEXT_WINDOW = 64

_PERSON_FIELD_PREFIX_RE = re.compile(
    r"^(?:"
    r"applicant|"
    r"employee(?:\s+name)?|"
    r"account\s+holder|"
    r"customer(?:\s+name)?|"
    r"student(?:\s+name)?|"
    r"candidate"
    r")\s*[:\-]?\s+",
    re.IGNORECASE,
)

_ORGANIZATION_FIELD_PREFIX_RE = re.compile(
    r"^(?:"
    r"employer|"
    r"organisation|"
    r"organization|"
    r"company|"
    r"issued\s+by|"
    r"verified\s+by|"
    r"employment\s+verified\s+by|"
    r"maintained\s+by"
    r")\s*[:\-]?\s+",
    re.IGNORECASE,
)

_LOCATION_CONTEXT_RE = re.compile(
    r"(?:"
    r"residence\s+city|"
    r"city|"
    r"country|"
    r"place\s+of\s+issue|"
    r"branch\s+location|"
    r"office\s+location|"
    r"campus\s+located\s+in|"
    r"located\s+in|"
    r"location"
    r")\s*[:\-]?\s*$",
    re.IGNORECASE,
)

_ORGANIZATION_CONTEXT_RE = re.compile(
    r"(?:"
    r"employer|"
    r"organisation|"
    r"organization|"
    r"company|"
    r"issued\s+by|"
    r"verified\s+by|"
    r"employment\s+verified\s+by|"
    r"maintained\s+by"
    r")\s*[:\-]?\s*$",
    re.IGNORECASE,
)

_ORGANIZATION_NAME_SIGNAL_RE = re.compile(
    r"\b(?:"
    r"bank|"
    r"plc|"
    r"ltd|"
    r"limited|"
    r"llp|"
    r"llc|"
    r"inc|"
    r"incorporated|"
    r"company|"
    r"corporation|"
    r"university|"
    r"college|"
    r"institute|"
    r"foundation|"
    r"trust|"
    r"council|"
    r"authority|"
    r"department"
    r")\b",
    re.IGNORECASE,
)


def reconcile_contextual_ner_candidates(
    page: PageTextIndex,
    candidates: list[DetectionCandidate],
) -> list[DetectionCandidate]:
    """Normalize contextual NER evidence using nearby document semantics."""

    reconciled: list[DetectionCandidate] = []

    for candidate in candidates:
        normalized = _trim_field_prefix(page, candidate)

        if normalized is None:
            continue

        if normalized.entity_type is EntityType.ORGANIZATION:
            if _has_location_context(page, normalized.start):
                normalized = normalized.model_copy(
                    update={
                        "entity_type": EntityType.LOCATION,
                    }
                )

            elif not _has_organization_support(
                page,
                normalized,
            ):
                # Generic NER models frequently interpret ambiguous
                # proper nouns as organizations. For privacy processing,
                # unsupported organization evidence remains too weak to
                # become an actionable detection.
                continue

        reconciled.append(normalized)

    return reconciled


def _trim_field_prefix(
    page: PageTextIndex,
    candidate: DetectionCandidate,
) -> DetectionCandidate | None:
    """Remove document field labels accidentally absorbed into an entity."""

    pattern: re.Pattern[str] | None = None

    if candidate.entity_type is EntityType.PERSON_NAME:
        pattern = _PERSON_FIELD_PREFIX_RE

    elif candidate.entity_type is EntityType.ORGANIZATION:
        pattern = _ORGANIZATION_FIELD_PREFIX_RE

    if pattern is None:
        return candidate

    match = pattern.match(candidate.text)

    if match is None:
        return candidate

    new_start = candidate.start + match.end()
    new_end = candidate.end

    while new_start < new_end and page.text[new_start].isspace():
        new_start += 1

    while new_end > new_start and page.text[new_end - 1].isspace():
        new_end -= 1

    if new_end <= new_start:
        return None

    bbox = page.bbox_for_range(
        new_start,
        new_end,
    )

    if bbox is None:
        return None

    return candidate.model_copy(
        update={
            "text": page.text[new_start:new_end],
            "start": new_start,
            "end": new_end,
            "bbox": bbox,
        }
    )


def _has_location_context(
    page: PageTextIndex,
    entity_start: int,
) -> bool:
    context = _preceding_context(
        page,
        entity_start,
    )

    return _LOCATION_CONTEXT_RE.search(context) is not None


def _has_organization_support(
    page: PageTextIndex,
    candidate: DetectionCandidate,
) -> bool:
    if _ORGANIZATION_NAME_SIGNAL_RE.search(candidate.text):
        return True

    context = _preceding_context(
        page,
        candidate.start,
    )

    return _ORGANIZATION_CONTEXT_RE.search(context) is not None


def _preceding_context(
    page: PageTextIndex,
    entity_start: int,
) -> str:
    context_start = max(
        0,
        entity_start - _CONTEXT_WINDOW,
    )

    return page.text[context_start:entity_start]
