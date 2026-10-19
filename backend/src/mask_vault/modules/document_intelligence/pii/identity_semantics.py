"""Document-aware reconciliation for identity-document detections."""

from __future__ import annotations

import re
from collections.abc import Sequence

from mask_vault.modules.document_intelligence.extraction.types import (
    PageExtraction,
)
from mask_vault.modules.document_intelligence.pii.text_index import (
    PageTextIndex,
)
from mask_vault.modules.document_intelligence.pii.types import (
    DetectionCandidate,
    DetectorSource,
    EntityType,
)

_PRIMARY_NAME_CONTEXT_RE = re.compile(
    r"(?:"
    r"\bname|"
    r"\bcard\s*holder(?:'s)?\s*name|"
    r"\bholder(?:'s)?\s*name|"
    r"\bname\s+of\s+(?:the\s+)?(?:assessee|applicant)"
    r")\s*[:\-]?\s*$",
    re.IGNORECASE,
)

_SECONDARY_NAME_CONTEXT_RE = re.compile(
    r"(?:"
    r"\bfather(?:'s)?(?:\s+name)?|"
    r"\bmother(?:'s)?(?:\s+name)?|"
    r"\bparent(?:'s)?(?:\s+name)?|"
    r"\bguardian(?:'s)?(?:\s+name)?|"
    r"\bspouse(?:'s)?(?:\s+name)?"
    r")\s*[:\-]?\s*$",
    re.IGNORECASE,
)

_WEAK_CONTEXTUAL_SOURCES = frozenset(
    {
        DetectorSource.CONTEXTUAL_NER,
        DetectorSource.CUSTOM_CONTEXTUAL_MODEL,
    }
)

_CONTEXT_WINDOW = 120


def reconcile_identity_document_candidates(
    *,
    document_type: object,
    pages: Sequence[PageExtraction],
    candidates: list[DetectionCandidate],
) -> list[DetectionCandidate]:
    """Reduce generic identity-card noise and add field-role semantics.

    This pass is intentionally narrow. It currently changes only PAN-card
    results because the real-document smoke test established evidence for
    that document type. Other document classes retain their validated v5
    behaviour.
    """

    if _document_type_value(document_type) != "pan_card":
        return list(candidates)

    page_text = {page.page_number: PageTextIndex.from_page(page).text for page in pages}

    transformed: list[DetectionCandidate] = []
    semantic_person_ranges: list[tuple[int, int, int]] = []

    for candidate in candidates:
        current = candidate

        if candidate.entity_type is EntityType.PERSON_NAME:
            context = _preceding_context(
                page_text.get(
                    candidate.page_number,
                    "",
                ),
                candidate.start,
            )

            if _SECONDARY_NAME_CONTEXT_RE.search(context):
                current = candidate.model_copy(
                    update={
                        "entity_type": (EntityType.SECONDARY_PERSON_NAME),
                        "sources": _with_semantic_source(candidate.sources),
                    }
                )

                semantic_person_ranges.append(
                    (
                        current.page_number,
                        current.start,
                        current.end,
                    )
                )

            elif _PRIMARY_NAME_CONTEXT_RE.search(context):
                current = candidate.model_copy(
                    update={"sources": _with_semantic_source(candidate.sources)}
                )

                semantic_person_ranges.append(
                    (
                        current.page_number,
                        current.start,
                        current.end,
                    )
                )

        transformed.append(current)

    has_specific_dob = any(item.entity_type is EntityType.DATE_OF_BIRTH for item in transformed)

    filtered: list[DetectionCandidate] = []

    for candidate in transformed:
        # PAN cards have a dedicated DOB detector. Generic date/time
        # findings add review noise and previously contributed to
        # over-redaction. Once a specific DOB is present, discard the
        # generic PAN-card date candidates.
        if candidate.entity_type is EntityType.DATE_TIME and has_specific_dob:
            continue

        # Low-confidence contextual organization/location findings on a
        # PAN card are normally issuer/header text rather than disclosure
        # fields. Do not turn them into unnecessary redaction regions.
        if (
            candidate.entity_type
            in {
                EntityType.ORGANIZATION,
                EntityType.LOCATION,
            }
            and candidate.confidence <= 0.80
            and _only_weak_contextual_sources(candidate.sources)
        ):
            continue

        # When explicit Name / Father's Name-style anchors were found,
        # remove unrelated weak PERSON predictions rather than presenting
        # every capitalised phrase on the card as a person's name.
        if (
            candidate.entity_type is EntityType.PERSON_NAME
            and semantic_person_ranges
            and DetectorSource.DOCUMENT_SEMANTIC not in candidate.sources
            and candidate.confidence <= 0.80
            and _only_weak_contextual_sources(candidate.sources)
            and not _overlaps_semantic_person(
                candidate,
                semantic_person_ranges,
            )
        ):
            continue

        filtered.append(candidate)

    return filtered


def _document_type_value(
    document_type: object,
) -> str:
    value = getattr(
        document_type,
        "value",
        document_type,
    )

    return str(value)


def _preceding_context(
    text: str,
    start: int,
) -> str:
    context_start = max(
        0,
        start - _CONTEXT_WINDOW,
    )

    return text[context_start:start]


def _with_semantic_source(
    sources: list[DetectorSource],
) -> list[DetectorSource]:
    return sorted(
        set(
            [
                *sources,
                DetectorSource.DOCUMENT_SEMANTIC,
            ]
        ),
        key=lambda item: item.value,
    )


def _only_weak_contextual_sources(
    sources: list[DetectorSource],
) -> bool:
    return bool(sources) and all(source in _WEAK_CONTEXTUAL_SOURCES for source in sources)


def _overlaps_semantic_person(
    candidate: DetectionCandidate,
    ranges: list[tuple[int, int, int]],
) -> bool:
    for (
        page_number,
        start,
        end,
    ) in ranges:
        if page_number != candidate.page_number:
            continue

        overlap = max(
            0,
            min(
                candidate.end,
                end,
            )
            - max(
                candidate.start,
                start,
            ),
        )

        length = max(
            1,
            candidate.end - candidate.start,
        )

        if overlap / length >= 0.80:
            return True

    return False
