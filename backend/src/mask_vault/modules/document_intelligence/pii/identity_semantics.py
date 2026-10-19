"""Document-aware reconciliation for identity-document detections."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from mask_vault.modules.document_intelligence.extraction.types import (
    ExtractedTextSpan,
    PageExtraction,
)
from mask_vault.modules.document_intelligence.pii.text_index import (
    IndexedTextSpan,
    PageTextIndex,
)
from mask_vault.modules.document_intelligence.pii.types import (
    DetectionCandidate,
    DetectorSource,
    EntityType,
)

_PRIMARY_NAME_LABEL_RE = re.compile(
    r"(?:"
    r"\bname\b|"
    r"\bcard\s*holder(?:'s)?\s*name\b|"
    r"\bholder(?:'s)?\s*name\b|"
    r"\bname\s+of\s+(?:the\s+)?(?:assessee|applicant)\b"
    r")",
    re.IGNORECASE,
)

_SECONDARY_NAME_LABEL_RE = re.compile(
    r"(?:"
    r"\bfather(?:'s)?(?:\s+name)?\b|"
    r"\bmother(?:'s)?(?:\s+name)?\b|"
    r"\bparent(?:'s)?(?:\s+name)?\b|"
    r"\bguardian(?:'s)?(?:\s+name)?\b|"
    r"\bspouse(?:'s)?(?:\s+name)?\b"
    r")",
    re.IGNORECASE,
)

_DOB_LABEL_RE = re.compile(
    r"\b(?:date\s+of\s+birth|dob)\b",
    re.IGNORECASE,
)

_PAN_LABEL_RE = re.compile(
    r"\b(?:"
    r"permanent\s+account\s+(?:number|no)|"
    r"pan\s+(?:number|no)"
    r")\b",
    re.IGNORECASE,
)

_PAN_VALUE_RE = re.compile(
    r"^[A-Z]{5}\d{4}[A-Z]$",
    re.IGNORECASE,
)

_DATE_VALUE_RE = re.compile(r"^\d{1,2}[-/.]\d{1,2}[-/.]\d{4}$")

_NON_NAME_VALUE_RE = re.compile(
    r"(?:"
    r"income\s+tax|"
    r"government|"
    r"govt|"
    r"department|"
    r"permanent\s+account|"
    r"e[\s-]*pan|"
    r"signature|"
    r"digitally|"
    r"issued|"
    r"valid|"
    r"scan|"
    r"download|"
    r"verify"
    r")",
    re.IGNORECASE,
)

_WEAK_CONTEXTUAL_SOURCES = frozenset(
    {
        DetectorSource.CONTEXTUAL_NER,
        DetectorSource.CUSTOM_CONTEXTUAL_MODEL,
    }
)

_SEMANTIC_CONFIDENCE = 0.96


@dataclass(frozen=True, slots=True)
class _LabelAnchor:
    entity_type: EntityType
    span: ExtractedTextSpan


def reconcile_identity_document_candidates(
    *,
    document_type: object,
    pages: Sequence[PageExtraction],
    candidates: list[DetectionCandidate],
) -> list[DetectionCandidate]:
    """Apply document-aware identity-field reconciliation.

    PAN cards are field-oriented documents. Generic NER is useful as
    supporting evidence, but weak generic PERSON/ORG/LOCATION candidates
    must not become review regions when deterministic document-field
    structure is available.
    """

    if _document_type_value(document_type) != "pan_card":
        return list(candidates)

    semantic_people = _resolve_pan_people(
        pages=pages,
        candidates=candidates,
    )

    has_specific_dob = any(item.entity_type is EntityType.DATE_OF_BIRTH for item in candidates)

    output: list[DetectionCandidate] = []

    for candidate in candidates:
        if candidate.entity_type is EntityType.DATE_TIME and has_specific_dob:
            # A PAN card has a specific DOB field.
            # Generic date recognitions only introduce
            # unnecessary review/redaction collisions.
            continue

        if candidate.entity_type in {
            EntityType.ORGANIZATION,
            EntityType.LOCATION,
        } and (candidate.confidence <= 0.80 and _only_weak_contextual_sources(candidate.sources)):
            continue

        if candidate.entity_type in {
            EntityType.PERSON_NAME,
            EntityType.SECONDARY_PERSON_NAME,
        }:
            if _overlaps_any_semantic_person(
                candidate,
                semantic_people,
            ):
                # Replaced by deterministic field-aware
                # semantic evidence below.
                continue

            if DetectorSource.DOCUMENT_SEMANTIC not in candidate.sources and (
                candidate.confidence <= 0.80 or _only_weak_contextual_sources(candidate.sources)
            ):
                # Prevent headers, issuer text, instructions,
                # and unrelated capitalised text from becoming
                # human-review PERSON regions.
                continue

        output.append(candidate)

    output.extend(semantic_people)

    return _deduplicate(output)


def _resolve_pan_people(
    *,
    pages: Sequence[PageExtraction],
    candidates: list[DetectionCandidate],
) -> list[DetectionCandidate]:
    resolved: list[DetectionCandidate] = []

    for page in pages:
        index = PageTextIndex.from_page(page)

        source_offsets = {id(indexed.span): indexed for indexed in index.spans}

        anchors = _find_pan_name_anchors(page)

        page_people = [
            candidate
            for candidate in candidates
            if (
                candidate.page_number == page.page_number
                and candidate.entity_type
                in {
                    EntityType.PERSON_NAME,
                    EntityType.SECONDARY_PERSON_NAME,
                }
            )
        ]

        used_ranges: set[tuple[int, int]] = set()

        for role in (
            EntityType.PERSON_NAME,
            EntityType.SECONDARY_PERSON_NAME,
        ):
            role_anchors = [anchor for anchor in anchors if anchor.entity_type is role]

            role_anchors.sort(
                key=lambda anchor: (
                    anchor.span.bbox.y0,
                    anchor.span.bbox.x0,
                )
            )

            # The first valid labelled field is the primary
            # PAN identity field. Lower miniature/auxiliary
            # repeats are handled independently by identifier
            # repeat propagation where required.
            for anchor in role_anchors:
                candidate = _candidate_from_nearby_span(
                    page=page,
                    index=index,
                    source_offsets=source_offsets,
                    anchor=anchor,
                    used_ranges=used_ranges,
                )

                if candidate is None:
                    candidate = _candidate_from_existing_person(
                        anchor=anchor,
                        page_people=page_people,
                        used_ranges=used_ranges,
                    )

                if candidate is None:
                    continue

                resolved.append(candidate)

                used_ranges.add(
                    (
                        candidate.start,
                        candidate.end,
                    )
                )

                break

    return resolved


def _find_pan_name_anchors(
    page: PageExtraction,
) -> list[_LabelAnchor]:
    output: list[_LabelAnchor] = []

    for span in page.text_spans:
        normalized = _normalize_label_text(span.text)

        if not normalized:
            continue

        if _SECONDARY_NAME_LABEL_RE.search(normalized):
            output.append(
                _LabelAnchor(
                    entity_type=(EntityType.SECONDARY_PERSON_NAME),
                    span=span,
                )
            )
            continue

        if (
            _PRIMARY_NAME_LABEL_RE.search(normalized)
            and not _DOB_LABEL_RE.search(normalized)
            and not _PAN_LABEL_RE.search(normalized)
        ):
            output.append(
                _LabelAnchor(
                    entity_type=(EntityType.PERSON_NAME),
                    span=span,
                )
            )

    return output


def _candidate_from_nearby_span(
    *,
    page: PageExtraction,
    index: PageTextIndex,
    source_offsets: dict[
        int,
        IndexedTextSpan,
    ],
    anchor: _LabelAnchor,
    used_ranges: set[tuple[int, int]],
) -> DetectionCandidate | None:
    scored: list[
        tuple[
            float,
            ExtractedTextSpan,
            IndexedTextSpan,
        ]
    ] = []

    for span in page.text_spans:
        if span is anchor.span:
            continue

        indexed = source_offsets.get(id(span))

        if indexed is None:
            continue

        if (
            indexed.start,
            indexed.end,
        ) in used_ranges:
            continue

        if not _looks_like_person_value(span.text):
            continue

        relation_score = _field_relation_score(
            label=anchor.span,
            value=span,
        )

        if relation_score is None:
            continue

        scored.append(
            (
                relation_score,
                span,
                indexed,
            )
        )

    if not scored:
        return None

    scored.sort(
        key=lambda item: (
            item[0],
            item[1].bbox.y0,
            item[1].bbox.x0,
        )
    )

    _, span, indexed = scored[0]

    candidate_text = index.text[indexed.start : indexed.end]

    if not candidate_text.strip():
        return None

    return DetectionCandidate(
        entity_type=(anchor.entity_type),
        page_number=(page.page_number),
        text=candidate_text,
        start=indexed.start,
        end=indexed.end,
        bbox=span.bbox,
        confidence=max(
            _SEMANTIC_CONFIDENCE,
            min(
                0.99,
                float(span.confidence),
            ),
        ),
        sources=[DetectorSource.DOCUMENT_SEMANTIC],
    )


def _candidate_from_existing_person(
    *,
    anchor: _LabelAnchor,
    page_people: list[DetectionCandidate],
    used_ranges: set[tuple[int, int]],
) -> DetectionCandidate | None:
    scored: list[
        tuple[
            float,
            DetectionCandidate,
        ]
    ] = []

    for candidate in page_people:
        if (
            candidate.start,
            candidate.end,
        ) in used_ranges:
            continue

        relation_score = _bbox_relation_score(
            label=anchor.span.bbox,
            value=candidate.bbox,
        )

        if relation_score is None:
            continue

        scored.append(
            (
                relation_score,
                candidate,
            )
        )

    if not scored:
        return None

    scored.sort(
        key=lambda item: (
            item[0],
            -item[1].confidence,
        )
    )

    candidate = scored[0][1]

    sources = sorted(
        set(
            [
                *candidate.sources,
                DetectorSource.DOCUMENT_SEMANTIC,
            ]
        ),
        key=lambda source: source.value,
    )

    return candidate.model_copy(
        update={
            "entity_type": (anchor.entity_type),
            "confidence": max(
                _SEMANTIC_CONFIDENCE,
                candidate.confidence,
            ),
            "sources": sources,
        }
    )


def _field_relation_score(
    *,
    label: ExtractedTextSpan,
    value: ExtractedTextSpan,
) -> float | None:
    return _bbox_relation_score(
        label=label.bbox,
        value=value.bbox,
    )


class _BoundingBoxLike(Protocol):
    """Read-only normalized rectangle coordinates."""

    @property
    def x0(self) -> float: ...

    @property
    def y0(self) -> float: ...

    @property
    def x1(self) -> float: ...

    @property
    def y1(self) -> float: ...


def _bbox_relation_score(
    *,
    label: _BoundingBoxLike,
    value: _BoundingBoxLike,
) -> float | None:
    label_x0 = float(label.x0)
    label_y0 = float(label.y0)
    label_x1 = float(label.x1)
    label_y1 = float(label.y1)

    value_x0 = float(value.x0)
    value_y0 = float(value.y0)
    float(value.x1)
    value_y1 = float(value.y1)

    label_center_y = (label_y0 + label_y1) / 2.0

    value_center_y = (value_y0 + value_y1) / 2.0

    vertical_delta = abs(label_center_y - value_center_y)

    label_height = max(
        0.001,
        label_y1 - label_y0,
    )

    value_height = max(
        0.001,
        value_y1 - value_y0,
    )

    same_row_tolerance = max(
        0.025,
        1.75
        * max(
            label_height,
            value_height,
        ),
    )

    # Standard PAN table layout:
    # label on the left and value on the right.
    if vertical_delta <= same_row_tolerance and value_x0 >= label_x0 + 0.05:
        horizontal_penalty = max(
            0.0,
            value_x0 - label_x1,
        )

        return vertical_delta * 4.0 + horizontal_penalty

    vertical_gap = value_y0 - label_y1

    # Also support stacked/cropped PAN layouts.
    if -0.004 <= vertical_gap <= 0.065 and abs(value_x0 - label_x0) <= 0.30:
        return 0.5 + vertical_gap * 5.0 + abs(value_x0 - label_x0)

    return None


def _looks_like_person_value(
    value: str,
) -> bool:
    text = " ".join(value.split()).strip()

    if not (2 <= len(text) <= 80):
        return False

    normalized = _normalize_label_text(text)

    if not normalized:
        return False

    if (
        _SECONDARY_NAME_LABEL_RE.search(normalized)
        or _DOB_LABEL_RE.search(normalized)
        or _PAN_LABEL_RE.search(normalized)
    ):
        return False

    if _PRIMARY_NAME_LABEL_RE.fullmatch(normalized) is not None:
        return False

    compact = re.sub(
        r"\s+",
        "",
        text,
    )

    if _PAN_VALUE_RE.fullmatch(compact):
        return False

    if _DATE_VALUE_RE.fullmatch(compact):
        return False

    if _NON_NAME_VALUE_RE.search(normalized):
        return False

    letters = sum(character.isalpha() for character in text)

    digits = sum(character.isdigit() for character in text)

    if letters < 3:
        return False

    return not digits > 0


def _normalize_label_text(
    value: str,
) -> str:
    text = value.casefold()

    text = re.sub(
        r"[^\w\s'/.-]+",
        " ",
        text,
    )

    return re.sub(
        r"\s+",
        " ",
        text,
    ).strip()


def _document_type_value(
    document_type: object,
) -> str:
    if document_type is None:
        return ""

    value = getattr(
        document_type,
        "value",
        document_type,
    )

    return str(value)


def _only_weak_contextual_sources(
    sources: list[DetectorSource],
) -> bool:
    return bool(sources) and all(source in _WEAK_CONTEXTUAL_SOURCES for source in sources)


def _overlaps_any_semantic_person(
    candidate: DetectionCandidate,
    semantic_people: list[DetectionCandidate],
) -> bool:
    return any(
        candidate.page_number == semantic.page_number
        and _bbox_overlap_ratio(
            candidate,
            semantic,
        )
        >= 0.60
        for semantic in semantic_people
    )


def _bbox_overlap_ratio(
    first: DetectionCandidate,
    second: DetectionCandidate,
) -> float:
    x0 = max(
        first.bbox.x0,
        second.bbox.x0,
    )
    y0 = max(
        first.bbox.y0,
        second.bbox.y0,
    )
    x1 = min(
        first.bbox.x1,
        second.bbox.x1,
    )
    y1 = min(
        first.bbox.y1,
        second.bbox.y1,
    )

    intersection = max(
        0.0,
        x1 - x0,
    ) * max(
        0.0,
        y1 - y0,
    )

    first_area = max(
        0.000001,
        (first.bbox.x1 - first.bbox.x0) * (first.bbox.y1 - first.bbox.y0),
    )

    return intersection / first_area


def _deduplicate(
    candidates: list[DetectionCandidate],
) -> list[DetectionCandidate]:
    ordered = sorted(
        candidates,
        key=lambda candidate: (
            candidate.page_number,
            candidate.start,
            candidate.end,
            candidate.entity_type.value,
            -candidate.confidence,
        ),
    )

    output: list[DetectionCandidate] = []

    seen: set[
        tuple[
            int,
            int,
            int,
            str,
        ]
    ] = set()

    for candidate in ordered:
        key = (
            candidate.page_number,
            candidate.start,
            candidate.end,
            candidate.entity_type.value,
        )

        if key in seen:
            continue

        seen.add(key)

        output.append(candidate)

    return output
