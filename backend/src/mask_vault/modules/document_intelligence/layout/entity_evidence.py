"""Convert deterministic layout relationships into entity evidence."""

from __future__ import annotations

import re

from mask_vault.modules.document_intelligence.extraction.types import (
    PageExtraction,
)
from mask_vault.modules.document_intelligence.layout.types import (
    LayoutPage,
    LayoutRelation,
    LayoutRelationType,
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

_SECONDARY_PERSON_LABEL_RE = re.compile(
    r"^(?:"
    r"father(?:'s)?\s+name|"
    r"mother(?:'s)?\s+name|"
    r"spouse(?:'s)?\s+name|"
    r"guardian(?:'s)?\s+name|"
    r"parent(?:'s)?\s+name"
    r")$",
    re.IGNORECASE,
)

_PERSON_LABEL_RE = re.compile(
    r"^(?:"
    r"name|"
    r"full\s+name|"
    r"surname|"
    r"family\s+name|"
    r"given\s+names?|"
    r"forenames?|"
    r"card\s*holder\s+name|"
    r"cardholder\s+name|"
    r"account\s+holder|"
    r"employee\s+name|"
    r"applicant|"
    r"applicant\s+name|"
    r"student\s+name|"
    r"candidate\s+name|"
    r"customer\s+name|"
    r"holder\s+name|"
    r"recipient\s+name"
    r")$",
    re.IGNORECASE,
)

_ORGANIZATION_LABEL_RE = re.compile(
    r"^(?:"
    r"employer|"
    r"organisation|"
    r"organization|"
    r"company|"
    r"institution|"
    r"issued\s+by|"
    r"verified\s+by|"
    r"employment\s+verified\s+by|"
    r"maintained\s+by"
    r")$",
    re.IGNORECASE,
)

_LOCATION_LABEL_RE = re.compile(
    r"^(?:"
    r"branch\s+location|"
    r"office\s+location|"
    r"campus\s+location|"
    r"place\s+of\s+issue|"
    r"residence\s+city|"
    r"city|"
    r"country|"
    r"location"
    r")$",
    re.IGNORECASE,
)

_ADDRESS_LABEL_RE = re.compile(
    r"^(?:(?:"
    r"residential|"
    r"home|"
    r"mailing|"
    r"postal|"
    r"registered|"
    r"correspondence|"
    r"permanent|"
    r"current"
    r")\s+)?address$",
    re.IGNORECASE,
)


class LayoutEntityEvidenceDetector:
    """Produce entity candidates from validated layout relations."""

    def detect(
        self,
        extraction_page: PageExtraction,
        layout_page: LayoutPage,
    ) -> list[DetectionCandidate]:
        """Convert supported label/value relations to entity evidence."""

        if extraction_page.page_number != layout_page.page_number:
            raise ValueError("Extraction and layout pages must refer to the same page number.")

        if not layout_page.relations:
            return []

        text_index = PageTextIndex.from_page(extraction_page)

        source_offsets = _build_source_offset_map(text_index)

        candidates: list[DetectionCandidate] = []

        for relation in layout_page.relations:
            candidate = _candidate_from_relation(
                extraction_page=extraction_page,
                layout_page=layout_page,
                relation=relation,
                text_index=text_index,
                source_offsets=source_offsets,
            )

            if candidate is not None:
                candidates.append(candidate)

        return candidates


def _candidate_from_relation(
    *,
    extraction_page: PageExtraction,
    layout_page: LayoutPage,
    relation: LayoutRelation,
    text_index: PageTextIndex,
    source_offsets: dict[int, IndexedTextSpan],
) -> DetectionCandidate | None:
    if relation.relation_type != LayoutRelationType.LABEL_VALUE:
        return None

    entity_type = _entity_type_for_label(relation.label_text)

    if entity_type is None:
        return None

    indexed_value_spans: list[IndexedTextSpan] = []

    for token_index in relation.value_token_indices:
        if token_index < 0 or token_index >= len(layout_page.tokens):
            return None

        token = layout_page.tokens[token_index]

        source_span_index = token.source_span_index

        if source_span_index < 0 or source_span_index >= len(extraction_page.text_spans):
            return None

        source_span = extraction_page.text_spans[source_span_index]

        indexed_span = source_offsets.get(id(source_span))

        if indexed_span is None:
            return None

        indexed_value_spans.append(indexed_span)

    if not indexed_value_spans:
        return None

    start = min(item.start for item in indexed_value_spans)

    end = max(item.end for item in indexed_value_spans)

    if end <= start:
        return None

    candidate_text = text_index.text[start:end]

    if _normalize_text(candidate_text) != _normalize_text(relation.value_text):
        return None

    bbox = text_index.bbox_for_range(
        start,
        end,
    )

    if bbox is None:
        return None

    return DetectionCandidate(
        entity_type=entity_type,
        page_number=(extraction_page.page_number),
        text=candidate_text,
        start=start,
        end=end,
        bbox=bbox,
        confidence=relation.evidence_score,
        sources=[DetectorSource.LAYOUT_RELATION],
    )


def _build_source_offset_map(
    text_index: PageTextIndex,
) -> dict[int, IndexedTextSpan]:
    """Map source span identity to its reconstructed text offsets."""

    return {id(indexed.span): indexed for indexed in text_index.spans}


def _entity_type_for_label(
    value: str,
) -> EntityType | None:
    normalized = _normalize_label(value)

    if _SECONDARY_PERSON_LABEL_RE.fullmatch(normalized):
        return EntityType.SECONDARY_PERSON_NAME

    if _PERSON_LABEL_RE.fullmatch(normalized):
        return EntityType.PERSON_NAME

    if _ORGANIZATION_LABEL_RE.fullmatch(normalized):
        return EntityType.ORGANIZATION

    if _LOCATION_LABEL_RE.fullmatch(normalized):
        return EntityType.LOCATION

    if _ADDRESS_LABEL_RE.fullmatch(normalized):
        return EntityType.ADDRESS

    return None


def _normalize_label(
    value: str,
) -> str:
    normalized = " ".join(value.split())

    return normalized.rstrip(" :;-")


def _normalize_text(
    value: str,
) -> str:
    return " ".join(value.split())
