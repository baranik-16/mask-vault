"""Conservative context-aware postal-address detection."""

from __future__ import annotations

import re

from mask_vault.modules.document_intelligence.pii.text_index import PageTextIndex
from mask_vault.modules.document_intelligence.pii.types import (
    DetectionCandidate,
    DetectorSource,
    EntityType,
)

_ADDRESS_LABEL_RE = re.compile(
    r"\b(?:(?:residential|home|mailing|postal|registered|"
    r"correspondence|permanent|current)\s+)?address\b\s*[:\-]?\s*",
    re.IGNORECASE,
)

_FIELD_BOUNDARY_RE = re.compile(
    r"\b(?:account(?:\s+number)?|sort\s+code|iban|customer\s+id|"
    r"email|phone|telephone|mobile|payment\s+reference|"
    r"statement\s+date|employee\s+name|employer)\b\s*[:\-]?",
    re.IGNORECASE,
)

_STREET_SUFFIX_RE = re.compile(
    r"\b(?:street|st\.?|road|rd\.?|avenue|ave\.?|lane|ln\.?|"
    r"drive|dr\.?|close|way|court|ct\.?|crescent|place|pl\.?|"
    r"terrace|gardens?|nagar|colony|layout)\b",
    re.IGNORECASE,
)

_UK_POSTCODE_RE = re.compile(
    r"\b(?:GIR\s?0AA|"
    r"(?:[A-Z]{1,2}\d[A-Z\d]?\s?\d[A-Z]{2}))\b",
    re.IGNORECASE,
)

_INDIA_PIN_RE = re.compile(r"\b[1-9]\d{5}\b")

_HOUSE_NUMBER_RE = re.compile(r"\b\d{1,5}[A-Za-z]?(?:[-/]\d{1,5}[A-Za-z]?)?\b")

_MAX_ADDRESS_WINDOW = 180
_MAX_TAIL_TOKENS = 4


class ContextualAddressDetector:
    """Detect conservative postal-address candidates using local context."""

    def __init__(self, *, evidence_score: float) -> None:
        self._evidence_score = evidence_score

    def detect(self, page: PageTextIndex) -> list[DetectionCandidate]:
        """Return coordinate-aware address candidates for one page."""

        if not page.text:
            return []

        candidates: list[DetectionCandidate] = []

        for label_match in _ADDRESS_LABEL_RE.finditer(page.text):
            candidate = self._detect_after_label(
                page,
                label_match.end(),
            )

            if candidate is not None:
                candidates.append(candidate)

        return _deduplicate(candidates)

    def _detect_after_label(
        self,
        page: PageTextIndex,
        address_start: int,
    ) -> DetectionCandidate | None:
        window_end = min(
            len(page.text),
            address_start + _MAX_ADDRESS_WINDOW,
        )

        boundary = _FIELD_BOUNDARY_RE.search(
            page.text,
            address_start,
            window_end,
        )

        if boundary is not None:
            window_end = boundary.start()

        raw = page.text[address_start:window_end]

        leading_length = len(raw) - len(raw.lstrip(" \t,:;-"))

        raw = raw.lstrip(" \t,:;-")

        if not raw:
            return None

        actual_start = address_start + leading_length
        selected_length = _select_address_length(raw)

        if selected_length <= 0:
            return None

        text = raw[:selected_length].strip(" \t,;:-")

        if not _looks_like_address(text):
            return None

        actual_end = actual_start + len(text)

        bbox = page.bbox_for_range(
            actual_start,
            actual_end,
        )

        if bbox is None:
            return None

        return DetectionCandidate(
            entity_type=EntityType.ADDRESS,
            page_number=page.page_number,
            text=text,
            start=actual_start,
            end=actual_end,
            bbox=bbox,
            confidence=self._evidence_score,
            sources=[DetectorSource.CONTEXTUAL_ADDRESS],
        )


def _select_address_length(value: str) -> int:
    """Choose a conservative end boundary for a candidate address."""

    postcode_matches = [
        *_UK_POSTCODE_RE.finditer(value),
        *_INDIA_PIN_RE.finditer(value),
    ]

    if postcode_matches:
        first_postcode = min(
            postcode_matches,
            key=lambda match: match.start(),
        )
        return first_postcode.end()

    street_match = _STREET_SUFFIX_RE.search(value)

    if street_match is None:
        return 0

    tail = value[street_match.end() :]

    tokens = list(re.finditer(r"\S+", tail))

    if not tokens:
        return street_match.end()

    selected = tokens[
        min(
            len(tokens),
            _MAX_TAIL_TOKENS,
        )
        - 1
    ]

    return street_match.end() + selected.end()


def _looks_like_address(value: str) -> bool:
    """Require multiple independent postal-address signals."""

    has_house_number = _HOUSE_NUMBER_RE.search(value) is not None
    has_street = _STREET_SUFFIX_RE.search(value) is not None

    has_postcode = (
        _UK_POSTCODE_RE.search(value) is not None or _INDIA_PIN_RE.search(value) is not None
    )

    word_count = len(value.split())

    return word_count >= 3 and has_house_number and (has_street or has_postcode)


def _deduplicate(
    candidates: list[DetectionCandidate],
) -> list[DetectionCandidate]:
    """Keep the longest candidate when address ranges overlap."""

    ordered = sorted(
        candidates,
        key=lambda item: (
            item.page_number,
            item.start,
            -(item.end - item.start),
        ),
    )

    output: list[DetectionCandidate] = []

    for candidate in ordered:
        conflict = next(
            (
                existing
                for existing in output
                if existing.page_number == candidate.page_number
                and existing.end > candidate.start
                and candidate.end > existing.start
            ),
            None,
        )

        if conflict is None:
            output.append(candidate)

    return output
