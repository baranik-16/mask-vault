"""Deterministic recognizers for document-specific structured identifiers."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from mask_vault.modules.document_intelligence.pii.text_index import PageTextIndex
from mask_vault.modules.document_intelligence.pii.types import (
    DetectionCandidate,
    DetectorSource,
    EntityType,
)

Validator = Callable[[str], bool]

_REPEAT_PROPAGATION_ENTITY_TYPES = frozenset(
    {
        EntityType.AADHAAR_NUMBER,
        EntityType.PAN_NUMBER,
        EntityType.DRIVING_LICENCE_NUMBER,
        EntityType.PASSPORT_NUMBER,
    }
)


@dataclass(frozen=True, slots=True)
class PatternRule:
    """One structured-identifier rule with optional validation and context."""

    entity_type: EntityType
    pattern: re.Pattern[str]
    confidence: float
    validator: Validator | None = None
    required_context: re.Pattern[str] | None = None
    context_window: int = 64
    value_group: str | int = 0


class StructuredPatternDetector:
    """Detect stable financial/document identifiers without probabilistic NLP."""

    def __init__(self) -> None:
        self._rules = (
            PatternRule(
                entity_type=EntityType.AADHAAR_NUMBER,
                pattern=re.compile(r"(?<!\d)[2-9]\d{3}(?:[ -]?\d{4}){2}(?!\d)"),
                confidence=0.99,
                validator=_valid_aadhaar,
                required_context=re.compile(
                    r"\b(?:aadhaar|aadhar|uidai|uid(?:\s*(?:no\.?|number))?)\b",
                    re.IGNORECASE,
                ),
                context_window=56,
            ),
            PatternRule(
                entity_type=EntityType.PAN_NUMBER,
                pattern=re.compile(
                    r"\b[A-Z]{5}\d{4}[A-Z]\b",
                    re.IGNORECASE,
                ),
                confidence=0.99,
                validator=_valid_pan,
                required_context=re.compile(
                    r"\b(?:pan|permanent\s+account\s+(?:number|no\.?))\b",
                    re.IGNORECASE,
                ),
                context_window=56,
            ),
            PatternRule(
                entity_type=EntityType.DRIVING_LICENCE_NUMBER,
                pattern=re.compile(
                    r"\b[A-Z]{2}[- ]?\d{2}[ -]?(?:19|20)\d{2}[ -]?\d{7}\b",
                    re.IGNORECASE,
                ),
                confidence=0.97,
                validator=_valid_driving_licence,
                required_context=re.compile(
                    r"\b(?:"
                    r"driving\s+licen[cs]e|"
                    r"dl\s*(?:no\.?|number)|"
                    r"licen[cs]e\s*(?:no\.?|number)"
                    r")\b",
                    re.IGNORECASE,
                ),
                context_window=72,
            ),
            PatternRule(
                entity_type=EntityType.PASSPORT_NUMBER,
                pattern=re.compile(
                    r"\b[A-Z]\d{7}\b",
                    re.IGNORECASE,
                ),
                confidence=0.97,
                validator=_valid_passport,
                required_context=re.compile(
                    r"\bpassport(?:\s*(?:no\.?|number))?\b",
                    re.IGNORECASE,
                ),
                context_window=56,
            ),
            PatternRule(
                entity_type=EntityType.DATE_OF_BIRTH,
                pattern=re.compile(
                    r"(?<!\d)"
                    r"(?:0?[1-9]|[12]\d|3[01])"
                    r"[./-]"
                    r"(?:0?[1-9]|1[0-2])"
                    r"[./-]"
                    r"(?:19|20)\d{2}"
                    r"(?!\d)"
                ),
                confidence=0.97,
                validator=_valid_date_of_birth,
                required_context=re.compile(
                    r"\b(?:date\s+of\s+birth|birth\s+date|dob|d\.o\.b)\b",
                    re.IGNORECASE,
                ),
                context_window=48,
            ),
            PatternRule(
                entity_type=EntityType.DATE_OF_BIRTH,
                pattern=re.compile(r"\b(?:19|20)\d{2}\b"),
                confidence=0.94,
                validator=_valid_birth_year,
                required_context=re.compile(
                    r"\b(?:year\s+of\s+birth|yob)\b",
                    re.IGNORECASE,
                ),
                context_window=40,
            ),
            PatternRule(
                entity_type=EntityType.IBAN,
                pattern=re.compile(
                    r"\bGB\d{2}[ ]?[A-Z]{4}(?:[ ]?\d{4}){3}[ ]?\d{2}\b",
                    re.IGNORECASE,
                ),
                confidence=0.99,
                validator=_valid_iban,
            ),
            PatternRule(
                entity_type=EntityType.SORT_CODE,
                pattern=re.compile(r"(?<!\d)\d{2}[- ]\d{2}[- ]\d{2}(?!\d)"),
                confidence=0.96,
            ),
            PatternRule(
                entity_type=EntityType.PHONE_NUMBER,
                pattern=re.compile(
                    r"(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)",
                    re.IGNORECASE,
                ),
                confidence=0.93,
                validator=_valid_phone_candidate,
                required_context=re.compile(
                    r"\b(?:phone|telephone|mobile|tel)\b",
                    re.IGNORECASE,
                ),
                context_window=24,
            ),
            PatternRule(
                entity_type=EntityType.ACCOUNT_NUMBER,
                pattern=re.compile(r"(?<!\d)(?:\d[ -]?){7,17}\d(?!\d)"),
                confidence=0.88,
                validator=_valid_account_candidate,
                required_context=re.compile(
                    r"(?:account\s*(?:number|no\.?|#)|acct\.?|a/c)",
                    re.IGNORECASE,
                ),
                context_window=32,
            ),
            PatternRule(
                entity_type=EntityType.CUSTOMER_ID,
                pattern=re.compile(r"\bCUST[-_][A-Z0-9]{4,16}\b", re.IGNORECASE),
                confidence=0.94,
            ),
            PatternRule(
                entity_type=EntityType.PAYMENT_REFERENCE,
                pattern=re.compile(
                    r"\b(?:PAY|DD|CARD|TRF|INV|ATM|CC|RENT)(?:-[A-Z0-9]+){1,3}\b",
                    re.IGNORECASE,
                ),
                confidence=0.91,
            ),
            # Treat variable reference formats as sensitive only when a field
            # label explicitly identifies them. The named group excludes the
            # label itself from candidate text and character offsets.
            PatternRule(
                entity_type=EntityType.PAYMENT_REFERENCE,
                pattern=re.compile(
                    r"\b(?:payment\s+ref(?:erence)?\.?|"
                    r"transaction\s+ref(?:erence)?\.?|"
                    r"(?:txn|upi)\s+(?:ref(?:erence)?\.?|id)|"
                    r"utr(?:\s*(?:no\.?|number))?|"
                    r"rrn(?:\s*(?:no\.?|number))?)"
                    r"\s*[:#=]\s*"
                    r"(?P<value>[A-Z0-9][A-Z0-9_./-]{4,63})\b",
                    re.IGNORECASE,
                ),
                confidence=0.94,
                validator=_valid_labeled_payment_reference,
                value_group="value",
            ),
        )

    def detect(self, page: PageTextIndex) -> list[DetectionCandidate]:
        output: list[DetectionCandidate] = []

        for rule in self._rules:
            valid_matches = []

            for match in rule.pattern.finditer(page.text):
                value = match.group(rule.value_group)

                if rule.validator is not None and not rule.validator(value):
                    continue

                valid_matches.append(match)

            anchored_values: set[str] = set()

            if rule.required_context is not None:
                for match in valid_matches:
                    if _has_required_context(
                        text=page.text,
                        start=match.start(rule.value_group),
                        end=match.end(rule.value_group),
                        rule=rule,
                    ):
                        anchored_values.add(_normalize_repeated_identifier(match.group(rule.value_group)))

            for match in valid_matches:
                value = match.group(rule.value_group)

                if rule.required_context is not None and not _has_required_context(
                    text=page.text,
                    start=match.start(rule.value_group),
                    end=match.end(rule.value_group),
                    rule=rule,
                ):
                    repeated_value = _normalize_repeated_identifier(value)

                    may_propagate = (
                        rule.entity_type in _REPEAT_PROPAGATION_ENTITY_TYPES
                        and repeated_value in anchored_values
                    )

                    if not may_propagate:
                        continue

                bbox = page.bbox_for_range(
                    match.start(rule.value_group),
                    match.end(rule.value_group),
                )

                if bbox is None:
                    continue

                output.append(
                    DetectionCandidate(
                        entity_type=rule.entity_type,
                        page_number=page.page_number,
                        text=value,
                        start=match.start(rule.value_group),
                        end=match.end(rule.value_group),
                        bbox=bbox,
                        confidence=rule.confidence,
                        sources=[DetectorSource.STRUCTURED_PATTERN],
                    )
                )

        return output


_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)

_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def _valid_aadhaar(value: str) -> bool:
    digits = re.sub(r"\D", "", value)

    if len(digits) != 12:
        return False

    if digits[0] in {"0", "1"}:
        return False

    if len(set(digits)) <= 2:
        return False

    checksum = 0

    for index, char in enumerate(reversed(digits)):
        checksum = _VERHOEFF_D[checksum][_VERHOEFF_P[index % 8][int(char)]]

    return checksum == 0


def _valid_pan(value: str) -> bool:
    compact = re.sub(
        r"[^A-Z0-9]",
        "",
        value.upper(),
    )

    if re.fullmatch(r"[A-Z]{5}\d{4}[A-Z]", compact) is None:
        return False

    # Fourth PAN character encodes the holder category.
    return compact[3] in {
        "A",
        "B",
        "C",
        "F",
        "G",
        "H",
        "J",
        "L",
        "P",
        "T",
    }


def _valid_driving_licence(value: str) -> bool:
    compact = re.sub(
        r"[^A-Z0-9]",
        "",
        value.upper(),
    )

    return (
        re.fullmatch(
            r"[A-Z]{2}\d{2}(?:19|20)\d{2}\d{7}",
            compact,
        )
        is not None
    )


def _valid_passport(value: str) -> bool:
    compact = re.sub(
        r"[^A-Z0-9]",
        "",
        value.upper(),
    )

    return (
        re.fullmatch(
            r"[A-Z]\d{7}",
            compact,
        )
        is not None
    )


def _valid_date_of_birth(value: str) -> bool:
    normalized = value.strip()

    for format_string in (
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%d.%m.%Y",
    ):
        try:
            parsed = datetime.strptime(
                normalized,
                format_string,
            )
        except ValueError:
            continue

        return 1900 <= parsed.year <= 2099

    return False


def _valid_birth_year(value: str) -> bool:
    try:
        year = int(value)
    except ValueError:
        return False

    return 1900 <= year <= 2099


def _has_required_context(
    *,
    text: str,
    start: int,
    end: int,
    rule: PatternRule,
) -> bool:
    if rule.required_context is None:
        return True

    context_start = max(
        0,
        start - rule.context_window,
    )

    context_end = min(
        len(text),
        end + rule.context_window,
    )

    return rule.required_context.search(text[context_start:context_end]) is not None


def _normalize_repeated_identifier(
    value: str,
) -> str:
    """Canonicalize one already-validated identifier for exact-repeat matching."""

    return re.sub(
        r"[^A-Z0-9]",
        "",
        value.upper(),
    )


def _valid_labeled_payment_reference(value: str) -> bool:
    """Reject likely headings and dates even when near a reference label."""

    if len(value) < 6 or re.search(r"\d", value) is None:
        return False

    # A date on the next field must not be mistaken for a payment reference.
    return re.fullmatch(r"\d{1,2}[./-]\d{1,2}[./-]\d{2,4}", value) is None


def _valid_account_candidate(value: str) -> bool:
    digits = re.sub(r"\D", "", value)
    return 8 <= len(digits) <= 18 and len(set(digits)) > 1


def _valid_iban(value: str) -> bool:
    compact = re.sub(r"\s+", "", value).upper()
    if not (15 <= len(compact) <= 34):
        return False
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]+", compact):
        return False
    rearranged = compact[4:] + compact[:4]
    numeric = "".join(str(ord(char) - 55) if char.isalpha() else char for char in rearranged)
    remainder = 0
    for char in numeric:
        remainder = (remainder * 10 + int(char)) % 97
    return remainder == 1


def _valid_phone_candidate(value: str) -> bool:
    digits = re.sub(r"\D", "", value)

    return 10 <= len(digits) <= 15
