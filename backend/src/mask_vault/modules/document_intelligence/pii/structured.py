"""Deterministic recognizers for document-specific structured identifiers."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from mask_vault.modules.document_intelligence.pii.text_index import PageTextIndex
from mask_vault.modules.document_intelligence.pii.types import (
    DetectionCandidate,
    DetectorSource,
    EntityType,
)

Validator = Callable[[str], bool]


@dataclass(frozen=True, slots=True)
class PatternRule:
    """One structured-identifier rule with optional validation and context."""

    entity_type: EntityType
    pattern: re.Pattern[str]
    confidence: float
    validator: Validator | None = None
    required_context: re.Pattern[str] | None = None
    context_window: int = 64


class StructuredPatternDetector:
    """Detect stable financial/document identifiers without probabilistic NLP."""

    def __init__(self) -> None:
        self._rules = (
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
        )

    def detect(self, page: PageTextIndex) -> list[DetectionCandidate]:
        output: list[DetectionCandidate] = []
        for rule in self._rules:
            for match in rule.pattern.finditer(page.text):
                value = match.group(0)
                if rule.validator is not None and not rule.validator(value):
                    continue
                if rule.required_context is not None:
                    context_start = max(0, match.start() - rule.context_window)
                    context_end = min(len(page.text), match.end() + rule.context_window)
                    if rule.required_context.search(page.text[context_start:context_end]) is None:
                        continue
                bbox = page.bbox_for_range(match.start(), match.end())
                if bbox is None:
                    continue
                output.append(
                    DetectionCandidate(
                        entity_type=rule.entity_type,
                        page_number=page.page_number,
                        text=value,
                        start=match.start(),
                        end=match.end(),
                        bbox=bbox,
                        confidence=rule.confidence,
                        sources=[DetectorSource.STRUCTURED_PATTERN],
                    )
                )
        return output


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
