"""Tests for deterministic financial/document recognizers."""

from mask_vault.modules.document_intelligence.extraction.types import (
    ExtractedTextSpan,
    NormalizedBoundingBox,
    PageContentKind,
    PageExtraction,
    TextGranularity,
    TextSource,
)
from mask_vault.modules.document_intelligence.pii.structured import StructuredPatternDetector
from mask_vault.modules.document_intelligence.pii.text_index import PageTextIndex
from mask_vault.modules.document_intelligence.pii.types import EntityType


def _index(text: str) -> PageTextIndex:
    page = PageExtraction(
        page_number=1,
        width=600,
        height=800,
        source_coordinate_unit="pdf_points",
        content_kind=PageContentKind.NATIVE_TEXT,
        image_coverage_ratio=0.0,
        text_spans=[
            ExtractedTextSpan(
                text=text,
                bbox=NormalizedBoundingBox(x0=0.1, y0=0.1, x1=0.9, y1=0.2),
                confidence=1.0,
                source=TextSource.NATIVE_PDF,
                granularity=TextGranularity.LINE,
            )
        ],
        render_required=False,
    )
    return PageTextIndex.from_page(page)


def test_structured_detector_finds_valid_financial_identifiers() -> None:
    detections = StructuredPatternDetector().detect(
        _index(
            "Account number 4587 2196 0341 Sort code 20-91-76 "
            "IBAN GB29 NWBK 6016 1331 9268 19 Customer ID CUST-784219 "
            "Payment reference PAY-882013"
        )
    )
    kinds = {item.entity_type for item in detections}

    assert EntityType.ACCOUNT_NUMBER in kinds
    assert EntityType.SORT_CODE in kinds
    assert EntityType.IBAN in kinds
    assert EntityType.CUSTOMER_ID in kinds
    assert EntityType.PAYMENT_REFERENCE in kinds


def test_structured_detector_rejects_invalid_iban_and_unlabelled_account_number() -> None:
    detections = StructuredPatternDetector().detect(
        _index("IBAN GB00 TEST 0000 0000 0000 00 random 4587 2196 0341")
    )
    kinds = {item.entity_type for item in detections}

    assert EntityType.IBAN not in kinds
    assert EntityType.ACCOUNT_NUMBER not in kinds
