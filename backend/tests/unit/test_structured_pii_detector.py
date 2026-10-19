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


def test_structured_detector_finds_indian_identity_identifiers() -> None:
    detections = StructuredPatternDetector().detect(
        _index(
            "Aadhaar No: 2345 6789 0124 "
            "PAN: ABCPD1234E "
            "Driving Licence No: TN01 2020 1234567 "
            "Passport No: N1234567 "
            "Date of Birth: 01/02/2000"
        )
    )

    kinds = {item.entity_type for item in detections}

    assert EntityType.AADHAAR_NUMBER in kinds
    assert EntityType.PAN_NUMBER in kinds
    assert EntityType.DRIVING_LICENCE_NUMBER in kinds
    assert EntityType.PASSPORT_NUMBER in kinds
    assert EntityType.DATE_OF_BIRTH in kinds


def test_aadhaar_requires_valid_verhoeff_checksum() -> None:
    valid = StructuredPatternDetector().detect(_index("Aadhaar number 2345 6789 0124"))

    invalid = StructuredPatternDetector().detect(_index("Aadhaar number 2345 6789 0123"))

    assert any(item.entity_type == EntityType.AADHAAR_NUMBER for item in valid)

    assert all(item.entity_type != EntityType.AADHAAR_NUMBER for item in invalid)


def test_identity_numbers_require_document_context() -> None:
    detections = StructuredPatternDetector().detect(
        _index("Reference ABCPD1234E Code N1234567 Number TN01 2020 1234567")
    )

    kinds = {item.entity_type for item in detections}

    assert EntityType.PAN_NUMBER not in kinds
    assert EntityType.PASSPORT_NUMBER not in kinds
    assert EntityType.DRIVING_LICENCE_NUMBER not in kinds


def test_invalid_pan_holder_category_is_rejected() -> None:
    detections = StructuredPatternDetector().detect(_index("PAN: ABCZD1234E"))

    assert all(item.entity_type != EntityType.PAN_NUMBER for item in detections)


def test_date_of_birth_requires_birth_context() -> None:
    contextual = StructuredPatternDetector().detect(_index("DOB: 01-02-2000"))

    unrelated = StructuredPatternDetector().detect(_index("Document issued 01-02-2000"))

    assert any(item.entity_type == EntityType.DATE_OF_BIRTH for item in contextual)

    assert all(item.entity_type != EntityType.DATE_OF_BIRTH for item in unrelated)


def test_year_of_birth_is_supported() -> None:
    detections = StructuredPatternDetector().detect(_index("Year of Birth: 1987"))

    assert any(item.entity_type == EntityType.DATE_OF_BIRTH for item in detections)
