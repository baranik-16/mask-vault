"""Regression tests for context-aware payment reference detection."""

import pytest

from mask_vault.modules.document_intelligence.extraction.types import (
    ExtractedTextSpan,
    NormalizedBoundingBox,
    PageContentKind,
    PageExtraction,
    TextGranularity,
    TextSource,
)
from mask_vault.modules.document_intelligence.pii.structured import (
    StructuredPatternDetector,
)
from mask_vault.modules.document_intelligence.pii.text_index import (
    PageTextIndex,
)
from mask_vault.modules.document_intelligence.pii.types import (
    EntityType,
)


@pytest.mark.parametrize(
    "label",
    [
        "Payment Reference",
        "Payment Ref",
    ],
)
def test_labeled_payment_reference_is_detected(label: str) -> None:
    value = "MV-PRIVATE-8821"
    text = f"{label}: {value}"

    page = PageExtraction(
        page_number=1,
        width=1200,
        height=800,
        source_coordinate_unit="pixels",
        content_kind=PageContentKind.IMAGE_ONLY,
        image_coverage_ratio=1.0,
        text_spans=[
            ExtractedTextSpan(
                text=text,
                bbox=NormalizedBoundingBox(
                    x0=0.10,
                    y0=0.20,
                    x1=0.70,
                    y1=0.24,
                ),
                confidence=0.99,
                source=TextSource.OCR,
                granularity=TextGranularity.LINE,
            )
        ],
        render_required=True,
    )

    detections = StructuredPatternDetector().detect(
        PageTextIndex.from_page(page)
    )

    payment_references = [
        item
        for item in detections
        if item.entity_type == EntityType.PAYMENT_REFERENCE
    ]

    assert any(
        item.text.strip() == value
        for item in payment_references
    ), (
        f"Payment reference not correctly detected: "
        f"{[(item.entity_type.value, item.text) for item in detections]}"
    )


@pytest.mark.parametrize(
    ("label", "value"),
    [
        ("Transaction Reference", "TRX/984735120"),
        ("Txn ID", "UTR_2345678901"),
        ("UPI Ref", "UPI/109876543210"),
        ("UTR No", "109876543210"),
        ("RRN", "098765432109"),
    ],
)
def test_other_labeled_reference_formats(label: str, value: str) -> None:
    page = _payment_page([f"{label}: {value}"])
    matches = _payment_matches(page)
    assert any(item.text == value for item in matches)


@pytest.mark.parametrize(
    "text",
    [
        "Unrelated code MV-PRIVATE-8821",
        "Document ID: MV-PRIVATE-8821",
        "Payment Reference: PENDING",
        "Payment Reference: 20/10/2026",
        "Payment Reference: NIL",
    ],
)
def test_unlabeled_or_invalid_payment_reference_is_not_promoted(text: str) -> None:
    assert not _payment_matches(_payment_page([text]))


def _payment_page(parts: list[str]) -> PageTextIndex:
    spans = [
        ExtractedTextSpan(
            text=part,
            bbox=NormalizedBoundingBox(
                x0=0.1 + (index * 0.3),
                y0=0.2,
                x1=0.3 + (index * 0.3),
                y1=0.24,
            ),
            confidence=0.99,
            source=TextSource.NATIVE_PDF,
            granularity=TextGranularity.WORD,
        )
        for index, part in enumerate(parts)
    ]
    return PageTextIndex.from_page(
        PageExtraction(
            page_number=1,
            width=1200,
            height=800,
            source_coordinate_unit="pdf_points",
            content_kind=PageContentKind.NATIVE_TEXT,
            image_coverage_ratio=0.0,
            text_spans=spans,
            render_required=False,
        )
    )


def _payment_matches(page: PageTextIndex):
    return [
        item
        for item in StructuredPatternDetector().detect(page)
        if item.entity_type == EntityType.PAYMENT_REFERENCE
    ]


def test_labeled_reference_has_value_only_offsets_and_word_bbox() -> None:
    page = _payment_page(["Payment Reference:", "MV-PRIVATE-8821"])
    candidates = _payment_matches(page)
    assert len(candidates) == 1
    item = candidates[0]
    assert page.text[item.start:item.end] == "MV-PRIVATE-8821"
    assert item.bbox == page.spans[1].span.bbox
    assert item.bbox != page.spans[0].span.bbox


def test_legacy_payment_reference_prefix_still_detected() -> None:
    assert any(
        item.text == "PAY-882013"
        for item in _payment_matches(_payment_page(["PAY-882013"]))
    )


def test_native_pdf_identifier_redaction_preserves_its_field_label() -> None:
    import pymupdf

    from mask_vault.modules.redaction.engine import PermanentRedactionEngine
    from mask_vault.modules.redaction.types import RedactionRegion

    document = pymupdf.open()
    page = document.new_page(width=420, height=200)
    page.insert_text((30, 75), "Payment Reference: MV-PRIVATE-8821")
    page.insert_text((30, 115), "Name: Ananya Example")

    label_rect = page.search_for("Payment Reference:")[0]
    value_rect = page.search_for("MV-PRIVATE-8821")[0]

    def normalized(rect):
        return NormalizedBoundingBox(
            x0=rect.x0 / page.rect.width,
            y0=rect.y0 / page.rect.height,
            x1=rect.x1 / page.rect.width,
            y1=rect.y1 / page.rect.height,
        )

    spans = [
        ExtractedTextSpan(
            text=text,
            bbox=normalized(rect),
            confidence=1.0,
            source=TextSource.NATIVE_PDF,
            granularity=TextGranularity.WORD,
        )
        for text, rect in [
            ("Payment Reference:", label_rect),
            ("MV-PRIVATE-8821", value_rect),
        ]
    ]
    index = PageTextIndex.from_page(
        PageExtraction(
            page_number=1,
            width=420,
            height=200,
            source_coordinate_unit="pdf_points",
            content_kind=PageContentKind.NATIVE_TEXT,
            image_coverage_ratio=0.0,
            text_spans=spans,
            render_required=False,
        )
    )
    matches = _payment_matches(index)
    assert len(matches) == 1
    assert matches[0].bbox == normalized(value_rect)

    sanitized = PermanentRedactionEngine(padding_ratio=0.0).redact(
        content=document.tobytes(),
        media_type="application/pdf",
        regions=[RedactionRegion(page_number=1, bbox=matches[0].bbox)],
    )
    document.close()

    with pymupdf.open(stream=sanitized.content, filetype="pdf") as output:
        text = output[0].get_text()
        assert "MV-PRIVATE-8821" not in text
        assert "Payment Reference:" in text
        assert "Ananya Example" in text
