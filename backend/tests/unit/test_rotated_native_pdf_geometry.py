"""Regression tests for displayed coordinates and reading order of native PDFs."""

from hashlib import sha256

import pymupdf
import pytest

from mask_vault.modules.document_intelligence.extraction.pdf_extractor import (
    PdfCoordinateExtractor,
)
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
from mask_vault.modules.document_intelligence.pii.text_index import PageTextIndex
from mask_vault.modules.document_intelligence.pii.types import EntityType
from mask_vault.modules.redaction.engine import PermanentRedactionEngine
from mask_vault.modules.redaction.types import RedactionRegion
from mask_vault.modules.verification.types import VerificationRegion
from mask_vault.modules.verification.verifier import SanitizedDocumentVerifier


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_rotated_native_pdf_detects_and_redacts_only_reference(rotation: int) -> None:
    source = pymupdf.open()
    page = source.new_page(width=480, height=280)
    page.insert_text((30, 65), "Payment Reference: MV-PRIVATE-8821", fontsize=11)
    page.insert_text((30, 135), "Name: Ananya Example", fontsize=11)
    page.insert_text((30, 195), "PUBLIC INFORMATION", fontsize=11)
    page.set_rotation(rotation)

    value_rectangle = page.search_for("MV-PRIVATE-8821")[0] * page.rotation_matrix
    expected = {
        "x0": value_rectangle.x0 / page.rect.width,
        "y0": value_rectangle.y0 / page.rect.height,
        "x1": value_rectangle.x1 / page.rect.width,
        "y1": value_rectangle.y1 / page.rect.height,
    }
    pdf_bytes = source.tobytes()
    source.close()

    extracted = PdfCoordinateExtractor().extract(pdf_bytes)
    assert len(extracted.pages) == 1
    assert extracted.pages[0].content_kind is PageContentKind.NATIVE_TEXT
    assert all(span.granularity is TextGranularity.WORD for span in extracted.pages[0].text_spans)
    indexed = PageTextIndex.from_page(extracted.pages[0])
    assert "Payment Reference: MV-PRIVATE-8821" in indexed.text
    assert "Name: Ananya Example" in indexed.text

    references = [
        entity
        for entity in StructuredPatternDetector().detect(indexed)
        if entity.entity_type is EntityType.PAYMENT_REFERENCE
        and entity.text == "MV-PRIVATE-8821"
    ]
    assert len(references) == 1
    bbox = references[0].bbox
    for coordinate, expected_value in expected.items():
        assert getattr(bbox, coordinate) == pytest.approx(expected_value, abs=0.0002)

    sanitized = PermanentRedactionEngine().redact(
        content=pdf_bytes,
        media_type="application/pdf",
        regions=[RedactionRegion(page_number=1, bbox=bbox)],
    )
    with pymupdf.open(stream=sanitized.content, filetype="pdf") as output:
        text = output[0].get_text()
        assert "MV-PRIVATE-8821" not in text
        assert "Payment Reference:" in text
        assert "Name: Ananya Example" in text
        assert "PUBLIC INFORMATION" in text

    checked = SanitizedDocumentVerifier().verify(
        content=sanitized.content,
        media_type="application/pdf",
        regions=[VerificationRegion(page_number=1, bbox=bbox)],
        expected_sha256_hex=sha256(sanitized.content).hexdigest(),
        expected_byte_size=len(sanitized.content),
        expected_page_count=1,
    )
    assert checked.region_count == 1


def test_ocr_word_level_detection_keeps_value_only_box() -> None:
    spans = [
        ExtractedTextSpan(
            text=word,
            bbox=NormalizedBoundingBox(x0=x0, y0=0.2, x1=x1, y1=0.24),
            source=TextSource.OCR,
            granularity=TextGranularity.WORD,
            confidence=0.99,
        )
        for word, x0, x1 in [
            ("Payment", 0.10, 0.20),
            ("Reference:", 0.22, 0.35),
            ("MV-PRIVATE-8821", 0.37, 0.62),
        ]
    ]
    page = PageExtraction(
        page_number=1,
        width=1000,
        height=600,
        source_coordinate_unit="pixels",
        content_kind=PageContentKind.IMAGE_ONLY,
        image_coverage_ratio=1,
        text_spans=spans,
        render_required=True,
    )
    index = PageTextIndex.from_page(page)
    candidates = [
        candidate
        for candidate in StructuredPatternDetector().detect(index)
        if candidate.entity_type is EntityType.PAYMENT_REFERENCE
    ]
    assert len(candidates) == 1
    assert candidates[0].bbox == spans[2].bbox


def test_coarse_ocr_line_requires_more_precise_word_geometry() -> None:
    """A coarse OCR line cannot provide value-only geometry without word boxes."""
    entire_line = NormalizedBoundingBox(x0=0.10, y0=0.20, x1=0.85, y1=0.24)
    page = PageExtraction(
        page_number=1,
        width=1000,
        height=600,
        source_coordinate_unit="pixels",
        content_kind=PageContentKind.IMAGE_ONLY,
        image_coverage_ratio=1,
        text_spans=[ExtractedTextSpan(
            text="Payment Reference: MV-PRIVATE-8821",
            bbox=entire_line,
            confidence=0.99,
            source=TextSource.OCR,
            granularity=TextGranularity.LINE,
        )],
        render_required=True,
    )
    index = PageTextIndex.from_page(page)
    candidates = [
        candidate
        for candidate in StructuredPatternDetector().detect(index)
        if candidate.entity_type is EntityType.PAYMENT_REFERENCE
    ]
    assert len(candidates) == 1
    assert candidates[0].bbox == entire_line


def test_untrusted_native_word_spans_reconstruct_spatial_reading_order() -> None:
    """Manually reordered native spans must not borrow PDF-extractor ordering."""
    def word(
        text: str,
        y: float,
        x: float,
        *,
        source: TextSource = TextSource.NATIVE_PDF,
    ) -> ExtractedTextSpan:
        return ExtractedTextSpan(
            text=text,
            bbox=NormalizedBoundingBox(x0=x, y0=y, x1=x + 0.15, y1=y + 0.025),
            confidence=1.0,
            source=source,
            granularity=TextGranularity.WORD,
        )

    # Original span identities: Raman -> 0, Account holder -> 1, Priya -> 2.
    # Spatial reading order is intentionally different.
    page = PageExtraction(
        page_number=1,
        width=600,
        height=800,
        source_coordinate_unit="pdf_points",
        content_kind=PageContentKind.NATIVE_TEXT,
        image_coverage_ratio=0.0,
        text_spans=[
            word("Raman", 0.32, 0.15),
            word("Account holder:", 0.20, 0.10),
            word("Priya", 0.26, 0.15),
        ],
        render_required=False,
    )
    assert page.text_spans_in_reading_order is False
    indexed = PageTextIndex.from_page(page)
    assert indexed.text == "Account holder: Priya Raman"
    assert [item.span.text for item in indexed.spans] == ["Account holder:", "Priya", "Raman"]
    assert page.text_spans[0].text == "Raman"  # Original source identities untouched.


def test_explicit_trusted_native_word_order_is_preserved() -> None:
    """A trusted extractor page retains original PDF reading order after rotation."""
    source = pymupdf.open()
    page = source.new_page(width=440, height=300)
    page.insert_text((40, 65), "Payment Reference: MV-PRIVATE-8821")
    page.insert_text((40, 150), "Name: Ananya Example")
    page.set_rotation(180)
    content = source.tobytes()
    source.close()

    extracted_page = PdfCoordinateExtractor().extract(content).pages[0]
    assert extracted_page.text_spans_in_reading_order is True
    restored = PageExtraction.model_validate_json(extracted_page.model_dump_json())
    assert restored.text_spans_in_reading_order is True
    index = PageTextIndex.from_page(restored)
    assert "Payment Reference: MV-PRIVATE-8821" in index.text
    assert "Name: Ananya Example" in index.text
