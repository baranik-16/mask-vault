"""Tests for layout-derived entity evidence."""

from mask_vault.modules.document_intelligence.extraction.types import (
    ExtractedTextSpan,
    NormalizedBoundingBox,
    PageContentKind,
    PageExtraction,
    TextGranularity,
    TextSource,
)
from mask_vault.modules.document_intelligence.layout.builder import (
    LayoutRepresentationBuilder,
)
from mask_vault.modules.document_intelligence.layout.entity_evidence import (
    LayoutEntityEvidenceDetector,
)
from mask_vault.modules.document_intelligence.layout.relations import (
    LabelValueRelationDetector,
)
from mask_vault.modules.document_intelligence.pii.types import (
    DetectorSource,
    EntityType,
)


def _span(
    text: str,
    *,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> ExtractedTextSpan:
    return ExtractedTextSpan(
        text=text,
        bbox=NormalizedBoundingBox(
            x0=x0,
            y0=y0,
            x1=x1,
            y1=y1,
        ),
        confidence=1.0,
        source=TextSource.NATIVE_PDF,
        granularity=TextGranularity.WORD,
    )


def _page(
    spans: list[ExtractedTextSpan],
) -> PageExtraction:
    return PageExtraction(
        page_number=1,
        width=595.0,
        height=842.0,
        source_coordinate_unit="points",
        content_kind=(PageContentKind.NATIVE_TEXT),
        image_coverage_ratio=0.0,
        text_spans=spans,
        render_required=False,
    )


def _detect(
    extraction: PageExtraction,
):
    layout = LayoutRepresentationBuilder().build_page(extraction)

    layout = LabelValueRelationDetector().enrich_page(layout)

    return LayoutEntityEvidenceDetector().detect(
        extraction,
        layout,
    )


def test_emits_person_name_from_account_holder_relation() -> None:
    extraction = _page(
        [
            _span(
                "Account",
                x0=0.10,
                y0=0.10,
                x1=0.20,
                y1=0.13,
            ),
            _span(
                "holder:",
                x0=0.21,
                y0=0.10,
                x1=0.29,
                y1=0.13,
            ),
            _span(
                "Priya",
                x0=0.31,
                y0=0.10,
                x1=0.38,
                y1=0.13,
            ),
            _span(
                "Raman",
                x0=0.40,
                y0=0.10,
                x1=0.48,
                y1=0.13,
            ),
        ]
    )

    candidates = _detect(extraction)

    assert len(candidates) == 1

    candidate = candidates[0]

    assert candidate.entity_type == EntityType.PERSON_NAME

    assert candidate.text == ("Priya Raman")

    assert candidate.start >= 0
    assert candidate.end > candidate.start

    assert candidate.sources == [DetectorSource.LAYOUT_RELATION]

    assert candidate.confidence == 0.92


def test_emits_multiline_address_evidence() -> None:
    extraction = _page(
        [
            _span(
                "Address:",
                x0=0.10,
                y0=0.10,
                x1=0.20,
                y1=0.13,
            ),
            _span(
                "42",
                x0=0.31,
                y0=0.10,
                x1=0.34,
                y1=0.13,
            ),
            _span(
                "King",
                x0=0.35,
                y0=0.10,
                x1=0.41,
                y1=0.13,
            ),
            _span(
                "Street",
                x0=0.42,
                y0=0.10,
                x1=0.50,
                y1=0.13,
            ),
            _span(
                "Birmingham",
                x0=0.31,
                y0=0.15,
                x1=0.45,
                y1=0.18,
            ),
            _span(
                "B1",
                x0=0.46,
                y0=0.15,
                x1=0.50,
                y1=0.18,
            ),
            _span(
                "1AA",
                x0=0.51,
                y0=0.15,
                x1=0.56,
                y1=0.18,
            ),
        ]
    )

    candidates = _detect(extraction)

    assert len(candidates) == 1

    candidate = candidates[0]

    assert candidate.entity_type == EntityType.ADDRESS

    assert candidate.text == ("42 King Street Birmingham B1 1AA")

    assert candidate.bbox.x0 == 0.31
    assert candidate.bbox.x1 == 0.56


def test_emits_organization_and_location_evidence() -> None:
    extraction = _page(
        [
            _span(
                "Employer:",
                x0=0.10,
                y0=0.10,
                x1=0.22,
                y1=0.13,
            ),
            _span(
                "Acme",
                x0=0.31,
                y0=0.10,
                x1=0.38,
                y1=0.13,
            ),
            _span(
                "Solutions",
                x0=0.39,
                y0=0.10,
                x1=0.50,
                y1=0.13,
            ),
            _span(
                "Ltd",
                x0=0.51,
                y0=0.10,
                x1=0.55,
                y1=0.13,
            ),
            _span(
                "Branch",
                x0=0.10,
                y0=0.20,
                x1=0.18,
                y1=0.23,
            ),
            _span(
                "location:",
                x0=0.19,
                y0=0.20,
                x1=0.30,
                y1=0.23,
            ),
            _span(
                "Birmingham",
                x0=0.31,
                y0=0.20,
                x1=0.45,
                y1=0.23,
            ),
        ]
    )

    candidates = _detect(extraction)

    assert len(candidates) == 2

    assert candidates[0].entity_type == EntityType.ORGANIZATION

    assert candidates[0].text == ("Acme Solutions Ltd")

    assert candidates[1].entity_type == EntityType.LOCATION

    assert candidates[1].text == ("Birmingham")


def test_ignores_unsupported_field_label() -> None:
    extraction = _page(
        [
            _span(
                "Reference:",
                x0=0.10,
                y0=0.10,
                x1=0.22,
                y1=0.13,
            ),
            _span(
                "ABC-123",
                x0=0.31,
                y0=0.10,
                x1=0.42,
                y1=0.13,
            ),
        ]
    )

    candidates = _detect(extraction)

    assert candidates == []
