"""Controlled validation of spatial label/value relationships."""

from __future__ import annotations

import json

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
from mask_vault.modules.document_intelligence.layout.relations import (
    LabelValueRelationDetector,
)


def _word(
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


def main() -> None:
    extraction = PageExtraction(
        page_number=1,
        width=595.0,
        height=842.0,
        source_coordinate_unit="points",
        content_kind=(PageContentKind.NATIVE_TEXT),
        image_coverage_ratio=0.0,
        text_spans=[
            _word(
                "Account",
                x0=0.10,
                y0=0.10,
                x1=0.20,
                y1=0.13,
            ),
            _word(
                "holder:",
                x0=0.21,
                y0=0.10,
                x1=0.29,
                y1=0.13,
            ),
            _word(
                "Priya",
                x0=0.31,
                y0=0.10,
                x1=0.38,
                y1=0.13,
            ),
            _word(
                "Raman",
                x0=0.40,
                y0=0.10,
                x1=0.48,
                y1=0.13,
            ),
            _word(
                "Address:",
                x0=0.10,
                y0=0.20,
                x1=0.20,
                y1=0.23,
            ),
            _word(
                "42",
                x0=0.31,
                y0=0.20,
                x1=0.34,
                y1=0.23,
            ),
            _word(
                "King",
                x0=0.35,
                y0=0.20,
                x1=0.41,
                y1=0.23,
            ),
            _word(
                "Street",
                x0=0.42,
                y0=0.20,
                x1=0.50,
                y1=0.23,
            ),
            _word(
                "Birmingham",
                x0=0.31,
                y0=0.25,
                x1=0.45,
                y1=0.28,
            ),
            _word(
                "B1",
                x0=0.46,
                y0=0.25,
                x1=0.50,
                y1=0.28,
            ),
            _word(
                "1AA",
                x0=0.51,
                y0=0.25,
                x1=0.56,
                y1=0.28,
            ),
        ],
        render_required=False,
    )

    page = LayoutRepresentationBuilder().build_page(extraction)

    enriched = LabelValueRelationDetector().enrich_page(page)

    expected = [
        {
            "label": "Account holder:",
            "value": "Priya Raman",
        },
        {
            "label": "Address:",
            "value": ("42 King Street Birmingham B1 1AA"),
        },
    ]

    actual = [
        {
            "label": relation.label_text,
            "value": relation.value_text,
        }
        for relation in enriched.relations
    ]

    output = {
        "dataset": ("synthetic_internal_layout_relation_set"),
        "relation_count": len(enriched.relations),
        "expected_relation_count": len(expected),
        "exact_relation_match": (actual == expected),
        "relations": actual,
        "all_relation_bboxes_valid": all(
            relation.label_bbox.x1 > relation.label_bbox.x0
            and relation.label_bbox.y1 > relation.label_bbox.y0
            and relation.value_bbox.x1 > relation.value_bbox.x0
            and relation.value_bbox.y1 > relation.value_bbox.y0
            for relation in enriched.relations
        ),
        "scope_note": (
            "Controlled synthetic engineering validation "
            "of deterministic label/value relationships only."
        ),
    }

    print(
        json.dumps(
            output,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
