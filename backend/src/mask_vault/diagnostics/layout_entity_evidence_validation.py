"""Controlled validation of layout-derived entity evidence."""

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
from mask_vault.modules.document_intelligence.layout.entity_evidence import (
    LayoutEntityEvidenceDetector,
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
                "Employer:",
                x0=0.10,
                y0=0.20,
                x1=0.22,
                y1=0.23,
            ),
            _word(
                "Acme",
                x0=0.31,
                y0=0.20,
                x1=0.38,
                y1=0.23,
            ),
            _word(
                "Solutions",
                x0=0.39,
                y0=0.20,
                x1=0.50,
                y1=0.23,
            ),
            _word(
                "Ltd",
                x0=0.51,
                y0=0.20,
                x1=0.55,
                y1=0.23,
            ),
            _word(
                "Address:",
                x0=0.10,
                y0=0.30,
                x1=0.20,
                y1=0.33,
            ),
            _word(
                "42",
                x0=0.31,
                y0=0.30,
                x1=0.34,
                y1=0.33,
            ),
            _word(
                "King",
                x0=0.35,
                y0=0.30,
                x1=0.41,
                y1=0.33,
            ),
            _word(
                "Street",
                x0=0.42,
                y0=0.30,
                x1=0.50,
                y1=0.33,
            ),
            _word(
                "Birmingham",
                x0=0.31,
                y0=0.35,
                x1=0.45,
                y1=0.38,
            ),
            _word(
                "B1",
                x0=0.46,
                y0=0.35,
                x1=0.50,
                y1=0.38,
            ),
            _word(
                "1AA",
                x0=0.51,
                y0=0.35,
                x1=0.56,
                y1=0.38,
            ),
        ],
        render_required=False,
    )

    layout = LayoutRepresentationBuilder().build_page(extraction)

    layout = LabelValueRelationDetector().enrich_page(layout)

    candidates = LayoutEntityEvidenceDetector().detect(
        extraction,
        layout,
    )

    actual = [
        {
            "entity_type": (candidate.entity_type.value),
            "text": candidate.text,
            "source": (candidate.sources[0].value),
        }
        for candidate in candidates
    ]

    expected = [
        {
            "entity_type": "person_name",
            "text": "Priya Raman",
            "source": "layout_relation",
        },
        {
            "entity_type": "organization",
            "text": "Acme Solutions Ltd",
            "source": "layout_relation",
        },
        {
            "entity_type": "address",
            "text": ("42 King Street Birmingham B1 1AA"),
            "source": "layout_relation",
        },
    ]

    output = {
        "dataset": ("synthetic_internal_layout_entity_evidence_set"),
        "relation_count": len(layout.relations),
        "candidate_count": len(candidates),
        "expected_candidate_count": len(expected),
        "exact_candidate_match": (actual == expected),
        "all_offsets_valid": all(
            candidate.start >= 0 and candidate.end > candidate.start for candidate in candidates
        ),
        "all_bboxes_valid": all(
            candidate.bbox.x1 > candidate.bbox.x0 and candidate.bbox.y1 > candidate.bbox.y0
            for candidate in candidates
        ),
        "candidates": actual,
        "scope_note": (
            "Controlled synthetic engineering validation "
            "of deterministic layout-derived entity "
            "evidence only."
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
