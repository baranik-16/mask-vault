"""Controlled validation of deterministic layout representation."""

from __future__ import annotations

import json
from time import perf_counter
from uuid import UUID

from mask_vault.modules.document_intelligence.extraction.types import (
    ExtractedTextSpan,
    ExtractionManifest,
    NormalizedBoundingBox,
    PageContentKind,
    PageExtraction,
    TextGranularity,
    TextSource,
)
from mask_vault.modules.document_intelligence.layout.builder import (
    LayoutRepresentationBuilder,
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
    manifest = ExtractionManifest(
        document_id=UUID("11111111-1111-1111-1111-111111111111"),
        media_type="application/pdf",
        pages=[
            PageExtraction(
                page_number=1,
                width=595.0,
                height=842.0,
                source_coordinate_unit="points",
                content_kind=(PageContentKind.NATIVE_TEXT),
                image_coverage_ratio=0.0,
                text_spans=[
                    _word(
                        "Raman",
                        x0=0.40,
                        y0=0.10,
                        x1=0.48,
                        y1=0.13,
                    ),
                    _word(
                        "Account",
                        x0=0.10,
                        y0=0.10,
                        x1=0.20,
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
                        "holder:",
                        x0=0.21,
                        y0=0.10,
                        x1=0.29,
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
        ],
    )

    expected_reading_order = [
        "Account",
        "holder:",
        "Priya",
        "Raman",
        "Address:",
        "42",
        "King",
        "Street",
        "Birmingham",
        "B1",
        "1AA",
    ]

    expected_lines = [
        "Account holder: Priya Raman",
        "Address: 42 King Street",
        "Birmingham B1 1AA",
    ]

    started = perf_counter()

    result = LayoutRepresentationBuilder().build_manifest(manifest)

    elapsed_ms = round(
        (perf_counter() - started) * 1000,
        3,
    )

    page = result.pages[0]

    actual_reading_order = [token.text for token in page.tokens]

    actual_lines = [line.text for line in page.lines]

    output = {
        "dataset": ("synthetic_internal_layout_representation_set"),
        "page_count": len(result.pages),
        "token_count": len(page.tokens),
        "line_count": len(page.lines),
        "reading_order_match": (actual_reading_order == expected_reading_order),
        "line_grouping_match": (actual_lines == expected_lines),
        "all_spatial_features_valid": all(
            token.spatial.width > 0.0 and token.spatial.height > 0.0 and token.spatial.area > 0.0
            for token in page.tokens
        ),
        "reading_order": actual_reading_order,
        "lines": actual_lines,
        "elapsed_ms": elapsed_ms,
        "scope_note": (
            "Controlled synthetic engineering validation of deterministic layout construction only."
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
