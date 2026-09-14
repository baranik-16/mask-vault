"""Controlled validation of LayoutLMv3 textual token alignment."""

from __future__ import annotations

import json

from PIL import Image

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
from mask_vault.modules.document_intelligence.layout.layoutlmv3 import (
    LayoutLMv3Runtime,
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
        width=1000.0,
        height=1400.0,
        source_coordinate_unit="pixels",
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
        ],
        render_required=False,
    )

    page = LayoutRepresentationBuilder().build_page(extraction)

    image = Image.new(
        "RGB",
        (1000, 1400),
        "white",
    )

    runtime = LayoutLMv3Runtime(
        model_name=("microsoft/layoutlmv3-base"),
        max_length=128,
        device="cpu",
    )

    result = runtime.align_text_tokens(
        image=image,
        page=page,
    )

    first_subword_indices = [
        item.layout_token_index for item in result.alignments if item.is_first_subword
    ]

    output = {
        "model_name": ("microsoft/layoutlmv3-base"),
        "layout_token_count": len(page.tokens),
        "aligned_subword_count": len(result.alignments),
        "mapped_layout_token_count": len(result.mapped_layout_token_indices),
        "unmapped_layout_token_count": len(result.unmapped_layout_token_indices),
        "all_layout_tokens_mapped": (len(result.unmapped_layout_token_indices) == 0),
        "first_subword_layout_indices": (first_subword_indices),
        "expected_layout_indices": [token.token_index for token in page.tokens],
        "first_subword_mapping_exact": (
            first_subword_indices == [token.token_index for token in page.tokens]
        ),
        "scope_note": (
            "Controlled local tokenizer-alignment "
            "validation only. Visual patch positions "
            "are intentionally excluded from textual "
            "entity alignment."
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
