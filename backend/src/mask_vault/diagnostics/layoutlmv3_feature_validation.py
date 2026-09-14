"""Controlled validation of aligned LayoutLMv3 token features."""

from __future__ import annotations

import json
from math import isfinite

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

    result = runtime.extract_token_features(
        image=image,
        page=page,
    )

    feature_dimensions = [len(item.feature_vector) for item in result.features]

    all_values_finite = all(
        isfinite(value) for item in result.features for value in item.feature_vector
    )

    feature_token_indices = [item.layout_token_index for item in result.features]

    expected_token_indices = [token.token_index for token in page.tokens]

    output = {
        "model_name": ("microsoft/layoutlmv3-base"),
        "layout_token_count": len(page.tokens),
        "feature_count": len(result.features),
        "hidden_size": result.hidden_size,
        "feature_dimensions": (feature_dimensions),
        "unmapped_layout_token_count": len(result.unmapped_layout_token_indices),
        "all_layout_tokens_have_features": (
            len(result.features) == len(page.tokens) and not (result.unmapped_layout_token_indices)
        ),
        "layout_token_mapping_exact": (feature_token_indices == expected_token_indices),
        "all_feature_dimensions_match": all(
            dimension == result.hidden_size for dimension in feature_dimensions
        ),
        "all_feature_values_finite": (all_values_finite),
        "subword_counts": [item.subword_count for item in result.features],
        "scope_note": (
            "Controlled local LayoutLMv3 feature "
            "extraction validation only. Learned "
            "representations are not entity "
            "classification predictions."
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
