"""Controlled local LayoutLMv3 runtime validation."""

from __future__ import annotations

import json
from time import perf_counter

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

    layout_page = LayoutRepresentationBuilder().build_page(extraction)

    image = Image.new(
        "RGB",
        (1000, 1400),
        "white",
    )

    started = perf_counter()

    runtime = LayoutLMv3Runtime(
        model_name=("microsoft/layoutlmv3-base"),
        max_length=128,
        device="cpu",
    )

    summary = runtime.encode(
        image=image,
        page=layout_page,
    )

    elapsed_ms = round((perf_counter() - started) * 1000)

    output = {
        "model_name": summary.model_name,
        "device": summary.device,
        "source_unit_count": (summary.source_unit_count),
        "encoded_token_count": (summary.encoded_token_count),
        "hidden_sequence_length": (summary.hidden_sequence_length),
        "hidden_size": (summary.hidden_size),
        "bbox_min": summary.bbox_min,
        "bbox_max": summary.bbox_max,
        "pixel_values_shape": list(summary.pixel_values_shape),
        "coordinate_range_valid": (summary.bbox_min >= 0 and summary.bbox_max <= 1000),
        "encoder_output_valid": (summary.hidden_sequence_length > 0 and summary.hidden_size > 0),
        "elapsed_ms": elapsed_ms,
        "scope_note": (
            "Controlled synthetic local encoder "
            "runtime validation only. The base "
            "LayoutLMv3 model is not being treated "
            "as an entity classifier."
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
