"""Tests for LayoutLMv3 coordinate preprocessing."""

from mask_vault.modules.document_intelligence.extraction.types import (
    NormalizedBoundingBox,
)
from mask_vault.modules.document_intelligence.layout.layoutlmv3 import (
    normalize_bbox_for_layoutlmv3,
)


def test_converts_normalized_bbox_to_model_scale() -> None:
    bbox = NormalizedBoundingBox(
        x0=0.10,
        y0=0.20,
        x1=0.75,
        y1=0.90,
    )

    result = normalize_bbox_for_layoutlmv3(bbox)

    assert result == (
        100,
        200,
        750,
        900,
    )


def test_preserves_full_page_bounds() -> None:
    bbox = NormalizedBoundingBox(
        x0=0.0,
        y0=0.0,
        x1=1.0,
        y1=1.0,
    )

    result = normalize_bbox_for_layoutlmv3(bbox)

    assert result == (
        0,
        0,
        1000,
        1000,
    )
