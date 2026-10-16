"""Operational validation for the trained Mask-Vault contextual PII model."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

from mask_vault.modules.document_intelligence.extraction.types import (
    ExtractedTextSpan,
    NormalizedBoundingBox,
    PageContentKind,
    PageExtraction,
    TextGranularity,
    TextSource,
)
from mask_vault.modules.document_intelligence.pii.custom_contextual_model import (
    CustomContextualPiiDetector,
)
from mask_vault.modules.document_intelligence.pii.text_index import PageTextIndex
from mask_vault.modules.document_intelligence.pii.types import (
    DetectorSource,
)

CHECKPOINT_PATH = Path(
    "data/contextual_pii/processed/model_runs/"
    "contextual_pii_v1_cpu_seed42/best.pt"
)

VOCABULARY_PATH = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_v1_vocab_freq1.json"
)


def _build_page() -> PageTextIndex:
    page = PageExtraction(
        render_required=False,
        page_number=1,
        width=1000.0,
        height=1400.0,
        source_coordinate_unit="points",
        content_kind=PageContentKind.NATIVE_TEXT,
        image_coverage_ratio=0.0,
        text_spans=[
            ExtractedTextSpan(
                granularity=TextGranularity.WORD,
                text="Barack Obama visited London",
                bbox=NormalizedBoundingBox(
                    x0=0.10,
                    y0=0.10,
                    x1=0.40,
                    y1=0.13,
                ),
                confidence=1.0,
                source=TextSource.NATIVE_PDF,
            ),
            ExtractedTextSpan(
                granularity=TextGranularity.WORD,
                text="Microsoft opened an office in Paris",
                bbox=NormalizedBoundingBox(
                    x0=0.10,
                    y0=0.18,
                    x1=0.46,
                    y1=0.21,
                ),
                confidence=1.0,
                source=TextSource.NATIVE_PDF,
            ),
            ExtractedTextSpan(
                granularity=TextGranularity.WORD,
                text="Satya Nadella spoke in Seattle",
                bbox=NormalizedBoundingBox(
                    x0=0.10,
                    y0=0.26,
                    x1=0.41,
                    y1=0.29,
                ),
                confidence=1.0,
                source=TextSource.NATIVE_PDF,
            ),
        ],
    )

    return PageTextIndex.from_page(
        page
    )


def main() -> None:
    index = _build_page()

    detector = CustomContextualPiiDetector(
        checkpoint_path=CHECKPOINT_PATH,
        vocabulary_path=VOCABULARY_PATH,
        evidence_score=0.75,
    )

    cold_started = perf_counter()
    cold_detections = detector.detect(
        index
    )
    cold_ms = (
        perf_counter()
        - cold_started
    ) * 1000

    warm_started = perf_counter()
    warm_detections = detector.detect(
        index
    )
    warm_ms = (
        perf_counter()
        - warm_started
    ) * 1000

    serialized = []

    offsets_valid = True
    bboxes_valid = True
    sources_valid = True

    for item in warm_detections:
        extracted = index.text[
            item.start:
            item.end
        ]

        if extracted != item.text:
            offsets_valid = False

        if not (
            0.0 <= item.bbox.x0 <= item.bbox.x1 <= 1.0
            and 0.0 <= item.bbox.y0 <= item.bbox.y1 <= 1.0
        ):
            bboxes_valid = False

        if (
            DetectorSource.CUSTOM_CONTEXTUAL_MODEL
            not in item.sources
        ):
            sources_valid = False

        serialized.append(
            {
                "entity_type": item.entity_type.value,
                "text": item.text,
                "start": item.start,
                "end": item.end,
                "confidence": item.confidence,
                "sources": [
                    source.value
                    for source in item.sources
                ],
                "bbox": {
                    "x0": item.bbox.x0,
                    "y0": item.bbox.y0,
                    "x1": item.bbox.x1,
                    "y1": item.bbox.y1,
                },
            }
        )

    result = {
        "checkpoint_exists": CHECKPOINT_PATH.is_file(),
        "vocabulary_exists": VOCABULARY_PATH.is_file(),
        "page_text": index.text,
        "cold_detection_count": len(
            cold_detections
        ),
        "warm_detection_count": len(
            warm_detections
        ),
        "cold_inference_ms": round(
            cold_ms,
            3,
        ),
        "warm_inference_ms": round(
            warm_ms,
            3,
        ),
        "offsets_valid": offsets_valid,
        "bboxes_valid": bboxes_valid,
        "sources_valid": sources_valid,
        "detections": serialized,
    }

    print(
        json.dumps(
            result,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()