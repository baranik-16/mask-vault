"""Deterministic spatial layout representation construction."""

from __future__ import annotations

from dataclasses import dataclass, field

from mask_vault.modules.document_intelligence.extraction.types import (
    ExtractedTextSpan,
    ExtractionManifest,
    NormalizedBoundingBox,
    PageExtraction,
)
from mask_vault.modules.document_intelligence.layout.types import (
    LayoutLine,
    LayoutManifest,
    LayoutPage,
    LayoutSpatialFeatures,
    LayoutToken,
)

_MIN_VERTICAL_OVERLAP_RATIO = 0.50
_CENTER_TOLERANCE_FACTOR = 0.60


@dataclass(frozen=True, slots=True)
class _IndexedSpan:
    """Original extraction span paired with its stable source index."""

    source_span_index: int
    span: ExtractedTextSpan


@dataclass(slots=True)
class _LineBucket:
    """Mutable grouping structure used only while constructing a page."""

    spans: list[_IndexedSpan] = field(default_factory=list)
    bbox: NormalizedBoundingBox | None = None

    def add(self, item: _IndexedSpan) -> None:
        self.spans.append(item)

        if self.bbox is None:
            self.bbox = item.span.bbox
            return

        self.bbox = _union_bbox(
            self.bbox,
            item.span.bbox,
        )


class LayoutRepresentationBuilder:
    """Build deterministic reading-order and line-level layout features."""

    def build_manifest(
        self,
        manifest: ExtractionManifest,
    ) -> LayoutManifest:
        """Convert a unified extraction manifest into layout pages."""

        return LayoutManifest(
            document_id=manifest.document_id,
            pages=[self.build_page(page) for page in manifest.pages],
        )

    def build_page(
        self,
        page: PageExtraction,
    ) -> LayoutPage:
        """Build stable line grouping and reading order for one page."""

        indexed_spans = [
            _IndexedSpan(
                source_span_index=index,
                span=span,
            )
            for index, span in enumerate(page.text_spans)
            if _is_usable_span(span)
        ]

        if not indexed_spans:
            return LayoutPage(
                page_number=page.page_number,
                width=page.width,
                height=page.height,
            )

        buckets = _group_into_lines(indexed_spans)

        buckets.sort(key=_line_sort_key)

        tokens: list[LayoutToken] = []
        lines: list[LayoutLine] = []

        reading_order = 0

        for line_index, bucket in enumerate(buckets):
            ordered_spans = sorted(
                bucket.spans,
                key=_span_horizontal_sort_key,
            )

            token_indices: list[int] = []
            line_text_parts: list[str] = []

            for item in ordered_spans:
                token_index = len(tokens)

                token = LayoutToken(
                    token_index=token_index,
                    source_span_index=(item.source_span_index),
                    reading_order=reading_order,
                    line_index=line_index,
                    text=item.span.text.strip(),
                    bbox=item.span.bbox,
                    spatial=_spatial_features(item.span.bbox),
                    confidence=(item.span.confidence),
                    source=item.span.source,
                    granularity=(item.span.granularity),
                )

                tokens.append(token)
                token_indices.append(token_index)
                line_text_parts.append(token.text)

                reading_order += 1

            if not token_indices:
                continue

            line_bbox = _bbox_for_tokens(
                tokens,
                token_indices,
            )

            lines.append(
                LayoutLine(
                    line_index=line_index,
                    text=" ".join(line_text_parts),
                    bbox=line_bbox,
                    token_indices=(token_indices),
                    reading_order_start=(tokens[token_indices[0]].reading_order),
                    reading_order_end=(tokens[token_indices[-1]].reading_order),
                )
            )

        return LayoutPage(
            page_number=page.page_number,
            width=page.width,
            height=page.height,
            tokens=tokens,
            lines=lines,
        )


def _group_into_lines(
    spans: list[_IndexedSpan],
) -> list[_LineBucket]:
    ordered = sorted(
        spans,
        key=_span_vertical_sort_key,
    )

    buckets: list[_LineBucket] = []

    for item in ordered:
        best_bucket: _LineBucket | None = None
        best_distance: float | None = None

        for bucket in buckets:
            if bucket.bbox is None:
                continue

            if not _same_visual_line(
                item.span.bbox,
                bucket.bbox,
            ):
                continue

            distance = abs(_center_y(item.span.bbox) - _center_y(bucket.bbox))

            if best_distance is None or distance < best_distance:
                best_bucket = bucket
                best_distance = distance

        if best_bucket is None:
            bucket = _LineBucket()
            bucket.add(item)
            buckets.append(bucket)
        else:
            best_bucket.add(item)

    return buckets


def _same_visual_line(
    first: NormalizedBoundingBox,
    second: NormalizedBoundingBox,
) -> bool:
    first_height = first.y1 - first.y0
    second_height = second.y1 - second.y0

    if first_height <= 0.0 or second_height <= 0.0:
        return False

    overlap = max(
        0.0,
        min(first.y1, second.y1) - max(first.y0, second.y0),
    )

    overlap_ratio = overlap / min(
        first_height,
        second_height,
    )

    if overlap_ratio >= _MIN_VERTICAL_OVERLAP_RATIO:
        return True

    center_distance = abs(_center_y(first) - _center_y(second))

    tolerance = (
        max(
            first_height,
            second_height,
        )
        * _CENTER_TOLERANCE_FACTOR
    )

    return center_distance <= tolerance


def _spatial_features(
    bbox: NormalizedBoundingBox,
) -> LayoutSpatialFeatures:
    width = bbox.x1 - bbox.x0
    height = bbox.y1 - bbox.y0

    area = width * height

    aspect_ratio = width / height if height > 0.0 else 0.0

    return LayoutSpatialFeatures(
        width=width,
        height=height,
        center_x=(bbox.x0 + bbox.x1) / 2.0,
        center_y=(bbox.y0 + bbox.y1) / 2.0,
        area=area,
        aspect_ratio=aspect_ratio,
    )


def _is_usable_span(
    span: ExtractedTextSpan,
) -> bool:
    if not span.text.strip():
        return False

    return span.bbox.x1 > span.bbox.x0 and span.bbox.y1 > span.bbox.y0


def _span_vertical_sort_key(
    item: _IndexedSpan,
) -> tuple[float, float, int]:
    return (
        item.span.bbox.y0,
        item.span.bbox.x0,
        item.source_span_index,
    )


def _span_horizontal_sort_key(
    item: _IndexedSpan,
) -> tuple[float, float, int]:
    return (
        item.span.bbox.x0,
        item.span.bbox.y0,
        item.source_span_index,
    )


def _line_sort_key(
    bucket: _LineBucket,
) -> tuple[float, float]:
    if bucket.bbox is None:
        return (1.0, 1.0)

    return (
        bucket.bbox.y0,
        bucket.bbox.x0,
    )


def _center_y(
    bbox: NormalizedBoundingBox,
) -> float:
    return (bbox.y0 + bbox.y1) / 2.0


def _bbox_for_tokens(
    tokens: list[LayoutToken],
    indices: list[int],
) -> NormalizedBoundingBox:
    first = tokens[indices[0]].bbox
    combined = first

    for index in indices[1:]:
        combined = _union_bbox(
            combined,
            tokens[index].bbox,
        )

    return combined


def _union_bbox(
    first: NormalizedBoundingBox,
    second: NormalizedBoundingBox,
) -> NormalizedBoundingBox:
    return NormalizedBoundingBox(
        x0=min(
            first.x0,
            second.x0,
        ),
        y0=min(
            first.y0,
            second.y0,
        ),
        x1=max(
            first.x1,
            second.x1,
        ),
        y1=max(
            first.y1,
            second.y1,
        ),
    )
