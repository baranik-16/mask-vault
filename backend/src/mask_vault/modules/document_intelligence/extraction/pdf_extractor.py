"""Native PDF inspection, coordinate extraction, and OCR-page rendering."""

from __future__ import annotations

from dataclasses import dataclass

import pymupdf

from mask_vault.modules.document_intelligence.extraction.types import (
    ExtractedTextSpan,
    NormalizedBoundingBox,
    PageContentKind,
    PageExtraction,
    TextGranularity,
    TextSource,
)


@dataclass(frozen=True, slots=True)
class RenderedPage:
    """Rendered PNG for a page that requires OCR or visual processing."""

    page_number: int
    content: bytes


@dataclass(frozen=True, slots=True)
class PdfExtractionResult:
    """Coordinate-aware native extraction and only the renders needed downstream."""

    pages: list[PageExtraction]
    rendered_pages: list[RenderedPage]


class PdfCoordinateExtractor:
    """Extract native words and identify pages that require raster processing."""

    def __init__(
        self,
        *,
        render_dpi: int = 150,
        mixed_content_image_ratio: float = 0.20,
    ) -> None:
        self._render_dpi = render_dpi
        self._mixed_content_image_ratio = mixed_content_image_ratio

    def extract(self, content: bytes) -> PdfExtractionResult:
        document = pymupdf.open(stream=content, filetype="pdf")
        pages: list[PageExtraction] = []
        rendered: list[RenderedPage] = []

        try:
            for index in range(document.page_count):
                page = document.load_page(index)
                page_number = index + 1
                width = float(page.rect.width)
                height = float(page.rect.height)
                spans = self._extract_words(page, width=width, height=height)
                image_ratio = self._largest_image_coverage(page)
                content_kind = self._classify_page(
                    has_native_text=bool(spans),
                    image_coverage_ratio=image_ratio,
                )
                render_required = content_kind is not PageContentKind.NATIVE_TEXT

                pages.append(
                    PageExtraction(
                        page_number=page_number,
                        width=width,
                        height=height,
                        source_coordinate_unit="pdf_points",
                        content_kind=content_kind,
                        image_coverage_ratio=image_ratio,
                        text_spans=spans,
                        render_required=render_required,
                    )
                )

                if render_required:
                    scale = self._render_dpi / 72.0
                    pixmap = page.get_pixmap(
                        matrix=pymupdf.Matrix(scale, scale),
                        alpha=False,
                    )
                    rendered.append(
                        RenderedPage(
                            page_number=page_number,
                            content=pixmap.tobytes("png"),
                        )
                    )
        finally:
            document.close()

        return PdfExtractionResult(pages=pages, rendered_pages=rendered)

    @staticmethod
    def _extract_words(
        page: pymupdf.Page,
        *,
        width: float,
        height: float,
    ) -> list[ExtractedTextSpan]:
        output: list[ExtractedTextSpan] = []
        for item in page.get_text("words", sort=True):
            x0, y0, x1, y1, raw_text = item[:5]
            text = str(raw_text).strip()
            if not text:
                continue
            output.append(
                ExtractedTextSpan(
                    text=text,
                    bbox=NormalizedBoundingBox(
                        x0=_clamp(float(x0) / width),
                        y0=_clamp(float(y0) / height),
                        x1=_clamp(float(x1) / width),
                        y1=_clamp(float(y1) / height),
                    ),
                    confidence=1.0,
                    source=TextSource.NATIVE_PDF,
                    granularity=TextGranularity.WORD,
                )
            )
        return output

    @staticmethod
    def _largest_image_coverage(page: pymupdf.Page) -> float:
        page_area = max(float(page.rect.width * page.rect.height), 1.0)
        largest = 0.0
        for image in page.get_images(full=True):
            xref = int(image[0])
            try:
                rectangles = page.get_image_rects(xref)
            except (RuntimeError, ValueError):
                continue
            for rectangle in rectangles:
                area = max(float(rectangle.width * rectangle.height), 0.0)
                largest = max(largest, area / page_area)
        return _clamp(largest)

    def _classify_page(
        self,
        *,
        has_native_text: bool,
        image_coverage_ratio: float,
    ) -> PageContentKind:
        if not has_native_text:
            return PageContentKind.IMAGE_ONLY
        if image_coverage_ratio >= self._mixed_content_image_ratio:
            return PageContentKind.MIXED_CONTENT
        return PageContentKind.NATIVE_TEXT


def _clamp(value: float) -> float:
    return min(max(value, 0.0), 1.0)
