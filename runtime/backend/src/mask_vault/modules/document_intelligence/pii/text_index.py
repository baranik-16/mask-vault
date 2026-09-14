"""Character-offset indexing for coordinate-aware page text."""

from __future__ import annotations

from dataclasses import dataclass

from mask_vault.modules.document_intelligence.extraction.types import (
    ExtractedTextSpan,
    NormalizedBoundingBox,
    PageExtraction,
)


@dataclass(frozen=True, slots=True)
class IndexedTextSpan:
    """One normalized text span positioned in the reconstructed page string."""

    start: int
    end: int
    span: ExtractedTextSpan


@dataclass(frozen=True, slots=True)
class PageTextIndex:
    """Text and offset-to-coordinate map for one page."""

    page_number: int
    text: str
    spans: tuple[IndexedTextSpan, ...]

    @classmethod
    def from_page(cls, page: PageExtraction) -> "PageTextIndex":
        """Create stable reading-order text while retaining spatial provenance."""

        ordered = sorted(
            (span for span in page.text_spans if span.text.strip()),
            key=lambda span: (
                round(span.bbox.y0, 4),
                round(span.bbox.x0, 4),
                round(span.bbox.y1, 4),
                round(span.bbox.x1, 4),
            ),
        )

        pieces: list[str] = []
        indexed: list[IndexedTextSpan] = []
        cursor = 0
        for span in ordered:
            cleaned = " ".join(span.text.split())
            if not cleaned:
                continue
            if pieces:
                pieces.append(" ")
                cursor += 1
            start = cursor
            pieces.append(cleaned)
            cursor += len(cleaned)
            indexed.append(IndexedTextSpan(start=start, end=cursor, span=span))

        return cls(page_number=page.page_number, text="".join(pieces), spans=tuple(indexed))

    def bbox_for_range(self, start: int, end: int) -> NormalizedBoundingBox | None:
        """Return the union of source boxes overlapping a character range."""

        overlapping = [
            item.span.bbox
            for item in self.spans
            if item.end > start and item.start < end
        ]
        if not overlapping:
            return None
        return NormalizedBoundingBox(
            x0=min(box.x0 for box in overlapping),
            y0=min(box.y0 for box in overlapping),
            x1=max(box.x1 for box in overlapping),
            y1=max(box.y1 for box in overlapping),
        )
