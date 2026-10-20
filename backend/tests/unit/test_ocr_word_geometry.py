"""Native PaddleOCR word geometry must never rely on guessed text widths."""

from __future__ import annotations

from io import BytesIO

import pytest
from PIL import Image

from mask_vault.modules.document_intelligence.extraction.types import (
    PageContentKind,
    PageExtraction,
    TextGranularity,
)
from mask_vault.modules.document_intelligence.ocr.paddle_engine import (
    PaddleOcrEngine,
    parse_paddle_prediction,
)
from mask_vault.modules.document_intelligence.pii.structured import (
    StructuredPatternDetector,
)
from mask_vault.modules.document_intelligence.pii.text_index import PageTextIndex
from mask_vault.modules.document_intelligence.pii.types import EntityType
from mask_vault.modules.redaction.engine import PermanentRedactionEngine
from mask_vault.modules.redaction.types import RedactionRegion


def poly(x0: int, x1: int) -> list[list[int]]:
    return [[x0, 30], [x1, 30], [x1, 55], [x0, 55]]


def prediction() -> dict:
    return {
        "rec_texts": ["Payment Reference: MV-PRIVATE-8821"],
        "rec_scores": [0.98],
        "rec_boxes": [[10, 28, 450, 58]],
        "text_word": [["Payment", " ", "Reference:", " ", "MV-PRIVATE-8821"]],
        "text_word_region": [[
            poly(11, 95), poly(95, 101), poly(102, 207),
            poly(207, 222), poly(225, 448)
        ]],
    }


def spans(payload: dict):
    return parse_paddle_prediction(payload, width=500, height=100, min_confidence=0.55)


def test_native_word_boxes_preserve_label_and_value_geometry() -> None:
    recognized = spans(prediction())
    assert [part.text for part in recognized] == [
        "Payment", "Reference:", "MV-PRIVATE-8821"
    ]
    assert all(part.granularity is TextGranularity.WORD for part in recognized)
    assert recognized[2].bbox.x0 == pytest.approx(225 / 500)
    assert recognized[0].bbox.x1 == pytest.approx(95 / 500)

    page = PageExtraction(
        page_number=1,
        width=500,
        height=100,
        source_coordinate_unit="pixels",
        content_kind=PageContentKind.IMAGE_ONLY,
        image_coverage_ratio=1.0,
        text_spans=recognized,
        render_required=True,
    )
    index = PageTextIndex.from_page(page)
    found = [
        item for item in StructuredPatternDetector().detect(index)
        if item.entity_type is EntityType.PAYMENT_REFERENCE
    ]
    assert len(found) == 1
    assert found[0].text == "MV-PRIVATE-8821"
    assert found[0].bbox == recognized[2].bbox

    image = Image.new("RGB", (500, 100), "white")
    raw = BytesIO()
    image.save(raw, format="PNG")
    image.close()
    sanitized = PermanentRedactionEngine(padding_ratio=0).redact(
        content=raw.getvalue(), media_type="image/png",
        regions=[RedactionRegion(page_number=1, bbox=found[0].bbox)],
    )
    with Image.open(BytesIO(sanitized.content)) as output:
        assert output.getpixel((250, 40)) == (0, 0, 0)
        assert output.getpixel((160, 40)) == (255, 255, 255)


def test_missing_word_boxes_fallback_to_whole_line() -> None:
    raw = prediction()
    raw.pop("text_word_region")
    result = spans(raw)
    assert len(result) == 1
    assert result[0].granularity is TextGranularity.LINE


@pytest.mark.parametrize("mutation", [
    lambda value: value["text_word"].__setitem__(0, ["wrong", "text"]),
    lambda value: value["text_word_region"][0].pop(),
    lambda value: value["text_word_region"][0][-1].__setitem__(0, [800, 30]),
])
def test_bad_alignment_never_creates_narrow_boxes(mutation) -> None:
    raw = prediction()
    mutation(raw)
    result = spans(raw)
    assert len(result) == 1
    assert result[0].granularity is TextGranularity.LINE


def test_character_tokens_are_grouped_using_verified_recognized_word_boundaries() -> None:
    raw = {
        "rec_texts": ["Payment Reference"],
        "rec_scores": [0.99],
        "rec_boxes": [[5, 28, 200, 58]],
        "text_word": [list("PaymentReference")],
        "text_word_region": [[poly(5 + i * 12, 15 + i * 12) for i in range(16)]],
    }
    result = spans(raw)
    assert [item.text for item in result] == ["Payment", "Reference"]
    assert all(item.granularity is TextGranularity.WORD for item in result)
    assert result[0].bbox.x1 < result[1].bbox.x0


def test_whole_word_tokens_without_explicit_space_boxes() -> None:
    raw = prediction()
    raw["text_word"] = [["Payment", "Reference:", "MV-PRIVATE-8821"]]
    raw["text_word_region"] = [[poly(11, 95), poly(102, 207), poly(225, 448)]]
    result = spans(raw)
    assert len(result) == 3
    assert result[-1].text == "MV-PRIVATE-8821"


def test_character_tokens_merge_into_complete_sensitive_value() -> None:
    raw = prediction()
    raw["text_word"] = [[
        "Payment", " ", "Reference", ":", " ",
        "MV", "-", "PRIVATE", "-", "8821",
    ]]
    raw["text_word_region"] = [[
        poly(11, 95), poly(95, 101), poly(102, 196), poly(196, 207),
        poly(207, 222), poly(225, 260), poly(260, 271), poly(271, 350),
        poly(350, 360), poly(360, 448),
    ]]
    result = spans(raw)
    assert [part.text for part in result] == [
        "Payment", "Reference:", "MV-PRIVATE-8821"
    ]
    assert result[-1].bbox.x0 == pytest.approx(225 / 500)


def test_no_text_payload_is_safe() -> None:
    assert spans({"rec_texts": [], "rec_scores": [], "rec_boxes": []}) == []


class FakePipeline:
    def __init__(self):
        self.calls = []

    def predict(self, image, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("return_word_box"):
            raise KeyError("text_word_region")
        return [{"res": {"rec_texts": [], "rec_scores": [], "rec_boxes": []}}]


def test_recognizer_handles_paddle_blank_image_word_box_error() -> None:
    pipeline = FakePipeline()
    engine = PaddleOcrEngine.__new__(PaddleOcrEngine)
    engine._min_confidence = 0.55
    engine._pipeline = pipeline
    image = Image.new("RGB", (32, 32), "white")
    raw = BytesIO()
    image.save(raw, format="PNG")
    result = engine.recognize(raw.getvalue())
    assert result == []
    assert pipeline.calls == [
        {"return_word_box": True}, {"return_word_box": False}
    ]

def test_paddle_native_tokens_omit_spaces_and_label_colon() -> None:
    """Paddle's real word tokenizer commonly omits separators entirely."""
    raw = prediction()
    raw["text_word"] = [["Payment", "Reference", "MV-PRIVATE-8821"]]
    raw["text_word_region"] = [[poly(11, 95), poly(102, 204), poly(225, 448)]]
    recognized = spans(raw)
    assert [part.text for part in recognized] == [
        "Payment", "Reference:", "MV-PRIVATE-8821"
    ]
    assert all(part.granularity is TextGranularity.WORD for part in recognized)
    assert recognized[-1].bbox.x0 == pytest.approx(225 / 500)

    page = PageExtraction(
        page_number=1,
        width=500,
        height=100,
        source_coordinate_unit="pixels",
        content_kind=PageContentKind.IMAGE_ONLY,
        image_coverage_ratio=1.0,
        text_spans=recognized,
        render_required=True,
    )
    matches = [
        item for item in StructuredPatternDetector().detect(PageTextIndex.from_page(page))
        if item.entity_type is EntityType.PAYMENT_REFERENCE
    ]
    assert len(matches) == 1
    assert matches[0].bbox == recognized[-1].bbox


def test_paddle_tokens_rejoin_punctuation_within_one_value() -> None:
    raw = prediction()
    raw["text_word"] = [[
        "Payment", "Reference", "MV", "PRIVATE", "8821"
    ]]
    raw["text_word_region"] = [[
        poly(11, 95), poly(102, 204), poly(225, 259),
        poly(270, 356), poly(365, 448),
    ]]
    recognized = spans(raw)
    assert [part.text for part in recognized] == [
        "Payment", "Reference:", "MV-PRIVATE-8821"
    ]
    assert recognized[-1].bbox.x0 == pytest.approx(225 / 500)
    assert recognized[-1].bbox.x1 == pytest.approx(448 / 500)


def test_paddle_tokens_rejoin_email_without_losing_punctuation() -> None:
    raw = {
        "rec_texts": ["Email alex.morgan@example.com"],
        "rec_scores": [0.99],
        "rec_boxes": [[10, 28, 450, 58]],
        "text_word": [["Email", "alex", "morgan", "example", "com"]],
        "text_word_region": [[
            poly(10, 90), poly(105, 155), poly(156, 237),
            poly(245, 355), poly(361, 445),
        ]],
    }
    recognized = spans(raw)
    assert [part.text for part in recognized] == [
        "Email", "alex.morgan@example.com"
    ]
    assert recognized[1].granularity is TextGranularity.WORD
    assert recognized[1].bbox.x0 == pytest.approx(105 / 500)


def test_unmatched_native_tokens_fail_closed_to_line_region() -> None:
    raw = prediction()
    raw["text_word"] = [["Payment", "Account", "MV-PRIVATE-8821"]]
    raw["text_word_region"] = [[poly(11, 95), poly(102, 204), poly(225, 448)]]
    recognized = spans(raw)
    assert len(recognized) == 1
    assert recognized[0].granularity is TextGranularity.LINE


def test_paddlex_json_rectangles_produce_value_only_boxes() -> None:
    """Real OCRResult.json exposes text_word_boxes, not text_word_region."""
    raw = prediction()
    raw.pop("text_word_region")
    raw["text_word"] = [["Payment", "Reference", "MV-PRIVATE-8821"]]
    raw["text_word_boxes"] = [[
        [11, 30, 95, 55],
        [102, 30, 204, 55],
        [225, 30, 448, 55],
    ]]
    recognized = spans(raw)
    assert [item.text for item in recognized] == [
        "Payment", "Reference:", "MV-PRIVATE-8821",
    ]
    assert all(item.granularity is TextGranularity.WORD for item in recognized)
    assert recognized[-1].bbox.x0 == pytest.approx(225 / 500)

    page = PageExtraction(
        page_number=1,
        width=500,
        height=100,
        source_coordinate_unit="pixels",
        content_kind=PageContentKind.IMAGE_ONLY,
        image_coverage_ratio=1.0,
        text_spans=recognized,
        render_required=True,
    )
    candidates = [
        item for item in StructuredPatternDetector().detect(PageTextIndex.from_page(page))
        if item.entity_type is EntityType.PAYMENT_REFERENCE
    ]
    assert len(candidates) == 1
    assert candidates[0].bbox == recognized[-1].bbox


def test_paddlex_json_character_rectangles_preserve_value_bounds() -> None:
    phrase = "Payment Reference: MV-PRIVATE-8821"
    tokens = list("PaymentReferenceMVPRIVATE8821")
    raw = {
        "rec_texts": [phrase],
        "rec_scores": [0.99],
        "rec_boxes": [[10, 25, 450, 60]],
        "text_word": [tokens],
        "text_word_boxes": [[
            [12 + index * 12, 30, 22 + index * 12, 55]
            for index in range(len(tokens))
        ]],
    }
    recognized = spans(raw)
    assert [item.text for item in recognized] == [
        "Payment", "Reference:", "MV-PRIVATE-8821",
    ]
    assert all(item.granularity is TextGranularity.WORD for item in recognized)
    assert recognized[1].bbox.x1 < recognized[2].bbox.x0


def test_invalid_serialized_word_rectangle_falls_back_to_line() -> None:
    raw = prediction()
    raw.pop("text_word_region")
    raw["text_word_boxes"] = [[
        [11, 30, 95, 55], [102, 30, 204, 55], [225, 30, 900, 55],
    ]]
    raw["text_word"] = [["Payment", "Reference", "MV-PRIVATE-8821"]]
    recognized = spans(raw)
    assert len(recognized) == 1
    assert recognized[0].granularity is TextGranularity.LINE


def test_absent_serialized_geometry_remains_line_level() -> None:
    raw = prediction()
    raw.pop("text_word_region")
    assert [item.granularity for item in spans(raw)] == [TextGranularity.LINE]


def test_thin_paddlex_word_boxes_inherit_full_parent_line_height() -> None:
    """A four-pixel PaddleX word strip must not leave the glyphs visible."""
    raw = {
        "rec_texts": ["Payment Reference: MV-PRIVATE-8821"],
        "rec_scores": [0.98],
        "rec_boxes": [[10, 28, 450, 58]],
        "text_word": [["Payment", "Reference", "MV-PRIVATE-8821"]],
        "text_word_boxes": [[
            [11, 39, 95, 43],
            [102, 39, 204, 43],
            [225, 39, 448, 43],
        ]],
    }
    recognized = spans(raw)
    assert [part.text for part in recognized] == [
        "Payment", "Reference:", "MV-PRIVATE-8821",
    ]
    assert all(part.granularity is TextGranularity.WORD for part in recognized)
    assert recognized[-1].bbox.x0 == pytest.approx(225 / 500)
    assert recognized[-1].bbox.x1 == pytest.approx(448 / 500)
    assert recognized[-1].bbox.y0 == pytest.approx(28 / 100)
    assert recognized[-1].bbox.y1 == pytest.approx(58 / 100)
    assert recognized[0].bbox.y0 == pytest.approx(28 / 100)

    page = PageExtraction(
        page_number=1,
        width=500,
        height=100,
        source_coordinate_unit="pixels",
        content_kind=PageContentKind.IMAGE_ONLY,
        image_coverage_ratio=1.0,
        text_spans=recognized,
        render_required=True,
    )
    matches = [
        item
        for item in StructuredPatternDetector().detect(PageTextIndex.from_page(page))
        if item.entity_type is EntityType.PAYMENT_REFERENCE
    ]
    assert len(matches) == 1
    assert matches[0].bbox == recognized[-1].bbox

    from PIL import ImageDraw

    source = Image.new("RGB", (500, 100), "white")
    draw = ImageDraw.Draw(source)
    draw.rectangle((11, 30, 204, 55), fill=(220, 0, 0))
    draw.rectangle((225, 30, 448, 55), fill=(0, 0, 220))
    payload = BytesIO()
    source.save(payload, format="PNG")
    source.close()

    sanitized = PermanentRedactionEngine(padding_ratio=0.0).redact(
        content=payload.getvalue(),
        media_type="image/png",
        regions=[RedactionRegion(page_number=1, bbox=matches[0].bbox)],
    )
    with Image.open(BytesIO(sanitized.content)) as output:
        for y in (30, 41, 54):
            assert output.getpixel((300, y)) == (0, 0, 0)
            assert output.getpixel((150, y)) == (220, 0, 0)


def test_parent_line_height_preserved_for_polygon_word_regions() -> None:
    """Polygon and serialized rectangle paths both use safe vertical extent."""
    raw = prediction()
    raw["text_word_region"] = [[
        poly(11, 95), poly(95, 101), poly(102, 207),
        poly(207, 222), poly(225, 448),
    ]]
    recognized = spans(raw)
    assert len(recognized) == 3
    assert all(item.bbox.y0 == pytest.approx(28 / 100) for item in recognized)
    assert all(item.bbox.y1 == pytest.approx(58 / 100) for item in recognized)
