"""Tests for safe image-page normalization."""

from io import BytesIO

from PIL import Image, ImageDraw

from mask_vault.modules.document_intelligence.extraction.image_processor import ImagePageNormalizer


def _image_bytes() -> bytes:
    image = Image.new("RGB", (800, 500), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((80, 80, 720, 420), outline="black", width=3)
    draw.text((120, 180), "Synthetic document sample", fill="black")
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    return buffer.getvalue()


def test_normalizer_outputs_decodable_png() -> None:
    result = ImagePageNormalizer().normalize(_image_bytes())

    assert result.content.startswith(b"\x89PNG")
    assert result.width == 800
    assert result.height == 500
    assert abs(result.applied_rotation_degrees) <= 5.0

    with Image.open(BytesIO(result.content)) as normalized:
        assert normalized.format == "PNG"
        assert normalized.mode == "RGB"
