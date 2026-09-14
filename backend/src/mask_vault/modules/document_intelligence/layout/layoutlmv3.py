"""Local LayoutLMv3 preprocessing and encoder runtime."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from PIL import Image
from transformers import (
    LayoutLMv3ImageProcessor,
    LayoutLMv3Model,
    LayoutLMv3Processor,
    LayoutLMv3TokenizerFast,
)

from mask_vault.modules.document_intelligence.extraction.types import (
    NormalizedBoundingBox,
)
from mask_vault.modules.document_intelligence.layout.alignment import (
    LayoutLMv3AlignmentResult,
    build_layoutlmv3_alignment,
)
from mask_vault.modules.document_intelligence.layout.features import (
    LayoutTokenFeatureBatch,
    pool_layout_token_features,
)
from mask_vault.modules.document_intelligence.layout.types import (
    LayoutPage,
)

_LAYOUT_SCALE = 1000


@dataclass(frozen=True, slots=True)
class LayoutLMv3PageInput:
    """Pretokenized document units supplied to LayoutLMv3."""

    words: tuple[str, ...]
    boxes: tuple[
        tuple[int, int, int, int],
        ...,
    ]
    layout_token_indices: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class LayoutLMv3RuntimeSummary:
    """Non-sensitive runtime information returned by an encoder smoke run."""

    model_name: str
    device: str
    source_unit_count: int
    encoded_token_count: int
    hidden_sequence_length: int
    hidden_size: int
    bbox_min: int
    bbox_max: int
    pixel_values_shape: tuple[int, ...]


def normalize_bbox_for_layoutlmv3(
    bbox: NormalizedBoundingBox,
) -> tuple[int, int, int, int]:
    """Convert Mask-Vault 0..1 coordinates to LayoutLMv3 0..1000."""

    if bbox.x1 < bbox.x0 or bbox.y1 < bbox.y0:
        raise ValueError("Bounding box coordinates are not ordered.")

    return (
        _scale_coordinate(bbox.x0),
        _scale_coordinate(bbox.y0),
        _scale_coordinate(bbox.x1),
        _scale_coordinate(bbox.y1),
    )


def prepare_layoutlmv3_page(
    page: LayoutPage,
) -> LayoutLMv3PageInput:
    """Prepare reading-ordered text units and boxes for LayoutLMv3."""

    ordered_tokens = sorted(
        (token for token in page.tokens if token.text.strip()),
        key=lambda token: (
            token.reading_order,
            token.token_index,
        ),
    )

    words: list[str] = []
    boxes: list[tuple[int, int, int, int]] = []
    token_indices: list[int] = []

    for token in ordered_tokens:
        words.append(" ".join(token.text.split()))

        boxes.append(normalize_bbox_for_layoutlmv3(token.bbox))

        token_indices.append(token.token_index)

    return LayoutLMv3PageInput(
        words=tuple(words),
        boxes=tuple(boxes),
        layout_token_indices=tuple(token_indices),
    )


class LayoutLMv3Runtime:
    """Run the LayoutLMv3 base encoder entirely on the local machine."""

    def __init__(
        self,
        *,
        model_name: str,
        max_length: int = 512,
        device: str = "cpu",
    ) -> None:
        if max_length < 32 or max_length > 512:
            raise ValueError("LayoutLMv3 max_length must be between 32 and 512.")

        self._model_name = model_name
        self._max_length = max_length
        self._device = device

        image_processor = LayoutLMv3ImageProcessor.from_pretrained(
            model_name,
            apply_ocr=False,
        )

        tokenizer = LayoutLMv3TokenizerFast.from_pretrained(model_name)

        self._processor: Any = LayoutLMv3Processor(  # type: ignore[no-untyped-call]
            image_processor=image_processor,
            tokenizer=tokenizer,
        )

        self._model: Any = LayoutLMv3Model.from_pretrained(model_name)

        self._model.to(device)
        self._model.eval()

    def extract_token_features(
        self,
        *,
        image: Image.Image,
        page: LayoutPage,
    ) -> LayoutTokenFeatureBatch:
        """Return one aligned learned feature vector per layout token."""

        prepared = prepare_layoutlmv3_page(page)

        if not prepared.words:
            raise ValueError("Layout page contains no text units.")

        encoding: Any = self._processor(
            images=image.convert("RGB"),
            text=list(prepared.words),
            boxes=[list(box) for box in prepared.boxes],
            truncation=True,
            padding="max_length",
            max_length=self._max_length,
            return_tensors="pt",
        )

        word_ids_callable: Any = encoding.word_ids

        raw_word_ids: list[int | None] = word_ids_callable(batch_index=0)

        attention_tensor: Any = encoding["attention_mask"][0]

        attention_mask = [int(value) for value in attention_tensor.tolist()]

        alignment = build_layoutlmv3_alignment(
            word_ids=raw_word_ids,
            attention_mask=attention_mask,
            layout_token_indices=(prepared.layout_token_indices),
        )

        model_inputs: dict[str, Any] = {
            key: value.to(self._device) for key, value in encoding.items()
        }

        with torch.no_grad():
            output: Any = self._model(**model_inputs)

        hidden_state: Any = output.last_hidden_state[0]

        return pool_layout_token_features(
            hidden_state=hidden_state,
            alignment=alignment,
        )

    def encode(
        self,
        *,
        image: Image.Image,
        page: LayoutPage,
    ) -> LayoutLMv3RuntimeSummary:
        """Execute one local LayoutLMv3 encoder pass."""

        prepared = prepare_layoutlmv3_page(page)

        if not prepared.words:
            raise ValueError("Layout page contains no text units.")

        encoding: Any = self._processor(
            images=image.convert("RGB"),
            text=list(prepared.words),
            boxes=[list(box) for box in prepared.boxes],
            truncation=True,
            padding="max_length",
            max_length=self._max_length,
            return_tensors="pt",
        )

        model_inputs: dict[str, Any] = {
            key: value.to(self._device) for key, value in encoding.items()
        }

        with torch.no_grad():
            output: Any = self._model(**model_inputs)

        hidden_state: Any = output.last_hidden_state

        encoded_token_count = int(encoding["attention_mask"][0].sum().item())

        box_values = [coordinate for box in prepared.boxes for coordinate in box]

        return LayoutLMv3RuntimeSummary(
            model_name=self._model_name,
            device=self._device,
            source_unit_count=len(prepared.words),
            encoded_token_count=(encoded_token_count),
            hidden_sequence_length=int(hidden_state.shape[1]),
            hidden_size=int(hidden_state.shape[2]),
            bbox_min=min(box_values),
            bbox_max=max(box_values),
            pixel_values_shape=tuple(int(value) for value in encoding["pixel_values"].shape),
        )

    def align_text_tokens(
        self,
        *,
        image: Image.Image,
        page: LayoutPage,
    ) -> LayoutLMv3AlignmentResult:
        """Map LayoutLMv3 textual subwords back to layout-token indices."""

        prepared = prepare_layoutlmv3_page(page)

        if not prepared.words:
            raise ValueError("Layout page contains no text units.")

        encoding: Any = self._processor(
            images=image.convert("RGB"),
            text=list(prepared.words),
            boxes=[list(box) for box in prepared.boxes],
            truncation=True,
            padding="max_length",
            max_length=self._max_length,
            return_tensors="pt",
        )

        word_ids_callable: Any = encoding.word_ids

        raw_word_ids: list[int | None] = word_ids_callable(batch_index=0)

        attention_tensor: Any = encoding["attention_mask"][0]

        attention_mask = [int(value) for value in attention_tensor.tolist()]

        return build_layoutlmv3_alignment(
            word_ids=raw_word_ids,
            attention_mask=attention_mask,
            layout_token_indices=(prepared.layout_token_indices),
        )


def _scale_coordinate(
    value: float,
) -> int:
    scaled = round(value * _LAYOUT_SCALE)

    return max(
        0,
        min(
            _LAYOUT_SCALE,
            int(scaled),
        ),
    )
