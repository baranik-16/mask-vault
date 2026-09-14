"""Deterministic label/value relationship detection."""

from __future__ import annotations

import re

from mask_vault.modules.document_intelligence.extraction.types import (
    NormalizedBoundingBox,
)
from mask_vault.modules.document_intelligence.layout.types import (
    LayoutLine,
    LayoutPage,
    LayoutRelation,
    LayoutRelationType,
    LayoutToken,
)

_MAX_LABEL_TOKENS = 6
_MAX_CONTINUATION_LINES = 2

_MAX_CONTINUATION_VERTICAL_GAP = 0.055
_MAX_VALUE_ALIGNMENT_DELTA = 0.055
_MIN_CONTINUATION_INDENT = 0.05

_RELATION_EVIDENCE_SCORE = 0.92

_LABEL_TEXT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9 &'()/.+-]{0,79}:$")


class LabelValueRelationDetector:
    """Detect label/value relationships from page geometry."""

    def detect(
        self,
        page: LayoutPage,
    ) -> list[LayoutRelation]:
        """Return deterministic label/value relations for one page."""

        relations: list[LayoutRelation] = []

        ordered_lines = sorted(
            page.lines,
            key=lambda line: line.line_index,
        )

        for line_position, line in enumerate(ordered_lines):
            split = _split_label_and_value(
                page,
                line,
            )

            if split is None:
                continue

            label_indices, value_indices = split

            label_tokens = [page.tokens[index] for index in label_indices]

            if not label_tokens:
                continue

            label_text = _join_tokens(label_tokens)

            if not _valid_label_text(label_text):
                continue

            value_line_indices: list[int] = []
            all_value_indices = list(value_indices)

            if value_indices:
                value_line_indices.append(line.line_index)

                value_x0 = min(page.tokens[index].bbox.x0 for index in value_indices)

                continuation_indices = _find_continuation_tokens(
                    page=page,
                    ordered_lines=ordered_lines,
                    current_position=line_position,
                    value_x0=value_x0,
                )

                for (
                    continuation_line_index,
                    token_indices,
                ) in continuation_indices:
                    value_line_indices.append(continuation_line_index)
                    all_value_indices.extend(token_indices)

            else:
                following = _find_value_below_label(
                    page=page,
                    ordered_lines=ordered_lines,
                    current_position=line_position,
                    label_tokens=label_tokens,
                )

                if following is None:
                    continue

                (
                    value_line_indices,
                    all_value_indices,
                ) = following

            if not all_value_indices:
                continue

            all_value_tokens = [page.tokens[index] for index in all_value_indices]

            value_text = _join_tokens(all_value_tokens)

            if not value_text:
                continue

            relation = LayoutRelation(
                relation_index=len(relations),
                relation_type=(LayoutRelationType.LABEL_VALUE),
                label_line_index=(line.line_index),
                value_line_indices=(value_line_indices),
                label_token_indices=(label_indices),
                value_token_indices=(all_value_indices),
                label_text=label_text,
                value_text=value_text,
                label_bbox=_union_token_bboxes(label_tokens),
                value_bbox=_union_token_bboxes(all_value_tokens),
                evidence_score=(_RELATION_EVIDENCE_SCORE),
            )

            relations.append(relation)

        return relations

    def enrich_page(
        self,
        page: LayoutPage,
    ) -> LayoutPage:
        """Return the page with deterministic relations attached."""

        return page.model_copy(
            update={
                "relations": self.detect(page),
            }
        )


def _split_label_and_value(
    page: LayoutPage,
    line: LayoutLine,
) -> tuple[list[int], list[int]] | None:
    token_indices = line.token_indices

    if not token_indices:
        return None

    colon_position: int | None = None

    for position, token_index in enumerate(token_indices[:_MAX_LABEL_TOKENS]):
        token = page.tokens[token_index]

        if token.text.rstrip().endswith(":"):
            colon_position = position
            break

    if colon_position is None:
        return None

    label_indices = token_indices[: colon_position + 1]

    value_indices = token_indices[colon_position + 1 :]

    return (
        list(label_indices),
        list(value_indices),
    )


def _find_continuation_tokens(
    *,
    page: LayoutPage,
    ordered_lines: list[LayoutLine],
    current_position: int,
    value_x0: float,
) -> list[tuple[int, list[int]]]:
    output: list[tuple[int, list[int]]] = []

    previous_line = ordered_lines[current_position]

    for offset in range(
        1,
        _MAX_CONTINUATION_LINES + 1,
    ):
        candidate_position = current_position + offset

        if candidate_position >= len(ordered_lines):
            break

        candidate_line = ordered_lines[candidate_position]

        if _line_has_label(
            page,
            candidate_line,
        ):
            break

        vertical_gap = candidate_line.bbox.y0 - previous_line.bbox.y1

        if vertical_gap < 0.0 or vertical_gap > _MAX_CONTINUATION_VERTICAL_GAP:
            break

        alignment_delta = abs(candidate_line.bbox.x0 - value_x0)

        if alignment_delta > _MAX_VALUE_ALIGNMENT_DELTA:
            break

        output.append(
            (
                candidate_line.line_index,
                list(candidate_line.token_indices),
            )
        )

        previous_line = candidate_line

    return output


def _find_value_below_label(
    *,
    page: LayoutPage,
    ordered_lines: list[LayoutLine],
    current_position: int,
    label_tokens: list[LayoutToken],
) -> (
    tuple[
        list[int],
        list[int],
    ]
    | None
):
    next_position = current_position + 1

    if next_position >= len(ordered_lines):
        return None

    current_line = ordered_lines[current_position]
    next_line = ordered_lines[next_position]

    if _line_has_label(
        page,
        next_line,
    ):
        return None

    vertical_gap = next_line.bbox.y0 - current_line.bbox.y1

    if vertical_gap < 0.0 or vertical_gap > _MAX_CONTINUATION_VERTICAL_GAP:
        return None

    label_bbox = _union_token_bboxes(label_tokens)

    if next_line.bbox.x0 < label_bbox.x0 + _MIN_CONTINUATION_INDENT:
        return None

    value_indices = list(next_line.token_indices)

    value_x0 = next_line.bbox.x0

    continuation = _find_continuation_tokens(
        page=page,
        ordered_lines=ordered_lines,
        current_position=next_position,
        value_x0=value_x0,
    )

    line_indices = [next_line.line_index]

    for (
        continuation_line_index,
        continuation_indices,
    ) in continuation:
        line_indices.append(continuation_line_index)

        value_indices.extend(continuation_indices)

    return (
        line_indices,
        value_indices,
    )


def _line_has_label(
    page: LayoutPage,
    line: LayoutLine,
) -> bool:
    split = _split_label_and_value(
        page,
        line,
    )

    if split is None:
        return False

    label_indices, _ = split

    label_text = _join_tokens([page.tokens[index] for index in label_indices])

    return _valid_label_text(label_text)


def _valid_label_text(
    value: str,
) -> bool:
    if "://" in value:
        return False

    return _LABEL_TEXT_RE.fullmatch(value) is not None


def _join_tokens(
    tokens: list[LayoutToken],
) -> str:
    return " ".join(token.text.strip() for token in tokens if token.text.strip())


def _union_token_bboxes(
    tokens: list[LayoutToken],
) -> NormalizedBoundingBox:
    bbox = tokens[0].bbox

    for token in tokens[1:]:
        bbox = _union_bbox(
            bbox,
            token.bbox,
        )

    return bbox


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
