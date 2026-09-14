"""Confidence-gated learned layout entity evidence."""

from __future__ import annotations

from dataclasses import dataclass

from mask_vault.modules.document_intelligence.extraction.types import (
    PageExtraction,
)
from mask_vault.modules.document_intelligence.layout.classifier import (
    LayoutEntityClassifierHead,
    LayoutEntityLabel,
    predict_layout_entity_probabilities,
)
from mask_vault.modules.document_intelligence.layout.features import (
    LayoutTokenFeatureBatch,
)
from mask_vault.modules.document_intelligence.layout.types import (
    LayoutPage,
    LayoutToken,
)
from mask_vault.modules.document_intelligence.pii.text_index import (
    IndexedTextSpan,
    PageTextIndex,
)
from mask_vault.modules.document_intelligence.pii.types import (
    DetectionCandidate,
    DetectorSource,
    EntityType,
)


@dataclass(frozen=True, slots=True)
class LearnedLayoutDetectorConfig:
    """Confidence thresholds for learned layout evidence."""

    person_name_threshold: float = 0.90
    organization_threshold: float = 0.90
    location_threshold: float = 0.90
    address_threshold: float = 0.90

    def __post_init__(self) -> None:
        thresholds = (
            self.person_name_threshold,
            self.organization_threshold,
            self.location_threshold,
            self.address_threshold,
        )

        if any(threshold < 0.0 or threshold > 1.0 for threshold in thresholds):
            raise ValueError("Learned layout confidence thresholds must be between 0 and 1.")


_LABEL_TO_ENTITY = {
    LayoutEntityLabel.PERSON_NAME: EntityType.PERSON_NAME,
    LayoutEntityLabel.ORGANIZATION: EntityType.ORGANIZATION,
    LayoutEntityLabel.LOCATION: EntityType.LOCATION,
    LayoutEntityLabel.ADDRESS: EntityType.ADDRESS,
}


class LearnedLayoutEntityDetector:
    """Convert high-confidence learned token predictions into entity evidence."""

    def __init__(
        self,
        *,
        model: LayoutEntityClassifierHead,
        hidden_size: int,
        config: LearnedLayoutDetectorConfig | None = None,
    ) -> None:
        if hidden_size <= 0:
            raise ValueError("hidden_size must be greater than zero.")

        self._model = model
        self._hidden_size = hidden_size
        self._config = config or LearnedLayoutDetectorConfig()

    def detect(
        self,
        *,
        extraction_page: PageExtraction,
        layout_page: LayoutPage,
        features: LayoutTokenFeatureBatch,
    ) -> list[DetectionCandidate]:
        """Return confidence-gated learned layout candidates."""

        if extraction_page.page_number != layout_page.page_number:
            raise ValueError("Extraction and layout pages must refer to the same page number.")

        if features.hidden_size != self._hidden_size:
            raise ValueError(
                "Layout feature hidden size does not match the learned classifier hidden size."
            )

        feature_by_token = {feature.layout_token_index: feature for feature in features.features}

        ordered_tokens = sorted(
            (token for token in layout_page.tokens if token.token_index in feature_by_token),
            key=lambda token: (
                token.reading_order,
                token.token_index,
            ),
        )

        if not ordered_tokens:
            return []

        feature_vectors = [
            feature_by_token[token.token_index].feature_vector for token in ordered_tokens
        ]

        predictions = predict_layout_entity_probabilities(
            self._model,
            feature_vectors,
            hidden_size=self._hidden_size,
        )

        if len(predictions) != len(ordered_tokens):
            raise ValueError(
                "Learned classifier prediction count does not match the layout-token count."
            )

        accepted: list[
            tuple[
                LayoutToken,
                EntityType,
                float,
            ]
        ] = []

        for token, prediction in zip(
            ordered_tokens,
            predictions,
            strict=True,
        ):
            entity_type = _LABEL_TO_ENTITY.get(prediction.label)

            # OTHER must never create an entity candidate.
            if entity_type is None:
                continue

            threshold = self._threshold_for(prediction.label)

            if prediction.confidence < threshold:
                continue

            accepted.append(
                (
                    token,
                    entity_type,
                    prediction.confidence,
                )
            )

        if not accepted:
            return []

        return self._build_candidates(
            extraction_page=extraction_page,
            accepted=accepted,
        )

    def _threshold_for(
        self,
        label: LayoutEntityLabel,
    ) -> float:
        if label == LayoutEntityLabel.PERSON_NAME:
            return self._config.person_name_threshold

        if label == LayoutEntityLabel.ORGANIZATION:
            return self._config.organization_threshold

        if label == LayoutEntityLabel.LOCATION:
            return self._config.location_threshold

        if label == LayoutEntityLabel.ADDRESS:
            return self._config.address_threshold

        return 1.0

    def _build_candidates(
        self,
        *,
        extraction_page: PageExtraction,
        accepted: list[
            tuple[
                LayoutToken,
                EntityType,
                float,
            ]
        ],
    ) -> list[DetectionCandidate]:
        groups = _group_accepted_tokens(accepted)

        text_index = PageTextIndex.from_page(extraction_page)

        # Same proven mechanism used by entity_evidence.py:
        # identify reconstructed text spans by the identity
        # of the original extraction span object.
        source_offsets = _build_source_offset_map(text_index)

        candidates: list[DetectionCandidate] = []

        for group in groups:
            candidate = _candidate_from_group(
                extraction_page=(extraction_page),
                group=group,
                text_index=text_index,
                source_offsets=(source_offsets),
            )

            if candidate is not None:
                candidates.append(candidate)

        return candidates


def _group_accepted_tokens(
    accepted: list[
        tuple[
            LayoutToken,
            EntityType,
            float,
        ]
    ],
) -> list[
    list[
        tuple[
            LayoutToken,
            EntityType,
            float,
        ]
    ]
]:
    """Group adjacent learned predictions of the same entity type."""

    if not accepted:
        return []

    groups: list[
        list[
            tuple[
                LayoutToken,
                EntityType,
                float,
            ]
        ]
    ] = []

    current_group: list[
        tuple[
            LayoutToken,
            EntityType,
            float,
        ]
    ] = []

    for item in accepted:
        (
            token,
            entity_type,
            _,
        ) = item

        if not current_group:
            current_group = [item]
            continue

        (
            previous_token,
            previous_entity_type,
            _,
        ) = current_group[-1]

        same_entity_type = entity_type == previous_entity_type

        contiguous_reading_order = token.reading_order == previous_token.reading_order + 1

        same_or_next_line = token.line_index in (
            previous_token.line_index,
            previous_token.line_index + 1,
        )

        if same_entity_type and contiguous_reading_order and same_or_next_line:
            current_group.append(item)

        else:
            groups.append(current_group)

            current_group = [item]

    if current_group:
        groups.append(current_group)

    return groups


def _candidate_from_group(
    *,
    extraction_page: PageExtraction,
    group: list[
        tuple[
            LayoutToken,
            EntityType,
            float,
        ]
    ],
    text_index: PageTextIndex,
    source_offsets: dict[
        int,
        IndexedTextSpan,
    ],
) -> DetectionCandidate | None:
    """Safely reconstruct one learned entity candidate."""

    if not group:
        return None

    entity_type = group[0][1]

    if any(candidate_type != entity_type for _, candidate_type, _ in group):
        return None

    indexed_spans: list[IndexedTextSpan] = []

    predicted_token_texts: list[str] = []

    for token, _, _ in group:
        source_span_index = token.source_span_index

        if source_span_index < 0 or source_span_index >= len(extraction_page.text_spans):
            # Never infer or guess a source relationship.
            return None

        source_span = extraction_page.text_spans[source_span_index]

        indexed_span = source_offsets.get(id(source_span))

        if indexed_span is None:
            # We cannot prove where this learned token
            # resides in the reconstructed page text.
            return None

        indexed_spans.append(indexed_span)

        normalized_text = _normalize_text(token.text)

        if not normalized_text:
            return None

        predicted_token_texts.append(normalized_text)

    if not indexed_spans:
        return None

    indexed_spans.sort(
        key=lambda item: (
            item.start,
            item.end,
        )
    )

    start = min(item.start for item in indexed_spans)

    end = max(item.end for item in indexed_spans)

    if end <= start:
        return None

    candidate_text = text_index.text[start:end]

    expected_text = " ".join(predicted_token_texts)

    # Important safety guard:
    # the text reconstructed from verified character
    # offsets must match exactly the learned token group
    # after whitespace normalization.
    if _normalize_text(candidate_text) != _normalize_text(expected_text):
        return None

    bbox = text_index.bbox_for_range(
        start,
        end,
    )

    if bbox is None:
        return None

    confidence = sum(value for _, _, value in group) / len(group)

    if confidence < 0.0 or confidence > 1.0:
        return None

    return DetectionCandidate(
        entity_type=entity_type,
        page_number=(extraction_page.page_number),
        text=candidate_text,
        start=start,
        end=end,
        bbox=bbox,
        confidence=confidence,
        sources=[DetectorSource.LAYOUT_MODEL],
    )


def _build_source_offset_map(
    text_index: PageTextIndex,
) -> dict[
    int,
    IndexedTextSpan,
]:
    """Map original extraction-span identity to reconstructed text offsets."""

    return {id(indexed.span): indexed for indexed in text_index.spans}


def _normalize_text(
    value: str,
) -> str:
    """Normalize whitespace without changing document content."""

    return " ".join(value.split())
