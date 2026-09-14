"""Construction of local document-layout analysis components."""

from __future__ import annotations

from functools import lru_cache

from mask_vault.core.config import (
    get_settings,
)
from mask_vault.modules.document_intelligence.layout.builder import (
    LayoutRepresentationBuilder,
)
from mask_vault.modules.document_intelligence.layout.classifier_artifact import (
    load_layout_classifier_artifact,
)
from mask_vault.modules.document_intelligence.layout.entity_evidence import (
    LayoutEntityEvidenceDetector,
)
from mask_vault.modules.document_intelligence.layout.layoutlmv3 import (
    LayoutLMv3Runtime,
)
from mask_vault.modules.document_intelligence.layout.learned_detector import (
    LearnedLayoutDetectorConfig,
    LearnedLayoutEntityDetector,
)
from mask_vault.modules.document_intelligence.layout.relations import (
    LabelValueRelationDetector,
)


def get_layout_representation_builder() -> LayoutRepresentationBuilder:
    """Return deterministic layout representation builder."""

    return LayoutRepresentationBuilder()


def get_layout_relation_detector() -> LabelValueRelationDetector:
    """Return deterministic label/value relation detector."""

    return LabelValueRelationDetector()


def get_layout_entity_evidence_detector() -> LayoutEntityEvidenceDetector:
    """Return deterministic layout entity evidence detector."""

    return LayoutEntityEvidenceDetector()


@lru_cache(maxsize=1)
def get_layout_model_runtime() -> LayoutLMv3Runtime:
    """Load the local frozen LayoutLMv3 encoder once per process."""

    settings = get_settings()

    return LayoutLMv3Runtime(
        model_name=(settings.layout_model_name),
        max_length=(settings.layout_model_max_length),
        device=(settings.layout_model_device),
    )


@lru_cache(maxsize=1)
def get_learned_layout_detector() -> LearnedLayoutEntityDetector:
    """Load the validated local classifier artifact once."""

    settings = get_settings()

    (
        model,
        metadata,
    ) = load_layout_classifier_artifact(
        weights_path=(settings.layout_model_weights_path),
        metadata_path=(settings.layout_model_metadata_path),
        expected_encoder_name=(settings.layout_model_name),
    )

    return LearnedLayoutEntityDetector(
        model=model,
        hidden_size=(metadata.hidden_size),
        config=(
            LearnedLayoutDetectorConfig(
                person_name_threshold=(settings.layout_model_person_name_threshold),
                organization_threshold=(settings.layout_model_organization_threshold),
                location_threshold=(settings.layout_model_location_threshold),
                address_threshold=(settings.layout_model_address_threshold),
            )
        ),
    )
