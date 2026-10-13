"""Fixed BIO label space for the Mask-Vault contextual PII V1 model."""

from __future__ import annotations

from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    ContextualPiiTag,
)

MODEL_LABELS: tuple[ContextualPiiTag, ...] = (
    ContextualPiiTag.OUTSIDE,
    ContextualPiiTag.B_PERSON_NAME,
    ContextualPiiTag.I_PERSON_NAME,
    ContextualPiiTag.B_ORGANIZATION,
    ContextualPiiTag.I_ORGANIZATION,
    ContextualPiiTag.B_LOCATION,
    ContextualPiiTag.I_LOCATION,
)

LABEL_TO_ID = {
    label: index
    for index, label in enumerate(
        MODEL_LABELS
    )
}

ID_TO_LABEL = {
    index: label
    for label, index in LABEL_TO_ID.items()
}


def label_to_id(
    label: ContextualPiiTag,
) -> int:
    """Return the stable V1 integer identifier for one BIO label."""

    label_id = LABEL_TO_ID.get(
        label,
    )

    if label_id is None:
        raise ValueError(
            f"Label is outside the V1 model label space: {label.value}",
        )

    return label_id


def id_to_label(
    label_id: int,
) -> ContextualPiiTag:
    """Return the BIO label represented by one V1 model identifier."""

    label = ID_TO_LABEL.get(
        label_id,
    )

    if label is None:
        raise ValueError(
            f"Unknown V1 model label identifier: {label_id}",
        )

    return label
