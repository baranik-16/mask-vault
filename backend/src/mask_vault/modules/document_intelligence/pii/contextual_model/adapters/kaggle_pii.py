"""Adapter for the Kaggle educational PII detection dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, model_validator

from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    ContextualPiiSequence,
    ContextualPiiTag,
    DatasetSplit,
    validate_dataset,
    write_dataset_jsonl,
)

_SOURCE_LABEL_MAP: dict[str, ContextualPiiTag] = {
    "O": ContextualPiiTag.OUTSIDE,
    "B-NAME_STUDENT": ContextualPiiTag.B_PERSON_NAME,
    "I-NAME_STUDENT": ContextualPiiTag.I_PERSON_NAME,
    "B-STREET_ADDRESS": ContextualPiiTag.B_ADDRESS,
    "I-STREET_ADDRESS": ContextualPiiTag.I_ADDRESS,
}

_IGNORED_PII_TYPES = {
    "EMAIL",
    "USERNAME",
    "ID_NUM",
    "PHONE_NUM",
    "URL_PERSONAL",
}

_KNOWN_SOURCE_LABELS = {
    "O",
    *{
        f"{prefix}-{entity_type}"
        for prefix in ("B", "I")
        for entity_type in (
            "NAME_STUDENT",
            "EMAIL",
            "USERNAME",
            "ID_NUM",
            "PHONE_NUM",
            "URL_PERSONAL",
            "STREET_ADDRESS",
        )
    },
}


class KagglePiiDocument(BaseModel):
    """One source record from the Kaggle training JSON."""

    document: int | str
    full_text: str
    tokens: list[str] = Field(
        min_length=1,
    )
    trailing_whitespace: list[bool]
    labels: list[str] = Field(
        min_length=1,
    )

    @model_validator(mode="after")
    def validate_alignment(self) -> KagglePiiDocument:
        """Require source token metadata to remain aligned."""

        expected = len(self.tokens)

        if len(self.labels) != expected:
            raise ValueError(
                "Source token and label counts do not match.",
            )

        if len(self.trailing_whitespace) != expected:
            raise ValueError(
                "Source token and trailing-whitespace counts do not match.",
            )

        unknown_labels = sorted(
            set(self.labels) - _KNOWN_SOURCE_LABELS
        )

        if unknown_labels:
            raise ValueError(
                "Unknown Kaggle PII labels: "
                + ", ".join(unknown_labels),
            )

        return self


class KaggleAdapterSummary(BaseModel):
    """Aggregate conversion statistics without source PII text."""

    source_document_count: int
    canonical_record_count: int

    removed_whitespace_token_count: int
    removed_whitespace_pii_label_count: int

    split_record_counts: dict[str, int]
    canonical_label_counts: dict[str, int]
    ignored_source_label_counts: dict[str, int]


def convert_document(
    document: KagglePiiDocument,
    *,
    seed: str,
) -> ContextualPiiSequence:
    """Map one source document into Mask-Vault's contextual BIO contract."""

    tokens: list[str] = []
    labels: list[ContextualPiiTag] = []

    for token, source_label in zip(
        document.tokens,
        document.labels,
        strict=True,
    ):
        if not token.strip():
            continue

        tokens.append(token)
        labels.append(
            _map_source_label(
                source_label,
            )
        )

    if not tokens:
        raise ValueError(
            "Source document contains no non-whitespace tokens: "
            f"{document.document}",
        )

    return ContextualPiiSequence(
        record_id=f"kaggle-pii-{document.document}",
        source_dataset="kaggle-pii-educational-data",
        source_document_id=str(document.document),
        split=assign_split(
            str(document.document),
            seed=seed,
        ),
        tokens=tokens,
        labels=labels,
    )

def assign_split(
    document_id: str,
    *,
    seed: str,
) -> DatasetSplit:
    """Assign one source document to a stable 80/10/10 split."""

    digest = hashlib.sha256(
        f"{seed}:{document_id}".encode(),
    ).digest()

    bucket = int.from_bytes(
        digest[:8],
        byteorder="big",
    ) / float(2**64)

    if bucket < 0.80:
        return "train"

    if bucket < 0.90:
        return "validation"

    return "test"


def prepare_dataset(
    *,
    source_path: Path,
    output_path: Path,
    summary_path: Path,
    seed: str,
) -> KaggleAdapterSummary:
    """Convert the Kaggle training JSON into canonical Mask-Vault JSONL."""

    with source_path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        raw: Any = json.load(handle)

    if not isinstance(raw, list):
        raise ValueError(
            "Expected the Kaggle training file to contain a JSON array.",
        )

    source_documents = [
        KagglePiiDocument.model_validate(item)
        for item in raw
    ]

    records = [
        convert_document(
            document,
            seed=seed,
        )
        for document in source_documents
    ]

    report = validate_dataset(
        records,
    )

    ignored_counts: Counter[str] = Counter()

    removed_whitespace_token_count = 0
    removed_whitespace_pii_label_count = 0

    for document in source_documents:
        for token, label in zip(
            document.tokens,
            document.labels,
            strict=True,
        ):
            if not token.strip():
                removed_whitespace_token_count += 1

                if label != "O":
                    removed_whitespace_pii_label_count += 1

            entity_type = _source_entity_type(
                label,
            )

            if entity_type in _IGNORED_PII_TYPES:
                ignored_counts[
                    entity_type
                ] += 1

    write_dataset_jsonl(
        output_path,
        records,
    )

    summary = KaggleAdapterSummary(
        source_document_count=len(
            source_documents,
        ),
        canonical_record_count=report.record_count,
        removed_whitespace_token_count=(
            removed_whitespace_token_count
        ),
        removed_whitespace_pii_label_count=(
            removed_whitespace_pii_label_count
        ),
        split_record_counts=report.split_record_counts,
        canonical_label_counts=report.label_counts,
        ignored_source_label_counts=dict(
            sorted(
                ignored_counts.items(),
            )
        ),
    )

    summary_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path.write_text(
        summary.model_dump_json(
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    return summary


def _map_source_label(
    label: str,
) -> ContextualPiiTag:
    mapped = _SOURCE_LABEL_MAP.get(
        label,
    )

    if mapped is not None:
        return mapped

    entity_type = _source_entity_type(
        label,
    )

    if entity_type in _IGNORED_PII_TYPES:
        return ContextualPiiTag.OUTSIDE

    raise ValueError(
        f"Unsupported Kaggle PII label: {label}",
    )


def _source_entity_type(
    label: str,
) -> str:
    if label == "O":
        return "O"

    _, separator, entity_type = label.partition(
        "-",
    )

    if not separator:
        raise ValueError(
            f"Invalid BIO label: {label}",
        )

    return entity_type


def main() -> None:
    """Run the local Kaggle-to-Mask-Vault dataset conversion."""

    parser = argparse.ArgumentParser(
        description=(
            "Convert Kaggle educational PII training data "
            "into the Mask-Vault contextual PII dataset."
        )
    )

    parser.add_argument(
        "--input",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--output",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--summary",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--seed",
        default="mask-vault-contextual-pii-v1",
    )

    args = parser.parse_args()

    summary = prepare_dataset(
        source_path=args.input,
        output_path=args.output,
        summary_path=args.summary,
        seed=args.seed,
    )

    print(
        summary.model_dump_json(
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
