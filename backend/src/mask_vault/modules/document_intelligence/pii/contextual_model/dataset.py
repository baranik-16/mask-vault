"""Canonical dataset contract for trainable contextual PII detection."""

from __future__ import annotations

from collections import Counter
from enum import StrEnum
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, Field, ValidationError, model_validator

type DatasetSplit = Literal[
    "train",
    "validation",
    "test",
]


class ContextualPiiTag(StrEnum):
    """BIO tags understood by the trainable contextual PII model."""

    OUTSIDE = "O"

    B_PERSON_NAME = "B-PERSON_NAME"
    I_PERSON_NAME = "I-PERSON_NAME"

    B_ORGANIZATION = "B-ORGANIZATION"
    I_ORGANIZATION = "I-ORGANIZATION"

    B_LOCATION = "B-LOCATION"
    I_LOCATION = "I-LOCATION"

    B_ADDRESS = "B-ADDRESS"
    I_ADDRESS = "I-ADDRESS"


class ContextualPiiSequence(BaseModel):
    """One token-aligned sequence from a source document."""

    record_id: str = Field(
        min_length=1,
    )

    source_dataset: str = Field(
        min_length=1,
    )

    source_document_id: str = Field(
        min_length=1,
    )

    split: DatasetSplit

    tokens: list[str] = Field(
        min_length=1,
    )

    labels: list[ContextualPiiTag] = Field(
        min_length=1,
    )

    @model_validator(mode="after")
    def validate_alignment(self) -> Self:
        """Require valid token alignment and BIO transitions."""

        if len(self.tokens) != len(self.labels):
            raise ValueError(
                "Token and label counts must match.",
            )

        if any(not token.strip() for token in self.tokens):
            raise ValueError(
                "Dataset tokens must not be empty.",
            )

        _validate_bio_sequence(
            self.labels,
        )

        return self


class DatasetValidationReport(BaseModel):
    """Non-sensitive statistics describing a validated dataset."""

    record_count: int = Field(
        ge=0,
    )

    token_count: int = Field(
        ge=0,
    )

    entity_token_count: int = Field(
        ge=0,
    )

    split_record_counts: dict[str, int]

    label_counts: dict[str, int]


def validate_dataset(
    records: list[ContextualPiiSequence],
) -> DatasetValidationReport:
    """Validate uniqueness, split isolation and aggregate statistics."""

    if not records:
        raise ValueError(
            "The contextual PII dataset is empty.",
        )

    record_ids: set[str] = set()

    source_document_splits: dict[
        tuple[str, str],
        DatasetSplit,
    ] = {}

    split_counts: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()

    token_count = 0
    entity_token_count = 0

    for record in records:
        if record.record_id in record_ids:
            raise ValueError(
                "Duplicate dataset record ID: "
                f"{record.record_id}",
            )

        record_ids.add(
            record.record_id,
        )

        document_key = (
            record.source_dataset,
            record.source_document_id,
        )

        existing_split = (
            source_document_splits.get(
                document_key,
            )
        )

        if (
            existing_split is not None
            and existing_split != record.split
        ):
            raise ValueError(
                "Source document appears in multiple "
                "dataset splits: "
                f"{record.source_dataset}/"
                f"{record.source_document_id}",
            )

        source_document_splits[
            document_key
        ] = record.split

        split_counts[
            record.split
        ] += 1

        token_count += len(
            record.tokens,
        )

        for label in record.labels:
            label_counts[
                label.value
            ] += 1

            if label is not ContextualPiiTag.OUTSIDE:
                entity_token_count += 1

    return DatasetValidationReport(
        record_count=len(records),
        token_count=token_count,
        entity_token_count=entity_token_count,
        split_record_counts=dict(
            sorted(
                split_counts.items(),
            )
        ),
        label_counts=dict(
            sorted(
                label_counts.items(),
            )
        ),
    )


def load_dataset_jsonl(
    path: Path,
) -> list[ContextualPiiSequence]:
    """Load canonical contextual PII records from JSONL."""

    records: list[
        ContextualPiiSequence
    ] = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        for line_number, raw_line in enumerate(
            handle,
            start=1,
        ):
            line = raw_line.strip()

            if not line:
                continue

            try:
                records.append(
                    ContextualPiiSequence.model_validate_json(
                        line,
                    )
                )
            except ValidationError as exc:
                raise ValueError(
                    "Invalid contextual PII dataset record "
                    f"at {path}:{line_number}.",
                ) from exc

    validate_dataset(
        records,
    )

    return records


def write_dataset_jsonl(
    path: Path,
    records: list[ContextualPiiSequence],
) -> None:
    """Write validated contextual PII records using canonical JSONL."""

    validate_dataset(
        records,
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as handle:
        for record in records:
            handle.write(
                record.model_dump_json(),
            )
            handle.write(
                "\n",
            )


def _validate_bio_sequence(
    labels: list[ContextualPiiTag],
) -> None:
    """Reject invalid I-tags that do not continue the same entity type."""

    previous = ContextualPiiTag.OUTSIDE

    for index, label in enumerate(
        labels,
    ):
        value = label.value

        if value.startswith("I-"):
            entity_name = value[2:]

            valid_previous = {
                f"B-{entity_name}",
                f"I-{entity_name}",
            }

            if previous.value not in valid_previous:
                raise ValueError(
                    "Invalid BIO transition at token "
                    f"{index}: {previous.value} -> {value}.",
                )

        previous = label

