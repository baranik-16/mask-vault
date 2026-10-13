"""Adapter for the English WikiANN named-entity dataset."""

from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any

from datasets import DatasetDict, load_dataset
from pydantic import BaseModel

from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    ContextualPiiSequence,
    ContextualPiiTag,
    DatasetSplit,
    validate_dataset,
    write_dataset_jsonl,
)

_DATASET_NAME = "unimelb-nlp/wikiann"
_DATASET_CONFIG = "en"

_SPLITS: tuple[DatasetSplit, ...] = (
    "train",
    "validation",
    "test",
)

_EXPECTED_LABEL_NAMES = [
    "O",
    "B-PER",
    "I-PER",
    "B-ORG",
    "I-ORG",
    "B-LOC",
    "I-LOC",
]

_SOURCE_LABEL_MAP: dict[str, ContextualPiiTag] = {
    "O": ContextualPiiTag.OUTSIDE,
    "B-PER": ContextualPiiTag.B_PERSON_NAME,
    "I-PER": ContextualPiiTag.I_PERSON_NAME,
    "B-ORG": ContextualPiiTag.B_ORGANIZATION,
    "I-ORG": ContextualPiiTag.I_ORGANIZATION,
    "B-LOC": ContextualPiiTag.B_LOCATION,
    "I-LOC": ContextualPiiTag.I_LOCATION,
}


class WikiAnnAdapterSummary(BaseModel):
    """Aggregate statistics for the converted WikiANN corpus."""

    source_sequence_count: int
    canonical_record_count: int

    split_record_counts: dict[str, int]
    canonical_label_counts: dict[str, int]

    source_label_names: list[str]

    cross_split_duplicate_sequence_count: int


def convert_record(
    *,
    index: int,
    split: DatasetSplit,
    tokens: list[str],
    ner_tags: list[int],
    label_names: list[str],
) -> ContextualPiiSequence:
    """Convert one WikiANN sequence into the canonical Mask-Vault format."""

    if len(tokens) != len(ner_tags):
        raise ValueError(
            "WikiANN token and NER-tag counts do not match.",
        )

    if not tokens:
        raise ValueError(
            "WikiANN sequence must contain at least one token.",
        )

    if any(not token.strip() for token in tokens):
        raise ValueError(
            "WikiANN sequence contains an empty or whitespace-only token.",
        )

    labels: list[ContextualPiiTag] = []

    for tag_id in ner_tags:
        if tag_id < 0 or tag_id >= len(label_names):
            raise ValueError(
                f"WikiANN tag ID is outside the label vocabulary: {tag_id}",
            )

        source_label = label_names[tag_id]

        mapped = _SOURCE_LABEL_MAP.get(
            source_label,
        )

        if mapped is None:
            raise ValueError(
                f"Unsupported WikiANN NER label: {source_label}",
            )

        labels.append(
            mapped,
        )

    source_id = f"{split}-{index}"

    return ContextualPiiSequence(
        record_id=f"wikiann-en-{source_id}",
        source_dataset="wikiann-en",
        source_document_id=source_id,
        split=split,
        tokens=tokens,
        labels=labels,
    )


def prepare_dataset(
    *,
    output_path: Path,
    summary_path: Path,
) -> WikiAnnAdapterSummary:
    """Download and convert English WikiANN using its official splits."""

    loaded = load_dataset(
        _DATASET_NAME,
        _DATASET_CONFIG,
    )

    if not isinstance(
        loaded,
        DatasetDict,
    ):
        raise ValueError(
            "Expected WikiANN to load as a DatasetDict.",
        )

    records: list[ContextualPiiSequence] = []

    source_label_names: list[str] | None = None

    sequence_splits: dict[
        str,
        set[str],
    ] = defaultdict(set)

    for split in _SPLITS:
        split_data = loaded[split]

        label_names = _label_names(
            split_data,
        )

        if label_names != _EXPECTED_LABEL_NAMES:
            raise ValueError(
                "Unexpected WikiANN NER label vocabulary: "
                f"{label_names}",
            )

        if source_label_names is None:
            source_label_names = label_names
        elif source_label_names != label_names:
            raise ValueError(
                "WikiANN label vocabulary differs between splits.",
            )

        for index, raw_record in enumerate(
            split_data,
        ):
            tokens = _string_list(
                raw_record,
                "tokens",
            )

            ner_tags = _integer_list(
                raw_record,
                "ner_tags",
            )

            record = convert_record(
                index=index,
                split=split,
                tokens=tokens,
                ner_tags=ner_tags,
                label_names=label_names,
            )

            records.append(
                record,
            )

            sequence_hash = _sequence_hash(
                tokens,
            )

            sequence_splits[
                sequence_hash
            ].add(split)

    report = validate_dataset(
        records,
    )

    cross_split_duplicates = sum(
        1
        for splits in sequence_splits.values()
        if len(splits) > 1
    )

    write_dataset_jsonl(
        output_path,
        records,
    )

    summary = WikiAnnAdapterSummary(
        source_sequence_count=len(records),
        canonical_record_count=report.record_count,
        split_record_counts=report.split_record_counts,
        canonical_label_counts=report.label_counts,
        source_label_names=(
            source_label_names
            if source_label_names is not None
            else []
        ),
        cross_split_duplicate_sequence_count=(
            cross_split_duplicates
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


def _label_names(
    split_data: Any,
) -> list[str]:
    feature = split_data.features["ner_tags"]

    inner_feature = getattr(
        feature,
        "feature",
        None,
    )

    names = getattr(
        inner_feature,
        "names",
        None,
    )

    if not isinstance(
        names,
        list,
    ) or not all(
        isinstance(name, str)
        for name in names
    ):
        raise ValueError(
            "WikiANN NER label names are unavailable.",
        )

    return list(
        names,
    )


def _string_list(
    record: Any,
    key: str,
) -> list[str]:
    value = record[key]

    if not isinstance(
        value,
        list,
    ) or not all(
        isinstance(item, str)
        for item in value
    ):
        raise ValueError(
            f"Expected WikiANN field '{key}' to contain strings.",
        )

    return list(
        value,
    )


def _integer_list(
    record: Any,
    key: str,
) -> list[int]:
    value = record[key]

    if not isinstance(
        value,
        list,
    ) or not all(
        isinstance(item, int)
        for item in value
    ):
        raise ValueError(
            f"Expected WikiANN field '{key}' to contain integers.",
        )

    return list(
        value,
    )


def _sequence_hash(
    tokens: list[str],
) -> str:
    payload = "\x1f".join(
        tokens,
    ).encode(
        "utf-8",
    )

    return hashlib.sha256(
        payload,
    ).hexdigest()


def main() -> None:
    """Convert locally cached/downloaded English WikiANN."""

    parser = argparse.ArgumentParser(
        description=(
            "Convert English WikiANN into the "
            "Mask-Vault contextual PII dataset."
        )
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

    args = parser.parse_args()

    summary = prepare_dataset(
        output_path=args.output,
        summary_path=args.summary,
    )

    print(
        summary.model_dump_json(
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
