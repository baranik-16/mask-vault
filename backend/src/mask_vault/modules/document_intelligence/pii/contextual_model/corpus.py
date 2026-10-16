"""Build the clean Mask-Vault contextual PII V1 training corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from pydantic import BaseModel, Field

from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    ContextualPiiSequence,
    ContextualPiiTag,
    DatasetSplit,
    load_dataset_jsonl,
    validate_dataset,
    write_dataset_jsonl,
)

_V1_ENTITY_TAGS = {
    ContextualPiiTag.B_PERSON_NAME,
    ContextualPiiTag.I_PERSON_NAME,
    ContextualPiiTag.B_ORGANIZATION,
    ContextualPiiTag.I_ORGANIZATION,
    ContextualPiiTag.B_LOCATION,
    ContextualPiiTag.I_LOCATION,
}

_ADDRESS_TAGS = {
    ContextualPiiTag.B_ADDRESS,
    ContextualPiiTag.I_ADDRESS,
}


class CorpusBuildSummary(BaseModel):
    """Aggregate, non-sensitive statistics for the V1 training corpus."""

    max_tokens_per_sequence: int = Field(
        ge=1,
    )

    kaggle_negative_ratio: float = Field(
        ge=0.0,
    )

    input_record_counts: dict[str, int]
    final_record_counts: dict[str, int]

    final_source_counts: dict[str, int]
    final_split_counts: dict[str, int]

    final_token_count: int = Field(
        ge=0,
    )

    final_label_counts: dict[str, int]

    kaggle_positive_chunks_kept: int = Field(
        ge=0,
    )

    kaggle_negative_chunks_kept: int = Field(
        ge=0,
    )

    kaggle_address_chunks_excluded: int = Field(
        ge=0,
    )

    cross_split_duplicate_sequence_count: int = Field(
        ge=0,
    )

    cross_split_duplicate_record_count_removed: int = Field(
        ge=0,
    )


def build_v1_corpus(
    *,
    wikiann_path: Path,
    kaggle_path: Path,
    output_path: Path,
    summary_path: Path,
    max_tokens: int = 128,
    kaggle_negative_ratio: float = 1.0,
) -> CorpusBuildSummary:
    """Create the clean V1 PERSON/ORG/LOCATION contextual corpus."""

    if max_tokens < 1:
        raise ValueError(
            "max_tokens must be at least 1.",
        )

    if kaggle_negative_ratio < 0:
        raise ValueError(
            "kaggle_negative_ratio must not be negative.",
        )

    wikiann_records = load_dataset_jsonl(
        wikiann_path,
    )

    kaggle_records = load_dataset_jsonl(
        kaggle_path,
    )

    wikiann_chunks: list[ContextualPiiSequence] = []

    for record in wikiann_records:
        projected = project_v1_record(
            record,
        )

        wikiann_chunks.extend(
            chunk_record(
                projected,
                max_tokens=max_tokens,
            )
        )

    kaggle_positive: dict[
        DatasetSplit,
        list[ContextualPiiSequence],
    ] = defaultdict(list)

    kaggle_negative: dict[
        DatasetSplit,
        list[ContextualPiiSequence],
    ] = defaultdict(list)

    kaggle_address_chunks_excluded = 0

    for record in kaggle_records:
        for chunk in chunk_record(
            record,
            max_tokens=max_tokens,
        ):
            if _contains_address(
                chunk,
            ):
                kaggle_address_chunks_excluded += 1
                continue

            projected = project_v1_record(
                chunk,
            )

            if _contains_person(
                projected,
            ):
                kaggle_positive[
                    projected.split
                ].append(projected)
            elif _is_entity_free(
                projected,
            ):
                kaggle_negative[
                    projected.split
                ].append(projected)

    selected_kaggle: list[
        ContextualPiiSequence
    ] = []

    kaggle_positive_count = 0
    kaggle_negative_count = 0

    for split in (
        "train",
        "validation",
        "test",
    ):
        typed_split: DatasetSplit = split

        positives = kaggle_positive[
            typed_split
        ]

        negatives = kaggle_negative[
            typed_split
        ]

        selected_kaggle.extend(
            positives,
        )

        kaggle_positive_count += len(
            positives,
        )

        negative_target = math.ceil(
            len(positives)
            * kaggle_negative_ratio
        )

        selected_negatives = sorted(
            negatives,
            key=_stable_record_hash,
        )[
            :negative_target
        ]

        selected_kaggle.extend(
            selected_negatives,
        )

        kaggle_negative_count += len(
            selected_negatives,
        )

    combined = [
        *wikiann_chunks,
        *selected_kaggle,
    ]

    (
        cleaned,
        duplicate_sequence_count,
        duplicate_record_count,
    ) = remove_cross_split_duplicates(
        combined,
    )

    report = validate_dataset(
        cleaned,
    )

    write_dataset_jsonl(
        output_path,
        cleaned,
    )

    source_counts: Counter[str] = Counter(
        record.source_dataset
        for record in cleaned
    )

    summary = CorpusBuildSummary(
        max_tokens_per_sequence=max_tokens,
        kaggle_negative_ratio=kaggle_negative_ratio,
        input_record_counts={
            "wikiann-en": len(
                wikiann_records,
            ),
            "kaggle-pii-educational-data": len(
                kaggle_records,
            ),
        },
        final_record_counts={
            "total": len(
                cleaned,
            ),
        },
        final_source_counts=dict(
            sorted(
                source_counts.items(),
            )
        ),
        final_split_counts=report.split_record_counts,
        final_token_count=report.token_count,
        final_label_counts=report.label_counts,
        kaggle_positive_chunks_kept=(
            kaggle_positive_count
        ),
        kaggle_negative_chunks_kept=(
            kaggle_negative_count
        ),
        kaggle_address_chunks_excluded=(
            kaggle_address_chunks_excluded
        ),
        cross_split_duplicate_sequence_count=(
            duplicate_sequence_count
        ),
        cross_split_duplicate_record_count_removed=(
            duplicate_record_count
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


def project_v1_record(
    record: ContextualPiiSequence,
) -> ContextualPiiSequence:
    """Project the canonical label set onto the V1 model label space."""

    labels = [
        (
            label
            if label in _V1_ENTITY_TAGS
            else ContextualPiiTag.OUTSIDE
        )
        for label in record.labels
    ]

    return record.model_copy(
        update={
            "labels": labels,
        }
    )


def chunk_record(
    record: ContextualPiiSequence,
    *,
    max_tokens: int,
) -> list[ContextualPiiSequence]:
    """Split one sequence without cutting through BIO entities."""

    if max_tokens < 1:
        raise ValueError(
            "max_tokens must be at least 1.",
        )

    output: list[
        ContextualPiiSequence
    ] = []

    start = 0
    chunk_index = 0

    while start < len(
        record.tokens,
    ):
        end = min(
            start + max_tokens,
            len(record.tokens),
        )

        if end < len(
            record.tokens,
        ):
            while (
                end > start
                and record.labels[
                    end
                ].value.startswith(
                    "I-",
                )
            ):
                end -= 1

        if end <= start:
            raise ValueError(
                "An entity span exceeds the configured "
                f"maximum sequence length of {max_tokens} tokens.",
            )

        tokens = record.tokens[
            start:end
        ]

        labels = record.labels[
            start:end
        ]

        output.append(
            ContextualPiiSequence(
                record_id=(
                    f"{record.record_id}-chunk-{chunk_index}"
                ),
                source_dataset=record.source_dataset,
                source_document_id=record.source_document_id,
                split=record.split,
                tokens=tokens,
                labels=labels,
            )
        )

        chunk_index += 1
        start = end

    return output


def remove_cross_split_duplicates(
    records: list[ContextualPiiSequence],
) -> tuple[
    list[ContextualPiiSequence],
    int,
    int,
]:
    """Remove every exact token sequence appearing in multiple splits."""

    sequence_splits: dict[
        str,
        set[DatasetSplit],
    ] = defaultdict(set)

    sequence_records: dict[
        str,
        list[ContextualPiiSequence],
    ] = defaultdict(list)

    for record in records:
        sequence_hash = _token_sequence_hash(
            record.tokens,
        )

        sequence_splits[
            sequence_hash
        ].add(
            record.split,
        )

        sequence_records[
            sequence_hash
        ].append(
            record,
        )

    duplicate_hashes = {
        sequence_hash
        for sequence_hash, splits
        in sequence_splits.items()
        if len(splits) > 1
    }

    removed_record_count = sum(
        len(
            sequence_records[
                sequence_hash
            ]
        )
        for sequence_hash in duplicate_hashes
    )

    cleaned = [
        record
        for record in records
        if _token_sequence_hash(
            record.tokens,
        )
        not in duplicate_hashes
    ]

    return (
        cleaned,
        len(
            duplicate_hashes,
        ),
        removed_record_count,
    )


def _contains_person(
    record: ContextualPiiSequence,
) -> bool:
    return any(
        label
        in {
            ContextualPiiTag.B_PERSON_NAME,
            ContextualPiiTag.I_PERSON_NAME,
        }
        for label in record.labels
    )


def _contains_address(
    record: ContextualPiiSequence,
) -> bool:
    return any(
        label in _ADDRESS_TAGS
        for label in record.labels
    )


def _is_entity_free(
    record: ContextualPiiSequence,
) -> bool:
    return all(
        label is ContextualPiiTag.OUTSIDE
        for label in record.labels
    )


def _stable_record_hash(
    record: ContextualPiiSequence,
) -> str:
    return hashlib.sha256(
        record.record_id.encode(
            "utf-8",
        )
    ).hexdigest()


def _token_sequence_hash(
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
    """Build the V1 contextual PII corpus."""

    parser = argparse.ArgumentParser(
        description=(
            "Build the clean Mask-Vault V1 "
            "contextual PII training corpus."
        )
    )

    parser.add_argument(
        "--wikiann",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--kaggle",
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
        "--max-tokens",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--kaggle-negative-ratio",
        type=float,
        default=1.0,
    )

    args = parser.parse_args()

    summary = build_v1_corpus(
        wikiann_path=args.wikiann,
        kaggle_path=args.kaggle,
        output_path=args.output,
        summary_path=args.summary,
        max_tokens=args.max_tokens,
        kaggle_negative_ratio=(
            args.kaggle_negative_ratio
        ),
    )

    print(
        json.dumps(
            summary.model_dump(
                mode="json",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
