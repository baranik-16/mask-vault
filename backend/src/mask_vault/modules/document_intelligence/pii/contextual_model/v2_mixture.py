"""Build the Mask-Vault contextual PII V2 training mixture."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    ContextualPiiSequence,
    DatasetSplit,
    load_dataset_jsonl,
    validate_dataset,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.vocabulary import (
    build_vocabulary,
    save_vocabulary,
    vocabulary_statistics,
    write_statistics,
)

DEFAULT_V1_CORPUS = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_v1.jsonl"
)

DEFAULT_DOCUMENT_CORPUS = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_document_v2.jsonl"
)

DEFAULT_OUTPUT = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_v2_mixture.jsonl"
)

DEFAULT_SUMMARY = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_v2_mixture_summary.json"
)

DEFAULT_VOCABULARY = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_v2_vocab_freq1.json"
)

DEFAULT_VOCABULARY_SUMMARY = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_v2_vocab_freq1_summary.json"
)

DEFAULT_DOCUMENT_TRAIN_REPEAT = 5
DEFAULT_DOCUMENT_VALIDATION_REPEAT = 3
DEFAULT_V1_VALIDATION_LIMIT = 2500


def _records_for_split(
    records: list[ContextualPiiSequence],
    split: DatasetSplit,
) -> list[ContextualPiiSequence]:
    return [
        record
        for record in records
        if record.split == split
    ]


def _stable_validation_subset(
    records: list[ContextualPiiSequence],
    *,
    maximum_records: int,
) -> list[ContextualPiiSequence]:
    if maximum_records < 1:
        raise ValueError(
            "maximum_records must be at least 1."
        )

    ordered = sorted(
        records,
        key=lambda record: hashlib.sha256(
            record.record_id.encode(
                "utf-8"
            )
        ).hexdigest(),
    )

    return ordered[
        :maximum_records
    ]


def _weighted_copies(
    records: list[ContextualPiiSequence],
    *,
    repeat: int,
    weight_name: str,
) -> list[ContextualPiiSequence]:
    if repeat < 1:
        raise ValueError(
            "repeat must be at least 1."
        )

    output: list[
        ContextualPiiSequence
    ] = []

    for repetition in range(
        1,
        repeat + 1,
    ):
        for record in records:
            payload = (
                record.model_dump()
            )

            payload[
                "record_id"
            ] = (
                f"{record.record_id}"
                f"::{weight_name}"
                f"::{repetition:02d}"
            )

            output.append(
                ContextualPiiSequence.model_validate(
                    payload
                )
            )

    return output


def _write_jsonl(
    path: Path,
    records: list[ContextualPiiSequence],
) -> None:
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
                record.model_dump_json()
            )
            handle.write(
                "\n"
            )


def _source_counts(
    records: list[ContextualPiiSequence],
) -> dict[str, int]:
    counts = Counter(
        record.source_dataset
        for record in records
    )

    return dict(
        sorted(
            counts.items()
        )
    )


def _label_counts(
    records: list[ContextualPiiSequence],
) -> dict[str, int]:
    counts: Counter[str] = (
        Counter()
    )

    for record in records:
        counts.update(
            label.value
            for label in record.labels
        )

    return dict(
        sorted(
            counts.items()
        )
    )


def build_v2_mixture(
    *,
    v1_corpus_path: Path,
    document_corpus_path: Path,
    output_path: Path,
    summary_path: Path,
    vocabulary_path: Path,
    vocabulary_summary_path: Path,
    document_train_repeat: int,
    document_validation_repeat: int,
    v1_validation_limit: int,
) -> dict[str, object]:
    """Build the weighted V2 train/validation corpus and vocabulary."""

    if document_train_repeat < 1:
        raise ValueError(
            "document_train_repeat must be at least 1."
        )

    if document_validation_repeat < 1:
        raise ValueError(
            "document_validation_repeat must be at least 1."
        )

    if v1_validation_limit < 1:
        raise ValueError(
            "v1_validation_limit must be at least 1."
        )

    v1_records = load_dataset_jsonl(
        v1_corpus_path
    )

    document_records = (
        load_dataset_jsonl(
            document_corpus_path
        )
    )

    v1_training = _records_for_split(
        v1_records,
        "train",
    )

    v1_validation_all = (
        _records_for_split(
            v1_records,
            "validation",
        )
    )

    document_training = (
        _records_for_split(
            document_records,
            "train",
        )
    )

    document_validation = (
        _records_for_split(
            document_records,
            "validation",
        )
    )

    if not v1_training:
        raise RuntimeError(
            "V1 corpus contains no training records."
        )

    if not v1_validation_all:
        raise RuntimeError(
            "V1 corpus contains no validation records."
        )

    if not document_training:
        raise RuntimeError(
            "Document corpus contains no training records."
        )

    if not document_validation:
        raise RuntimeError(
            "Document corpus contains no validation records."
        )

    v1_validation = (
        _stable_validation_subset(
            v1_validation_all,
            maximum_records=(
                v1_validation_limit
            ),
        )
    )

    weighted_document_training = (
        _weighted_copies(
            document_training,
            repeat=(
                document_train_repeat
            ),
            weight_name="v2-train-weight",
        )
    )

    weighted_document_validation = (
        _weighted_copies(
            document_validation,
            repeat=(
                document_validation_repeat
            ),
            weight_name=(
                "v2-validation-weight"
            ),
        )
    )

    final_training = (
        v1_training
        + weighted_document_training
    )

    final_validation = (
        v1_validation
        + weighted_document_validation
    )

    mixture = (
        final_training
        + final_validation
    )

    report = validate_dataset(
        mixture
    )

    unexpected_test_records = [
        record.record_id
        for record in mixture
        if record.split == "test"
    ]

    if unexpected_test_records:
        raise RuntimeError(
            "Test records were included in the V2 mixture."
        )

    record_ids = [
        record.record_id
        for record in mixture
    ]

    if len(record_ids) != len(
        set(
            record_ids
        )
    ):
        raise RuntimeError(
            "Duplicate record IDs exist in the V2 mixture."
        )

    _write_jsonl(
        output_path,
        mixture,
    )

    training_records = (
        _records_for_split(
            mixture,
            "train",
        )
    )

    vocabulary = build_vocabulary(
        training_records,
        minimum_token_frequency=1,
    )

    save_vocabulary(
        vocabulary_path,
        vocabulary,
    )

    vocabulary_stats = (
        vocabulary_statistics(
            vocabulary
        )
    )

    write_statistics(
        vocabulary_summary_path,
        vocabulary_stats,
    )

    document_training_share = (
        len(
            weighted_document_training
        )
        / len(
            final_training
        )
    )

    document_validation_share = (
        len(
            weighted_document_validation
        )
        / len(
            final_validation
        )
    )

    summary: dict[
        str,
        object,
    ] = {
        "mixture_version": "v2",
        "strategy": (
            "V1 general-domain retention plus "
            "weighted document-domain augmentation"
        ),
        "v1_train_records": len(
            v1_training
        ),
        "v1_validation_records_available": len(
            v1_validation_all
        ),
        "v1_validation_records_selected": len(
            v1_validation
        ),
        "document_train_records_original": len(
            document_training
        ),
        "document_validation_records_original": len(
            document_validation
        ),
        "document_train_repeat": (
            document_train_repeat
        ),
        "document_validation_repeat": (
            document_validation_repeat
        ),
        "document_train_records_weighted": len(
            weighted_document_training
        ),
        "document_validation_records_weighted": len(
            weighted_document_validation
        ),
        "final_train_records": len(
            final_training
        ),
        "final_validation_records": len(
            final_validation
        ),
        "document_training_share": round(
            document_training_share,
            6,
        ),
        "document_validation_share": round(
            document_validation_share,
            6,
        ),
        "test_records_included": 0,
        "v1_test_used_for_training": False,
        "document_test_used_for_training": False,
        "training_source_counts": (
            _source_counts(
                final_training
            )
        ),
        "validation_source_counts": (
            _source_counts(
                final_validation
            )
        ),
        "training_label_counts": (
            _label_counts(
                final_training
            )
        ),
        "validation_label_counts": (
            _label_counts(
                final_validation
            )
        ),
        "validated_record_count": (
            report.record_count
        ),
        "validated_token_count": (
            report.token_count
        ),
        "validated_split_counts": (
            report.split_record_counts
        ),
        "vocabulary": (
            vocabulary_stats
        ),
        "vocabulary_minimum_frequency": 1,
        "selection_note": (
            "Only train and validation records "
            "are present. V1 and document-domain "
            "test records remain excluded."
        ),
    }

    summary_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    return summary


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the Mask-Vault contextual PII "
            "V2 weighted training mixture."
        )
    )

    parser.add_argument(
        "--v1-corpus",
        type=Path,
        default=DEFAULT_V1_CORPUS,
    )

    parser.add_argument(
        "--document-corpus",
        type=Path,
        default=DEFAULT_DOCUMENT_CORPUS,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    parser.add_argument(
        "--summary",
        type=Path,
        default=DEFAULT_SUMMARY,
    )

    parser.add_argument(
        "--vocabulary",
        type=Path,
        default=DEFAULT_VOCABULARY,
    )

    parser.add_argument(
        "--vocabulary-summary",
        type=Path,
        default=(
            DEFAULT_VOCABULARY_SUMMARY
        ),
    )

    parser.add_argument(
        "--document-train-repeat",
        type=int,
        default=(
            DEFAULT_DOCUMENT_TRAIN_REPEAT
        ),
    )

    parser.add_argument(
        "--document-validation-repeat",
        type=int,
        default=(
            DEFAULT_DOCUMENT_VALIDATION_REPEAT
        ),
    )

    parser.add_argument(
        "--v1-validation-limit",
        type=int,
        default=(
            DEFAULT_V1_VALIDATION_LIMIT
        ),
    )

    return parser.parse_args()


def main() -> None:
    args = _parse_arguments()

    summary = build_v2_mixture(
        v1_corpus_path=args.v1_corpus,
        document_corpus_path=(
            args.document_corpus
        ),
        output_path=args.output,
        summary_path=args.summary,
        vocabulary_path=args.vocabulary,
        vocabulary_summary_path=(
            args.vocabulary_summary
        ),
        document_train_repeat=(
            args.document_train_repeat
        ),
        document_validation_repeat=(
            args.document_validation_repeat
        ),
        v1_validation_limit=(
            args.v1_validation_limit
        ),
    )

    print(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()