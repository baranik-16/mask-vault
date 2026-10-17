"""Build the Mask-Vault contextual PII V3 development mixture."""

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

DEFAULT_V3_DEV_CORPUS = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_document_v3_dev.jsonl"
)

DEFAULT_OUTPUT = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_v3_mixture.jsonl"
)

DEFAULT_SUMMARY = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_v3_mixture_summary.json"
)

DEFAULT_VOCABULARY = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_v3_vocab_freq1.json"
)

DEFAULT_VOCABULARY_SUMMARY = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_v3_vocab_freq1_summary.json"
)

EXPECTED_V3_DEV_SHA256 = (
    "0d852a6c5a6561a90e9bbf9a4c7ee045"
    "8b64a81ab4a292771989ac49bac7c02d"
)

DEFAULT_DOCUMENT_TRAIN_REPEAT = 2
DEFAULT_V1_VALIDATION_LIMIT = 2500


def _sha256(
    path: Path,
) -> str:
    digest = hashlib.sha256()

    with path.open(
        "rb"
    ) as handle:
        while chunk := handle.read(
            1024 * 1024
        ):
            digest.update(
                chunk
            )

    return digest.hexdigest()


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
    counts: Counter[str] = Counter()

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


def build_v3_mixture(
    *,
    v1_corpus_path: Path,
    v3_dev_corpus_path: Path,
    output_path: Path,
    summary_path: Path,
    vocabulary_path: Path,
    vocabulary_summary_path: Path,
    document_train_repeat: int,
    v1_validation_limit: int,
) -> dict[str, object]:
    """Build the V3 train/validation mixture and training vocabulary."""

    if document_train_repeat < 1:
        raise ValueError(
            "document_train_repeat must be at least 1."
        )

    if v1_validation_limit < 1:
        raise ValueError(
            "v1_validation_limit must be at least 1."
        )

    if not v3_dev_corpus_path.is_file():
        raise FileNotFoundError(
            v3_dev_corpus_path
        )

    actual_v3_sha256 = _sha256(
        v3_dev_corpus_path
    )

    if (
        actual_v3_sha256
        != EXPECTED_V3_DEV_SHA256
    ):
        raise RuntimeError(
            "V3 development corpus SHA256 "
            "does not match the frozen corpus. "
            f"Expected {EXPECTED_V3_DEV_SHA256}, "
            f"received {actual_v3_sha256}."
        )

    v1_records = load_dataset_jsonl(
        v1_corpus_path
    )

    v3_dev_records = load_dataset_jsonl(
        v3_dev_corpus_path
    )

    unexpected_v3_test_records = [
        record.record_id
        for record in v3_dev_records
        if record.split == "test"
    ]

    if unexpected_v3_test_records:
        raise RuntimeError(
            "The V3 development corpus contains "
            "test records."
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
            v3_dev_records,
            "train",
        )
    )

    document_validation = (
        _records_for_split(
            v3_dev_records,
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
            "V3 development corpus contains "
            "no training records."
        )

    if not document_validation:
        raise RuntimeError(
            "V3 development corpus contains "
            "no validation records."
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
            weight_name=(
                "v3-document-train"
            ),
        )
    )

    final_training = (
        v1_training
        + weighted_document_training
    )

    final_validation = (
        v1_validation
        + document_validation
    )

    mixture = (
        final_training
        + final_validation
    )

    unexpected_test_records = [
        record.record_id
        for record in mixture
        if record.split == "test"
    ]

    if unexpected_test_records:
        raise RuntimeError(
            "Test records were included "
            "in the V3 mixture."
        )

    record_ids = [
        record.record_id
        for record in mixture
    ]

    if len(
        record_ids
    ) != len(
        set(
            record_ids
        )
    ):
        raise RuntimeError(
            "Duplicate record IDs exist "
            "in the V3 mixture."
        )

    report = validate_dataset(
        mixture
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
            document_validation
        )
        / len(
            final_validation
        )
    )

    summary: dict[
        str,
        object,
    ] = {
        "mixture_version": "v3",
        "strategy": (
            "V1 general-domain retention plus "
            "fresh V3 document-domain development data"
        ),
        "v3_development_sha256": (
            actual_v3_sha256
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
        "document_train_records_weighted": len(
            weighted_document_training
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
        "v3_test_used_for_training": False,
        "v3_test_file_loaded": False,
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
            "Only V1/V3 train and validation "
            "records are present. The sealed "
            "V3 test file is never loaded."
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
            "V3 development mixture."
        )
    )

    parser.add_argument(
        "--v1-corpus",
        type=Path,
        default=DEFAULT_V1_CORPUS,
    )

    parser.add_argument(
        "--v3-dev-corpus",
        type=Path,
        default=DEFAULT_V3_DEV_CORPUS,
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
        "--v1-validation-limit",
        type=int,
        default=(
            DEFAULT_V1_VALIDATION_LIMIT
        ),
    )

    return parser.parse_args()


def main() -> None:
    args = _parse_arguments()

    summary = build_v3_mixture(
        v1_corpus_path=args.v1_corpus,
        v3_dev_corpus_path=(
            args.v3_dev_corpus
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