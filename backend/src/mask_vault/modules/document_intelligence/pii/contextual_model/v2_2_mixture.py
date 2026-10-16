"""Build the Mask-Vault contextual PII V2.2 training mixture."""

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

DEFAULT_BOUNDARY_CORPUS = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_boundary_v2_1.jsonl"
)

DEFAULT_CORRECTIVE_CORPUS = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_corrective_v2_2.jsonl"
)

DEFAULT_OUTPUT = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_v2_2_mixture.jsonl"
)

DEFAULT_SUMMARY = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_v2_2_mixture_summary.json"
)

DEFAULT_VOCABULARY = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_v2_2_vocab_freq1.json"
)

DEFAULT_VOCABULARY_SUMMARY = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_v2_2_vocab_freq1_summary.json"
)


DEFAULT_DOCUMENT_TRAIN_REPEAT = 2
DEFAULT_DOCUMENT_VALIDATION_REPEAT = 3
DEFAULT_V1_VALIDATION_LIMIT = 2500

EXPECTED_V1_TRAIN = 21235
EXPECTED_DOCUMENT_TRAIN = 1020
EXPECTED_DOCUMENT_VALIDATION = 198
EXPECTED_BOUNDARY_TRAIN = 2400
EXPECTED_CORRECTIVE_TRAIN = 1000

EXPECTED_FINAL_TRAIN = 26675
EXPECTED_FINAL_VALIDATION = 3094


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
            payload = record.model_dump()

            payload["record_id"] = (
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


def _assert_expected_count(
    *,
    name: str,
    records: list[ContextualPiiSequence],
    expected: int,
) -> None:
    actual = len(
        records
    )

    if actual != expected:
        raise RuntimeError(
            f"Unexpected {name} count: "
            f"{actual}; expected {expected}."
        )


def build_v2_2_mixture(
    *,
    v1_corpus_path: Path,
    document_corpus_path: Path,
    boundary_corpus_path: Path,
    corrective_corpus_path: Path,
    output_path: Path,
    summary_path: Path,
    vocabulary_path: Path,
    vocabulary_summary_path: Path,
    document_train_repeat: int,
    document_validation_repeat: int,
    v1_validation_limit: int,
) -> dict[str, object]:
    """Build the V2.2 train/validation mixture."""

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

    document_records = load_dataset_jsonl(
        document_corpus_path
    )

    boundary_records = load_dataset_jsonl(
        boundary_corpus_path
    )

    corrective_records = load_dataset_jsonl(
        corrective_corpus_path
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

    boundary_training = (
        _records_for_split(
            boundary_records,
            "train",
        )
    )

    corrective_training = (
        _records_for_split(
            corrective_records,
            "train",
        )
    )

    if any(
        record.split != "train"
        for record in boundary_records
    ):
        raise RuntimeError(
            "Boundary corpus contains "
            "non-training records."
        )

    if any(
        record.split != "train"
        for record in corrective_records
    ):
        raise RuntimeError(
            "Corrective corpus contains "
            "non-training records."
        )

    _assert_expected_count(
        name="V1 training",
        records=v1_training,
        expected=EXPECTED_V1_TRAIN,
    )

    _assert_expected_count(
        name="document training",
        records=document_training,
        expected=EXPECTED_DOCUMENT_TRAIN,
    )

    _assert_expected_count(
        name="document validation",
        records=document_validation,
        expected=EXPECTED_DOCUMENT_VALIDATION,
    )

    _assert_expected_count(
        name="boundary training",
        records=boundary_training,
        expected=EXPECTED_BOUNDARY_TRAIN,
    )

    _assert_expected_count(
        name="corrective training",
        records=corrective_training,
        expected=EXPECTED_CORRECTIVE_TRAIN,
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
            repeat=document_train_repeat,
            weight_name=(
                "v2-2-document-train"
            ),
        )
    )

    weighted_document_validation = (
        _weighted_copies(
            document_validation,
            repeat=(
                document_validation_repeat
            ),
            weight_name=(
                "v2-2-document-validation"
            ),
        )
    )

    final_training = (
        v1_training
        + weighted_document_training
        + boundary_training
        + corrective_training
    )

    final_validation = (
        v1_validation
        + weighted_document_validation
    )

    if len(final_training) != (
        EXPECTED_FINAL_TRAIN
    ):
        raise RuntimeError(
            "Unexpected final training count: "
            f"{len(final_training)}"
        )

    if len(final_validation) != (
        EXPECTED_FINAL_VALIDATION
    ):
        raise RuntimeError(
            "Unexpected final validation count: "
            f"{len(final_validation)}"
        )

    mixture = (
        final_training
        + final_validation
    )

    if any(
        record.split == "test"
        for record in mixture
    ):
        raise RuntimeError(
            "Test records were included "
            "in the V2.2 mixture."
        )

    record_ids = [
        record.record_id
        for record in mixture
    ]

    if len(record_ids) != len(
        set(record_ids)
    ):
        raise RuntimeError(
            "Duplicate record IDs exist "
            "in the V2.2 mixture."
        )

    report = validate_dataset(
        mixture
    )

    _write_jsonl(
        output_path,
        mixture,
    )

    vocabulary = build_vocabulary(
        final_training,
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

    boundary_training_share = (
        len(
            boundary_training
        )
        / len(
            final_training
        )
    )

    corrective_training_share = (
        len(
            corrective_training
        )
        / len(
            final_training
        )
    )

    synthetic_training_share = (
        (
            len(
                weighted_document_training
            )
            + len(
                boundary_training
            )
            + len(
                corrective_training
            )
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
        "mixture_version": "v2.2",
        "strategy": (
            "V1 general-domain retention plus "
            "document-domain, boundary-focused, "
            "and targeted corrective augmentation"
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
        "boundary_train_records": len(
            boundary_training
        ),
        "corrective_train_records": len(
            corrective_training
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
        "boundary_training_share": round(
            boundary_training_share,
            6,
        ),
        "corrective_training_share": round(
            corrective_training_share,
            6,
        ),
        "synthetic_training_share": round(
            synthetic_training_share,
            6,
        ),
        "document_validation_share": round(
            document_validation_share,
            6,
        ),
        "test_records_included": 0,
        "v1_test_used_for_training": False,
        "document_test_used_for_training": False,
        "boundary_test_used_for_training": False,
        "corrective_test_used_for_training": False,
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
        "vocabulary": vocabulary_stats,
        "vocabulary_minimum_frequency": 1,
        "selection_note": (
            "V2.2 keeps the validation composition "
            "identical to V2 and V2.1. The document "
            "training repeat is reduced from three "
            "to two while the V2.2 corrective corpus "
            "is added. All test records remain excluded."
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
            "Build the Mask-Vault contextual "
            "PII V2.2 training mixture."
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
        "--boundary-corpus",
        type=Path,
        default=DEFAULT_BOUNDARY_CORPUS,
    )

    parser.add_argument(
        "--corrective-corpus",
        type=Path,
        default=DEFAULT_CORRECTIVE_CORPUS,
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

    summary = build_v2_2_mixture(
        v1_corpus_path=args.v1_corpus,
        document_corpus_path=(
            args.document_corpus
        ),
        boundary_corpus_path=(
            args.boundary_corpus
        ),
        corrective_corpus_path=(
            args.corrective_corpus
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