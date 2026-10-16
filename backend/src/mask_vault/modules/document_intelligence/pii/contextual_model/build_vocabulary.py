"""Build and evaluate the Mask-Vault contextual PII vocabulary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    load_dataset_jsonl,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.vocabulary import (
    build_vocabulary,
    save_vocabulary,
    vocabulary_statistics,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.vocabulary_analysis import (
    analyze_vocabulary_coverage,
)


def main() -> None:
    """Build vocabulary from train only and report validation coverage."""

    parser = argparse.ArgumentParser(
        description=(
            "Build the Mask-Vault contextual PII vocabulary "
            "strictly from training data."
        )
    )

    parser.add_argument(
        "--dataset",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--vocabulary",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--summary",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--minimum-token-frequency",
        type=int,
        default=2,
    )

    args = parser.parse_args()

    records = load_dataset_jsonl(
        args.dataset,
    )

    training_records = [
        record
        for record in records
        if record.split == "train"
    ]

    validation_records = [
        record
        for record in records
        if record.split == "validation"
    ]

    if not training_records:
        raise ValueError(
            "Dataset does not contain training records.",
        )

    if not validation_records:
        raise ValueError(
            "Dataset does not contain validation records.",
        )

    vocabulary = build_vocabulary(
        training_records,
        minimum_token_frequency=(
            args.minimum_token_frequency
        ),
    )

    save_vocabulary(
        args.vocabulary,
        vocabulary,
    )

    training_coverage = analyze_vocabulary_coverage(
        training_records,
        vocabulary,
    )

    validation_coverage = analyze_vocabulary_coverage(
        validation_records,
        vocabulary,
    )

    summary = {
        "minimum_token_frequency": (
            args.minimum_token_frequency
        ),
        "vocabulary": vocabulary_statistics(
            vocabulary,
        ),
        "training_coverage": (
            training_coverage.model_dump(
                mode="json",
            )
        ),
        "validation_coverage": (
            validation_coverage.model_dump(
                mode="json",
            )
        ),
        "test_split_used": False,
    }

    args.summary.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.summary.write_text(
        json.dumps(
            summary,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
