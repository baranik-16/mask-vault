"""One-time final document-domain evaluation for contextual PII V2.1."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    load_dataset_jsonl,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.tensor_data import (
    ContextualPiiTensorDataset,
    make_collate_fn,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.train_contextual_model import (
    _reload_checkpoint,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.training import (
    EntityMetrics,
    EvaluationMetrics,
    evaluate_model,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.vocabulary import (
    load_vocabulary,
)

DOCUMENT_CORPUS = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_document_v2.jsonl"
)

CHECKPOINT_PATH = Path(
    "data/contextual_pii/processed/model_runs/"
    "contextual_pii_v2_1_cpu_seed42/best.pt"
)

VOCABULARY_PATH = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_v2_1_vocab_freq1.json"
)

RESULT_PATH = Path(
    "data/contextual_pii/processed/model_runs/"
    "contextual_pii_v2_1_cpu_seed42/"
    "document_test_result.json"
)

EXPECTED_TEST_RECORDS = 198
BATCH_SIZE = 64


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        while chunk := handle.read(
            1024 * 1024
        ):
            digest.update(chunk)

    return digest.hexdigest()


def _metric_payload(
    metrics: EntityMetrics,
) -> dict[str, float | int]:
    return {
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
        "true_positive": (
            metrics.true_positive
        ),
        "false_positive": (
            metrics.false_positive
        ),
        "false_negative": (
            metrics.false_negative
        ),
    }


def _evaluation_payload(
    metrics: EvaluationMetrics,
) -> dict[str, object]:
    per_entity: dict[
        str,
        dict[str, float | int],
    ] = {}

    for entity_type, values in (
        metrics.per_entity.items()
    ):
        per_entity[
            entity_type
        ] = _metric_payload(
            values
        )

    return {
        "loss": metrics.loss,
        "micro": _metric_payload(
            metrics.micro
        ),
        "macro_f1": (
            metrics.macro_f1
        ),
        "per_entity": per_entity,
    }


def main() -> None:
    if RESULT_PATH.exists():
        raise RuntimeError(
            "Document test result already exists. "
            "The final test must not be rerun."
        )

    if not DOCUMENT_CORPUS.is_file():
        raise FileNotFoundError(
            DOCUMENT_CORPUS
        )

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            CHECKPOINT_PATH
        )

    if not VOCABULARY_PATH.is_file():
        raise FileNotFoundError(
            VOCABULARY_PATH
        )

    records = load_dataset_jsonl(
        DOCUMENT_CORPUS
    )

    test_records = [
        record
        for record in records
        if record.split == "test"
    ]

    if len(
        test_records
    ) != EXPECTED_TEST_RECORDS:
        raise RuntimeError(
            "Unexpected document test "
            "record count: "
            f"{len(test_records)}"
        )

    record_ids = [
        record.record_id
        for record in test_records
    ]

    if len(
        record_ids
    ) != len(
        set(record_ids)
    ):
        raise RuntimeError(
            "Duplicate document test "
            "record IDs detected."
        )

    if any(
        record.split != "test"
        for record in test_records
    ):
        raise RuntimeError(
            "Non-test records entered "
            "final evaluation."
        )

    vocabulary = load_vocabulary(
        VOCABULARY_PATH
    )

    dataset = ContextualPiiTensorDataset(
        test_records,
        vocabulary,
        max_characters_per_token=32,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=make_collate_fn(
            vocabulary
        ),
    )

    device = torch.device(
        "cpu"
    )

    model = _reload_checkpoint(
        checkpoint_path=CHECKPOINT_PATH,
        device=device,
    )

    metrics = evaluate_model(
        model=model,
        batches=loader,
        device=device,
    )

    output = {
        "selected_model": (
            "contextual_pii_v2_1"
        ),
        "evaluation": (
            "final_document_domain_test"
        ),
        "evaluation_layer": (
            "native_sequence_model"
        ),
        "record_count": len(
            test_records
        ),
        "batch_size": BATCH_SIZE,
        "checkpoint": str(
            CHECKPOINT_PATH
        ),
        "checkpoint_sha256": _sha256(
            CHECKPOINT_PATH
        ),
        "vocabulary": str(
            VOCABULARY_PATH
        ),
        "vocabulary_sha256": _sha256(
            VOCABULARY_PATH
        ),
        "test_data_used": True,
        "model_selection_completed_before_test": True,
        "metrics": _evaluation_payload(
            metrics
        ),
        "scope_note": (
            "Final one-time evaluation of the "
            "frozen V2.1 checkpoint on the "
            "198-record document-domain test "
            "split. No model selection or "
            "training is performed here."
        ),
    }

    RESULT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULT_PATH.write_text(
        json.dumps(
            output,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        json.dumps(
            output,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()