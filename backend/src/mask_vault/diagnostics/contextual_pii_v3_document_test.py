"""One-time final document-domain evaluation for contextual PII V3."""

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
    "contextual_pii_document_v3_test.jsonl"
)

CHECKPOINT_PATH = Path(
    "data/contextual_pii/processed/model_runs/"
    "contextual_pii_v3_cpu_seed42/best.pt"
)

VOCABULARY_PATH = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_v3_vocab_freq1.json"
)

RESULT_PATH = Path(
    "data/contextual_pii/processed/model_runs/"
    "contextual_pii_v3_cpu_seed42/"
    "document_test_result.json"
)

EXPECTED_CHECKPOINT_SHA256 = (
    "eb58096da1baec8bdb980e1b165b4a00"
    "b1b70267cf0ffec6af5fea5d760f25ba"
)

EXPECTED_VOCABULARY_SHA256 = (
    "0c179fabdfab6f1ff239546f505bbce2"
    "9971983a6cfbb8955a320ce86b8c0ec5"
)

EXPECTED_TEST_CORPUS_SHA256 = (
    "73b83a18053198dd69f3f9f01bd2f9d"
    "29ca4701bd36a102ad602b89dfbacca70"
)

EXPECTED_TEST_RECORDS = 550
PREDECLARED_MACRO_F1_GATE = 0.80
BATCH_SIZE = 64


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        while chunk := handle.read(
            1024 * 1024
        ):
            digest.update(chunk)

    return digest.hexdigest()


def _verify_fingerprint(
    *,
    path: Path,
    expected_sha256: str,
    artifact_name: str,
) -> str:
    actual_sha256 = _sha256(
        path
    )

    if actual_sha256 != expected_sha256:
        raise RuntimeError(
            f"{artifact_name} SHA256 mismatch. "
            f"Expected {expected_sha256}, "
            f"received {actual_sha256}."
        )

    return actual_sha256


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
            "The final V3 test must not be rerun."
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

    checkpoint_sha256 = (
        _verify_fingerprint(
            path=CHECKPOINT_PATH,
            expected_sha256=(
                EXPECTED_CHECKPOINT_SHA256
            ),
            artifact_name=(
                "Frozen V3 checkpoint"
            ),
        )
    )

    vocabulary_sha256 = (
        _verify_fingerprint(
            path=VOCABULARY_PATH,
            expected_sha256=(
                EXPECTED_VOCABULARY_SHA256
            ),
            artifact_name=(
                "Frozen V3 vocabulary"
            ),
        )
    )

    test_corpus_sha256 = (
        _verify_fingerprint(
            path=DOCUMENT_CORPUS,
            expected_sha256=(
                EXPECTED_TEST_CORPUS_SHA256
            ),
            artifact_name=(
                "Sealed V3 test corpus"
            ),
        )
    )

    records = load_dataset_jsonl(
        DOCUMENT_CORPUS
    )

    if len(
        records
    ) != EXPECTED_TEST_RECORDS:
        raise RuntimeError(
            "Unexpected V3 test "
            "record count: "
            f"{len(records)}"
        )

    if any(
        record.split != "test"
        for record in records
    ):
        raise RuntimeError(
            "Non-test records detected in "
            "the sealed V3 test corpus."
        )

    record_ids = [
        record.record_id
        for record in records
    ]

    if len(
        record_ids
    ) != len(
        set(record_ids)
    ):
        raise RuntimeError(
            "Duplicate V3 test "
            "record IDs detected."
        )

    vocabulary = load_vocabulary(
        VOCABULARY_PATH
    )

    dataset = ContextualPiiTensorDataset(
        records,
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

    gate_passed = (
        metrics.macro_f1
        >= PREDECLARED_MACRO_F1_GATE
    )

    output = {
        "selected_model": (
            "contextual_pii_v3"
        ),
        "evaluation": (
            "final_document_domain_test"
        ),
        "evaluation_layer": (
            "native_sequence_model"
        ),
        "record_count": len(
            records
        ),
        "batch_size": BATCH_SIZE,
        "checkpoint": str(
            CHECKPOINT_PATH
        ),
        "checkpoint_sha256": (
            checkpoint_sha256
        ),
        "vocabulary": str(
            VOCABULARY_PATH
        ),
        "vocabulary_sha256": (
            vocabulary_sha256
        ),
        "test_corpus": str(
            DOCUMENT_CORPUS
        ),
        "test_corpus_sha256": (
            test_corpus_sha256
        ),
        "predeclared_macro_f1_gate": (
            PREDECLARED_MACRO_F1_GATE
        ),
        "macro_f1_gate_passed": (
            gate_passed
        ),
        "test_data_used": True,
        "model_selection_completed_before_test": True,
        "metrics": _evaluation_payload(
            metrics
        ),
        "scope_note": (
            "Final one-time evaluation of the "
            "frozen V3 checkpoint on the "
            "550-record sealed synthetic "
            "document-domain test split. "
            "Model selection was completed "
            "before opening this test set. "
            "No training or model selection "
            "is performed here."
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