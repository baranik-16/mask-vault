"""Small-set memorization diagnostic for the contextual PII model."""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    ContextualPiiSequence,
    load_dataset_jsonl,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.model import (
    ContextualPiiEncoderConfig,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.sequence_model import (
    ContextualPiiModel,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.tensor_data import (
    ContextualPiiTensorDataset,
    make_collate_fn,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.training import (
    evaluate_model,
    set_training_seed,
    train_one_epoch,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.vocabulary import (
    PAD_CHARACTER,
    PAD_TOKEN,
    UNK_TOKEN,
    load_vocabulary,
)

CORPUS_PATH = Path(
    "data/contextual_pii/processed/contextual_pii_v1.jsonl"
)

VOCABULARY_PATH = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_v1_vocab_freq1.json"
)

TARGET_LABELS = (
    "B-PERSON_NAME",
    "B-ORGANIZATION",
    "B-LOCATION",
)

EXAMPLES_PER_ENTITY = 16
MAXIMUM_EPOCHS = 40
TARGET_MICRO_F1 = 0.90
TARGET_MACRO_F1 = 0.85


def _contains_label(
    record: ContextualPiiSequence,
    target: str,
) -> bool:
    return any(
        label.value == target
        for label in record.labels
    )


def _select_diagnostic_records(
    records: list[ContextualPiiSequence],
) -> list[ContextualPiiSequence]:
    generator = random.Random(
        42
    )

    selected: dict[
        str,
        ContextualPiiSequence,
    ] = {}

    for target in TARGET_LABELS:
        candidates = [
            record
            for record in records
            if _contains_label(
                record,
                target,
            )
        ]

        if len(candidates) < EXAMPLES_PER_ENTITY:
            raise RuntimeError(
                f"Not enough training examples for {target}: "
                f"{len(candidates)}"
            )

        for record in generator.sample(
            candidates,
            EXAMPLES_PER_ENTITY,
        ):
            selected[
                record.record_id
            ] = record

    return list(
        selected.values()
    )


def main() -> None:
    set_training_seed(
        42
    )

    records = load_dataset_jsonl(
        CORPUS_PATH
    )

    training_records = [
        record
        for record in records
        if record.split == "train"
    ]

    diagnostic_records = (
        _select_diagnostic_records(
            training_records
        )
    )

    vocabulary = load_vocabulary(
        VOCABULARY_PATH
    )

    dataset = ContextualPiiTensorDataset(
        diagnostic_records,
        vocabulary,
        max_characters_per_token=32,
    )

    collate = make_collate_fn(
        vocabulary
    )

    generator = torch.Generator()
    generator.manual_seed(
        42
    )

    training_loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=True,
        collate_fn=collate,
        num_workers=0,
        generator=generator,
    )

    evaluation_loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        collate_fn=collate,
        num_workers=0,
    )

    config = ContextualPiiEncoderConfig(
        token_vocabulary_size=len(
            vocabulary.token_to_id
        ),
        character_vocabulary_size=len(
            vocabulary.character_to_id
        ),
        token_padding_id=vocabulary.token_to_id[
            PAD_TOKEN
        ],
        token_unknown_id=vocabulary.token_to_id[
            UNK_TOKEN
        ],
        character_padding_id=vocabulary.character_to_id[
            PAD_CHARACTER
        ],
        word_embedding_dim=128,
        character_embedding_dim=32,
        character_channels=64,
        character_kernel_size=3,
        lstm_hidden_size=128,
        dropout=0.0,
        word_dropout=0.0,
    )

    model = ContextualPiiModel(
        config
    )

    device = torch.device(
        "cpu"
    )

    model.to(
        device
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-3,
        weight_decay=0.0,
    )

    print(
        json.dumps(
            {
                "purpose": "memorization diagnostic",
                "device": str(
                    device
                ),
                "record_count": len(
                    diagnostic_records
                ),
                "maximum_epochs": MAXIMUM_EPOCHS,
                "target_micro_f1": TARGET_MICRO_F1,
                "target_macro_f1": TARGET_MACRO_F1,
            },
            indent=2,
        )
    )

    passed = False

    for epoch in range(
        1,
        MAXIMUM_EPOCHS + 1,
    ):
        training_loss = train_one_epoch(
            model=model,
            batches=training_loader,
            optimizer=optimizer,
            device=device,
            maximum_gradient_norm=5.0,
        )

        metrics = evaluate_model(
            model=model,
            batches=evaluation_loader,
            device=device,
        )

        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "training_loss": training_loss,
                    "micro_f1": metrics.micro.f1,
                    "macro_f1": metrics.macro_f1,
                    "person_f1": (
                        metrics.per_entity[
                            "PERSON_NAME"
                        ].f1
                    ),
                    "organization_f1": (
                        metrics.per_entity[
                            "ORGANIZATION"
                        ].f1
                    ),
                    "location_f1": (
                        metrics.per_entity[
                            "LOCATION"
                        ].f1
                    ),
                }
            )
        )

        if (
            metrics.micro.f1 >= TARGET_MICRO_F1
            and metrics.macro_f1 >= TARGET_MACRO_F1
        ):
            passed = True
            break

    if not passed:
        raise RuntimeError(
            "Memorization diagnostic did not reach "
            "the required entity-level F1 thresholds."
        )

    print()
    print(
        "Memorization diagnostic passed."
    )


if __name__ == "__main__":
    main()