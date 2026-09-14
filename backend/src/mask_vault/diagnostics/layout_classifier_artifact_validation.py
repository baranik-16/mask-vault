"""Train, persist, reload, and validate the learned layout classifier."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from mask_vault.modules.document_intelligence.layout.builder import (
    LayoutRepresentationBuilder,
)
from mask_vault.modules.document_intelligence.layout.classifier import (
    LayoutClassificationExample,
    LayoutEntityLabel,
    predict_layout_entity_probabilities,
    train_layout_entity_classifier,
)
from mask_vault.modules.document_intelligence.layout.classifier_artifact import (
    load_layout_classifier_artifact,
    save_layout_classifier_artifact,
)
from mask_vault.modules.document_intelligence.layout.layoutlmv3 import (
    LayoutLMv3Runtime,
)
from mask_vault.modules.document_intelligence.layout.synthetic_corpus import (
    CorpusSplit,
    iter_synthetic_layout_corpus,
)

_ENCODER_NAME = "microsoft/layoutlmv3-base"

_HIDDEN_WIDTH = 128

_TRAIN_PAGE_COUNT = 150
_EVALUATION_PAGE_COUNT = 50

_TRAIN_SEED = 1337
_EVALUATION_SEED = 7331

_ENTITY_PRECISION_GATE = 0.90
_ENTITY_RECALL_GATE = 0.90
_SENSITIVE_MACRO_F1_GATE = 0.80
_MINIMUM_SENSITIVE_F1_GATE = 0.65


@dataclass(frozen=True, slots=True)
class GateMetrics:
    """Held-out metrics required before artifact persistence."""

    entity_precision: float
    entity_recall: float
    sensitive_macro_f1: float
    minimum_sensitive_class_f1: float


def main() -> None:
    started = perf_counter()

    runtime = LayoutLMv3Runtime(
        model_name=_ENCODER_NAME,
        max_length=192,
        device="cpu",
    )

    (
        train_examples,
        hidden_size,
    ) = _extract_dataset(
        runtime=runtime,
        split="train",
        page_count=_TRAIN_PAGE_COUNT,
        seed=_TRAIN_SEED,
    )

    (
        evaluation_examples,
        evaluation_hidden_size,
    ) = _extract_dataset(
        runtime=runtime,
        split="evaluation",
        page_count=(_EVALUATION_PAGE_COUNT),
        seed=_EVALUATION_SEED,
    )

    if evaluation_hidden_size != hidden_size:
        raise ValueError("Training and evaluation hidden dimensions do not match.")

    (
        model,
        training_summary,
    ) = train_layout_entity_classifier(
        train_examples,
        hidden_size=hidden_size,
        epoch_count=60,
        learning_rate=1e-3,
        weight_decay=2e-2,
        random_seed=42,
    )

    before_predictions = predict_layout_entity_probabilities(
        model,
        [example.feature_vector for example in evaluation_examples],
        hidden_size=hidden_size,
    )

    gate_metrics = _calculate_gate_metrics(
        expected=tuple(example.label for example in evaluation_examples),
        predicted=tuple(prediction.label for prediction in before_predictions),
    )

    gate_passed = all(
        (
            gate_metrics.entity_precision >= _ENTITY_PRECISION_GATE,
            gate_metrics.entity_recall >= _ENTITY_RECALL_GATE,
            gate_metrics.sensitive_macro_f1 >= _SENSITIVE_MACRO_F1_GATE,
            gate_metrics.minimum_sensitive_class_f1 >= _MINIMUM_SENSITIVE_F1_GATE,
        )
    )

    if not gate_passed:
        raise RuntimeError(
            "Learned layout classifier did not "
            "meet the supporting-evidence gate; "
            "artifact was not persisted."
        )

    repository_root = Path(__file__).resolve().parents[4]

    artifact_directory = repository_root / "runtime" / "models" / "layout"

    weights_path = artifact_directory / "layout_entity_head.pt"

    metadata_path = artifact_directory / "layout_entity_head.json"

    metadata = save_layout_classifier_artifact(
        model=model,
        weights_path=weights_path,
        metadata_path=metadata_path,
        encoder_name=_ENCODER_NAME,
        hidden_size=hidden_size,
        hidden_width=_HIDDEN_WIDTH,
        training_page_count=(_TRAIN_PAGE_COUNT),
        training_seed=_TRAIN_SEED,
        evaluation_page_count=(_EVALUATION_PAGE_COUNT),
        evaluation_seed=(_EVALUATION_SEED),
    )

    (
        reloaded_model,
        reloaded_metadata,
    ) = load_layout_classifier_artifact(
        weights_path=weights_path,
        metadata_path=metadata_path,
        expected_encoder_name=(_ENCODER_NAME),
    )

    after_predictions = predict_layout_entity_probabilities(
        reloaded_model,
        [example.feature_vector for example in evaluation_examples],
        hidden_size=(reloaded_metadata.hidden_size),
    )

    labels_match = tuple(prediction.label for prediction in before_predictions) == tuple(
        prediction.label for prediction in after_predictions
    )

    maximum_probability_delta = 0.0

    for before, after in zip(
        before_predictions,
        after_predictions,
        strict=True,
    ):
        for (
            before_probability,
            after_probability,
        ) in zip(
            before.probabilities,
            after.probabilities,
            strict=True,
        ):
            delta = abs(before_probability - after_probability)

            maximum_probability_delta = max(
                maximum_probability_delta,
                delta,
            )

    reproducible = labels_match and maximum_probability_delta <= 1e-7

    if not reproducible:
        raise RuntimeError("Reloaded classifier did not reproduce the original predictions.")

    elapsed_ms = round((perf_counter() - started) * 1000)

    output = {
        "encoder": _ENCODER_NAME,
        "encoder_frozen": True,
        "training": {
            "page_count": (_TRAIN_PAGE_COUNT),
            "token_count": len(train_examples),
            "seed": _TRAIN_SEED,
            "epoch_count": (training_summary.epoch_count),
            "final_loss": round(
                training_summary.final_loss,
                6,
            ),
        },
        "evaluation": {
            "page_count": (_EVALUATION_PAGE_COUNT),
            "token_count": len(evaluation_examples),
            "seed": (_EVALUATION_SEED),
        },
        "supporting_evidence_gate": {
            "entity_precision": round(
                gate_metrics.entity_precision,
                6,
            ),
            "entity_recall": round(
                gate_metrics.entity_recall,
                6,
            ),
            "sensitive_macro_f1": round(
                gate_metrics.sensitive_macro_f1,
                6,
            ),
            "minimum_sensitive_class_f1": round(
                gate_metrics.minimum_sensitive_class_f1,
                6,
            ),
            "passed": gate_passed,
        },
        "artifact": {
            "schema_version": (metadata.schema_version),
            "hidden_size": (metadata.hidden_size),
            "hidden_width": (metadata.hidden_width),
            "weights_sha256": (metadata.weights_sha256),
            "weights_path": str(weights_path.relative_to(repository_root)),
            "metadata_path": str(metadata_path.relative_to(repository_root)),
        },
        "reload_validation": {
            "labels_match": (labels_match),
            "maximum_probability_delta": round(
                maximum_probability_delta,
                12,
            ),
            "reproducible": (reproducible),
        },
        "elapsed_ms": elapsed_ms,
        "scope_note": (
            "Controlled synthetic local artifact "
            "validation only. No user documents "
            "are used for classifier training."
        ),
    }

    print(
        json.dumps(
            output,
            indent=2,
        )
    )


def _extract_dataset(
    *,
    runtime: LayoutLMv3Runtime,
    split: CorpusSplit,
    page_count: int,
    seed: int,
) -> tuple[
    list[LayoutClassificationExample],
    int,
]:
    builder = LayoutRepresentationBuilder()

    examples: list[LayoutClassificationExample] = []

    hidden_size: int | None = None

    for page in iter_synthetic_layout_corpus(
        split=split,
        page_count=page_count,
        seed=seed,
    ):
        layout_page = builder.build_page(page.extraction)

        feature_batch = runtime.extract_token_features(
            image=page.image,
            page=layout_page,
        )

        if feature_batch.unmapped_layout_token_indices:
            page.image.close()

            raise ValueError("Artifact validation encountered unmapped layout tokens.")

        if hidden_size is None:
            hidden_size = feature_batch.hidden_size

        elif feature_batch.hidden_size != hidden_size:
            page.image.close()

            raise ValueError("Encoder hidden size changed between synthetic pages.")

        feature_by_token = {
            feature.layout_token_index: (feature) for feature in feature_batch.features
        }

        for token in layout_page.tokens:
            feature = feature_by_token.get(token.token_index)

            if feature is None:
                page.image.close()

                raise ValueError("Layout token does not have an encoder feature.")

            if token.source_span_index < 0 or token.source_span_index >= len(
                page.labels_by_source_span
            ):
                page.image.close()

                raise ValueError("Synthetic supervision index is invalid.")

            examples.append(
                LayoutClassificationExample(
                    feature_vector=(feature.feature_vector),
                    label=(page.labels_by_source_span[token.source_span_index]),
                )
            )

        page.image.close()

    if hidden_size is None:
        raise ValueError("Synthetic corpus produced no encoder features.")

    return (
        examples,
        hidden_size,
    )


def _calculate_gate_metrics(
    *,
    expected: tuple[
        LayoutEntityLabel,
        ...,
    ],
    predicted: tuple[
        LayoutEntityLabel,
        ...,
    ],
) -> GateMetrics:
    if len(expected) != len(predicted):
        raise ValueError("Expected and predicted counts must match.")

    entity_true_positive = 0
    entity_false_positive = 0
    entity_false_negative = 0

    sensitive_labels = (
        LayoutEntityLabel.PERSON_NAME,
        LayoutEntityLabel.ORGANIZATION,
        LayoutEntityLabel.LOCATION,
        LayoutEntityLabel.ADDRESS,
    )

    per_class_f1: list[float] = []

    for actual, prediction in zip(
        expected,
        predicted,
        strict=True,
    ):
        actual_sensitive = actual != LayoutEntityLabel.OTHER

        predicted_sensitive = prediction != LayoutEntityLabel.OTHER

        if actual_sensitive and predicted_sensitive:
            entity_true_positive += 1

        elif not actual_sensitive and predicted_sensitive:
            entity_false_positive += 1

        elif actual_sensitive and not predicted_sensitive:
            entity_false_negative += 1

    entity_precision = _precision(
        true_positive=(entity_true_positive),
        false_positive=(entity_false_positive),
    )

    entity_recall = _recall(
        true_positive=(entity_true_positive),
        false_negative=(entity_false_negative),
    )

    for label in sensitive_labels:
        true_positive = sum(
            1
            for actual, prediction in zip(
                expected,
                predicted,
                strict=True,
            )
            if (actual == label and prediction == label)
        )

        false_positive = sum(
            1
            for actual, prediction in zip(
                expected,
                predicted,
                strict=True,
            )
            if (actual != label and prediction == label)
        )

        false_negative = sum(
            1
            for actual, prediction in zip(
                expected,
                predicted,
                strict=True,
            )
            if (actual == label and prediction != label)
        )

        precision = _precision(
            true_positive=true_positive,
            false_positive=false_positive,
        )

        recall = _recall(
            true_positive=true_positive,
            false_negative=false_negative,
        )

        per_class_f1.append(
            _f1(
                precision=precision,
                recall=recall,
            )
        )

    return GateMetrics(
        entity_precision=(entity_precision),
        entity_recall=(entity_recall),
        sensitive_macro_f1=(sum(per_class_f1) / len(per_class_f1)),
        minimum_sensitive_class_f1=(min(per_class_f1)),
    )


def _precision(
    *,
    true_positive: int,
    false_positive: int,
) -> float:
    denominator = true_positive + false_positive

    if denominator == 0:
        return 0.0

    return true_positive / denominator


def _recall(
    *,
    true_positive: int,
    false_negative: int,
) -> float:
    denominator = true_positive + false_negative

    if denominator == 0:
        return 0.0

    return true_positive / denominator


def _f1(
    *,
    precision: float,
    recall: float,
) -> float:
    denominator = precision + recall

    if denominator == 0.0:
        return 0.0

    return 2.0 * precision * recall / denominator


if __name__ == "__main__":
    main()
