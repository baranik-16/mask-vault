"""Large held-out synthetic benchmark for frozen LayoutLMv3 entity evidence."""

from __future__ import annotations

import json
from dataclasses import dataclass
from time import perf_counter

from mask_vault.modules.document_intelligence.layout.builder import (
    LayoutRepresentationBuilder,
)
from mask_vault.modules.document_intelligence.layout.classifier import (
    LayoutClassificationExample,
    LayoutEntityLabel,
    layout_entity_labels,
    predict_layout_entity_labels,
    train_layout_entity_classifier,
)
from mask_vault.modules.document_intelligence.layout.layoutlmv3 import (
    LayoutLMv3Runtime,
)
from mask_vault.modules.document_intelligence.layout.synthetic_corpus import (
    CorpusSplit,
    iter_synthetic_layout_corpus,
)

_TRAIN_PAGE_COUNT = 150
_EVALUATION_PAGE_COUNT = 50

_TRAIN_SEED = 1337
_EVALUATION_SEED = 7331

_MIN_ENTITY_PRECISION = 0.90
_MIN_ENTITY_RECALL = 0.90
_MIN_SENSITIVE_MACRO_F1 = 0.80
_MIN_SENSITIVE_CLASS_F1 = 0.65


@dataclass(frozen=True, slots=True)
class TokenMetadata:
    """Synthetic token identity used for diagnostic error analysis."""

    document_id: str
    token_text: str
    expected: LayoutEntityLabel


@dataclass(frozen=True, slots=True)
class MetricValues:
    """Precision/recall/F1 values for one classification view."""

    true_positive: int
    false_positive: int
    false_negative: int
    precision: float
    recall: float
    f1: float

    def as_dict(
        self,
    ) -> dict[str, float | int]:
        return {
            "true_positive": (self.true_positive),
            "false_positive": (self.false_positive),
            "false_negative": (self.false_negative),
            "precision": round(
                self.precision,
                6,
            ),
            "recall": round(
                self.recall,
                6,
            ),
            "f1": round(
                self.f1,
                6,
            ),
        }


@dataclass(frozen=True, slots=True)
class LabelMetricValues:
    """One entity class metric including held-out support."""

    support: int
    metric: MetricValues

    def as_dict(
        self,
    ) -> dict[str, float | int]:
        return {
            "support": self.support,
            **self.metric.as_dict(),
        }


def main() -> None:
    started = perf_counter()

    runtime = LayoutLMv3Runtime(
        model_name=("microsoft/layoutlmv3-base"),
        max_length=192,
        device="cpu",
    )

    (
        train_examples,
        _train_metadata,
        train_hidden_size,
    ) = _extract_dataset(
        runtime=runtime,
        split="train",
        page_count=_TRAIN_PAGE_COUNT,
        seed=_TRAIN_SEED,
    )

    (
        evaluation_examples,
        evaluation_metadata,
        evaluation_hidden_size,
    ) = _extract_dataset(
        runtime=runtime,
        split="evaluation",
        page_count=(_EVALUATION_PAGE_COUNT),
        seed=_EVALUATION_SEED,
    )

    if train_hidden_size != evaluation_hidden_size:
        raise ValueError("Training and evaluation hidden dimensions do not match.")

    model, training_summary = train_layout_entity_classifier(
        train_examples,
        hidden_size=(train_hidden_size),
        epoch_count=60,
        learning_rate=1e-3,
        weight_decay=2e-2,
        random_seed=42,
    )

    predictions = predict_layout_entity_labels(
        model,
        evaluation_examples,
        hidden_size=(evaluation_hidden_size),
    )

    expected = tuple(example.label for example in evaluation_examples)

    (
        metrics,
        binary_metrics,
        sensitive_macro_f1,
        minimum_sensitive_f1,
    ) = _classification_metrics(
        expected=expected,
        predicted=predictions,
    )

    misclassifications = [
        {
            "document_id": (metadata.document_id),
            "token_text": (metadata.token_text),
            "expected": (metadata.expected.value),
            "predicted": (prediction.value),
        }
        for metadata, prediction in zip(
            evaluation_metadata,
            predictions,
            strict=True,
        )
        if (metadata.expected != prediction)
    ]

    evidence_gate_passed = all(
        (
            binary_metrics.precision >= _MIN_ENTITY_PRECISION,
            binary_metrics.recall >= _MIN_ENTITY_RECALL,
            sensitive_macro_f1 >= _MIN_SENSITIVE_MACRO_F1,
            minimum_sensitive_f1 >= _MIN_SENSITIVE_CLASS_F1,
        )
    )

    elapsed_ms = round((perf_counter() - started) * 1000)

    result = {
        "dataset": ("synthetic_internal_layout_classifier_benchmark"),
        "encoder": ("microsoft/layoutlmv3-base"),
        "encoder_frozen": True,
        "device": "cpu",
        "corpus": {
            "train_page_count": (_TRAIN_PAGE_COUNT),
            "evaluation_page_count": (_EVALUATION_PAGE_COUNT),
            "train_seed": (_TRAIN_SEED),
            "evaluation_seed": (_EVALUATION_SEED),
            "train_token_count": len(train_examples),
            "evaluation_token_count": len(evaluation_examples),
        },
        "classifier": {
            "type": ("layer_norm_mlp"),
            "hidden_size": (train_hidden_size),
            "epoch_count": (training_summary.epoch_count),
            "final_training_loss": round(
                training_summary.final_loss,
                6,
            ),
        },
        "metrics": metrics,
        "supporting_evidence_gate": {
            "thresholds": {
                "entity_precision": (_MIN_ENTITY_PRECISION),
                "entity_recall": (_MIN_ENTITY_RECALL),
                "sensitive_macro_f1": (_MIN_SENSITIVE_MACRO_F1),
                "minimum_sensitive_class_f1": (_MIN_SENSITIVE_CLASS_F1),
            },
            "observed": {
                "entity_precision": round(
                    binary_metrics.precision,
                    6,
                ),
                "entity_recall": round(
                    binary_metrics.recall,
                    6,
                ),
                "sensitive_macro_f1": round(
                    sensitive_macro_f1,
                    6,
                ),
                "minimum_sensitive_class_f1": round(
                    minimum_sensitive_f1,
                    6,
                ),
            },
            "passed": (evidence_gate_passed),
        },
        "misclassification_count": len(misclassifications),
        "misclassifications_sample": (misclassifications[:50]),
        "elapsed_ms": elapsed_ms,
        "scope_note": (
            "Controlled reproducible synthetic held-out "
            "engineering benchmark only. The LayoutLMv3 "
            "encoder remains frozen and no user documents "
            "are used for training. Results are not "
            "representative of real-world document "
            "classification performance."
        ),
    }

    print(
        json.dumps(
            result,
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
    list[TokenMetadata],
    int,
]:
    builder = LayoutRepresentationBuilder()

    examples: list[LayoutClassificationExample] = []

    metadata: list[TokenMetadata] = []

    hidden_size: int | None = None

    pages = iter_synthetic_layout_corpus(
        split=split,
        page_count=page_count,
        seed=seed,
    )

    for synthetic_page in pages:
        layout_page = builder.build_page(synthetic_page.extraction)

        feature_batch = runtime.extract_token_features(
            image=synthetic_page.image,
            page=layout_page,
        )

        if feature_batch.unmapped_layout_token_indices:
            raise ValueError("Benchmark encountered unmapped layout tokens.")

        if hidden_size is None:
            hidden_size = feature_batch.hidden_size

        elif feature_batch.hidden_size != hidden_size:
            raise ValueError("LayoutLMv3 hidden size changed between benchmark pages.")

        feature_by_token = {
            feature.layout_token_index: (feature) for feature in feature_batch.features
        }

        for token in layout_page.tokens:
            feature = feature_by_token.get(token.token_index)

            if feature is None:
                raise ValueError("Layout token is missing its aligned feature.")

            if token.source_span_index >= len(synthetic_page.labels_by_source_span):
                raise ValueError("Synthetic supervision index is invalid.")

            expected_label = synthetic_page.labels_by_source_span[token.source_span_index]

            examples.append(
                LayoutClassificationExample(
                    feature_vector=(feature.feature_vector),
                    label=expected_label,
                )
            )

            metadata.append(
                TokenMetadata(
                    document_id=(synthetic_page.document_id),
                    token_text=token.text,
                    expected=(expected_label),
                )
            )

        synthetic_page.image.close()

    if hidden_size is None:
        raise ValueError("Benchmark corpus produced no model features.")

    return (
        examples,
        metadata,
        hidden_size,
    )


def _classification_metrics(
    *,
    expected: tuple[
        LayoutEntityLabel,
        ...,
    ],
    predicted: tuple[
        LayoutEntityLabel,
        ...,
    ],
) -> tuple[
    dict[str, object],
    MetricValues,
    float,
    float,
]:
    if len(expected) != len(predicted):
        raise ValueError("Expected and predicted counts must match.")

    labels = layout_entity_labels()

    confusion = {actual: {predicted_label: 0 for predicted_label in labels} for actual in labels}

    correct = 0

    for actual, prediction in zip(
        expected,
        predicted,
        strict=True,
    ):
        confusion[actual][prediction] += 1

        if actual == prediction:
            correct += 1

    per_label: dict[
        LayoutEntityLabel,
        LabelMetricValues,
    ] = {}

    for label in labels:
        true_positive = confusion[label][label]

        false_positive = sum(confusion[actual][label] for actual in labels if actual != label)

        false_negative = sum(
            confusion[label][candidate] for candidate in labels if candidate != label
        )

        metric = _metric_values(
            true_positive=true_positive,
            false_positive=(false_positive),
            false_negative=(false_negative),
        )

        per_label[label] = LabelMetricValues(
            support=sum(confusion[label].values()),
            metric=metric,
        )

    accuracy = correct / len(expected) if expected else 0.0

    macro_f1_all = sum(values.metric.f1 for values in per_label.values()) / len(per_label)

    sensitive_labels = tuple(label for label in labels if (label != LayoutEntityLabel.OTHER))

    sensitive_f1_values = [per_label[label].metric.f1 for label in sensitive_labels]

    sensitive_macro_f1 = sum(sensitive_f1_values) / len(sensitive_f1_values)

    minimum_sensitive_f1 = min(sensitive_f1_values)

    binary_metrics = _binary_entity_metrics(
        expected=expected,
        predicted=predicted,
    )

    output = {
        "accuracy": round(
            accuracy,
            6,
        ),
        "macro_f1_all": round(
            macro_f1_all,
            6,
        ),
        "macro_f1_sensitive": round(
            sensitive_macro_f1,
            6,
        ),
        "minimum_sensitive_class_f1": round(
            minimum_sensitive_f1,
            6,
        ),
        "entity_vs_other": (binary_metrics.as_dict()),
        "per_label": {label.value: (per_label[label].as_dict()) for label in labels},
        "confusion_matrix": {
            actual.value: {candidate.value: (confusion[actual][candidate]) for candidate in labels}
            for actual in labels
        },
    }

    return (
        output,
        binary_metrics,
        sensitive_macro_f1,
        minimum_sensitive_f1,
    )


def _binary_entity_metrics(
    *,
    expected: tuple[
        LayoutEntityLabel,
        ...,
    ],
    predicted: tuple[
        LayoutEntityLabel,
        ...,
    ],
) -> MetricValues:
    true_positive = 0
    false_positive = 0
    false_negative = 0

    for actual, prediction in zip(
        expected,
        predicted,
        strict=True,
    ):
        actual_entity = actual != LayoutEntityLabel.OTHER

        predicted_entity = prediction != LayoutEntityLabel.OTHER

        if actual_entity and predicted_entity:
            true_positive += 1

        elif not actual_entity and predicted_entity:
            false_positive += 1

        elif actual_entity and not predicted_entity:
            false_negative += 1

    return _metric_values(
        true_positive=true_positive,
        false_positive=false_positive,
        false_negative=false_negative,
    )


def _metric_values(
    *,
    true_positive: int,
    false_positive: int,
    false_negative: int,
) -> MetricValues:
    precision = (
        true_positive / (true_positive + false_positive)
        if (true_positive + false_positive)
        else 0.0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if (true_positive + false_negative)
        else 0.0
    )

    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return MetricValues(
        true_positive=(true_positive),
        false_positive=(false_positive),
        false_negative=(false_negative),
        precision=precision,
        recall=recall,
        f1=f1,
    )


if __name__ == "__main__":
    main()
