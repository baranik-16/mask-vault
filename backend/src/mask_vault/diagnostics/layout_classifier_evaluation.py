"""Held-out synthetic evaluation of a frozen LayoutLMv3 classifier head."""

from __future__ import annotations

import json
from dataclasses import dataclass
from time import perf_counter

from PIL import Image, ImageDraw

from mask_vault.modules.document_intelligence.extraction.types import (
    ExtractedTextSpan,
    NormalizedBoundingBox,
    PageContentKind,
    PageExtraction,
    TextGranularity,
    TextSource,
)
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


@dataclass(frozen=True, slots=True)
class FieldSpec:
    """One synthetic document field and the label assigned to its value."""

    label: str
    value: str
    entity_label: LayoutEntityLabel


@dataclass(frozen=True, slots=True)
class SyntheticPageSpec:
    """One controlled synthetic document page."""

    document_id: str
    fields: tuple[FieldSpec, ...]


@dataclass(frozen=True, slots=True)
class BuiltSyntheticPage:
    """Rendered synthetic page plus source-span supervision."""

    extraction: PageExtraction
    image: Image.Image
    labels_by_source_span: tuple[
        LayoutEntityLabel,
        ...,
    ]


@dataclass(frozen=True, slots=True)
class EvaluationTokenMetadata:
    """Safe synthetic metadata used only for diagnostic error reporting."""

    document_id: str
    token_text: str
    expected: LayoutEntityLabel


_TRAIN_PAGES = (
    SyntheticPageSpec(
        document_id="train_bank_01",
        fields=(
            FieldSpec(
                "Account holder:",
                "Priya Raman",
                LayoutEntityLabel.PERSON_NAME,
            ),
            FieldSpec(
                "Employer:",
                "Acme Solutions Ltd",
                LayoutEntityLabel.ORGANIZATION,
            ),
            FieldSpec(
                "Branch location:",
                "Birmingham",
                LayoutEntityLabel.LOCATION,
            ),
            FieldSpec(
                "Residential address:",
                "42 King Street Birmingham B1 1AA",
                LayoutEntityLabel.ADDRESS,
            ),
            FieldSpec(
                "Statement date:",
                "31 Aug 2026",
                LayoutEntityLabel.OTHER,
            ),
            FieldSpec(
                "Reference:",
                "MV 1001",
                LayoutEntityLabel.OTHER,
            ),
        ),
    ),
    SyntheticPageSpec(
        document_id="train_bank_02",
        fields=(
            FieldSpec(
                "Customer name:",
                "Daniel Chen",
                LayoutEntityLabel.PERSON_NAME,
            ),
            FieldSpec(
                "Organization:",
                "Northbridge Bank PLC",
                LayoutEntityLabel.ORGANIZATION,
            ),
            FieldSpec(
                "City:",
                "London",
                LayoutEntityLabel.LOCATION,
            ),
            FieldSpec(
                "Home address:",
                "18 Queen Road London SW1A 1AA",
                LayoutEntityLabel.ADDRESS,
            ),
            FieldSpec(
                "Account type:",
                "Current Account",
                LayoutEntityLabel.OTHER,
            ),
            FieldSpec(
                "Balance:",
                "1250 GBP",
                LayoutEntityLabel.OTHER,
            ),
        ),
    ),
    SyntheticPageSpec(
        document_id="train_payslip_01",
        fields=(
            FieldSpec(
                "Employee name:",
                "Meera Krishnan",
                LayoutEntityLabel.PERSON_NAME,
            ),
            FieldSpec(
                "Employer:",
                "Infosys Limited",
                LayoutEntityLabel.ORGANIZATION,
            ),
            FieldSpec(
                "Office location:",
                "Coventry",
                LayoutEntityLabel.LOCATION,
            ),
            FieldSpec(
                "Current address:",
                "24 Park Avenue Coventry CV1 2AB",
                LayoutEntityLabel.ADDRESS,
            ),
            FieldSpec(
                "Payroll month:",
                "August 2026",
                LayoutEntityLabel.OTHER,
            ),
            FieldSpec(
                "Employee code:",
                "EMP 2041",
                LayoutEntityLabel.OTHER,
            ),
        ),
    ),
    SyntheticPageSpec(
        document_id="train_payslip_02",
        fields=(
            FieldSpec(
                "Applicant name:",
                "James OConnor",
                LayoutEntityLabel.PERSON_NAME,
            ),
            FieldSpec(
                "Company:",
                "Barclays Bank PLC",
                LayoutEntityLabel.ORGANIZATION,
            ),
            FieldSpec(
                "Place of issue:",
                "Manchester",
                LayoutEntityLabel.LOCATION,
            ),
            FieldSpec(
                "Postal address:",
                "10 Market Street Manchester M1 1AA",
                LayoutEntityLabel.ADDRESS,
            ),
            FieldSpec(
                "Gross pay:",
                "4200 GBP",
                LayoutEntityLabel.OTHER,
            ),
            FieldSpec(
                "Tax period:",
                "08 2026",
                LayoutEntityLabel.OTHER,
            ),
        ),
    ),
    SyntheticPageSpec(
        document_id="train_certificate_01",
        fields=(
            FieldSpec(
                "Student name:",
                "Sarah Williams",
                LayoutEntityLabel.PERSON_NAME,
            ),
            FieldSpec(
                "Institution:",
                "University of Warwick",
                LayoutEntityLabel.ORGANIZATION,
            ),
            FieldSpec(
                "Location:",
                "Warwick",
                LayoutEntityLabel.LOCATION,
            ),
            FieldSpec(
                "Correspondence address:",
                "7 University Road Warwick CV4 7AL",
                LayoutEntityLabel.ADDRESS,
            ),
            FieldSpec(
                "Award:",
                "Master of Science",
                LayoutEntityLabel.OTHER,
            ),
            FieldSpec(
                "Year:",
                "2026",
                LayoutEntityLabel.OTHER,
            ),
        ),
    ),
    SyntheticPageSpec(
        document_id="train_certificate_02",
        fields=(
            FieldSpec(
                "Candidate name:",
                "Arjun Mehta",
                LayoutEntityLabel.PERSON_NAME,
            ),
            FieldSpec(
                "Issued by:",
                "Westbridge University",
                LayoutEntityLabel.ORGANIZATION,
            ),
            FieldSpec(
                "Country:",
                "United Kingdom",
                LayoutEntityLabel.LOCATION,
            ),
            FieldSpec(
                "Registered address:",
                "15 College Lane Oxford OX1 3AA",
                LayoutEntityLabel.ADDRESS,
            ),
            FieldSpec(
                "Qualification:",
                "Bachelor of Science",
                LayoutEntityLabel.OTHER,
            ),
            FieldSpec(
                "Certificate number:",
                "CERT 8821",
                LayoutEntityLabel.OTHER,
            ),
        ),
    ),
)


_EVALUATION_PAGES = (
    SyntheticPageSpec(
        document_id="eval_bank_01",
        fields=(
            FieldSpec(
                "Reference:",
                "MV 9001",
                LayoutEntityLabel.OTHER,
            ),
            FieldSpec(
                "Postal address:",
                "7 Harbour Road Bristol BS1 4ST",
                LayoutEntityLabel.ADDRESS,
            ),
            FieldSpec(
                "Account holder:",
                "Nadia Khan",
                LayoutEntityLabel.PERSON_NAME,
            ),
            FieldSpec(
                "Branch location:",
                "Bristol",
                LayoutEntityLabel.LOCATION,
            ),
            FieldSpec(
                "Employer:",
                "Orion Analytics Ltd",
                LayoutEntityLabel.ORGANIZATION,
            ),
            FieldSpec(
                "Statement date:",
                "14 Sep 2026",
                LayoutEntityLabel.OTHER,
            ),
        ),
    ),
    SyntheticPageSpec(
        document_id="eval_payslip_01",
        fields=(
            FieldSpec(
                "Gross pay:",
                "5100 GBP",
                LayoutEntityLabel.OTHER,
            ),
            FieldSpec(
                "Office location:",
                "Leeds",
                LayoutEntityLabel.LOCATION,
            ),
            FieldSpec(
                "Employee name:",
                "Rohan Patel",
                LayoutEntityLabel.PERSON_NAME,
            ),
            FieldSpec(
                "Current address:",
                "31 Station Road Leeds LS1 2AB",
                LayoutEntityLabel.ADDRESS,
            ),
            FieldSpec(
                "Company:",
                "Meridian Finance PLC",
                LayoutEntityLabel.ORGANIZATION,
            ),
            FieldSpec(
                "Payroll month:",
                "September 2026",
                LayoutEntityLabel.OTHER,
            ),
        ),
    ),
    SyntheticPageSpec(
        document_id="eval_certificate_01",
        fields=(
            FieldSpec(
                "Qualification:",
                "Master of Engineering",
                LayoutEntityLabel.OTHER,
            ),
            FieldSpec(
                "Institution:",
                "Cambridge Technical College",
                LayoutEntityLabel.ORGANIZATION,
            ),
            FieldSpec(
                "Candidate name:",
                "Elena Garcia",
                LayoutEntityLabel.PERSON_NAME,
            ),
            FieldSpec(
                "Correspondence address:",
                "9 Riverside Avenue Cambridge CB2 1TN",
                LayoutEntityLabel.ADDRESS,
            ),
            FieldSpec(
                "City:",
                "Cambridge",
                LayoutEntityLabel.LOCATION,
            ),
            FieldSpec(
                "Year:",
                "2026",
                LayoutEntityLabel.OTHER,
            ),
        ),
    ),
)


def main() -> None:
    started = perf_counter()

    runtime = LayoutLMv3Runtime(
        model_name=("microsoft/layoutlmv3-base"),
        max_length=256,
        device="cpu",
    )

    (
        train_examples,
        _train_metadata,
        hidden_size,
    ) = _extract_dataset(
        runtime,
        _TRAIN_PAGES,
    )

    (
        evaluation_examples,
        evaluation_metadata,
        evaluation_hidden_size,
    ) = _extract_dataset(
        runtime,
        _EVALUATION_PAGES,
    )

    if evaluation_hidden_size != hidden_size:
        raise ValueError("Train and evaluation encoder hidden sizes do not match.")

    model, training_summary = train_layout_entity_classifier(
        train_examples,
        hidden_size=hidden_size,
        epoch_count=120,
        learning_rate=2e-3,
        weight_decay=1e-2,
        random_seed=42,
    )

    predictions = predict_layout_entity_labels(
        model,
        evaluation_examples,
        hidden_size=hidden_size,
    )

    expected = tuple(example.label for example in evaluation_examples)

    metrics = _classification_metrics(
        expected=expected,
        predicted=predictions,
    )

    misclassifications = [
        {
            "document_id": metadata.document_id,
            "token_text": metadata.token_text,
            "expected": metadata.expected.value,
            "predicted": prediction.value,
        }
        for metadata, prediction in zip(
            evaluation_metadata,
            predictions,
            strict=True,
        )
        if metadata.expected != prediction
    ]

    elapsed_ms = round((perf_counter() - started) * 1000)

    output = {
        "dataset": ("synthetic_internal_layout_classifier_evaluation_set"),
        "encoder": ("microsoft/layoutlmv3-base"),
        "encoder_frozen": True,
        "device": "cpu",
        "train_page_count": len(_TRAIN_PAGES),
        "evaluation_page_count": len(_EVALUATION_PAGES),
        "train_token_count": len(train_examples),
        "evaluation_token_count": len(evaluation_examples),
        "hidden_size": hidden_size,
        "classifier": {
            "type": ("layer_norm_mlp"),
            "epoch_count": (training_summary.epoch_count),
            "final_training_loss": round(
                training_summary.final_loss,
                6,
            ),
        },
        "metrics": metrics,
        "misclassification_count": len(misclassifications),
        "misclassifications": (misclassifications),
        "elapsed_ms": elapsed_ms,
        "scope_note": (
            "Controlled synthetic held-out engineering "
            "evaluation only. The pretrained LayoutLMv3 "
            "encoder remains frozen. Results are not "
            "representative of real-world document entity "
            "classification performance."
        ),
    }

    print(
        json.dumps(
            output,
            indent=2,
        )
    )


def _extract_dataset(
    runtime: LayoutLMv3Runtime,
    specs: tuple[
        SyntheticPageSpec,
        ...,
    ],
) -> tuple[
    list[LayoutClassificationExample],
    list[EvaluationTokenMetadata],
    int,
]:
    examples: list[LayoutClassificationExample] = []

    metadata: list[EvaluationTokenMetadata] = []

    hidden_size: int | None = None

    builder = LayoutRepresentationBuilder()

    for spec in specs:
        built = _build_synthetic_page(spec)

        layout_page = builder.build_page(built.extraction)

        batch = runtime.extract_token_features(
            image=built.image,
            page=layout_page,
        )

        if batch.unmapped_layout_token_indices:
            raise ValueError("Synthetic classifier evaluation encountered unmapped layout tokens.")

        if hidden_size is None:
            hidden_size = batch.hidden_size
        elif batch.hidden_size != hidden_size:
            raise ValueError("Encoder hidden size changed between synthetic pages.")

        feature_by_token = {feature.layout_token_index: feature for feature in batch.features}

        for token in layout_page.tokens:
            feature = feature_by_token.get(token.token_index)

            if feature is None:
                raise ValueError("Layout token does not have an aligned encoder feature.")

            expected_label = built.labels_by_source_span[token.source_span_index]

            examples.append(
                LayoutClassificationExample(
                    feature_vector=(feature.feature_vector),
                    label=expected_label,
                )
            )

            metadata.append(
                EvaluationTokenMetadata(
                    document_id=(spec.document_id),
                    token_text=token.text,
                    expected=(expected_label),
                )
            )

    if hidden_size is None:
        raise ValueError("Synthetic classifier dataset contained no encoder features.")

    return (
        examples,
        metadata,
        hidden_size,
    )


def _build_synthetic_page(
    spec: SyntheticPageSpec,
) -> BuiltSyntheticPage:
    spans: list[ExtractedTextSpan] = []

    labels: list[LayoutEntityLabel] = []

    y = 0.08

    for field in spec.fields:
        label_tokens = field.label.split()

        value_tokens = field.value.split()

        _append_tokens(
            spans=spans,
            labels=labels,
            tokens=label_tokens,
            entity_label=(LayoutEntityLabel.OTHER),
            start_x=0.08,
            y=y,
        )

        _append_tokens(
            spans=spans,
            labels=labels,
            tokens=value_tokens,
            entity_label=(field.entity_label),
            start_x=0.42,
            y=y,
        )

        y += 0.10

    extraction = PageExtraction(
        page_number=1,
        width=1000.0,
        height=1400.0,
        source_coordinate_unit=("pixels"),
        content_kind=(PageContentKind.NATIVE_TEXT),
        image_coverage_ratio=0.0,
        text_spans=spans,
        render_required=False,
    )

    image = _render_synthetic_page(extraction)

    return BuiltSyntheticPage(
        extraction=extraction,
        image=image,
        labels_by_source_span=tuple(labels),
    )


def _append_tokens(
    *,
    spans: list[ExtractedTextSpan],
    labels: list[LayoutEntityLabel],
    tokens: list[str],
    entity_label: LayoutEntityLabel,
    start_x: float,
    y: float,
) -> None:
    x = start_x

    for token in tokens:
        width = min(
            0.14,
            max(
                0.035,
                len(token) * 0.012,
            ),
        )

        x1 = min(
            0.96,
            x + width,
        )

        spans.append(
            ExtractedTextSpan(
                text=token,
                bbox=(
                    NormalizedBoundingBox(
                        x0=x,
                        y0=y,
                        x1=x1,
                        y1=min(
                            0.98,
                            y + 0.03,
                        ),
                    )
                ),
                confidence=1.0,
                source=(TextSource.NATIVE_PDF),
                granularity=(TextGranularity.WORD),
            )
        )

        labels.append(entity_label)

        x = min(
            0.97,
            x1 + 0.012,
        )


def _render_synthetic_page(
    extraction: PageExtraction,
) -> Image.Image:
    width = int(extraction.width)

    height = int(extraction.height)

    image = Image.new(
        "RGB",
        (
            width,
            height,
        ),
        "white",
    )

    draw = ImageDraw.Draw(image)

    for span in extraction.text_spans:
        draw.text(
            (
                int(span.bbox.x0 * width),
                int(span.bbox.y0 * height),
            ),
            span.text,
            fill="black",
        )

    return image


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
) -> dict[str, object]:
    if len(expected) != len(predicted):
        raise ValueError("Expected and predicted label counts must match.")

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
        str,
        dict[str, float | int],
    ] = {}

    f1_values: list[float] = []
    sensitive_f1_values: list[float] = []

    for label in labels:
        true_positive = confusion[label][label]

        false_positive = sum(confusion[actual][label] for actual in labels if actual != label)

        false_negative = sum(
            confusion[label][prediction] for prediction in labels if prediction != label
        )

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

        support = sum(confusion[label].values())

        per_label[label.value] = {
            "support": support,
            "true_positive": (true_positive),
            "false_positive": (false_positive),
            "false_negative": (false_negative),
            "precision": round(
                precision,
                6,
            ),
            "recall": round(
                recall,
                6,
            ),
            "f1": round(
                f1,
                6,
            ),
        }

        f1_values.append(f1)

        if label != LayoutEntityLabel.OTHER:
            sensitive_f1_values.append(f1)

    accuracy = correct / len(expected) if expected else 0.0

    binary = _binary_entity_metrics(
        expected=expected,
        predicted=predicted,
    )

    return {
        "accuracy": round(
            accuracy,
            6,
        ),
        "macro_f1_all": round(
            sum(f1_values) / len(f1_values),
            6,
        ),
        "macro_f1_sensitive": round(
            sum(sensitive_f1_values) / len(sensitive_f1_values),
            6,
        ),
        "entity_vs_other": binary,
        "per_label": per_label,
        "confusion_matrix": {
            actual.value: {
                predicted_label.value: (confusion[actual][predicted_label])
                for predicted_label in labels
            }
            for actual in labels
        },
    }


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
) -> dict[str, float | int]:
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

    return {
        "true_positive": (true_positive),
        "false_positive": (false_positive),
        "false_negative": (false_negative),
        "precision": round(
            precision,
            6,
        ),
        "recall": round(
            recall,
            6,
        ),
        "f1": round(
            f1,
            6,
        ),
    }


if __name__ == "__main__":
    main()
