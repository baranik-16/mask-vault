"""Tests for the reproducible synthetic layout corpus."""

from mask_vault.modules.document_intelligence.layout.classifier import (
    LayoutEntityLabel,
)
from mask_vault.modules.document_intelligence.layout.synthetic_corpus import (
    iter_synthetic_layout_corpus,
)


def test_corpus_is_reproducible_for_same_seed() -> None:
    first = next(
        iter_synthetic_layout_corpus(
            split="train",
            page_count=1,
            seed=1337,
        )
    )

    second = next(
        iter_synthetic_layout_corpus(
            split="train",
            page_count=1,
            seed=1337,
        )
    )

    assert first.document_id == second.document_id

    assert [span.model_dump() for span in first.extraction.text_spans] == [
        span.model_dump() for span in second.extraction.text_spans
    ]

    assert first.labels_by_source_span == second.labels_by_source_span


def test_page_contains_all_sensitive_layout_classes() -> None:
    page = next(
        iter_synthetic_layout_corpus(
            split="train",
            page_count=1,
            seed=42,
        )
    )

    labels = set(page.labels_by_source_span)

    assert LayoutEntityLabel.PERSON_NAME in labels

    assert LayoutEntityLabel.ORGANIZATION in labels

    assert LayoutEntityLabel.LOCATION in labels

    assert LayoutEntityLabel.ADDRESS in labels

    assert LayoutEntityLabel.OTHER in labels


def test_train_and_evaluation_ids_are_separate() -> None:
    train_page = next(
        iter_synthetic_layout_corpus(
            split="train",
            page_count=1,
            seed=1,
        )
    )

    evaluation_page = next(
        iter_synthetic_layout_corpus(
            split="evaluation",
            page_count=1,
            seed=1,
        )
    )

    assert train_page.document_id != evaluation_page.document_id
