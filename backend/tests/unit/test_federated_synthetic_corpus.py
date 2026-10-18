"""Tests for the fresh non-IID federated synthetic corpus."""

from __future__ import annotations

from collections import Counter

from mask_vault.experiments.federated_learning.synthetic_corpus import (
    FEDERATED_SYNTHETIC_SOURCE,
    build_federated_synthetic_corpus,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    ContextualPiiTag,
    validate_dataset,
)
from mask_vault.modules.document_intelligence.pii.contextual_model.vocabulary import (
    build_vocabulary,
)


def test_corpus_contains_three_heterogeneous_clients() -> None:
    corpus = (
        build_federated_synthetic_corpus()
    )

    assert [
        client.client_id
        for client in corpus.clients
    ] == [
        "client-bank",
        "client-payroll",
        "client-academic",
    ]

    assert [
        len(
            client.train
        )
        for client in corpus.clients
    ] == [
        48,
        36,
        24,
    ]

    assert all(
        len(
            client.validation
        ) == 12
        for client in corpus.clients
    )

    assert all(
        len(
            client.test
        ) == 12
        for client in corpus.clients
    )


def test_corpus_is_valid_and_split_isolated() -> None:
    corpus = (
        build_federated_synthetic_corpus()
    )

    report = validate_dataset(
        corpus.all_records()
    )

    assert report.record_count == 180

    assert (
        report.split_record_counts
        == {
            "test": 36,
            "train": 108,
            "validation": 36,
        }
    )


def test_corpus_is_fresh_and_contains_no_address_labels() -> None:
    corpus = (
        build_federated_synthetic_corpus()
    )

    for record in corpus.all_records():
        assert (
            record.source_dataset
            == FEDERATED_SYNTHETIC_SOURCE
        )

        assert (
            ContextualPiiTag.B_ADDRESS
            not in record.labels
        )

        assert (
            ContextualPiiTag.I_ADDRESS
            not in record.labels
        )


def test_clients_have_different_entity_distributions() -> None:
    corpus = (
        build_federated_synthetic_corpus()
    )

    distributions = []

    for client in corpus.clients:
        counts: Counter[str] = Counter()

        for record in client.train:
            for label in record.labels:
                if label.value.startswith(
                    "B-"
                ):
                    counts[
                        label.value
                    ] += 1

        distributions.append(
            tuple(
                sorted(
                    counts.items()
                )
            )
        )

    assert len(
        set(
            distributions
        )
    ) == 3


def test_corpus_is_deterministic_for_same_seed() -> None:
    first = (
        build_federated_synthetic_corpus(
            seed=123
        )
    )

    second = (
        build_federated_synthetic_corpus(
            seed=123
        )
    )

    assert [
        record.model_dump()
        for record in first.all_records()
    ] == [
        record.model_dump()
        for record in second.all_records()
    ]


def test_training_records_build_shared_training_only_vocabulary() -> None:
    corpus = (
        build_federated_synthetic_corpus()
    )

    vocabulary = build_vocabulary(
        corpus.training_records(),
        minimum_token_frequency=1,
    )

    assert (
        vocabulary.training_token_count
        > 0
    )

    assert (
        len(
            vocabulary.token_to_id
        )
        > 2
    )

    assert (
        len(
            vocabulary.character_to_id
        )
        > 2
    )
