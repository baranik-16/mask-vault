"""Fresh synthetic non-IID corpus for federated PII experiments."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    ContextualPiiSequence,
    ContextualPiiTag,
    DatasetSplit,
    validate_dataset,
)

FEDERATED_SYNTHETIC_SOURCE = (
    "federated_synthetic_v1"
)

type ClientDomain = Literal[
    "bank",
    "payroll",
    "academic",
]


@dataclass(frozen=True, slots=True)
class FederatedClientCorpus:
    """Private records assigned to one simulated organisation."""

    client_id: str
    domain: ClientDomain
    train: tuple[
        ContextualPiiSequence,
        ...,
    ]
    validation: tuple[
        ContextualPiiSequence,
        ...,
    ]
    test: tuple[
        ContextualPiiSequence,
        ...,
    ]


@dataclass(frozen=True, slots=True)
class FederatedSyntheticCorpus:
    """Complete deterministic FL experiment corpus."""

    clients: tuple[
        FederatedClientCorpus,
        ...,
    ]

    def training_records(
        self,
    ) -> list[ContextualPiiSequence]:
        return [
            record
            for client in self.clients
            for record in client.train
        ]

    def validation_records(
        self,
    ) -> list[ContextualPiiSequence]:
        return [
            record
            for client in self.clients
            for record in client.validation
        ]

    def test_records(
        self,
    ) -> list[ContextualPiiSequence]:
        return [
            record
            for client in self.clients
            for record in client.test
        ]

    def all_records(
        self,
    ) -> list[ContextualPiiSequence]:
        return (
            self.training_records()
            + self.validation_records()
            + self.test_records()
        )


def build_federated_synthetic_corpus(
    *,
    seed: int = 20261018,
) -> FederatedSyntheticCorpus:
    """Build fresh deterministic non-IID records for three clients."""

    specifications: tuple[
        tuple[
            str,
            ClientDomain,
            int,
        ],
        ...,
    ] = (
        (
            "client-bank",
            "bank",
            48,
        ),
        (
            "client-payroll",
            "payroll",
            36,
        ),
        (
            "client-academic",
            "academic",
            24,
        ),
    )

    clients: list[
        FederatedClientCorpus
    ] = []

    for offset, (
        client_id,
        domain,
        training_count,
    ) in enumerate(
        specifications
    ):
        client_seed = (
            seed
            + offset * 10_000
        )

        clients.append(
            FederatedClientCorpus(
                client_id=client_id,
                domain=domain,
                train=tuple(
                    _build_split(
                        client_id=client_id,
                        domain=domain,
                        split="train",
                        count=training_count,
                        seed=client_seed,
                    )
                ),
                validation=tuple(
                    _build_split(
                        client_id=client_id,
                        domain=domain,
                        split="validation",
                        count=12,
                        seed=client_seed + 1,
                    )
                ),
                test=tuple(
                    _build_split(
                        client_id=client_id,
                        domain=domain,
                        split="test",
                        count=12,
                        seed=client_seed + 2,
                    )
                ),
            )
        )

    corpus = FederatedSyntheticCorpus(
        clients=tuple(
            clients
        )
    )

    validate_dataset(
        corpus.all_records()
    )

    return corpus


def _build_split(
    *,
    client_id: str,
    domain: ClientDomain,
    split: DatasetSplit,
    count: int,
    seed: int,
) -> list[ContextualPiiSequence]:
    if count < 1:
        raise ValueError(
            "Synthetic client split must contain records."
        )

    generator = random.Random(
        seed
    )

    records: list[
        ContextualPiiSequence
    ] = []

    for index in range(
        count
    ):
        record_key = (
            f"{client_id}-{split}-{index:04d}"
        )

        person = (
            f"Person{seed % 1000:03d}{index:03d}",
            f"Family{index:03d}",
        )

        organisation = (
            f"{domain.title()}Org"
            f"{generator.randrange(100, 999)}",
            _organisation_suffix(
                domain
            ),
        )

        location = (
            f"{domain.title()}City"
            f"{generator.randrange(100, 999)}",
        )

        tokens, labels = (
            _build_domain_sequence(
                domain=domain,
                person=person,
                organisation=organisation,
                location=location,
                reference=(
                    f"Ref{index:04d}"
                ),
                variant=(
                    generator.randrange(
                        3
                    )
                ),
            )
        )

        records.append(
            ContextualPiiSequence(
                record_id=record_key,
                source_dataset=(
                    FEDERATED_SYNTHETIC_SOURCE
                ),
                source_document_id=(
                    record_key
                ),
                split=split,
                tokens=tokens,
                labels=labels,
            )
        )

    return records


def _organisation_suffix(
    domain: ClientDomain,
) -> str:
    if domain == "bank":
        return "Bank"

    if domain == "payroll":
        return "Payroll"

    return "University"


def _build_domain_sequence(
    *,
    domain: ClientDomain,
    person: tuple[str, str],
    organisation: tuple[str, str],
    location: tuple[str],
    reference: str,
    variant: int,
) -> tuple[
    list[str],
    list[ContextualPiiTag],
]:
    if domain == "bank":
        return _bank_sequence(
            person=person,
            organisation=organisation,
            location=location,
            reference=reference,
            variant=variant,
        )

    if domain == "payroll":
        return _payroll_sequence(
            person=person,
            organisation=organisation,
            location=location,
            reference=reference,
            variant=variant,
        )

    return _academic_sequence(
        person=person,
        organisation=organisation,
        location=location,
        reference=reference,
        variant=variant,
    )


def _bank_sequence(
    *,
    person: tuple[str, str],
    organisation: tuple[str, str],
    location: tuple[str],
    reference: str,
    variant: int,
) -> tuple[
    list[str],
    list[ContextualPiiTag],
]:
    if variant == 0:
        return _compose(
            ("Statement", None),
            ("holder", None),
            (person, "PERSON_NAME"),
            ("institution", None),
            (organisation, "ORGANIZATION"),
            ("branch", None),
            (location, "LOCATION"),
            (reference, None),
        )

    if variant == 1:
        return _compose(
            ("Account", None),
            ("owner", None),
            (person, "PERSON_NAME"),
            ("provider", None),
            (organisation, "ORGANIZATION"),
            (reference, None),
        )

    return _compose(
        ("Branch", None),
        (location, "LOCATION"),
        ("operated", None),
        ("by", None),
        (organisation, "ORGANIZATION"),
        (reference, None),
    )


def _payroll_sequence(
    *,
    person: tuple[str, str],
    organisation: tuple[str, str],
    location: tuple[str],
    reference: str,
    variant: int,
) -> tuple[
    list[str],
    list[ContextualPiiTag],
]:
    if variant == 0:
        return _compose(
            ("Employee", None),
            (person, "PERSON_NAME"),
            ("employer", None),
            (organisation, "ORGANIZATION"),
            (reference, None),
        )

    if variant == 1:
        return _compose(
            ("Employee", None),
            (person, "PERSON_NAME"),
            ("office", None),
            (location, "LOCATION"),
            (reference, None),
        )

    return _compose(
        ("Payroll", None),
        (organisation, "ORGANIZATION"),
        ("processed", None),
        ("for", None),
        (person, "PERSON_NAME"),
        (reference, None),
    )


def _academic_sequence(
    *,
    person: tuple[str, str],
    organisation: tuple[str, str],
    location: tuple[str],
    reference: str,
    variant: int,
) -> tuple[
    list[str],
    list[ContextualPiiTag],
]:
    if variant == 0:
        return _compose(
            ("Student", None),
            (person, "PERSON_NAME"),
            ("institution", None),
            (organisation, "ORGANIZATION"),
            (reference, None),
        )

    if variant == 1:
        return _compose(
            ("Campus", None),
            (location, "LOCATION"),
            ("institution", None),
            (organisation, "ORGANIZATION"),
            (reference, None),
        )

    return _compose(
        ("Graduate", None),
        (person, "PERSON_NAME"),
        ("campus", None),
        (location, "LOCATION"),
        (reference, None),
    )


def _compose(
    *parts: tuple[
        str | tuple[str, ...],
        str | None,
    ],
) -> tuple[
    list[str],
    list[ContextualPiiTag],
]:
    tokens: list[str] = []
    labels: list[
        ContextualPiiTag
    ] = []

    for value, entity_type in parts:
        values = (
            (value,)
            if isinstance(
                value,
                str,
            )
            else value
        )

        for token_index, token in enumerate(
            values
        ):
            tokens.append(
                token
            )

            if entity_type is None:
                labels.append(
                    ContextualPiiTag.OUTSIDE
                )
                continue

            prefix = (
                "B"
                if token_index == 0
                else "I"
            )

            labels.append(
                ContextualPiiTag(
                    f"{prefix}-{entity_type}"
                )
            )

    return (
        tokens,
        labels,
    )
