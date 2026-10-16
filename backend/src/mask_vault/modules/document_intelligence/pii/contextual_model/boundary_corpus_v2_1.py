"""Build boundary-focused contextual PII training data for V2.1."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    ContextualPiiSequence,
    ContextualPiiTag,
    validate_dataset,
)

_SOURCE_DATASET = (
    "mask_vault_boundary_synthetic_v2_1"
)

_RANDOM_SEED = 42

DEFAULT_OUTPUT = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_boundary_v2_1.jsonl"
)

DEFAULT_SUMMARY = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_boundary_v2_1_summary.json"
)

_SINGLE_ORGANIZATION_RECORDS = 800
_MULTI_ENTITY_RECORDS = 1000
_CONTRAST_RECORDS = 400
_NEGATIVE_RECORDS = 200

_EXPECTED_RECORDS = (
    _SINGLE_ORGANIZATION_RECORDS
    + _MULTI_ENTITY_RECORDS
    + _CONTRAST_RECORDS
    + _NEGATIVE_RECORDS
)

_TOKEN_PATTERN = re.compile(
    r"\w+|[^\w\s]",
    re.UNICODE,
)

_PLACEHOLDER_PATTERN = re.compile(
    r"(\{person\}|\{organization\}|\{location\})"
)

_ENTITY_TAGS = {
    "person": (
        ContextualPiiTag.B_PERSON_NAME,
        ContextualPiiTag.I_PERSON_NAME,
    ),
    "organization": (
        ContextualPiiTag.B_ORGANIZATION,
        ContextualPiiTag.I_ORGANIZATION,
    ),
    "location": (
        ContextualPiiTag.B_LOCATION,
        ContextualPiiTag.I_LOCATION,
    ),
}

# These development-benchmark entities have already been used for
# engineering evaluation and are deliberately excluded from V2.1 training.
_FORBIDDEN_BENCHMARK_ENTITIES = {
    "Priya Raman",
    "James O'Connor",
    "Sarah Williams",
    "Daniel Chen",
    "Meera Krishnan",
    "Barclays Bank PLC",
    "University of Warwick",
    "Acme Solutions Ltd",
    "Infosys Limited",
    "Northbridge Bank",
    "Chennai",
    "Birmingham",
    "London",
    "United Kingdom",
    "Coventry",
}

_FORBIDDEN_BENCHMARK_TEXTS = {
    "Payment is due in May",
    "Reading level was recorded as 42",
    "Please visit the nearest bank branch",
    "Apple was placed on the desk",
    "Branch code is shown above",
}


_FIRST_NAMES = (
    "Dev",
    "Isha",
    "Kabir",
    "Zoya",
    "Neil",
    "Tara",
    "Farah",
    "Liam",
)

_LAST_NAMES = (
    "Malhotra",
    "Rao",
    "Mehta",
    "Khan",
    "Thomas",
    "Bose",
    "Ahmed",
    "Brooks",
)

_ORGANIZATION_STEMS = (
    "Meridian",
    "Harborview",
    "Crestwood",
    "Evermont",
    "Larkspur",
    "Fairmont",
    "Brookfield",
    "Kingsley",
    "Norwood",
    "Ashford",
    "Summit",
    "Horizon",
)

_ORGANIZATION_SUFFIXES = (
    "Payments Ltd",
    "Advisory Group",
    "Data Systems",
    "Health Services",
    "Retail Bank",
    "Engineering Ltd",
    "Consulting Group",
    "Digital Labs",
)

_LOCATIONS = (
    "Bengaluru",
    "Noida",
    "Gurugram",
    "Leeds",
    "Cambridge",
    "Rotterdam",
    "Frankfurt",
    "Sydney",
    "Montreal",
    "Stockholm",
    "Warsaw",
    "Prague",
    "Seoul",
    "Jakarta",
    "Bangkok",
    "Barcelona",
)


# The context words around the entity are intentionally OUTSIDE labels.
# These frames teach the model where an organization starts and stops.
_SINGLE_ORGANIZATION_TEMPLATES = (
    "Employer listed : {organization}",
    "Business name : {organization}",
    "Paying entity : {organization}",
    "Banking provider : {organization}",
    "Statement issuer : {organization}",
    "Service provider : {organization}",
    "Organisation field : {organization}",
    "Legal entity : {organization}",
    "Account institution : {organization}",
    "Merchant company : {organization}",
    "Processing partner : {organization}",
    "Workplace : {organization}",
    "Salary paid by {organization}",
    "Document source : {organization}",
    "Registered employer : {organization}",
    "Financial provider : {organization}",
    "Corporate customer : {organization}",
    "Employer of record : {organization}",
    "Account provider : {organization}",
    "Payment processor : {organization}",
    "Employer listed : {organization} ; reference follows",
    "Business name : {organization} ; account number follows",
    "Statement issuer : {organization} | statement date follows",
    "Service provider : {organization} ; customer ID follows",
    "{organization} is the employer listed on this record",
    "{organization} issued the document for this account",
    "{organization} provides services for the account holder",
    "Payments were processed by {organization} for this record",
)


# These force repeated transitions:
# PERSON -> O -> ORGANIZATION -> O -> LOCATION,
# plus several different entity orders.
_MULTI_ENTITY_TEMPLATES = (
    "Employee : {person} ; Employer : {organization} ; City : {location}",
    "Holder {person} | Provider {organization} | Location {location}",
    "Name {person} - Company {organization} - Branch city {location}",
    "Person {person} works at {organization} and lives in {location}",
    "Customer {person} ; Institution {organization} ; Region {location}",
    "Prepared for {person} by {organization} in {location}",
    "Staff member {person} at {organization} based in {location}",
    "{organization} employs {person} in {location}",
    "{location} office of {organization} employs {person}",
    "Employee {person} works for {organization} ; office city {location}",
    "Account holder {person} | issuer {organization} | city {location}",
    "Recipient {person} received the record from {organization} in {location}",
    "User {person} has an account with {organization} in {location}",
    "For {person} ; provider {organization} ; processing city {location}",
    "Worker {person} - employer {organization} - location {location}",
    "{organization} has employee {person} based in {location}",
    "City {location} ; company {organization} ; employee {person}",
    "Institution {organization} | customer {person} | region {location}",
    "Processed in {location} for {person} through {organization}",
    "The record for {person} was issued by {organization} in {location}",
)


_PERSON_CONTRAST_TEMPLATES = (
    "Employee name : {person}",
    "Account holder name : {person}",
    "Customer name : {person}",
    "Recipient name : {person}",
    "Prepared for : {person}",
    "Payee name : {person}",
    "Named user : {person}",
    "Staff member : {person}",
    "Primary contact : {person}",
    "Record owner : {person}",
)

_ORGANIZATION_CONTRAST_TEMPLATES = (
    "Employer name : {organization}",
    "Account provider name : {organization}",
    "Institution name : {organization}",
    "Issuer name : {organization}",
    "Service company : {organization}",
    "Paying company : {organization}",
    "Corporate provider : {organization}",
    "Registered business : {organization}",
    "Processing company : {organization}",
    "Financial provider : {organization}",
)


_NEGATIVE_TEMPLATES = (
    "Company reference code {marker} appears on the statement",
    "Employer reference {marker} is printed below",
    "Payroll period {marker} has been processed",
    "Financial institution field {marker} is blank",
    "Organization type code {marker} is not supplied",
    "Office reference {marker} appears on page two",
    "Branch identifier {marker} is shown above",
    "Account provider field {marker} was not completed",
    "Business category code {marker} is informational",
    "Corporate record {marker} was archived",
    "Institution field number {marker} requires review",
    "Company registration field {marker} is present",
    "Employer code {marker} is an internal reference",
    "Payroll reference {marker} is not a company name",
    "Office code {marker} is not a location value",
    "Branch code {marker} is an internal identifier",
)


def _person_pool() -> tuple[str, ...]:
    return tuple(
        f"{first} {last}"
        for first in _FIRST_NAMES
        for last in _LAST_NAMES
    )


def _organization_pool() -> tuple[str, ...]:
    return tuple(
        f"{stem} {suffix}"
        for stem in _ORGANIZATION_STEMS
        for suffix in _ORGANIZATION_SUFFIXES
    )


def _tokenize(
    text: str,
) -> list[str]:
    return _TOKEN_PATTERN.findall(
        text
    )


def _render_template(
    template: str,
    *,
    person: str | None = None,
    organization: str | None = None,
    location: str | None = None,
) -> tuple[
    list[str],
    list[ContextualPiiTag],
]:
    values = {
        "person": person,
        "organization": organization,
        "location": location,
    }

    tokens: list[str] = []
    labels: list[ContextualPiiTag] = []

    for piece in _PLACEHOLDER_PATTERN.split(
        template
    ):
        if not piece:
            continue

        if (
            piece.startswith("{")
            and piece.endswith("}")
        ):
            entity_kind = piece[
                1:-1
            ]

            value = values.get(
                entity_kind
            )

            if value is None:
                raise ValueError(
                    "Template requested missing "
                    f"entity value: {entity_kind}"
                )

            entity_tokens = _tokenize(
                value
            )

            begin_tag, inside_tag = (
                _ENTITY_TAGS[
                    entity_kind
                ]
            )

            tokens.extend(
                entity_tokens
            )

            labels.extend(
                [
                    begin_tag,
                    *(
                        inside_tag
                        for _ in entity_tokens[
                            1:
                        ]
                    ),
                ]
            )

            continue

        outside_tokens = _tokenize(
            piece
        )

        tokens.extend(
            outside_tokens
        )

        labels.extend(
            [
                ContextualPiiTag.OUTSIDE
                for _ in outside_tokens
            ]
        )

    if len(tokens) != len(
        labels
    ):
        raise RuntimeError(
            "Rendered token and label lengths differ."
        )

    return tokens, labels


def _record_id(
    *,
    category: str,
    tokens: list[str],
    labels: list[ContextualPiiTag],
) -> str:
    payload = (
        category
        + "\n"
        + "\u241f".join(
            tokens
        )
        + "\n"
        + "\u241f".join(
            label.value
            for label in labels
        )
    )

    digest = hashlib.sha256(
        payload.encode(
            "utf-8"
        )
    ).hexdigest()[
        :24
    ]

    return (
        "boundary-v2-1-train-"
        f"{digest}"
    )


def _make_record(
    *,
    category: str,
    tokens: list[str],
    labels: list[ContextualPiiTag],
) -> ContextualPiiSequence:
    record_id = _record_id(
        category=category,
        tokens=tokens,
        labels=labels,
    )

    return ContextualPiiSequence(
        record_id=record_id,
        source_dataset=(
            _SOURCE_DATASET
        ),
        source_document_id=record_id,
        split="train",
        tokens=tokens,
        labels=labels,
    )


def _write_jsonl(
    path: Path,
    records: list[ContextualPiiSequence],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as handle:
        for record in records:
            handle.write(
                record.model_dump_json()
            )
            handle.write(
                "\n"
            )


def _label_counts(
    records: list[ContextualPiiSequence],
) -> dict[str, int]:
    counts: Counter[str] = Counter()

    for record in records:
        counts.update(
            label.value
            for label in record.labels
        )

    return dict(
        sorted(
            counts.items()
        )
    )


def build_boundary_corpus(
    *,
    output_path: Path,
    summary_path: Path,
) -> dict[str, object]:
    """Build deterministic training-only V2.1 boundary examples."""

    rng = random.Random(
        _RANDOM_SEED
    )

    persons = _person_pool()
    organizations = (
        _organization_pool()
    )

    generated_entity_values = (
        set(persons)
        | set(organizations)
        | set(_LOCATIONS)
    )

    benchmark_overlap = (
        generated_entity_values
        & _FORBIDDEN_BENCHMARK_ENTITIES
    )

    if benchmark_overlap:
        raise RuntimeError(
            "Boundary corpus overlaps benchmark "
            f"entities: {sorted(benchmark_overlap)}"
        )

    records: list[
        ContextualPiiSequence
    ] = []

    token_sequences: set[
        tuple[str, ...]
    ] = set()

    category_counts: Counter[str] = (
        Counter()
    )

    def add_record(
        *,
        category: str,
        template: str,
        person: str | None = None,
        organization: str | None = None,
        location: str | None = None,
    ) -> bool:
        tokens, labels = _render_template(
            template,
            person=person,
            organization=organization,
            location=location,
        )

        token_key = tuple(
            tokens
        )

        if token_key in token_sequences:
            return False

        text = " ".join(
            tokens
        )

        if text in (
            _FORBIDDEN_BENCHMARK_TEXTS
        ):
            raise RuntimeError(
                "Boundary corpus reproduced a "
                "benchmark text."
            )

        token_sequences.add(
            token_key
        )

        records.append(
            _make_record(
                category=category,
                tokens=tokens,
                labels=labels,
            )
        )

        category_counts[
            category
        ] += 1

        return True

    attempts = 0

    while (
        category_counts[
            "organization_boundary"
        ]
        < _SINGLE_ORGANIZATION_RECORDS
    ):
        attempts += 1

        if attempts > 100_000:
            raise RuntimeError(
                "Could not generate enough unique "
                "organization boundary examples."
            )

        add_record(
            category="organization_boundary",
            template=rng.choice(
                _SINGLE_ORGANIZATION_TEMPLATES
            ),
            organization=rng.choice(
                organizations
            ),
        )

    attempts = 0

    while (
        category_counts[
            "multi_entity_separation"
        ]
        < _MULTI_ENTITY_RECORDS
    ):
        attempts += 1

        if attempts > 100_000:
            raise RuntimeError(
                "Could not generate enough unique "
                "multi-entity examples."
            )

        add_record(
            category="multi_entity_separation",
            template=rng.choice(
                _MULTI_ENTITY_TEMPLATES
            ),
            person=rng.choice(
                persons
            ),
            organization=rng.choice(
                organizations
            ),
            location=rng.choice(
                _LOCATIONS
            ),
        )

    person_contrast_target = (
        _CONTRAST_RECORDS // 2
    )

    organization_contrast_target = (
        _CONTRAST_RECORDS
        - person_contrast_target
    )

    attempts = 0

    while (
        category_counts[
            "person_contrast"
        ]
        < person_contrast_target
    ):
        attempts += 1

        if attempts > 100_000:
            raise RuntimeError(
                "Could not generate enough unique "
                "person contrast examples."
            )

        add_record(
            category="person_contrast",
            template=rng.choice(
                _PERSON_CONTRAST_TEMPLATES
            ),
            person=rng.choice(
                persons
            ),
        )

    attempts = 0

    while (
        category_counts[
            "organization_contrast"
        ]
        < organization_contrast_target
    ):
        attempts += 1

        if attempts > 100_000:
            raise RuntimeError(
                "Could not generate enough unique "
                "organization contrast examples."
            )

        add_record(
            category="organization_contrast",
            template=rng.choice(
                _ORGANIZATION_CONTRAST_TEMPLATES
            ),
            organization=rng.choice(
                organizations
            ),
        )

    negative_index = 0

    while (
        category_counts[
            "cue_negative"
        ]
        < _NEGATIVE_RECORDS
    ):
        template = (
            _NEGATIVE_TEMPLATES[
                negative_index
                % len(
                    _NEGATIVE_TEMPLATES
                )
            ]
        )

        marker = str(
            4100
            + negative_index
        )

        rendered = template.format(
            marker=marker
        )

        add_record(
            category="cue_negative",
            template=rendered,
        )

        negative_index += 1

    if len(records) != (
        _EXPECTED_RECORDS
    ):
        raise RuntimeError(
            "Unexpected V2.1 boundary record count: "
            f"{len(records)}"
        )

    report = validate_dataset(
        records
    )

    unexpected_splits = {
        record.split
        for record in records
        if record.split != "train"
    }

    if unexpected_splits:
        raise RuntimeError(
            "Boundary corpus must be training-only."
        )

    _write_jsonl(
        output_path,
        records,
    )

    summary: dict[
        str,
        object,
    ] = {
        "corpus_version": (
            "v2.1-boundary"
        ),
        "source_dataset": (
            _SOURCE_DATASET
        ),
        "seed": _RANDOM_SEED,
        "record_count": len(
            records
        ),
        "expected_record_count": (
            _EXPECTED_RECORDS
        ),
        "training_only": True,
        "test_data_used": False,
        "benchmark_entities_excluded": True,
        "category_counts": dict(
            sorted(
                category_counts.items()
            )
        ),
        "label_counts": (
            _label_counts(
                records
            )
        ),
        "validated_record_count": (
            report.record_count
        ),
        "validated_token_count": (
            report.token_count
        ),
        "validated_split_counts": (
            report.split_record_counts
        ),
        "unique_token_sequences": len(
            token_sequences
        ),
    }

    summary_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    return summary


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build Mask-Vault V2.1 "
            "boundary-focused contextual PII "
            "training data."
        )
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    parser.add_argument(
        "--summary",
        type=Path,
        default=DEFAULT_SUMMARY,
    )

    return parser.parse_args()


def main() -> None:
    args = _parse_arguments()

    summary = build_boundary_corpus(
        output_path=args.output,
        summary_path=args.summary,
    )

    print(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()