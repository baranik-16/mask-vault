"""Build synthetic document-domain augmentation data for contextual PII V2."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from itertools import product
from pathlib import Path
from typing import Literal

from mask_vault.modules.document_intelligence.pii.contextual_model.dataset import (
    ContextualPiiSequence,
    ContextualPiiTag,
    DatasetSplit,
    validate_dataset,
)

type EntityKind = Literal[
    "person",
    "organization",
    "location",
]


_SOURCE_DATASET = "mask_vault_document_synthetic_v2"
_RANDOM_SEED = 42

_TOKEN_PATTERN = re.compile(
    r"\w+|[^\w\s]",
    re.UNICODE,
)

_PLACEHOLDER_PATTERN = re.compile(
    r"(\{person\}|\{organization\}|\{location\})"
)

_ENTITY_TAGS: dict[
    EntityKind,
    tuple[
        ContextualPiiTag,
        ContextualPiiTag,
    ],
] = {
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


# ---------------------------------------------------------------------------
# Entity pools
#
# Split-specific entity pools deliberately do not overlap.
# Benchmark entities are deliberately absent.
# ---------------------------------------------------------------------------

_TRAIN_FIRST_NAMES = (
    "Aarav",
    "Nisha",
    "Kiran",
    "Maya",
    "Arjun",
    "Leena",
    "Omar",
    "Sofia",
)

_TRAIN_LAST_NAMES = (
    "Kapoor",
    "Iyer",
    "Nair",
    "Patel",
    "Hassan",
    "Clarke",
    "Wilson",
    "Garcia",
)

_VALIDATION_FIRST_NAMES = (
    "Rohan",
    "Anika",
    "Vikram",
    "Elena",
)

_VALIDATION_LAST_NAMES = (
    "Menon",
    "Shah",
    "Foster",
    "Marino",
)

_TEST_FIRST_NAMES = (
    "Ishaan",
    "Kavya",
    "Marcus",
    "Lucia",
)

_TEST_LAST_NAMES = (
    "Bhat",
    "Reddy",
    "Bennett",
    "Santos",
)


_TRAIN_ORG_STEMS = (
    "Cedar",
    "Bluehaven",
    "Silverline",
    "Oakbridge",
    "Clearwater",
    "Redwood",
    "Suncrest",
    "Greenfield",
)

_TRAIN_ORG_SUFFIXES = (
    "Bank",
    "Finance Ltd",
    "Analytics",
    "Services",
)

_VALIDATION_ORG_STEMS = (
    "Riverstone",
    "Amberfield",
    "Westlake",
    "Pinecrest",
)

_VALIDATION_ORG_SUFFIXES = (
    "Holdings",
    "Technologies",
    "Financial Group",
)

_TEST_ORG_STEMS = (
    "Northstar",
    "Meadowbrook",
    "Stonegate",
    "Brightpath",
)

_TEST_ORG_SUFFIXES = (
    "Capital",
    "Consulting",
    "Digital Services",
)


_TRAIN_LOCATIONS = (
    "Mumbai",
    "Delhi",
    "Hyderabad",
    "Pune",
    "Kolkata",
    "Ahmedabad",
    "Mysuru",
    "Nagpur",
    "Glasgow",
    "Manchester",
    "Oxford",
    "Liverpool",
    "Dublin",
    "Toronto",
    "Vancouver",
    "Singapore",
    "Tokyo",
    "Osaka",
    "Berlin",
    "Munich",
    "Madrid",
    "Lisbon",
    "Dubai",
    "Doha",
    "New Delhi",
    "Navi Mumbai",
    "Kuala Lumpur",
    "Abu Dhabi",
    "Hong Kong",
    "San Francisco",
    "Los Angeles",
    "Buenos Aires",
    "Rio de Janeiro",
    "South Africa",
    "Saudi Arabia",
    "Costa Rica",
)

_VALIDATION_LOCATIONS = (
    "Kochi",
    "Jaipur",
    "Bristol",
    "Cardiff",
    "Edinburgh",
    "Auckland",
    "Vienna",
    "Zurich",
    "Cape Town",
    "San Diego",
    "Port Louis",
    "New Orleans",
)

_TEST_LOCATIONS = (
    "Madurai",
    "Surat",
    "Leicester",
    "York",
    "Belfast",
    "Melbourne",
    "Brussels",
    "Geneva",
    "New York",
    "Las Vegas",
    "South Korea",
    "New South Wales",
)


# ---------------------------------------------------------------------------
# Templates
#
# Templates are also separated by split so evaluation is not simply memorising
# the exact sentence frame seen during training.
# ---------------------------------------------------------------------------

_TRAIN_SINGLE_TEMPLATES: dict[
    EntityKind,
    tuple[str, ...],
] = {
    "person": (
        "Account owner: {person}",
        "Full name {person}",
        "Statement prepared for {person}",
        "Payee name: {person}",
        "Student record belongs to {person}",
    ),
    "organization": (
        "Company: {organization}",
        "Payroll provider {organization}",
        "Financial institution: {organization}",
        "Organization name {organization}",
        "Document issued through {organization}",
    ),
    "location": (
        "Residential city: {location}",
        "Office city {location}",
        "Current location: {location}",
        "Registered branch city {location}",
        "Document processed in {location}",
    ),
}

_VALIDATION_SINGLE_TEMPLATES: dict[
    EntityKind,
    tuple[str, ...],
] = {
    "person": (
        "Customer named {person}",
        "Record created for {person}",
        "Primary user: {person}",
    ),
    "organization": (
        "Associated company {organization}",
        "Institution recorded as {organization}",
        "Payroll organization: {organization}",
    ),
    "location": (
        "Registered city {location}",
        "Processing centre: {location}",
        "Office based in {location}",
    ),
}

_TEST_SINGLE_TEMPLATES: dict[
    EntityKind,
    tuple[str, ...],
] = {
    "person": (
        "Primary account owner {person}",
        "Salary statement for {person}",
        "Named recipient: {person}",
    ),
    "organization": (
        "Corporate entity {organization}",
        "Service provided by {organization}",
        "Business recorded as {organization}",
    ),
    "location": (
        "Regional centre {location}",
        "Correspondence city: {location}",
        "Operational site in {location}",
    ),
}


_TRAIN_MULTI_TEMPLATES = (
    "{person} works for {organization} in {location}",
    "Name: {person} Employer: {organization} City: {location}",
    "Customer {person} Institution {organization} Branch {location}",
    "{organization} employee {person} is based in {location}",
    "Holder {person} has records with {organization} at {location}",
)

_VALIDATION_MULTI_TEMPLATES = (
    "Employee {person} Company {organization} Office {location}",
    "{person} is associated with {organization} near {location}",
    "Record for {person} from {organization} processed at {location}",
)

_TEST_MULTI_TEMPLATES = (
    "Account for {person} managed by {organization} in {location}",
    "{organization} lists {person} at its {location} office",
    "Recipient {person} Institution {organization} Region {location}",
)


_TRAIN_NEGATIVE_TERMS = (
    "March",
    "June",
    "August",
    "December",
    "Branch",
    "Account",
    "Certificate",
    "Statement",
    "Salary",
    "Current",
    "Total",
    "Reference",
)

_VALIDATION_NEGATIVE_TERMS = (
    "January",
    "April",
    "September",
    "Balance",
    "Customer",
    "Document",
)

_TEST_NEGATIVE_TERMS = (
    "February",
    "July",
    "October",
    "Payment",
    "Employee",
    "Invoice",
)


_TRAIN_NEGATIVE_TEMPLATES = (
    "The word {term} appears as a field label",
    "{term} is printed in the document header",
    "No value was entered after {term}",
    "The {term} field is currently blank",
    "Please verify the {term} section",
)

_VALIDATION_NEGATIVE_TEMPLATES = (
    "{term} is only a document heading",
    "The form contains a {term} field",
    "No information follows {term}",
)

_TEST_NEGATIVE_TEMPLATES = (
    "A section is labelled {term}",
    "{term} appears without a value",
    "Review the empty {term} box",
)


# ---------------------------------------------------------------------------
# Previously used engineering benchmark.
#
# These must never appear as generated V2 evaluation/training cases.
# ---------------------------------------------------------------------------

_FORBIDDEN_BENCHMARK_VALUES = {
    "priya raman",
    "james o'connor",
    "sarah williams",
    "daniel chen",
    "meera krishnan",
    "barclays bank plc",
    "university of warwick",
    "acme solutions ltd",
    "infosys limited",
    "northbridge bank",
    "chennai",
    "birmingham",
    "london",
    "united kingdom",
    "coventry",
}

_FORBIDDEN_BENCHMARK_TEXTS = {
    "account holder priya raman",
    "this payslip belongs to james o'connor",
    "certificate awarded to sarah williams",
    "employee name daniel chen",
    "applicant meera krishnan",
    "employer barclays bank plc",
    "issued by university of warwick",
    "employer acme solutions ltd",
    "employment verified by infosys limited",
    "account maintained by northbridge bank",
    "residence city chennai",
    "branch office birmingham",
    "place of issue london",
    "country united kingdom",
    "campus located in coventry",
    "payment is due in may",
    "reading level was recorded as 42",
    "please visit the nearest bank branch",
    "apple was placed on the desk",
    "branch code is shown above",
}


def _tokenize(
    value: str,
) -> list[str]:
    return [
        match.group(0)
        for match in _TOKEN_PATTERN.finditer(
            value
        )
    ]


def _person_pool(
    first_names: tuple[str, ...],
    last_names: tuple[str, ...],
) -> tuple[str, ...]:
    return tuple(
        f"{first_name} {last_name}"
        for first_name, last_name in product(
            first_names,
            last_names,
        )
    )


def _organization_pool(
    stems: tuple[str, ...],
    suffixes: tuple[str, ...],
) -> tuple[str, ...]:
    return tuple(
        f"{stem} {suffix}"
        for stem, suffix in product(
            stems,
            suffixes,
        )
    )


def _entity_pools(
    split: DatasetSplit,
) -> dict[EntityKind, tuple[str, ...]]:
    if split == "train":
        return {
            "person": _person_pool(
                _TRAIN_FIRST_NAMES,
                _TRAIN_LAST_NAMES,
            ),
            "organization": _organization_pool(
                _TRAIN_ORG_STEMS,
                _TRAIN_ORG_SUFFIXES,
            ),
            "location": _TRAIN_LOCATIONS,
        }

    if split == "validation":
        return {
            "person": _person_pool(
                _VALIDATION_FIRST_NAMES,
                _VALIDATION_LAST_NAMES,
            ),
            "organization": _organization_pool(
                _VALIDATION_ORG_STEMS,
                _VALIDATION_ORG_SUFFIXES,
            ),
            "location": _VALIDATION_LOCATIONS,
        }

    return {
        "person": _person_pool(
            _TEST_FIRST_NAMES,
            _TEST_LAST_NAMES,
        ),
        "organization": _organization_pool(
            _TEST_ORG_STEMS,
            _TEST_ORG_SUFFIXES,
        ),
        "location": _TEST_LOCATIONS,
    }


def _single_templates(
    split: DatasetSplit,
) -> dict[EntityKind, tuple[str, ...]]:
    if split == "train":
        return _TRAIN_SINGLE_TEMPLATES

    if split == "validation":
        return _VALIDATION_SINGLE_TEMPLATES

    return _TEST_SINGLE_TEMPLATES


def _multi_templates(
    split: DatasetSplit,
) -> tuple[str, ...]:
    if split == "train":
        return _TRAIN_MULTI_TEMPLATES

    if split == "validation":
        return _VALIDATION_MULTI_TEMPLATES

    return _TEST_MULTI_TEMPLATES


def _negative_terms(
    split: DatasetSplit,
) -> tuple[str, ...]:
    if split == "train":
        return _TRAIN_NEGATIVE_TERMS

    if split == "validation":
        return _VALIDATION_NEGATIVE_TERMS

    return _TEST_NEGATIVE_TERMS


def _negative_templates(
    split: DatasetSplit,
) -> tuple[str, ...]:
    if split == "train":
        return _TRAIN_NEGATIVE_TEMPLATES

    if split == "validation":
        return _VALIDATION_NEGATIVE_TEMPLATES

    return _TEST_NEGATIVE_TEMPLATES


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
    values: dict[
        EntityKind,
        str | None,
    ] = {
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

            if entity_kind not in values:
                raise ValueError(
                    f"Unknown entity placeholder: {piece}"
                )

            typed_kind = entity_kind

            if typed_kind not in _ENTITY_TAGS:
                raise ValueError(
                    f"Unsupported entity kind: {typed_kind}"
                )

            value = values[
                typed_kind
            ]

            if value is None:
                raise ValueError(
                    f"Missing value for {piece}"
                )

            entity_tokens = _tokenize(
                value
            )

            begin_tag, inside_tag = _ENTITY_TAGS[
                typed_kind
            ]

            for index, token in enumerate(
                entity_tokens
            ):
                tokens.append(
                    token
                )
                labels.append(
                    begin_tag
                    if index == 0
                    else inside_tag
                )

            continue

        literal_tokens = _tokenize(
            piece
        )

        tokens.extend(
            literal_tokens
        )

        labels.extend(
            [
                ContextualPiiTag.OUTSIDE
            ]
            * len(
                literal_tokens
            )
        )

    return (
        tokens,
        labels,
    )


def _make_record(
    *,
    split: DatasetSplit,
    tokens: list[str],
    labels: list[ContextualPiiTag],
) -> ContextualPiiSequence:
    digest = hashlib.sha256(
        (
            split
            + "\x1f"
            + "\x1f".join(
                tokens
            )
            + "\x1f"
            + "\x1f".join(
                label.value
                for label in labels
            )
        ).encode(
            "utf-8"
        )
    ).hexdigest()[
        :20
    ]

    record_id = (
        f"document-v2-{split}-{digest}"
    )

    return ContextualPiiSequence(
        record_id=record_id,
        source_dataset=_SOURCE_DATASET,
        source_document_id=record_id,
        split=split,
        tokens=tokens,
        labels=labels,
    )


def _negative_record(
    *,
    split: DatasetSplit,
    text: str,
) -> ContextualPiiSequence:
    tokens = _tokenize(
        text
    )

    return _make_record(
        split=split,
        tokens=tokens,
        labels=[
            ContextualPiiTag.OUTSIDE
            for _ in tokens
        ],
    )


def _build_split(
    *,
    split: DatasetSplit,
    multi_count: int,
    seed: int,
) -> list[ContextualPiiSequence]:
    pools = _entity_pools(
        split
    )

    single_templates = _single_templates(
        split
    )

    records: list[
        ContextualPiiSequence
    ] = []

    seen_sequences: set[
        tuple[str, ...]
    ] = set()

    def add_record(
        record: ContextualPiiSequence,
    ) -> None:
        token_key = tuple(
            record.tokens
        )

        if token_key in seen_sequences:
            return

        seen_sequences.add(
            token_key
        )

        records.append(
            record
        )

    for entity_kind, entity_values in pools.items():
        for entity_value in entity_values:
            for template in single_templates[
                entity_kind
            ]:
                kwargs: dict[
                    str,
                    str | None,
                ] = {
                    "person": None,
                    "organization": None,
                    "location": None,
                }

                kwargs[
                    entity_kind
                ] = entity_value

                tokens, labels = _render_template(
                    template,
                    person=kwargs[
                        "person"
                    ],
                    organization=kwargs[
                        "organization"
                    ],
                    location=kwargs[
                        "location"
                    ],
                )

                add_record(
                    _make_record(
                        split=split,
                        tokens=tokens,
                        labels=labels,
                    )
                )

    rng = random.Random(
        seed
    )

    templates = _multi_templates(
        split
    )

    target_total = (
        len(records)
        + multi_count
    )

    attempts = 0
    maximum_attempts = (
        multi_count
        * 50
    )

    while (
        len(records) < target_total
        and attempts < maximum_attempts
    ):
        attempts += 1

        template = rng.choice(
            templates
        )

        person = rng.choice(
            pools[
                "person"
            ]
        )

        organization = rng.choice(
            pools[
                "organization"
            ]
        )

        location = rng.choice(
            pools[
                "location"
            ]
        )

        tokens, labels = _render_template(
            template,
            person=person,
            organization=organization,
            location=location,
        )

        add_record(
            _make_record(
                split=split,
                tokens=tokens,
                labels=labels,
            )
        )

    if len(records) < target_total:
        raise RuntimeError(
            f"Could not generate enough unique "
            f"multi-entity examples for {split}."
        )

    for term in _negative_terms(
        split
    ):
        for template in _negative_templates(
            split
        ):
            text = template.format(
                term=term
            )

            add_record(
                _negative_record(
                    split=split,
                    text=text,
                )
            )

    return records


def _assert_entity_pool_isolation() -> None:
    splits: tuple[
        DatasetSplit,
        ...
    ] = (
        "train",
        "validation",
        "test",
    )

    split_pools = {
        split: _entity_pools(
            split
        )
        for split in splits
    }

    for entity_kind in (
        "person",
        "organization",
        "location",
    ):
        train_values = set(
            split_pools[
                "train"
            ][
                entity_kind
            ]
        )

        validation_values = set(
            split_pools[
                "validation"
            ][
                entity_kind
            ]
        )

        test_values = set(
            split_pools[
                "test"
            ][
                entity_kind
            ]
        )

        if (
            train_values
            & validation_values
            or train_values
            & test_values
            or validation_values
            & test_values
        ):
            raise RuntimeError(
                f"{entity_kind} values overlap "
                "across dataset splits."
            )

        all_values = (
            train_values
            | validation_values
            | test_values
        )

        forbidden = {
            value
            for value in all_values
            if value.lower()
            in _FORBIDDEN_BENCHMARK_VALUES
        }

        if forbidden:
            raise RuntimeError(
                "Benchmark entity leakage detected: "
                f"{sorted(forbidden)}"
            )


def _assert_sequence_isolation(
    records: list[ContextualPiiSequence],
) -> None:
    sequence_split: dict[
        tuple[str, ...],
        DatasetSplit,
    ] = {}

    for record in records:
        key = tuple(
            record.tokens
        )

        previous_split = (
            sequence_split.get(
                key
            )
        )

        if (
            previous_split is not None
            and previous_split
            != record.split
        ):
            raise RuntimeError(
                "Exact token sequence appears "
                "across multiple splits."
            )

        sequence_split[
            key
        ] = record.split


def _assert_benchmark_isolation(
    records: list[ContextualPiiSequence],
) -> None:
    generated_texts = {
        " ".join(
            record.tokens
        ).lower()
        for record in records
    }

    for benchmark_text in _FORBIDDEN_BENCHMARK_TEXTS:
        benchmark_tokens = " ".join(
            _tokenize(
                benchmark_text
            )
        ).lower()

        if benchmark_tokens in generated_texts:
            raise RuntimeError(
                "Engineering benchmark text leaked "
                "into the V2 corpus."
            )


def build_document_domain_corpus(
    *,
    output_path: Path,
    summary_path: Path,
) -> dict[str, object]:
    """Build deterministic train/validation/test document-style data."""

    _assert_entity_pool_isolation()

    train_records = _build_split(
        split="train",
        multi_count=300,
        seed=_RANDOM_SEED,
    )

    validation_records = _build_split(
        split="validation",
        multi_count=60,
        seed=_RANDOM_SEED + 1,
    )

    test_records = _build_split(
        split="test",
        multi_count=60,
        seed=_RANDOM_SEED + 2,
    )

    records = (
        train_records
        + validation_records
        + test_records
    )

    _assert_sequence_isolation(
        records
    )

    _assert_benchmark_isolation(
        records
    )

    validation_report = validate_dataset(
        records
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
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

    entity_counts: Counter[str] = (
        Counter()
    )

    for record in records:
        for label in record.labels:
            if label.value.startswith(
                "B-"
            ):
                entity_counts[
                    label.value[
                        2:
                    ]
                ] += 1

    summary: dict[
        str,
        object,
    ] = {
        "dataset": _SOURCE_DATASET,
        "seed": _RANDOM_SEED,
        "record_count": (
            validation_report.record_count
        ),
        "token_count": (
            validation_report.token_count
        ),
        "entity_token_count": (
            validation_report.entity_token_count
        ),
        "split_record_counts": (
            validation_report.split_record_counts
        ),
        "label_counts": (
            validation_report.label_counts
        ),
        "entity_counts": dict(
            sorted(
                entity_counts.items()
            )
        ),
        "entity_pools_disjoint": True,
        "token_sequences_cross_split": 0,
        "benchmark_cases_excluded": True,
        "test_split_status": "untouched",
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
            "Build Mask-Vault document-domain "
            "contextual PII augmentation data."
        )
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "data/contextual_pii/processed/"
            "contextual_pii_document_v2.jsonl"
        ),
    )

    parser.add_argument(
        "--summary",
        type=Path,
        default=Path(
            "data/contextual_pii/processed/"
            "contextual_pii_document_v2_summary.json"
        ),
    )

    return parser.parse_args()


def main() -> None:
    args = _parse_arguments()

    summary = build_document_domain_corpus(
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