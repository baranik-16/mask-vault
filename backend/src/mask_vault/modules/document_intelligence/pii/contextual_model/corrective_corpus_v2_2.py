"""Build targeted contextual PII corrective training data for V2.2."""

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

SOURCE_DATASET = (
    "mask_vault_corrective_synthetic_v2_2"
)

RANDOM_SEED = 42

DEFAULT_OUTPUT = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_corrective_v2_2.jsonl"
)

DEFAULT_SUMMARY = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_corrective_v2_2_summary.json"
)

PREFIX_BOUNDARY_RECORDS = 300
DENSE_MULTI_ENTITY_RECORDS = 300
RELATION_RECALL_RECORDS = 200
TECHNOLOGY_ORG_RECORDS = 150
TYPE_CONTRAST_RECORDS = 50

EXPECTED_RECORDS = (
    PREFIX_BOUNDARY_RECORDS
    + DENSE_MULTI_ENTITY_RECORDS
    + RELATION_RECALL_RECORDS
    + TECHNOLOGY_ORG_RECORDS
    + TYPE_CONTRAST_RECORDS
)

TOKEN_PATTERN = re.compile(
    r"\w+|[^\w\s]",
    re.UNICODE,
)

PLACEHOLDER_PATTERN = re.compile(
    r"(\{person\}|\{organization\}|\{location\})"
)

ENTITY_TAGS = {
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


# Deliberately different from the existing document-domain
# validation/test entity pools and development benchmark entities.
FIRST_NAMES = (
    "Aditya",
    "Rhea",
    "Naveen",
    "Mira",
    "Sameer",
    "Layla",
    "Jonah",
    "Amelia",
)

LAST_NAMES = (
    "Desai",
    "Varma",
    "Chopra",
    "Mirza",
    "Roy",
    "Morgan",
    "Evans",
    "Pereira",
)

ORG_STEMS = (
    "Maplewood",
    "Ironbridge",
    "Seabrook",
    "Northfield",
    "Alderstone",
    "Parkview",
    "Windermere",
    "Goldcrest",
    "Elmwood",
    "Highland",
    "Springwell",
    "Fairview",
)

ORG_SUFFIXES = (
    "Payments Group",
    "Advisory Services",
    "Financial Services",
    "Data Solutions",
    "Retail Services",
    "Business Group",
    "Software Systems",
    "Technology Group",
    "Tech Solutions",
    "Information Systems",
)

TECH_ORG_SUFFIXES = (
    "Technology Group",
    "Software Systems",
    "Tech Solutions",
    "Information Systems",
    "Digital Engineering",
    "Computing Services",
)

LOCATIONS = (
    "Indore",
    "Lucknow",
    "Reading",
    "Sheffield",
    "Hamburg",
    "Milan",
    "Copenhagen",
    "Helsinki",
    "Perth",
    "Ottawa",
    "Busan",
    "Manila",
    "Mexico City",
    "Kuwait City",
    "Gold Coast",
    "Kota Kinabalu",
)


# These are deliberately different from the validation templates.
PREFIX_BOUNDARY_TEMPLATES = (
    "Registered employer entity : {organization}",
    "Business entity on file : {organization}",
    "Named corporate provider : {organization}",
    "Employer record shows : {organization}",
    "Listed financial provider : {organization}",
    "Affiliated business entity : {organization}",
    "Account institution name : {organization}",
    "Document provider name : {organization}",
    "Corporate entity on record : {organization}",
    "Employer organisation listed : {organization}",
    "Service institution name : {organization}",
    "Business affiliation : {organization}",
    "Payment provider entity : {organization}",
    "Registered company name : {organization}",
    "Corporate account provider : {organization}",
    "Employer details : {organization} ; reference follows",
    "Institution details : {organization} ; account follows",
    "Business provider : {organization} | identifier follows",
    "Listed employer : {organization} ; payroll data follows",
    "Corporate provider : {organization} ; date follows",
)


DENSE_MULTI_ENTITY_TEMPLATES = (
    "Staff name : {person} ; Employer name : {organization} ; Work city : {location}",
    "Holder : {person} | Institution : {organization} | Processing city : {location}",
    "Customer {person} -- Provider {organization} -- Branch city {location}",
    "Person {person} ; Business {organization} ; Regional office {location}",
    "Worker {person} | Employer {organization} | Office location {location}",
    "Client {person} ; Account provider {organization} ; City {location}",
    "Contact {person} | Corporate provider {organization} | Region {location}",
    "User {person} ; Service company {organization} ; Processing centre {location}",
    "Office city {location} ; Employer {organization} ; Staff member {person}",
    "Region {location} | Institution {organization} | Account holder {person}",
    "{organization} employs {person} at its {location} branch",
    "{organization} serves {person} through its {location} office",
    "For {person} | Business entity {organization} | Based in {location}",
    "Account holder {person} ; Provider name {organization} ; Location {location}",
    "Named person {person} | Company name {organization} | Office city {location}",
)


RELATION_RECALL_TEMPLATES = (
    "Statement for {person} received from {organization} in {location}",
    "Profile for {person} supplied by {organization} at {location}",
    "Document belonging to {person} came from {organization} in {location}",
    "Account for {person} serviced by {organization} in {location}",
    "Record belonging to {person} was supplied by {organization} at {location}",
    "Details for {person} were received from {organization} in {location}",
    "File for {person} originated from {organization} at {location}",
    "Statement belonging to {person} was provided by {organization} in {location}",
    "Information for {person} came through {organization} at {location}",
    "Document for {person} was delivered by {organization} in {location}",
    "Account details for {person} came from {organization} at {location}",
    "Record belonging to {person} was issued through {organization} in {location}",
)


TECHNOLOGY_ORG_TEMPLATES = (
    "Technology provider : {organization}",
    "Software company : {organization}",
    "Digital service provider : {organization}",
    "Technical employer : {organization}",
    "IT organisation : {organization}",
    "Systems provider : {organization}",
    "Corporate technology provider : {organization}",
    "Software institution : {organization}",
    "Employer in technology : {organization}",
    "Digital business entity : {organization}",
)


PERSON_CONTRAST_TEMPLATES = (
    "Named employee : {person}",
    "Account owner : {person}",
    "Primary recipient : {person}",
    "Registered user : {person}",
    "Staff contact : {person}",
)

ORGANIZATION_CONTRAST_TEMPLATES = (
    "Named employer : {organization}",
    "Registered provider : {organization}",
    "Corporate institution : {organization}",
    "Business account provider : {organization}",
    "Recorded company : {organization}",
)


FORBIDDEN_ENTITIES = {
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
    "Riverstone",
    "Amberfield",
    "Westlake",
    "Pinecrest",
    "Rohan",
    "Anika",
    "Vikram",
    "Elena",
    "Northstar",
    "Meadowbrook",
    "Stonegate",
    "Brightpath",
    "Ishaan",
    "Kavya",
    "Marcus",
    "Lucia",
}


def _person_pool() -> tuple[str, ...]:
    return tuple(
        f"{first} {last}"
        for first in FIRST_NAMES
        for last in LAST_NAMES
    )


def _organization_pool(
    suffixes: tuple[str, ...] = ORG_SUFFIXES,
) -> tuple[str, ...]:
    return tuple(
        f"{stem} {suffix}"
        for stem in ORG_STEMS
        for suffix in suffixes
    )


def _tokenize(
    text: str,
) -> list[str]:
    return TOKEN_PATTERN.findall(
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

    for piece in PLACEHOLDER_PATTERN.split(
        template
    ):
        if not piece:
            continue

        if (
            piece.startswith("{")
            and piece.endswith("}")
        ):
            kind = piece[
                1:-1
            ]

            value = values.get(
                kind
            )

            if value is None:
                raise ValueError(
                    f"Missing entity value for {kind}."
                )

            entity_tokens = _tokenize(
                value
            )

            begin_tag, inside_tag = (
                ENTITY_TAGS[
                    kind
                ]
            )

            tokens.extend(
                entity_tokens
            )

            labels.append(
                begin_tag
            )

            labels.extend(
                inside_tag
                for _ in entity_tokens[
                    1:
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
            ContextualPiiTag.OUTSIDE
            for _ in outside_tokens
        )

    if len(tokens) != len(
        labels
    ):
        raise RuntimeError(
            "Rendered token and label lengths differ."
        )

    return tokens, labels


def _make_record(
    *,
    category: str,
    tokens: list[str],
    labels: list[ContextualPiiTag],
) -> ContextualPiiSequence:
    digest_input = (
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
        digest_input.encode(
            "utf-8"
        )
    ).hexdigest()[
        :24
    ]

    record_id = (
        "corrective-v2-2-train-"
        f"{digest}"
    )

    return ContextualPiiSequence(
        record_id=record_id,
        source_dataset=SOURCE_DATASET,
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


def build_corrective_corpus(
    *,
    output_path: Path,
    summary_path: Path,
) -> dict[str, object]:
    rng = random.Random(
        RANDOM_SEED
    )

    persons = _person_pool()
    organizations = (
        _organization_pool()
    )
    technology_organizations = (
        _organization_pool(
            TECH_ORG_SUFFIXES
        )
    )

    generated_values = (
        set(persons)
        | set(organizations)
        | set(technology_organizations)
        | set(LOCATIONS)
    )

    forbidden_overlap = {
        value
        for value in generated_values
        if (
            value in FORBIDDEN_ENTITIES
            or any(
                forbidden in value
                for forbidden in FORBIDDEN_ENTITIES
            )
        )
    }

    if forbidden_overlap:
        raise RuntimeError(
            "Corrective corpus overlaps forbidden "
            f"entities: {sorted(forbidden_overlap)}"
        )

    records: list[
        ContextualPiiSequence
    ] = []

    seen_tokens: set[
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

        key = tuple(
            tokens
        )

        if key in seen_tokens:
            return False

        seen_tokens.add(
            key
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

    def generate_until(
        *,
        category: str,
        target: int,
        templates: tuple[str, ...],
        include_person: bool = False,
        include_organization: bool = False,
        include_location: bool = False,
        technology_only: bool = False,
    ) -> None:
        attempts = 0

        while (
            category_counts[
                category
            ]
            < target
        ):
            attempts += 1

            if attempts > 100_000:
                raise RuntimeError(
                    "Could not generate enough unique "
                    f"{category} records."
                )

            organization_pool = (
                technology_organizations
                if technology_only
                else organizations
            )

            add_record(
                category=category,
                template=rng.choice(
                    templates
                ),
                person=(
                    rng.choice(
                        persons
                    )
                    if include_person
                    else None
                ),
                organization=(
                    rng.choice(
                        organization_pool
                    )
                    if include_organization
                    else None
                ),
                location=(
                    rng.choice(
                        LOCATIONS
                    )
                    if include_location
                    else None
                ),
            )

    generate_until(
        category="prefix_boundary",
        target=PREFIX_BOUNDARY_RECORDS,
        templates=PREFIX_BOUNDARY_TEMPLATES,
        include_organization=True,
    )

    generate_until(
        category="dense_multi_entity",
        target=DENSE_MULTI_ENTITY_RECORDS,
        templates=DENSE_MULTI_ENTITY_TEMPLATES,
        include_person=True,
        include_organization=True,
        include_location=True,
    )

    generate_until(
        category="relation_recall",
        target=RELATION_RECALL_RECORDS,
        templates=RELATION_RECALL_TEMPLATES,
        include_person=True,
        include_organization=True,
        include_location=True,
    )

    generate_until(
        category="technology_organization",
        target=TECHNOLOGY_ORG_RECORDS,
        templates=TECHNOLOGY_ORG_TEMPLATES,
        include_organization=True,
        technology_only=True,
    )

    contrast_person_target = (
        TYPE_CONTRAST_RECORDS
        // 2
    )

    generate_until(
        category="person_type_contrast",
        target=contrast_person_target,
        templates=PERSON_CONTRAST_TEMPLATES,
        include_person=True,
    )

    generate_until(
        category="organization_type_contrast",
        target=(
            TYPE_CONTRAST_RECORDS
            - contrast_person_target
        ),
        templates=ORGANIZATION_CONTRAST_TEMPLATES,
        include_organization=True,
    )

    if len(records) != EXPECTED_RECORDS:
        raise RuntimeError(
            "Unexpected corrective corpus size: "
            f"{len(records)}"
        )

    if any(
        record.split != "train"
        for record in records
    ):
        raise RuntimeError(
            "Corrective corpus must be training-only."
        )

    report = validate_dataset(
        records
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
            "v2.2-corrective"
        ),
        "source_dataset": (
            SOURCE_DATASET
        ),
        "seed": RANDOM_SEED,
        "record_count": len(
            records
        ),
        "expected_record_count": (
            EXPECTED_RECORDS
        ),
        "training_only": True,
        "test_data_used": False,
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
        "unique_token_sequences": len(
            seen_tokens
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
            "Build Mask-Vault V2.2 targeted "
            "contextual PII corrective data."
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

    summary = build_corrective_corpus(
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