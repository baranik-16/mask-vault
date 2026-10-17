"""Build synthetic document-domain contextual PII data for V3."""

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
    load_dataset_jsonl,
    validate_dataset,
)

type EntityKind = Literal[
    "person",
    "organization",
    "location",
]


_SOURCE_DATASET = "mask_vault_document_synthetic_v3"
_RANDOM_SEED = 314159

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


DEFAULT_LEGACY_V2_CORPUS = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_document_v2.jsonl"
)

DEFAULT_DEV_OUTPUT = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_document_v3_dev.jsonl"
)

DEFAULT_TEST_OUTPUT = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_document_v3_test.jsonl"
)

DEFAULT_SUMMARY = Path(
    "data/contextual_pii/processed/"
    "contextual_pii_document_v3_summary.json"
)


# ---------------------------------------------------------------------------
# Entity pools
#
# V3 deliberately uses fresh entity values. Train, validation and test pools
# are mutually disjoint. Values used by the V2 engineering benchmark are
# forbidden.
# ---------------------------------------------------------------------------

_TRAIN_FIRST_NAMES = (
    "Aditya",
    "Rhea",
    "Dev",
    "Aisha",
    "Neel",
    "Tara",
    "Rishi",
    "Imani",
    "Mateo",
    "Chloe",
)

_TRAIN_LAST_NAMES = (
    "Rao",
    "Deshmukh",
    "Kulkarni",
    "Verma",
    "Sethi",
    "Pereira",
    "Morgan",
    "Hughes",
    "Lambert",
    "Okafor",
)

_VALIDATION_FIRST_NAMES = (
    "Sanjay",
    "Diya",
    "Kabir",
    "Nadia",
    "Ethan",
)

_VALIDATION_LAST_NAMES = (
    "Chawla",
    "Bose",
    "Fernandes",
    "Turner",
    "Rossi",
)

_TEST_FIRST_NAMES = (
    "Vivek",
    "Pooja",
    "Nikhil",
    "Amara",
    "Lucas",
)

_TEST_LAST_NAMES = (
    "Malhotra",
    "D'Souza",
    "Cartwright",
    "Silva",
    "Novak",
)


_TRAIN_ORGANIZATIONS = (
    "Harborview Bank",
    "Lakeside Credit Union",
    "Meridian Trust Company",
    "Granite Financial Services",
    "Crescent Commercial Bank",
    "Pioneer Savings Cooperative",
    "Nexus Payroll Services",
    "Atlas HR Solutions",
    "Orion Business Services",
    "Cobalt Consulting Group",
    "Vertex Systems Private Limited",
    "Nimbus Software Solutions",
    "Orchid Data Services",
    "Sterling Manufacturing Limited",
    "Keystone Logistics Group",
    "Rivermark University",
    "Summit Institute of Technology",
    "Cedarbrook College of Engineering",
    "Bluecrest School of Management",
    "Horizon Academy of Science",
    "Parkview Medical Centre",
    "Aster Healthcare Services",
    "Willow Insurance Group",
    "Beacon Accounting Partners",
    "Copperline Energy Limited",
    "Mariner Retail Group",
    "Quarry Foods Limited",
    "Everpeak Telecommunications",
    "Juniper Legal Services",
    "Solstice Research Foundation",
)

_VALIDATION_ORGANIZATIONS = (
    "Clearpoint Bank",
    "Ironwood Credit Society",
    "Aurora Financial Partners",
    "Redcliff Payroll Bureau",
    "Helix Technology Services",
    "Monarch Consulting Limited",
    "Fairview University",
    "Northfield Institute of Science",
    "Westbridge School of Business",
    "Elmwood Health Network",
    "Seabrook Insurance Services",
    "Lighthouse Research Council",
)

_TEST_ORGANIZATIONS = (
    "Silvercrest Bank",
    "Maplefront Credit Union",
    "Crownstone Finance Corporation",
    "Delta Payroll Solutions",
    "Arcadia Digital Systems",
    "Stonebrook Advisory Group",
    "Greenridge University",
    "Southport Institute of Technology",
    "Highland College of Commerce",
    "Rosewood Medical Network",
    "Brightshore Insurance Company",
    "Oceanview Research Institute",
)


_TRAIN_LOCATIONS = (
    "Bengaluru",
    "Coimbatore",
    "Lucknow",
    "Indore",
    "Bhopal",
    "Visakhapatnam",
    "Thiruvananthapuram",
    "Chandigarh",
    "Vadodara",
    "Guwahati",
    "Patna",
    "Ranchi",
    "Bhubaneswar",
    "Dehradun",
    "Leeds",
    "Sheffield",
    "Nottingham",
    "Southampton",
    "Portsmouth",
    "Exeter",
    "Bath",
    "Paris",
    "Rome",
    "Amsterdam",
    "Rotterdam",
    "Copenhagen",
    "Stockholm",
    "Helsinki",
    "Warsaw",
    "Prague",
    "Budapest",
    "Athens",
    "Istanbul",
    "Bangkok",
    "Jakarta",
    "Manila",
)

_VALIDATION_LOCATIONS = (
    "Salem",
    "Tiruchirappalli",
    "Nashik",
    "Kanpur",
    "Swansea",
    "Aberdeen",
    "Newcastle",
    "Oslo",
    "Reykjavik",
    "Lyon",
    "Marseille",
    "Milan",
    "Taipei",
    "Hanoi",
)

_TEST_LOCATIONS = (
    "Vijayawada",
    "Raipur",
    "Jodhpur",
    "Amritsar",
    "Dundee",
    "Cambridge",
    "Canberra",
    "Wellington",
    "Barcelona",
    "Valencia",
    "Frankfurt",
    "Hamburg",
    "Kyoto",
    "Busan",
)


# ---------------------------------------------------------------------------
# Document-style templates
#
# Frames are split-specific. V3 uses field/value layouts, punctuation,
# administrative context and multi-entity lines resembling bank statements,
# payslips and academic records.
# ---------------------------------------------------------------------------

_TRAIN_SINGLE_TEMPLATES: dict[
    EntityKind,
    tuple[str, ...],
] = {
    "person": (
        "Account holder name | {person}",
        "Employee full name — {person}",
        "Student name on record: {person}",
        "Beneficiary / recipient {person}",
        "Prepared for employee {person}",
        "Name of certificate holder {person}",
        "Customer identity: {person}",
        "Pay statement employee {person}",
    ),
    "organization": (
        "Bank or institution | {organization}",
        "Employer legal entity: {organization}",
        "Issuing institution — {organization}",
        "Payroll processor {organization}",
        "Account service provider: {organization}",
        "Academic institution named {organization}",
        "Company / employer {organization}",
        "Document authority {organization}",
    ),
    "location": (
        "Branch or office location | {location}",
        "Employment city: {location}",
        "Campus locality — {location}",
        "Registered office place {location}",
        "Residence region: {location}",
        "Processing site {location}",
        "Branch jurisdiction {location}",
        "Country / city value: {location}",
    ),
}

_VALIDATION_SINGLE_TEMPLATES: dict[
    EntityKind,
    tuple[str, ...],
] = {
    "person": (
        "Named account party — {person}",
        "Employee shown on payslip: {person}",
        "Learner recorded as {person}",
        "Document recipient | {person}",
    ),
    "organization": (
        "Servicing bank — {organization}",
        "Employer shown in payroll: {organization}",
        "Awarding body | {organization}",
        "Responsible institution {organization}",
    ),
    "location": (
        "Servicing branch location — {location}",
        "Workplace locality | {location}",
        "Academic campus location: {location}",
        "Recorded geographic area {location}",
    ),
}

_TEST_SINGLE_TEMPLATES: dict[
    EntityKind,
    tuple[str, ...],
] = {
    "person": (
        "Person identified on statement: {person}",
        "Payroll record names {person}",
        "Award recipient shown as {person}",
        "Holder identity | {person}",
    ),
    "organization": (
        "Statement institution: {organization}",
        "Salary issuer — {organization}",
        "Certificate authority {organization}",
        "Organisation responsible | {organization}",
    ),
    "location": (
        "Account branch locality: {location}",
        "Employment location shown as {location}",
        "Place of academic issue | {location}",
        "Geographic entry — {location}",
    ),
}


_TRAIN_MULTI_TEMPLATES = (
    "Account Holder | {person} | Bank | {organization} | Branch Location | {location}",
    "Employee: {person} Employer: {organization} Work Location: {location}",
    "Student {person} Awarding Institution {organization} Campus {location}",
    "{organization} confirms {person} at the {location} office",
    "Prepared for {person}; institution {organization}; region {location}",
    "Name / {person} Company / {organization} City / {location}",
    "Recipient {person} — Issuer {organization} — Place {location}",
    "Payroll employee {person} is registered with {organization} in {location}",
    "Customer {person} holds a record from {organization}; servicing location {location}",
    "{organization} document for {person}; originating branch {location}",
    "Identity {person} | Authority {organization} | Geographic area {location}",
    "Record owner {person}; provider {organization}; operational location {location}",
)

_VALIDATION_MULTI_TEMPLATES = (
    "Account party {person}; institution {organization}; branch area {location}",
    "Payslip lists {person} under {organization} with workplace {location}",
    "Academic record: {person} | body {organization} | locality {location}",
    "{organization} reports {person} from its office serving {location}",
    "Recipient {person}, issuing body {organization}, registered place {location}",
    "Document name {person}; responsible organisation {organization}; area {location}",
)

_TEST_MULTI_TEMPLATES = (
    "Statement owner {person} / provider {organization} / branch {location}",
    "Salary record for {person}; employer {organization}; employment place {location}",
    "Qualification holder {person} | institution {organization} | issue place {location}",
    "The {location} office of {organization} records {person}",
    "Named party {person}; service organisation {organization}; locality {location}",
    "Record identifies {person}, {organization}, and geographic value {location}",
)


# ---------------------------------------------------------------------------
# Hard negatives
#
# These examples teach the model that capitalised headings and document labels
# are not automatically PERSON/ORGANIZATION/LOCATION entities.
# ---------------------------------------------------------------------------

_TRAIN_NEGATIVE_TERMS = (
    "Summary",
    "Department",
    "Section",
    "Amount",
    "Currency",
    "Debit",
    "Credit",
    "Period",
    "Grade",
    "Course",
    "Module",
    "Status",
    "Approved",
    "Verified",
    "Copy",
    "Page",
    "Office",
    "Institution",
    "Company",
    "City",
)

_VALIDATION_NEGATIVE_TERMS = (
    "Overview",
    "Category",
    "Description",
    "Value",
    "Score",
    "Term",
    "Level",
    "Code",
    "Region",
    "Employer",
)

_TEST_NEGATIVE_TERMS = (
    "Details",
    "Record",
    "Type",
    "Number",
    "Date",
    "Notes",
    "Address",
    "Authority",
    "Locality",
    "Provider",
)


_TRAIN_NEGATIVE_TEMPLATES = (
    "{term} appears only as a printed field label",
    "Header text reads {term} with no entered value",
    "The {term} column contains no named entity",
    "{term}: [ blank ]",
    "Document section titled {term}",
    "Use the {term} field when completing the form",
)

_VALIDATION_NEGATIVE_TEMPLATES = (
    "{term} is displayed as an empty heading",
    "No supplied value appears beside {term}",
    "Form label: {term}",
    "The document contains a section called {term}",
)

_TEST_NEGATIVE_TEMPLATES = (
    "Printed heading {term} has no associated value",
    "{term} is a label rather than entered information",
    "Blank field name | {term}",
    "A form section is headed {term}",
)


_TRAIN_STATIC_NEGATIVES = (
    "BANK STATEMENT SUMMARY",
    "MONTHLY PAYSLIP DETAILS",
    "ACADEMIC RECORD INFORMATION",
    "EMPLOYER DETAILS SECTION",
    "ACCOUNT INFORMATION PAGE",
    "TRANSACTION OVERVIEW",
    "PAY PERIOD SUMMARY",
    "COURSE AND GRADE DETAILS",
    "BRANCH INFORMATION",
    "DOCUMENT VERIFICATION STATUS",
    "INCOME AND DEDUCTIONS",
    "CUSTOMER SERVICE INFORMATION",
)

_VALIDATION_STATIC_NEGATIVES = (
    "ACCOUNT ACTIVITY OVERVIEW",
    "SALARY AND TAX DETAILS",
    "STUDENT RECORD SUMMARY",
    "COMPANY INFORMATION SECTION",
    "OFFICE DETAILS",
    "DOCUMENT STATUS PAGE",
)

_TEST_STATIC_NEGATIVES = (
    "FINANCIAL RECORD DETAILS",
    "EMPLOYMENT INFORMATION",
    "QUALIFICATION SUMMARY",
    "SERVICE PROVIDER DETAILS",
    "GEOGRAPHIC INFORMATION FIELD",
    "FORM COMPLETION NOTES",
)


# ---------------------------------------------------------------------------
# Previous benchmark protection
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


def _entity_pools(
    split: DatasetSplit,
) -> dict[EntityKind, tuple[str, ...]]:
    if split == "train":
        return {
            "person": _person_pool(
                _TRAIN_FIRST_NAMES,
                _TRAIN_LAST_NAMES,
            ),
            "organization": _TRAIN_ORGANIZATIONS,
            "location": _TRAIN_LOCATIONS,
        }

    if split == "validation":
        return {
            "person": _person_pool(
                _VALIDATION_FIRST_NAMES,
                _VALIDATION_LAST_NAMES,
            ),
            "organization": _VALIDATION_ORGANIZATIONS,
            "location": _VALIDATION_LOCATIONS,
        }

    return {
        "person": _person_pool(
            _TEST_FIRST_NAMES,
            _TEST_LAST_NAMES,
        ),
        "organization": _TEST_ORGANIZATIONS,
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


def _static_negatives(
    split: DatasetSplit,
) -> tuple[str, ...]:
    if split == "train":
        return _TRAIN_STATIC_NEGATIVES

    if split == "validation":
        return _VALIDATION_STATIC_NEGATIVES

    return _TEST_STATIC_NEGATIVES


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
        f"document-v3-{split}-{digest}"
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
            token.lower()
            for token in record.tokens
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
        * 100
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

    for text in _static_negatives(
        split
    ):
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
        ...,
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
        train_values = {
            value.lower()
            for value in split_pools[
                "train"
            ][
                entity_kind
            ]
        }

        validation_values = {
            value.lower()
            for value in split_pools[
                "validation"
            ][
                entity_kind
            ]
        }

        test_values = {
            value.lower()
            for value in split_pools[
                "test"
            ][
                entity_kind
            ]
        }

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
                "across V3 dataset splits."
            )

        all_values = (
            train_values
            | validation_values
            | test_values
        )

        forbidden = (
            all_values
            & _FORBIDDEN_BENCHMARK_VALUES
        )

        if forbidden:
            raise RuntimeError(
                "Engineering benchmark entity "
                "leakage detected: "
                f"{sorted(forbidden)}"
            )


def _template_inventory(
    split: DatasetSplit,
) -> set[str]:
    templates: set[str] = set()

    for entity_templates in (
        _single_templates(
            split
        ).values()
    ):
        templates.update(
            entity_templates
        )

    templates.update(
        _multi_templates(
            split
        )
    )

    templates.update(
        _negative_templates(
            split
        )
    )

    templates.update(
        _static_negatives(
            split
        )
    )

    return {
        " ".join(
            template.lower().split()
        )
        for template in templates
    }


def _assert_template_isolation() -> None:
    train_templates = _template_inventory(
        "train"
    )

    validation_templates = _template_inventory(
        "validation"
    )

    test_templates = _template_inventory(
        "test"
    )

    if (
        train_templates
        & validation_templates
        or train_templates
        & test_templates
        or validation_templates
        & test_templates
    ):
        raise RuntimeError(
            "Template text overlaps across "
            "V3 dataset splits."
        )


def _sequence_key(
    record: ContextualPiiSequence,
) -> tuple[str, ...]:
    return tuple(
        token.lower()
        for token in record.tokens
    )


def _assert_sequence_isolation(
    records: list[ContextualPiiSequence],
) -> None:
    sequence_split: dict[
        tuple[str, ...],
        DatasetSplit,
    ] = {}

    for record in records:
        key = _sequence_key(
            record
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
                "across multiple V3 splits."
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

    for benchmark_text in (
        _FORBIDDEN_BENCHMARK_TEXTS
    ):
        benchmark_tokens = " ".join(
            _tokenize(
                benchmark_text
            )
        ).lower()

        if benchmark_tokens in generated_texts:
            raise RuntimeError(
                "Engineering benchmark text leaked "
                "into the V3 corpus."
            )


def _extract_entity_token_values(
    records: list[ContextualPiiSequence],
) -> set[tuple[str, ...]]:
    values: set[
        tuple[str, ...]
    ] = set()

    for record in records:
        current: list[str] = []
        current_type: str | None = None

        def flush() -> None:
            nonlocal current
            nonlocal current_type

            if current:
                values.add(
                    tuple(
                        token.lower()
                        for token in current
                    )
                )

            current = []
            current_type = None

        for token, label in zip(
            record.tokens,
            record.labels,
            strict=True,
        ):
            label_value = label.value

            if label_value.startswith(
                "B-"
            ):
                flush()

                current = [
                    token
                ]

                current_type = (
                    label_value[
                        2:
                    ]
                )

                continue

            if label_value.startswith(
                "I-"
            ):
                entity_type = (
                    label_value[
                        2:
                    ]
                )

                if (
                    current
                    and current_type
                    == entity_type
                ):
                    current.append(
                        token
                    )

                    continue

                flush()
                continue

            flush()

        flush()

    return values


def _assert_legacy_v2_isolation(
    *,
    records: list[ContextualPiiSequence],
    legacy_v2_path: Path,
) -> dict[str, int]:
    if not legacy_v2_path.is_file():
        raise FileNotFoundError(
            "Legacy V2 document corpus is "
            "required for leakage validation: "
            f"{legacy_v2_path}"
        )

    legacy_records = load_dataset_jsonl(
        legacy_v2_path
    )

    legacy_sequences = {
        _sequence_key(
            record
        )
        for record in legacy_records
    }

    v3_sequences = {
        _sequence_key(
            record
        )
        for record in records
    }

    sequence_overlap = (
        legacy_sequences
        & v3_sequences
    )

    if sequence_overlap:
        raise RuntimeError(
            "V3 contains exact token sequences "
            "from the legacy V2 document corpus."
        )

    legacy_entities = (
        _extract_entity_token_values(
            legacy_records
        )
    )

    v3_entities = (
        _extract_entity_token_values(
            records
        )
    )

    entity_overlap = (
        legacy_entities
        & v3_entities
    )

    if entity_overlap:
        raise RuntimeError(
            "V3 reuses entity values from the "
            "legacy V2 document corpus: "
            f"{sorted(entity_overlap)[:10]}"
        )

    return {
        "legacy_v2_record_count": (
            len(
                legacy_records
            )
        ),
        "legacy_v2_sequence_overlap": 0,
        "legacy_v2_entity_overlap": 0,
    }


def _file_sha256(
    path: Path,
) -> str:
    digest = hashlib.sha256()

    with path.open(
        "rb"
    ) as handle:
        while chunk := handle.read(
            1024 * 1024
        ):
            digest.update(
                chunk
            )

    return digest.hexdigest()


def _write_records(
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


def build_document_domain_corpus_v3(
    *,
    dev_output_path: Path,
    test_output_path: Path,
    summary_path: Path,
    legacy_v2_path: Path,
) -> dict[str, object]:
    """Build isolated V3 document-domain train/validation/test data."""

    _assert_entity_pool_isolation()
    _assert_template_isolation()

    train_records = _build_split(
        split="train",
        multi_count=1400,
        seed=_RANDOM_SEED,
    )

    validation_records = _build_split(
        split="validation",
        multi_count=300,
        seed=_RANDOM_SEED + 1,
    )

    test_records = _build_split(
        split="test",
        multi_count=300,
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

    legacy_report = (
        _assert_legacy_v2_isolation(
            records=records,
            legacy_v2_path=legacy_v2_path,
        )
    )

    validation_report = validate_dataset(
        records
    )

    dev_records = (
        train_records
        + validation_records
    )

    _write_records(
        dev_output_path,
        dev_records,
    )

    _write_records(
        test_output_path,
        test_records,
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
        "templates_disjoint": True,
        "token_sequences_cross_split": 0,
        "benchmark_cases_excluded": True,
        "legacy_v2_record_count": (
            legacy_report[
                "legacy_v2_record_count"
            ]
        ),
        "legacy_v2_sequence_overlap": 0,
        "legacy_v2_entity_overlap": 0,
        "development_output": str(
            dev_output_path
        ),
        "test_output": str(
            test_output_path
        ),
        "development_record_count": (
            len(
                dev_records
            )
        ),
        "test_record_count": (
            len(
                test_records
            )
        ),
        "test_split_status": (
            "sealed_not_evaluated"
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

    summary[
        "development_sha256"
    ] = _file_sha256(
        dev_output_path
    )

    summary[
        "test_sha256"
    ] = _file_sha256(
        test_output_path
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
            "Build Mask-Vault V3 document-domain "
            "contextual PII augmentation data."
        )
    )

    parser.add_argument(
        "--dev-output",
        type=Path,
        default=DEFAULT_DEV_OUTPUT,
    )

    parser.add_argument(
        "--test-output",
        type=Path,
        default=DEFAULT_TEST_OUTPUT,
    )

    parser.add_argument(
        "--summary",
        type=Path,
        default=DEFAULT_SUMMARY,
    )

    parser.add_argument(
        "--legacy-v2-corpus",
        type=Path,
        default=DEFAULT_LEGACY_V2_CORPUS,
    )

    return parser.parse_args()


def main() -> None:
    args = _parse_arguments()

    summary = (
        build_document_domain_corpus_v3(
            dev_output_path=(
                args.dev_output
            ),
            test_output_path=(
                args.test_output
            ),
            summary_path=(
                args.summary
            ),
            legacy_v2_path=(
                args.legacy_v2_corpus
            ),
        )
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