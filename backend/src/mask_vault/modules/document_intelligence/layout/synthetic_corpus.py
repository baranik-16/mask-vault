"""Reproducible synthetic document corpus for layout-model evaluation."""

from __future__ import annotations

import random
from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from PIL import Image, ImageDraw

from mask_vault.modules.document_intelligence.extraction.types import (
    ExtractedTextSpan,
    NormalizedBoundingBox,
    PageContentKind,
    PageExtraction,
    TextGranularity,
    TextSource,
)
from mask_vault.modules.document_intelligence.layout.classifier import (
    LayoutEntityLabel,
)

CorpusSplit = Literal["train", "evaluation"]


class SyntheticDocumentType(StrEnum):
    """Supported synthetic document families."""

    BANK_STATEMENT = "bank_statement"
    PAYSLIP = "payslip"
    ACADEMIC_CERTIFICATE = "academic_certificate"


@dataclass(frozen=True, slots=True)
class SyntheticField:
    """One label/value field in a controlled synthetic document."""

    label: str
    value: str
    entity_label: LayoutEntityLabel
    multiline: bool = False


@dataclass(frozen=True, slots=True)
class SyntheticDocumentPage:
    """One in-memory synthetic document page."""

    document_id: str
    document_type: SyntheticDocumentType
    extraction: PageExtraction
    image: Image.Image
    labels_by_source_span: tuple[LayoutEntityLabel, ...]


_TRAIN_FIRST_NAMES = (
    "Priya",
    "Daniel",
    "Meera",
    "James",
    "Sarah",
    "Arjun",
    "Aisha",
    "Thomas",
    "Emily",
    "Vikram",
    "Sophie",
    "Rahul",
)

_TRAIN_LAST_NAMES = (
    "Raman",
    "Chen",
    "Krishnan",
    "OConnor",
    "Williams",
    "Mehta",
    "Ahmed",
    "Morgan",
    "Taylor",
    "Sharma",
    "Brown",
    "Kapoor",
)

_EVAL_FIRST_NAMES = (
    "Nadia",
    "Rohan",
    "Elena",
    "Marcus",
    "Ananya",
    "Oliver",
    "Leila",
    "Kieran",
)

_EVAL_LAST_NAMES = (
    "Khan",
    "Patel",
    "Garcia",
    "Evans",
    "Iyer",
    "Wilson",
    "Hassan",
    "Clarke",
)

_TRAIN_ORGANIZATION_ROOTS = (
    "Acme Solutions",
    "Northbridge Bank",
    "Infosys",
    "Barclays Bank",
    "Westbridge University",
    "Oakridge Analytics",
    "Vertex Systems",
    "Horizon Finance",
    "Riverside College",
    "BluePeak Technologies",
)

_EVAL_ORGANIZATION_ROOTS = (
    "Orion Analytics",
    "Meridian Finance",
    "Cambridge Technical College",
    "Nova Systems",
    "Harbour Financial",
    "Summit Research",
    "Atlas Technologies",
    "Greenfield Institute",
)

_ORGANIZATION_SUFFIXES = (
    "Ltd",
    "Limited",
    "PLC",
    "LLP",
)

_TRAIN_CITIES = (
    "Birmingham",
    "London",
    "Coventry",
    "Warwick",
    "Manchester",
    "Oxford",
    "Leicester",
    "Nottingham",
    "Reading",
    "Bristol",
)

_EVAL_CITIES = (
    "Leeds",
    "Cambridge",
    "Sheffield",
    "York",
    "Bath",
    "Derby",
    "Exeter",
    "Norwich",
)

_TRAIN_STREETS = (
    "King Street",
    "Queen Road",
    "Park Avenue",
    "Market Street",
    "University Road",
    "College Lane",
    "Station Road",
    "Victoria Street",
    "High Street",
    "Church Road",
)

_EVAL_STREETS = (
    "Harbour Road",
    "Riverside Avenue",
    "Mill Lane",
    "Castle Street",
    "Meadow Road",
    "Bridge Avenue",
    "Garden Street",
    "Hill Road",
)

_TRAIN_POSTCODES = (
    "B1 1AA",
    "SW1A 1AA",
    "CV1 2AB",
    "M1 1AA",
    "CV4 7AL",
    "OX1 3AA",
    "LE1 4AB",
    "NG1 5CD",
)

_EVAL_POSTCODES = (
    "LS1 2AB",
    "CB2 1TN",
    "S1 3EF",
    "YO1 4GH",
    "BA1 5JK",
    "DE1 6LM",
    "EX1 7NP",
    "NR1 8QR",
)

_PERSON_LABELS = {
    SyntheticDocumentType.BANK_STATEMENT: (
        "Account holder:",
        "Customer name:",
        "Holder name:",
    ),
    SyntheticDocumentType.PAYSLIP: (
        "Employee name:",
        "Applicant name:",
        "Staff name:",
    ),
    SyntheticDocumentType.ACADEMIC_CERTIFICATE: (
        "Student name:",
        "Candidate name:",
        "Recipient name:",
    ),
}

_ORGANIZATION_LABELS = {
    SyntheticDocumentType.BANK_STATEMENT: (
        "Employer:",
        "Organization:",
        "Maintained by:",
    ),
    SyntheticDocumentType.PAYSLIP: (
        "Employer:",
        "Company:",
        "Organization:",
    ),
    SyntheticDocumentType.ACADEMIC_CERTIFICATE: (
        "Institution:",
        "Issued by:",
        "Organization:",
    ),
}

_LOCATION_LABELS = {
    SyntheticDocumentType.BANK_STATEMENT: (
        "Branch location:",
        "City:",
        "Location:",
    ),
    SyntheticDocumentType.PAYSLIP: (
        "Office location:",
        "City:",
        "Location:",
    ),
    SyntheticDocumentType.ACADEMIC_CERTIFICATE: (
        "Place of issue:",
        "City:",
        "Location:",
    ),
}

_ADDRESS_LABELS = {
    SyntheticDocumentType.BANK_STATEMENT: (
        "Residential address:",
        "Postal address:",
        "Correspondence address:",
    ),
    SyntheticDocumentType.PAYSLIP: (
        "Current address:",
        "Home address:",
        "Permanent address:",
    ),
    SyntheticDocumentType.ACADEMIC_CERTIFICATE: (
        "Correspondence address:",
        "Registered address:",
        "Postal address:",
    ),
}


def iter_synthetic_layout_corpus(
    *,
    split: CorpusSplit,
    page_count: int,
    seed: int,
) -> Iterator[SyntheticDocumentPage]:
    """Yield deterministic synthetic pages without retaining the corpus in memory."""

    if page_count <= 0:
        raise ValueError("page_count must be greater than zero.")

    rng = random.Random(seed)

    document_types = tuple(SyntheticDocumentType)

    for page_index in range(page_count):
        document_type = document_types[page_index % len(document_types)]

        fields = _generate_fields(
            rng=rng,
            split=split,
            document_type=document_type,
        )

        rng.shuffle(fields)

        yield _build_page(
            rng=rng,
            split=split,
            page_index=page_index,
            document_type=document_type,
            fields=fields,
        )


def _generate_fields(
    *,
    rng: random.Random,
    split: CorpusSplit,
    document_type: SyntheticDocumentType,
) -> list[SyntheticField]:
    first_names = _TRAIN_FIRST_NAMES if split == "train" else _EVAL_FIRST_NAMES

    last_names = _TRAIN_LAST_NAMES if split == "train" else _EVAL_LAST_NAMES

    organization_roots = _TRAIN_ORGANIZATION_ROOTS if split == "train" else _EVAL_ORGANIZATION_ROOTS

    cities = _TRAIN_CITIES if split == "train" else _EVAL_CITIES

    streets = _TRAIN_STREETS if split == "train" else _EVAL_STREETS

    postcodes = _TRAIN_POSTCODES if split == "train" else _EVAL_POSTCODES

    person = f"{rng.choice(first_names)} {rng.choice(last_names)}"

    organization = rng.choice(organization_roots)

    if not (
        organization.endswith("Bank")
        or organization.endswith("University")
        or organization.endswith("College")
        or organization.endswith("Institute")
    ):
        organization = f"{organization} {rng.choice(_ORGANIZATION_SUFFIXES)}"

    city = rng.choice(cities)

    house_number = rng.randint(
        1,
        199,
    )

    street = rng.choice(streets)

    postcode = rng.choice(postcodes)

    address = f"{house_number} {street} {city} {postcode}"

    fields = [
        SyntheticField(
            label=rng.choice(_PERSON_LABELS[document_type]),
            value=person,
            entity_label=(LayoutEntityLabel.PERSON_NAME),
        ),
        SyntheticField(
            label=rng.choice(_ORGANIZATION_LABELS[document_type]),
            value=organization,
            entity_label=(LayoutEntityLabel.ORGANIZATION),
        ),
        SyntheticField(
            label=rng.choice(_LOCATION_LABELS[document_type]),
            value=city,
            entity_label=(LayoutEntityLabel.LOCATION),
        ),
        SyntheticField(
            label=rng.choice(_ADDRESS_LABELS[document_type]),
            value=address,
            entity_label=(LayoutEntityLabel.ADDRESS),
            multiline=(rng.random() < 0.65),
        ),
    ]

    fields.extend(
        _other_fields(
            rng=rng,
            document_type=document_type,
        )
    )

    return fields


def _other_fields(
    *,
    rng: random.Random,
    document_type: SyntheticDocumentType,
) -> list[SyntheticField]:
    if document_type == SyntheticDocumentType.BANK_STATEMENT:
        candidates = [
            (
                "Statement date:",
                f"{rng.randint(1, 28)} Sep 2026",
            ),
            (
                "Reference:",
                f"MV {rng.randint(1000, 9999)}",
            ),
            (
                "Balance:",
                f"{rng.randint(100, 9999)} GBP",
            ),
            (
                "Account type:",
                rng.choice(
                    (
                        "Current Account",
                        "Savings Account",
                    )
                ),
            ),
            (
                "Period:",
                "01 Sep 2026 to 30 Sep 2026",
            ),
        ]

    elif document_type == SyntheticDocumentType.PAYSLIP:
        candidates = [
            (
                "Gross pay:",
                f"{rng.randint(1800, 8500)} GBP",
            ),
            (
                "Payroll month:",
                "September 2026",
            ),
            (
                "Employee code:",
                f"EMP {rng.randint(1000, 9999)}",
            ),
            (
                "Tax period:",
                f"{rng.randint(1, 12):02d} 2026",
            ),
            (
                "Net pay:",
                f"{rng.randint(1500, 7000)} GBP",
            ),
        ]

    else:
        candidates = [
            (
                "Qualification:",
                rng.choice(
                    (
                        "Bachelor of Science",
                        "Master of Science",
                        "Master of Engineering",
                    )
                ),
            ),
            (
                "Certificate number:",
                f"CERT {rng.randint(1000, 9999)}",
            ),
            (
                "Year:",
                "2026",
            ),
            (
                "Award:",
                rng.choice(
                    (
                        "First Class",
                        "Distinction",
                        "Merit",
                    )
                ),
            ),
            (
                "Programme:",
                rng.choice(
                    (
                        "Computer Science",
                        "Data Science",
                        "Engineering",
                    )
                ),
            ),
        ]

    rng.shuffle(candidates)

    return [
        SyntheticField(
            label=label,
            value=value,
            entity_label=(LayoutEntityLabel.OTHER),
        )
        for label, value in candidates[:3]
    ]


def _build_page(
    *,
    rng: random.Random,
    split: CorpusSplit,
    page_index: int,
    document_type: SyntheticDocumentType,
    fields: list[SyntheticField],
) -> SyntheticDocumentPage:
    width = rng.choice(
        (
            1000,
            1100,
            1200,
        )
    )

    height = rng.choice(
        (
            1400,
            1500,
            1600,
        )
    )

    spans: list[ExtractedTextSpan] = []

    labels: list[LayoutEntityLabel] = []

    header = {
        SyntheticDocumentType.BANK_STATEMENT: ("ACCOUNT STATEMENT"),
        SyntheticDocumentType.PAYSLIP: ("PAYSLIP"),
        SyntheticDocumentType.ACADEMIC_CERTIFICATE: ("ACADEMIC CERTIFICATE"),
    }[document_type]

    y = rng.uniform(
        0.045,
        0.075,
    )

    _append_token_sequence(
        spans=spans,
        labels=labels,
        tokens=header.split(),
        entity_label=(LayoutEntityLabel.OTHER),
        start_x=rng.uniform(
            0.07,
            0.14,
        ),
        y=y,
        line_start_x=None,
    )

    y += rng.uniform(
        0.075,
        0.10,
    )

    for field in fields:
        label_x = rng.uniform(
            0.06,
            0.15,
        )

        value_x = rng.uniform(
            0.38,
            0.53,
        )

        label_tokens = field.label.split()

        _append_token_sequence(
            spans=spans,
            labels=labels,
            tokens=label_tokens,
            entity_label=(LayoutEntityLabel.OTHER),
            start_x=label_x,
            y=y,
            line_start_x=label_x,
        )

        value_tokens = field.value.split()

        if field.multiline and len(value_tokens) >= 4:
            split_at = max(
                2,
                len(value_tokens) // 2,
            )

            _append_token_sequence(
                spans=spans,
                labels=labels,
                tokens=value_tokens[:split_at],
                entity_label=(field.entity_label),
                start_x=value_x,
                y=y,
                line_start_x=value_x,
            )

            _append_token_sequence(
                spans=spans,
                labels=labels,
                tokens=value_tokens[split_at:],
                entity_label=(field.entity_label),
                start_x=(
                    value_x
                    + rng.uniform(
                        -0.015,
                        0.015,
                    )
                ),
                y=(
                    y
                    + rng.uniform(
                        0.035,
                        0.050,
                    )
                ),
                line_start_x=value_x,
            )

            y += rng.uniform(
                0.090,
                0.115,
            )

        else:
            _append_token_sequence(
                spans=spans,
                labels=labels,
                tokens=value_tokens,
                entity_label=(field.entity_label),
                start_x=value_x,
                y=y,
                line_start_x=value_x,
            )

            y += rng.uniform(
                0.070,
                0.095,
            )

    extraction = PageExtraction(
        page_number=1,
        width=float(width),
        height=float(height),
        source_coordinate_unit=("pixels"),
        content_kind=(PageContentKind.NATIVE_TEXT),
        image_coverage_ratio=0.0,
        text_spans=spans,
        render_required=False,
    )

    image = _render_page(extraction)

    document_id = f"synthetic_{split}_{page_index:04d}_{document_type.value}"

    return SyntheticDocumentPage(
        document_id=document_id,
        document_type=document_type,
        extraction=extraction,
        image=image,
        labels_by_source_span=tuple(labels),
    )


def _append_token_sequence(
    *,
    spans: list[ExtractedTextSpan],
    labels: list[LayoutEntityLabel],
    tokens: list[str],
    entity_label: LayoutEntityLabel,
    start_x: float,
    y: float,
    line_start_x: float | None,
) -> None:
    x = start_x

    fallback_x = start_x if line_start_x is None else line_start_x

    current_y = y

    for token in tokens:
        token_width = min(
            0.135,
            max(
                0.026,
                len(token) * 0.0095,
            ),
        )

        if x + token_width > 0.955:
            current_y += 0.038
            x = fallback_x

        x1 = min(
            0.97,
            x + token_width,
        )

        y1 = min(
            0.985,
            current_y + 0.026,
        )

        if x1 <= x or y1 <= current_y:
            continue

        spans.append(
            ExtractedTextSpan(
                text=token,
                bbox=(
                    NormalizedBoundingBox(
                        x0=x,
                        y0=current_y,
                        x1=x1,
                        y1=y1,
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
            x1 + 0.010,
        )


def _render_page(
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
