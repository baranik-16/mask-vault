"""Generate a synthetic document for local entity-pipeline validation."""

from __future__ import annotations

from pathlib import Path

import pymupdf


def main() -> None:
    output = Path(
        "../runtime/diagnostics/entity_pipeline_fixture.pdf"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    document = pymupdf.open()
    page = document.new_page(
        width=595,
        height=842,
    )

    lines = [
        "MASK-VAULT SYNTHETIC BANK STATEMENT",
        "",
        "Account holder: Priya Raman",
        "Employer: Acme Solutions Ltd",
        "Branch location: Birmingham",
        (
            "Residential address: "
            "42 King Street, Birmingham B1 1AA"
        ),
        "",
        "Account number: 4587 2196 0341",
        "Sort code: 20-91-76",
        "IBAN: GB29 NWBK 6016 1331 9268 19",
        "Customer ID: CUST-784219",
        "Email: alex.morgan@example.com",
        "Phone: +44 7700 900123",
        "Payment reference: PAY-882013",
        "Statement date: 31 Aug 2026",
        "",
        (
            "Synthetic engineering document. "
            "Contains no real customer information."
        ),
    ]

    y = 72.0

    for line in lines:
        if line:
            page.insert_text(
                (72.0, y),
                line,
                fontsize=11,
            )

        y += 24.0

    document.save(output)
    document.close()

    print(f"Saved: {output.resolve()}")


if __name__ == "__main__":
    main()