# OCR and unified text normalization

Mask-Vault keeps native PDF extraction and OCR behind one encrypted document
representation so downstream privacy modules do not need source-specific logic.

## Runtime

Image-only pages and mixed-content pages are rendered during preprocessing. The
local OCR adapter uses PaddleOCR 3.x with the configured English model and does
not transmit document images to a third-party AI API.

The default development configuration uses CPU inference. Model weights may be
downloaded during the first local initialization and are then reused by the
PaddleOCR runtime.

## Text representation

Native PDF words and OCR text regions are expressed in the same 0..1 normalized
coordinate system. Every span records its source, confidence, and granularity.

Mixed-content pages prefer exact native PDF text. OCR-only regions are retained,
while geometrically and textually equivalent OCR output is suppressed to avoid
duplicate downstream PII detections.

## Protected artifacts

OCR-enriched text remains inside the AES-256-GCM protected extraction manifest.
Raw OCR text is not written to PostgreSQL or application logs.

## Engineering validation

`python -m mask_vault.diagnostics.ocr_validation` creates a controlled synthetic
image and records character error rate, word error rate, average confidence, and
latency under `runtime/diagnostics/`. Those artifacts are internal engineering
outputs and are ignored by Git.
