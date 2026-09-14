# Coordinate-Aware Document Extraction

Mask-Vault prepares validated encrypted documents for downstream OCR and privacy analysis without persisting plaintext intermediates to disk.

## Processing flow

1. Read and authenticate the encrypted source object.
2. Inspect PDF pages or normalize an uploaded image in memory.
3. Extract native PDF words with page-relative coordinates where available.
4. Classify pages as native-text, image-only, or mixed-content.
5. Render only pages that require later OCR/visual processing.
6. Store page renders and the extraction manifest as AES-256-GCM protected artifacts.
7. Persist only non-sensitive extraction summaries in PostgreSQL.
8. Advance the processing job to the detection boundary.

## Coordinate model

Text bounding boxes are normalized to a 0..1 page-relative coordinate space. This avoids coupling later detector and review components to a specific PDF point size or image resolution.

## Privacy boundary

Raw extracted text is intentionally excluded from relational tables and operational logs. The extraction manifest containing text and coordinates is stored only as an encrypted protected artifact.

## Execution model

The current private/local application schedules preprocessing through an application-owned background entry point. Extraction logic is isolated from HTTP handlers so a durable worker backend can invoke the same service without changing document-intelligence code.
