# Milestone 2 — Secure Document Ingestion and Processing Job Foundation

## Objective

Accept only supported PDF/JPEG/PNG documents, validate untrusted bytes defensively, persist encrypted document objects outside the web root, record minimal database metadata, and create an explicit processing-job lifecycle for later Document AI workers.

## Implemented

- Multipart upload endpoint: `POST /api/v1/documents`
- Required controlled inputs: document type and sharing purpose
- 25 MB configurable bounded-memory upload limit
- Extension + file-signature + MIME consistency checks
- PyMuPDF parseability, password, and page-count validation for PDFs
- Pillow format, dimensions, pixel-count, and decode validation for images
- SHA-256 source integrity digest stored as metadata
- AES-256-GCM local encrypted object storage
- Opaque application-generated object identifiers
- PostgreSQL `documents` and `processing_jobs` tables via Alembic
- `GET /api/v1/documents/{id}` safe metadata endpoint
- `GET /api/v1/jobs/{id}` job lifecycle endpoint
- `DELETE /api/v1/documents/{id}` delete-now control
- Frontend drag/drop ingestion flow and visible Privacy Mode panel

## Deliberately not implemented yet

The queued job does not yet run OCR or extraction. The next milestone supplies the PDF/image preprocessing and coordinate-aware extraction worker. This avoids introducing a fake processing implementation that would later be replaced.

## Security boundary

This milestone is intended for localhost/private-environment development. Authentication and multi-user authorization are not implemented yet, so this build must not be exposed as a public internet service.
