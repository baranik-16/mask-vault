# Secure Document Ingestion and Processing Lifecycle

## Purpose

Accept only supported PDF/JPEG/PNG documents, validate untrusted bytes defensively, persist encrypted document objects outside the web root, record minimal database metadata, and create an explicit processing-job lifecycle.

## Controls

- Multipart upload endpoint: `POST /api/v1/documents`
- Required controlled inputs: document type and sharing purpose
- 25 MB configurable bounded-memory upload limit
- Extension + file-signature + MIME consistency checks
- PyMuPDF parseability, password, and page-count validation for PDFs
- Pillow format, dimensions, pixel-count, and decode validation for images
- SHA-256 source integrity digest stored as metadata
- AES-256-GCM local encrypted object storage
- Opaque application-generated object identifiers
- PostgreSQL document and processing-job records managed through Alembic
- Safe metadata and job-lifecycle endpoints
- Delete-now control for protected source and derived artifacts
- Frontend drag/drop ingestion flow and visible Privacy Mode panel

## Processing boundary

Validated documents are queued into the document-intelligence pipeline. Coordinate-aware extraction is handled separately from OCR and PII detection so each subsystem can be tested and evolved independently.

## Security boundary

The current build is intended for localhost/private-environment development. Authentication and multi-user authorization are not implemented yet, so the application must not be exposed directly as a public internet service.
