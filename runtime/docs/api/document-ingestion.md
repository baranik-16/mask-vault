# Document Ingestion API

## POST `/api/v1/documents`

Multipart form fields:

- `file`: PDF, JPEG, or PNG
- `document_type`: `bank_statement`, `payslip`, or `academic_certificate`
- `sharing_purpose`: `proof_of_address`, `proof_of_income`, or `academic_verification`

Successful response: HTTP 201 with safe document metadata and its processing-job record. Coordinate-aware preprocessing is scheduled after the response through the application-owned background entry point.

The response deliberately excludes the client filename, encrypted storage path, encryption material, raw document text, and PII values.

## GET `/api/v1/documents/{document_id}`

Returns safe lifecycle metadata for an active document.

## GET `/api/v1/documents/{document_id}/analysis`

Returns only the non-sensitive extraction summary: page classifications, extracted word count, number of rendered pages, schema version, and processing duration. Raw extracted text and coordinates are not exposed by this endpoint.

## DELETE `/api/v1/documents/{document_id}`

Immediately deletes the encrypted source object and encrypted derived artifacts, records the document as deleted, and cancels queued/running jobs.

## GET `/api/v1/jobs/{job_id}`

Returns current pipeline status, stage, progress, and a non-sensitive failure code if present.
