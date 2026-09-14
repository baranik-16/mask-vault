# Document Processing Data Model

## `documents`

Stores only lifecycle and technical metadata required to process an encrypted source object:

- UUID document ID
- controlled document type
- sharing purpose
- lifecycle status
- detected media type and extension
- byte size and page count
- SHA-256 digest
- opaque encrypted storage key
- retention deadline
- creation/update/deletion timestamps

The table intentionally does not contain raw document bytes, extracted text, OCR output, or the client-supplied filename.

## `processing_jobs`

Represents processing state separately from document metadata:

- UUID job ID
- document ID
- status
- pipeline stage
- progress percentage
- non-sensitive failure code
- lifecycle timestamps

This separation lets processing components update state without overloading the document record and supports later durable-worker execution.

## `document_analyses`

Stores a non-sensitive summary of coordinate-aware extraction:

- document ID
- extraction schema version
- page count
- native-text, image-only, and mixed-content page counts
- extracted word count
- rendered page count
- processing duration
- completion timestamp

Raw text and coordinates are deliberately excluded.

## `document_artifacts`

Tracks encrypted derived objects required by downstream processing:

- document ID
- artifact role
- opaque storage key
- media type
- byte size
- SHA-256 digest
- optional page number

Current artifact roles are the encrypted extraction manifest and OCR-ready page renders. The generic artifact model provides a controlled lifecycle for later protected outputs without placing document content in PostgreSQL.
