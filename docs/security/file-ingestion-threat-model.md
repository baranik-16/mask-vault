# File Ingestion Threat Model

Uploads are untrusted input. The ingestion layer therefore rejects files based on actual bytes rather than trusting user-controlled names or browser MIME labels.

## Controls

- Allowed formats are restricted to PDF, JPEG, and PNG.
- File extensions must match detected magic bytes.
- Specific browser MIME values must agree with the detected format; generic octet-stream is tolerated because some clients omit specific MIME information.
- Upload size is bounded before parsing.
- PDFs must parse successfully, contain at least one page, remain below the configured page limit, and not require a password.
- Images must decode successfully, match the detected image type, and remain below the configured pixel limit.
- The client filename is never used as the storage object name and is not persisted in the current database schema.
- Plaintext document bytes are held only in bounded process memory during ingestion; the runtime filesystem receives only AES-256-GCM ciphertext.
- AES-GCM additional authenticated data binds ciphertext to its opaque storage key, making object swapping detectable.
- Storage paths reject traversal and absolute-path input.
- Raw OCR text and PII values are prohibited from operational logs.
- Delete-now removes the encrypted object and cancels unfinished jobs.

## Deferred controls

Malware scanning, PDF active-content normalization, authentication/authorization, automated retention cleanup, redaction sanitization, and independent verification are separate hardening workstreams. Public deployment is prohibited before authentication and network hardening are completed.
