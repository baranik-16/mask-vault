# Structured PII Detection

Mask-Vault performs coordinate-aware structured PII detection only after native PDF text
and OCR output have been normalized into a common encrypted extraction manifest.

The current detector layer combines deterministic financial/document recognizers with
selected Microsoft Presidio recognizers. Structured rules cover account numbers, sort
codes, IBANs, customer identifiers, and payment references. Presidio contributes global
recognizers for email addresses, phone numbers, IBANs, and dates/times.

Plaintext detected values are stored only inside an AES-256-GCM protected detection
manifest. PostgreSQL stores entity type, confidence, page number, bounding coordinates,
and detector provenance, but not the sensitive value itself.

This layer intentionally does not classify person names or addresses yet. Contextual
language and layout-aware entity recognition are separate document-intelligence modules.
