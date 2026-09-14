# Mask-Vault

**Mask-Vault: AI-Powered Purpose-Aware Document Privacy and Secure Sharing Platform**

Mask-Vault is a privacy-preserving Document AI system that aims to disclose only the information required for a declared sharing purpose. The application separates document understanding, privacy decisions, human approval, permanent transformation, and independent verification into auditable components.

## Current implementation

The repository currently provides a secure local/private processing foundation with coordinate-aware source extraction:

- production-structured FastAPI and Next.js applications
- PostgreSQL + Redis development infrastructure
- controlled Alembic database migrations
- PDF/JPEG/PNG signature, size, and parseability validation
- AES-256-GCM encrypted local object storage
- opaque storage identifiers; client filenames are not persisted
- controlled document-type and sharing-purpose inputs
- document and processing-job lifecycle records
- delete-now privacy control for protected source and derived artifacts
- native PDF word extraction with normalized bounding boxes
- PDF page classification into native-text, image-only, and mixed-content representations
- selective rasterization of pages requiring later OCR or visual analysis
- EXIF-safe image normalization and conservative deskewing
- encrypted extraction manifests and encrypted page-render artifacts
- non-sensitive extraction summaries for backend diagnostics
- local background preprocessing isolated from the HTTP handler layer
- local PaddleOCR enrichment for scanned/image-backed pages
- unified native/OCR text spans with normalized coordinates and confidence
- structured financial/document identifier detection with deterministic validation
- selected Microsoft Presidio recognizers for email, phone, IBAN, and date/time entities
- encrypted detection manifests; plaintext entity values are excluded from PostgreSQL
- safe detection summaries containing only type, confidence, coordinates, and provenance

Raw extracted document text and detected PII values are not written to PostgreSQL or operational logs. Sensitive text, coordinates, and detector evidence required by later stages are stored only in AES-256-GCM protected manifests.

## Initial research scope

- Document classes: bank statements, payslips, academic certificates
- Inputs: PDF, JPEG, PNG
- Language: English initially
- Sensitive information: approximately 8–12 core textual classes plus selected visual classes
- Core inference: local/open-source; no third-party AI APIs for the core privacy pipeline
- Federated learning: separate periodic research plane with 3–5 simulated clients

## Repository areas

- `backend/` — FastAPI API, document-intelligence modules, database models, migrations, and background entry points
- `frontend/` — Next.js/React/TypeScript user experience
- `docs/` — architecture, development, security, and API documentation
- `infra/` — deployment/container configuration
- `research/` — controlled experiment configuration and evaluation assets
- `runtime/` — encrypted/generated local artifacts and diagnostics; excluded from Git
- `scripts/` — Windows PowerShell developer automation

## Windows quick start

1. Install Python 3.12, Node.js LTS, Docker Desktop, Git, and VS Code.
2. Open Windows Terminal in the project root.
3. Run `powershell -ExecutionPolicy Bypass -File .\scripts\bootstrap.ps1`.
4. In `backend`, run `uv run fastapi dev src/mask_vault/main.py --host 127.0.0.1 --port 8000`.
5. In `frontend`, run `npm run dev`.
6. Open `http://localhost:3000`.

See `docs/development/setup-windows.md` for the full procedure.

> **Do not publicly deploy this development build.** Authentication and multi-user authorization are not implemented yet; keep the application on localhost or a controlled private environment.


## Local OCR runtime

Scanned PDFs and image documents use a local PaddleOCR runtime. Install the OCR
dependency group after the standard bootstrap:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\install-ocr.ps1
```

The first initialization may download OCR model weights. Document images remain
inside the local/private Mask-Vault processing environment.


## Local structured PII runtime

The backend uses Microsoft Presidio locally for selected global recognizers. Prepare the
small English spaCy model after OCR setup:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\install-pii.ps1
```

No document text is sent to a hosted PII or AI service.
