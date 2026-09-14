# Dependency Strategy

Mask-Vault installs dependencies when their subsystem requires them, keeping the baseline reproducible and avoiding unnecessary model runtimes.

## Application foundation

- FastAPI / Uvicorn — HTTP application
- Pydantic Settings — typed configuration
- SQLAlchemy + asyncpg — async PostgreSQL access
- Redis — cache/job infrastructure health
- Next.js / React / TypeScript — web application

## Secure ingestion and protected storage

- Alembic — controlled database schema migrations
- python-multipart — multipart document uploads
- PyMuPDF — defensive PDF validation and native coordinate extraction
- Pillow — JPEG/PNG validation and image decoding
- cryptography — AES-256-GCM protected local object storage

## Coordinate-aware extraction

- PyMuPDF — native PDF word bounding boxes, image inspection, and selective page rendering
- OpenCV — conservative document-image deskewing and image preparation
- NumPy — in-memory image array operations used by OpenCV
- Pillow — EXIF orientation normalization and PNG artifact generation

## Local OCR

- PaddleOCR / PaddlePaddle — local OCR for scanned PDFs and image documents

## Structured PII detection

- Presidio Analyzer — selected global recognizers and recognizer orchestration
- spaCy `en_core_web_sm` — local tokenizer/context pipeline used by Presidio
- Mask-Vault deterministic recognizers — account numbers, sort codes, customer identifiers, payment references, and validated GB IBANs

## Later model runtimes

Transformers, LayoutLMv3, YOLO, PyTorch, Flower, and related model assets are introduced only when their subsystem is implemented.

