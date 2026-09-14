"""FastAPI dependency providers for document-ingestion services."""

from functools import lru_cache

from mask_vault.core.config import get_settings
from mask_vault.core.exceptions import AppError
from mask_vault.modules.ingestion.storage import DocumentStorage, LocalEncryptedStorage
from mask_vault.modules.ingestion.validator import DocumentUploadValidator


@lru_cache(maxsize=1)
def get_document_storage() -> DocumentStorage:
    """Build the encrypted storage adapter from validated application settings."""

    settings = get_settings()
    try:
        key = settings.storage_key_bytes()
    except ValueError as exc:
        raise AppError(
            code="storage_not_configured",
            message=(
                "Encrypted document storage is not configured. Run the project bootstrap "
                "script or set MASK_VAULT_STORAGE_ENCRYPTION_KEY."
            ),
            status_code=503,
        ) from exc

    return LocalEncryptedStorage(settings.runtime_storage_path, key)


def get_upload_validator() -> DocumentUploadValidator:
    """Return the stateless upload validator."""

    return DocumentUploadValidator(get_settings())
