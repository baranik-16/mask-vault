
"""Typed application configuration loaded from environment variables."""

from base64 import b64decode
from binascii import Error as Base64Error
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the Mask-Vault API.

    Secrets and environment-specific values belong in environment variables
    or local .env files that are excluded from version control.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="MASK_VAULT_",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "Mask-Vault API"
    environment: Literal[
        "development",
        "test",
        "staging",
        "production",
    ] = "development"

    api_v1_prefix: str = "/api/v1"
    log_level: str = "INFO"

    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000"]
    )

    database_url: str = (
        "postgresql+asyncpg://mask_vault:mask_vault_local_only@localhost:5432/mask_vault"
    )

    redis_url: str = "redis://localhost:6379/0"

    runtime_storage_path: Path = Path("../runtime/storage")

    storage_encryption_key: str = ""

    # Static API credential used to protect sensitive document operations.
    # Loaded only from configuration/environment and redacted by SecretStr.
    api_bearer_token: SecretStr | None = None

    # Separate secret shared by the Next.js BFF and the backend for signed user identities.
    identity_signing_secret: SecretStr | None = None

    max_upload_bytes: int = Field(
        default=25 * 1024 * 1024,
        ge=1,
        le=100 * 1024 * 1024,
    )

    max_pdf_pages: int = Field(
        default=100,
        ge=1,
        le=1000,
    )

    max_image_pixels: int = Field(
        default=50_000_000,
        ge=1,
        le=200_000_000,
    )

    retention_hours: int = Field(
        default=24,
        ge=1,
        le=24 * 30,
    )

    page_render_dpi: int = Field(
        default=150,
        ge=96,
        le=300,
    )

    mixed_content_image_ratio: float = Field(
        default=0.20,
        ge=0.0,
        le=1.0,
    )

    max_deskew_degrees: float = Field(
        default=5.0,
        ge=0.0,
        le=15.0,
    )

    # OCR

    ocr_enabled: bool = True

    ocr_language: str = "en"

    ocr_version: str = "PP-OCRv5"

    ocr_device: Literal[
        "cpu",
        "gpu",
    ] = "cpu"

    ocr_min_confidence: float = Field(
        default=0.55,
        ge=0.0,
        le=1.0,
    )

    # Entity detection

    pii_detection_enabled: bool = True

    # Visual sensitive-content detection

    visual_detection_enabled: bool = True

    presidio_enabled: bool = True

    pii_language: str = "en"

    pii_spacy_model: str = "en_core_web_sm"

    pii_min_confidence: float = Field(
        default=0.55,
        ge=0.0,
        le=1.0,
    )

    # Contextual NER

    contextual_ner_enabled: bool = True

    contextual_ner_model: str = "en_core_web_sm"

    contextual_ner_evidence_score: float = Field(
        default=0.75,
        ge=0.0,
        le=1.0,
    )

    # Custom contextual NER shadow evaluation.
    #
    # Disabled by default. Shadow detections are diagnostic only and
    # must never enter the production entity candidate collection.

    contextual_ner_shadow_enabled: bool = False

    contextual_ner_shadow_checkpoint_path: Path = Path(
        "data/contextual_pii/processed/model_runs/"
        "contextual_pii_v3_cpu_seed42/best.pt"
    )

    contextual_ner_shadow_vocabulary_path: Path = Path(
        "data/contextual_pii/processed/"
        "contextual_pii_v3_vocab_freq1.json"
    )

    contextual_ner_shadow_evidence_score: float = Field(
        default=0.75,
        ge=0.0,
        le=1.0,
    )

    # Contextual address evidence

    contextual_address_enabled: bool = True

    contextual_address_evidence_score: float = Field(
        default=0.85,
        ge=0.0,
        le=1.0,
    )

    # Deterministic document-layout evidence

    layout_relation_enabled: bool = True

    # Learned LayoutLMv3 evidence.
    #
    # Disabled by default because environments without the validated
    # local model artifact must still be able to start normally.
    # It can be enabled explicitly after the artifact has been installed.

    layout_model_enabled: bool = False

    layout_model_name: str = "microsoft/layoutlmv3-base"

    # The trained classifier benchmark used 192 as the textual
    # maximum sequence length. Keep inference aligned with that
    # validated configuration unless a new artifact is evaluated.
    layout_model_max_length: int = Field(
        default=192,
        ge=32,
        le=512,
    )

    layout_model_device: Literal["cpu"] = "cpu"

    layout_model_weights_path: Path = Path(
        "../runtime/models/layout/layout_entity_head.pt"
    )

    layout_model_metadata_path: Path = Path(
        "../runtime/models/layout/layout_entity_head.json"
    )

    layout_model_person_name_threshold: float = Field(
        default=0.90,
        ge=0.0,
        le=1.0,
    )

    layout_model_organization_threshold: float = Field(
        default=0.90,
        ge=0.0,
        le=1.0,
    )

    layout_model_location_threshold: float = Field(
        default=0.90,
        ge=0.0,
        le=1.0,
    )

    layout_model_address_threshold: float = Field(
        default=0.90,
        ge=0.0,
        le=1.0,
    )

    @property
    def is_production(self) -> bool:
        """Return True when production hardening rules should apply."""

        return self.environment == "production"

    def storage_key_bytes(
        self,
    ) -> bytes:
        """Decode and validate the AES-256 local-storage key.

        The key is intentionally validated only when encrypted document
        storage is used. This keeps health endpoints available even when
        a developer has not completed secure-ingestion setup yet.
        """

        if not self.storage_encryption_key:
            raise ValueError(
                "MASK_VAULT_STORAGE_ENCRYPTION_KEY is not configured"
            )

        try:
            decoded = b64decode(
                self.storage_encryption_key,
                validate=True,
            )

        except (
            Base64Error,
            ValueError,
        ) as exc:
            raise ValueError(
                "storage encryption key must be valid base64"
            ) from exc

        if len(decoded) != 32:
            raise ValueError(
                "storage encryption key must decode to exactly 32 bytes"
            )

        return decoded


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached settings object loaded once per process."""

    return Settings()
