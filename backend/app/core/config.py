from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # App
    APP_NAME: str = "FILLY"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = Field(default=True, validation_alias="FILLY_DEBUG")

    # Database
    DATABASE_URL: str = Field(default="sqlite:///./filly.db", validation_alias="DATABASE_URL")

    # CORS
    CORS_ORIGINS: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://localhost:3000"],
        validation_alias="CORS_ORIGINS",
    )

    # NLP inference
    MAX_INPUT_LENGTH: int = Field(default=5000, ge=1, validation_alias="MAX_INPUT_LENGTH")
    GECTOR_ITERATIONS: int = Field(default=1, ge=1, validation_alias="GECTOR_ITERATIONS")
    DEVICE: str = Field(default="auto", validation_alias="DEVICE")
    GECTOR_CHECKPOINT_PROFILE: Literal["legacy", "stage3_epoch2"] = Field(
        default="stage3_epoch2",
        validation_alias="GECTOR_CHECKPOINT_PROFILE",
    )
    ROBERTA_MODEL: str = Field(
        default="jcblaise/roberta-tagalog-large",
        validation_alias="ROBERTA_MODEL",
    )

    # Paths. These fields can be overridden with matching environment variables.
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
    NORMALIZATION_DATA_DIR: Path = BASE_DIR / "normalization" / "data"
    NORMALIZER_RULES_PATH: Path = Field(
        default=BASE_DIR / "artifacts" / "normalizer" / "rules.json",
        validation_alias="NORMALIZER_RULES_PATH",
    )
    NORMALIZER_VOCAB_PATH: Path = Field(
        default=BASE_DIR / "artifacts" / "normalizer" / "vocabulary.txt",
        validation_alias="NORMALIZER_VOCAB_PATH",
    )
    NORMALIZER_MINIMUM_TOKEN_LENGTH_FOR_DLD2: int | None = Field(
        default=None,
        ge=2,
        validation_alias="NORMALIZER_MINIMUM_TOKEN_LENGTH_FOR_DLD2",
    )
    GECTOR_MODEL_PATH: Path | None = Field(
        default=None,
        validation_alias="GECTOR_MODEL_PATH",
    )

    @property
    def resolved_gec_model_path(self) -> Path:
        """Return the configured checkpoint path or a portable profile default."""
        if self.GECTOR_MODEL_PATH is not None:
            return self.GECTOR_MODEL_PATH.expanduser().resolve()
        filename = (
            "epoch_002.pt"
            if self.GECTOR_CHECKPOINT_PROFILE == "stage3_epoch2"
            else "best.pt"
        )
        return (self.BASE_DIR.parent / filename).resolve()

    model_config = SettingsConfigDict(
        env_prefix="FILLY_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
