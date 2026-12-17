from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    log_level: str = "INFO"

    data_dir: Path = PROJECT_ROOT / "data"
    upload_dir: Path = PROJECT_ROOT / "data" / "uploads"
    database_url: str = f"sqlite:///{PROJECT_ROOT / 'data' / 'app.db'}"

    max_upload_bytes: int = 5 * 1024 * 1024
    max_cues_per_episode: int = 5000
    utterance_max_gap_ms: int = 500
    utterance_max_cues: int = 3

    llm_provider: str = "mock"
    llm_model: str = "mock-companion-v1"
    llm_api_key: SecretStr | None = None

    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    def resolved_data_dir(self) -> Path:
        return self.data_dir if self.data_dir.is_absolute() else (PROJECT_ROOT / self.data_dir).resolve()

    def resolved_upload_dir(self) -> Path:
        return self.upload_dir if self.upload_dir.is_absolute() else (PROJECT_ROOT / self.upload_dir).resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
