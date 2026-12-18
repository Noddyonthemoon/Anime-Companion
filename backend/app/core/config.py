from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]
BACKEND_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(str(PROJECT_ROOT / ".env"), str(BACKEND_ROOT / ".env")),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    log_level: str = "INFO"

    data_dir: Path = PROJECT_ROOT / "data"
    upload_dir: Path = PROJECT_ROOT / "data" / "uploads"
    database_url: str = f"sqlite:///{PROJECT_ROOT / 'data' / 'app.db'}"

    jmdict_path: Path = PROJECT_ROOT / "backend" / "data" / "dictionaries" / "jmdict-eng-3.6.2.json"
    jlpt_json_dir: Path = PROJECT_ROOT / "backend" / "data" / "jlpt" / "json"
    frequency_csv_path: Path = PROJECT_ROOT / "backend" / "data" / "frequency" / "jiten-anime-frequency.csv"
    tatoeba_path: Path = PROJECT_ROOT / "backend" / "data" / "examples" / "jpn-eng_sentences.tsv"
    default_frequency_suppress_threshold: int = 2000

    examples_quick_limit: int = 2
    examples_deep_limit: int = 4
    examples_min_corpus_before_no_ai: int = 2

    max_upload_bytes: int = 5 * 1024 * 1024
    max_cues_per_episode: int = 5000
    utterance_max_gap_ms: int = 500
    utterance_max_cues: int = 3

    segmentation_version: str = "seg_v1"
    sequence_prompt_version: str = "seq_prompt_v2"
    sequence_schema_version: str = "seq_schema_v2"
    sequence_batch_size: int = 8
    gemini_sequence_batch_size: int = 4
    sequence_max_batch_prompt_tokens: int = 1200
    sequence_max_gap_ms: int = 4000
    sequence_max_utterances: int = 12

    llm_provider: str = "mock"
    llm_model: str = "mock-companion-v1"
    llm_api_key: SecretStr | None = None

    gemini_api_key: SecretStr | None = None
    google_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.8-flash"
    gemini_quick_model: str = "gemini-3.5-flash-lite"
    gemini_deep_model: str = "gemini-3.5-flash-lite"
    gemini_segmentation_model: str = "gemini-3.5-flash-lite"
    gemini_fallback_models: str = ""
    gemini_timeout_ms: int = 60000
    gemini_rpm_cooldown_seconds: int = 60
    gemini_sequence_review_max_output_tokens: int = 1024
    gemini_sequence_batch_max_output_tokens: int = 3072
    gemini_quick_max_output_tokens: int = 1024
    gemini_deep_max_output_tokens: int = 2560
    gemini_sequence_thinking_level: str = "MINIMAL"
    gemini_quick_thinking_level: str = "MINIMAL"
    gemini_deep_thinking_level: str = "LOW"
    gemini_check_models_on_startup: bool = True

    analysis_max_concurrency: int = 2
    analysis_max_prompt_tokens: int = 1400
    analysis_quick_max_prompt_tokens: int = 800
    analysis_deep_max_prompt_tokens: int = 1400
    analysis_prompt_version: str = "analysis_prompt_v3"
    analysis_schema_version: str = "analysis_schema_v2"

    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def gemini_fallback_model_list(self) -> list[str]:
        return [
            m.strip()
            for m in self.gemini_fallback_models.split(",")
            if m.strip() and m.strip() != self.gemini_model.strip()
        ]

    def resolved_gemini_api_key(self) -> str | None:
        for secret in (self.gemini_api_key, self.google_api_key, self.llm_api_key):
            if secret is not None:
                raw = secret if isinstance(secret, str) else secret.get_secret_value()
                val = raw.strip()
                if val:
                    return val
        return None

    def resolved_active_model_name(self) -> str:
        if self.llm_provider.strip().lower() == "gemini":
            return (
                self.gemini_quick_model.strip()
                or self.gemini_model.strip()
                or "gemini-3.8-flash"
            )
        return self.llm_model

    def resolved_sequence_batch_size(self) -> int:
        if self.llm_provider.strip().lower() == "gemini":
            return max(1, min(6, self.gemini_sequence_batch_size))
        return max(1, min(10, self.sequence_batch_size))

    def resolved_data_dir(self) -> Path:
        return self.data_dir if self.data_dir.is_absolute() else (PROJECT_ROOT / self.data_dir).resolve()

    def resolved_upload_dir(self) -> Path:
        return self.upload_dir if self.upload_dir.is_absolute() else (PROJECT_ROOT / self.upload_dir).resolve()

    def resolved_jmdict_path(self) -> Path:
        return self.jmdict_path if self.jmdict_path.is_absolute() else (PROJECT_ROOT / self.jmdict_path).resolve()

    def resolved_jlpt_json_dir(self) -> Path:
        return self.jlpt_json_dir if self.jlpt_json_dir.is_absolute() else (PROJECT_ROOT / self.jlpt_json_dir).resolve()

    def resolved_frequency_csv_path(self) -> Path:
        return (
            self.frequency_csv_path
            if self.frequency_csv_path.is_absolute()
            else (PROJECT_ROOT / self.frequency_csv_path).resolve()
        )

    def resolved_tatoeba_path(self) -> Path:
        return self.tatoeba_path if self.tatoeba_path.is_absolute() else (PROJECT_ROOT / self.tatoeba_path).resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
