from app.core.config import Settings
from app.services.llm.base import (
    LLMAnalysisError,
    LLMConfigurationError,
    LLMProvider,
    LLMQuotaExhaustedError,
)
from app.services.llm.gemini_provider import GeminiConfigurationError, GeminiProvider
from app.services.llm.mock_provider import MockProvider


def get_llm_provider(settings: Settings) -> LLMProvider:
    provider = settings.llm_provider.strip().lower()
    if provider == "mock":
        return MockProvider(model_name=settings.llm_model)
    if provider == "gemini":
        try:
            return GeminiProvider(
                api_key=settings.resolved_gemini_api_key(),
                model_name=settings.gemini_model,
                fallback_models=settings.gemini_fallback_model_list,
                timeout_ms=settings.gemini_timeout_ms,
                rpm_cooldown_seconds=settings.gemini_rpm_cooldown_seconds,
            )
        except GeminiConfigurationError as exc:
            raise LLMConfigurationError(str(exc)) from exc
    raise LLMConfigurationError(
        f"Unsupported LLM_PROVIDER={settings.llm_provider!r}. "
        "Supported values are 'mock' and 'gemini'."
    )


__all__ = [
    "GeminiConfigurationError",
    "GeminiProvider",
    "LLMAnalysisError",
    "LLMConfigurationError",
    "LLMProvider",
    "LLMQuotaExhaustedError",
    "MockProvider",
    "get_llm_provider",
]
