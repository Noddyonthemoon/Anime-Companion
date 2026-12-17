from app.core.config import Settings
from app.services.llm.base import (
    LLMAnalysisError,
    LLMConfigurationError,
    LLMProvider,
    LLMQuotaExhaustedError,
)
from app.services.llm.gemini_provider import (
    GeminiConfigurationError,
    GeminiProvider,
    check_gemini_models_availability,
    get_cached_gemini_health,
    get_last_healthy_model,
    get_llm_metrics_snapshot,
    is_model_unavailable,
    record_llm_usage_metric,
    sanitize_gemini_error_message,
)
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
                quick_model=settings.gemini_quick_model,
                deep_model=settings.gemini_deep_model,
                segmentation_model=settings.gemini_segmentation_model,
                fallback_models=settings.gemini_fallback_model_list,
                timeout_ms=settings.gemini_timeout_ms,
                rpm_cooldown_seconds=settings.gemini_rpm_cooldown_seconds,
                sequence_review_max_output_tokens=settings.gemini_sequence_review_max_output_tokens,
                sequence_batch_max_output_tokens=settings.gemini_sequence_batch_max_output_tokens,
                quick_max_output_tokens=settings.gemini_quick_max_output_tokens,
                deep_max_output_tokens=settings.gemini_deep_max_output_tokens,
                sequence_thinking_level=settings.gemini_sequence_thinking_level,
                quick_thinking_level=settings.gemini_quick_thinking_level,
                deep_thinking_level=settings.gemini_deep_thinking_level,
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
    "check_gemini_models_availability",
    "get_cached_gemini_health",
    "get_last_healthy_model",
    "get_llm_metrics_snapshot",
    "get_llm_provider",
    "is_model_unavailable",
    "record_llm_usage_metric",
    "sanitize_gemini_error_message",
]
