from app.core.config import Settings
from app.services.llm.base import LLMProvider
from app.services.llm.mock_provider import MockProvider


class LLMConfigurationError(RuntimeError):
    """Raised when a configured LLM provider cannot be initialized."""


def get_llm_provider(settings: Settings) -> LLMProvider:
    provider = settings.llm_provider.strip().lower()
    if provider == "mock":
        return MockProvider(model_name=settings.llm_model)
    raise LLMConfigurationError(
        f"LLM_PROVIDER={settings.llm_provider!r} is not configured in Milestone 0/1. "
        "Set LLM_PROVIDER=mock in .env for deterministic local execution."
    )
