from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.session import get_db
from app.schemas.health import HealthResponse
from app.services.llm import get_cached_gemini_health, get_llm_metrics_snapshot

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> HealthResponse:
    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_ok = False

    provider = settings.llm_provider.strip().lower()
    active_model = settings.resolved_active_model_name()
    if provider == "gemini":
        model_available, status_detail = get_cached_gemini_health(active_model)
        if status_detail is None and not settings.resolved_gemini_api_key():
            model_available = False
            status_detail = "GEMINI_API_KEY is missing."
    else:
        model_available = True
        status_detail = None

    return HealthResponse(
        status="ok" if db_ok else "degraded",
        app_env=settings.app_env,
        llm_provider=settings.llm_provider,
        llm_model=active_model,
        database_ok=db_ok,
        llm_model_available=model_available,
        llm_status_detail=status_detail,
    )


@router.get("/metrics")
def llm_metrics(settings: Settings = Depends(get_settings)) -> dict:
    """In-process sanitized LLM token/cache summary (no API keys or subtitle text)."""
    return {
        "llm_provider": settings.llm_provider,
        "models": {
            "quick": settings.gemini_quick_model,
            "deep": settings.gemini_deep_model,
            "segmentation": settings.gemini_segmentation_model,
            "fallback": settings.gemini_model,
        },
        **get_llm_metrics_snapshot(),
    }
