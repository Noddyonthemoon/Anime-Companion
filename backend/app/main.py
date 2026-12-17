from contextlib import asynccontextmanager
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.router import api_router
from app.core.config import get_settings
from app.db.session import init_db
from app.services.llm import check_gemini_models_availability


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    settings_fn = app.dependency_overrides.get(get_settings, get_settings)
    settings = settings_fn()
    if (
        settings.llm_provider.strip().lower() == "gemini"
        and settings.gemini_check_models_on_startup
        and settings.app_env != "test"
        and "PYTEST_CURRENT_TEST" not in os.environ
    ):
        check_gemini_models_availability(
            api_key=settings.resolved_gemini_api_key(),
            primary_model=settings.resolved_active_model_name(),
            fallback_models=[
                settings.gemini_model,
                settings.gemini_quick_model,
                settings.gemini_deep_model,
                settings.gemini_segmentation_model,
                *settings.gemini_fallback_model_list,
            ],
        )
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Anime Japanese Learning Companion API",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(api_router)
    return app


app = create_app()
