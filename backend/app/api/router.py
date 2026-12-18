from fastapi import APIRouter

from app.api.analysis import router as analysis_router
from app.api.dictionary import router as dictionary_router
from app.api.episodes import router as episodes_router
from app.api.examples import router as examples_router
from app.api.health import router as health_router
from app.api.settings import router as settings_router

api_router = APIRouter(prefix="/api")
api_router.include_router(health_router)
api_router.include_router(episodes_router)
api_router.include_router(analysis_router)
api_router.include_router(dictionary_router)
api_router.include_router(examples_router)
api_router.include_router(settings_router)
