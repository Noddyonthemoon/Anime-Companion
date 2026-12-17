from fastapi import APIRouter

from app.api.analysis import router as analysis_router
from app.api.episodes import router as episodes_router
from app.api.health import router as health_router

api_router = APIRouter(prefix="/api")
api_router.include_router(health_router)
api_router.include_router(episodes_router)
api_router.include_router(analysis_router)
