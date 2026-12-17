from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.session import get_db
from app.schemas.analysis import AnalysisRequest, AnalysisResponse, DeepAnalysisRequest
from app.services.analysis.analysis_service import (
    AnalysisNotFoundError,
    AnalysisValidationError,
    get_analysis_by_id,
    promote_to_deep,
    run_analysis,
)
from app.services.llm import LLMAnalysisError, LLMConfigurationError, LLMQuotaExhaustedError

router = APIRouter(tags=["analysis"])


@router.post("/analysis", response_model=AnalysisResponse)
def create_analysis(
    payload: AnalysisRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> AnalysisResponse:
    try:
        return run_analysis(db, payload, settings)
    except AnalysisValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except LLMQuotaExhaustedError as exc:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)) from exc
    except LLMAnalysisError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc


@router.get("/analysis/{analysis_id}", response_model=AnalysisResponse)
def read_analysis(
    analysis_id: str,
    learner_level: Literal["N5", "N4", "N3", "N2", "N1"] = Query(default="N3"),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> AnalysisResponse:
    try:
        return get_analysis_by_id(db, analysis_id, settings, learner_level=learner_level)
    except AnalysisNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/analysis/{analysis_id}/deep", response_model=AnalysisResponse)
def request_deep_analysis(
    analysis_id: str,
    payload: DeepAnalysisRequest | None = None,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> AnalysisResponse:
    req = payload or DeepAnalysisRequest()
    try:
        return promote_to_deep(db, analysis_id, settings, learner_level=req.learner_level)
    except AnalysisNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except AnalysisValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except LLMQuotaExhaustedError as exc:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)) from exc
    except LLMAnalysisError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
