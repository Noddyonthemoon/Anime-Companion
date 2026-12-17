from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.session import get_db
from app.schemas.analysis import AnalysisRequest, AnalysisResponse
from app.services.analysis.smoke_service import AnalysisValidationError, run_smoke_analysis
from app.services.llm import LLMConfigurationError

router = APIRouter(tags=["analysis"])


@router.post("/analysis", response_model=AnalysisResponse)
def create_analysis(
    payload: AnalysisRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> AnalysisResponse:
    try:
        return run_smoke_analysis(db, payload, settings)
    except AnalysisValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
