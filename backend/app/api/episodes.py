from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.session import get_db
from app.schemas.episode import (
    EncodingPreviewResponse,
    EpisodeDeleteResponse,
    EpisodeListResponse,
    EpisodeOut,
    EpisodeUpdate,
)
from app.schemas.sequence import (
    EpisodeContextsResponse,
    EpisodeSegmentRequest,
    SequenceBoundaryAdjustRequest,
)
from app.schemas.utterance import EpisodeUtterancesResponse, UtteranceOut
from app.services.episode_service import (
    EncodingUncertainError,
    EpisodeNotFoundError,
    create_episode_from_upload,
    delete_episode,
    get_episode,
    get_episode_utterances,
    get_utterance,
    list_episodes,
    preview_subtitle_upload,
    update_episode,
)
from app.services.segmentation import (
    SegmentationError,
    adjust_sequence_boundary,
    get_episode_contexts,
    segment_episode,
)
from app.services.llm import LLMAnalysisError, LLMConfigurationError
from app.services.subtitles.encoding import SubtitleEncodingError
from app.services.subtitles.parser import SubtitleParseError
from app.services.subtitles.validator import SubtitleValidationError

router = APIRouter(tags=["episodes"])


@router.post("/episodes/preview", response_model=EncodingPreviewResponse)
async def preview_episode_upload(
    file: UploadFile = File(...),
    encoding: str | None = Form(default=None),
    settings: Settings = Depends(get_settings),
) -> EncodingPreviewResponse:
    raw_bytes = await file.read()
    filename = file.filename or "subtitle.srt"
    try:
        return preview_subtitle_upload(raw_bytes, filename, settings, preferred_encoding=encoding)
    except (SubtitleValidationError, SubtitleEncodingError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/episodes", response_model=EpisodeOut, status_code=status.HTTP_201_CREATED)
async def upload_episode(
    file: UploadFile = File(...),
    anime_title: str | None = Form(default=None),
    season_number: int | None = Form(default=None),
    episode_number: int | None = Form(default=None),
    display_title: str | None = Form(default=None),
    encoding: str | None = Form(default=None),
    skip_sequence_context: bool = Form(default=False),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> EpisodeOut:
    raw_bytes = await file.read()
    filename = file.filename or "subtitle.srt"
    try:
        return create_episode_from_upload(
            db=db,
            raw_bytes=raw_bytes,
            filename=filename,
            settings=settings,
            encoding=encoding,
            anime_title=anime_title,
            season_number=season_number,
            episode_number=episode_number,
            display_title=display_title,
            skip_sequence_context=skip_sequence_context,
        )
    except EncodingUncertainError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "encoding_uncertain",
                "message": str(exc),
                "preview": exc.preview.model_dump(),
            },
        ) from exc
    except (SubtitleValidationError, SubtitleEncodingError, SubtitleParseError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/episodes", response_model=EpisodeListResponse)
def get_episodes(db: Session = Depends(get_db)) -> EpisodeListResponse:
    return EpisodeListResponse(episodes=list_episodes(db))


@router.get("/episodes/{episode_id}", response_model=EpisodeOut)
def get_episode_detail(episode_id: str, db: Session = Depends(get_db)) -> EpisodeOut:
    try:
        return get_episode(db, episode_id)
    except EpisodeNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.patch("/episodes/{episode_id}", response_model=EpisodeOut)
def patch_episode(
    episode_id: str, payload: EpisodeUpdate, db: Session = Depends(get_db)
) -> EpisodeOut:
    try:
        return update_episode(db, episode_id, payload)
    except EpisodeNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.delete("/episodes/{episode_id}", response_model=EpisodeDeleteResponse)
def remove_episode(episode_id: str, db: Session = Depends(get_db)) -> EpisodeDeleteResponse:
    try:
        delete_episode(db, episode_id)
    except EpisodeNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return EpisodeDeleteResponse(deleted=True, episode_id=episode_id)


@router.get("/episodes/{episode_id}/utterances", response_model=EpisodeUtterancesResponse)
def list_episode_utterances(
    episode_id: str, db: Session = Depends(get_db)
) -> EpisodeUtterancesResponse:
    try:
        return get_episode_utterances(db, episode_id)
    except EpisodeNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/utterances/{utterance_id}", response_model=UtteranceOut)
def read_utterance(utterance_id: str, db: Session = Depends(get_db)) -> UtteranceOut:
    try:
        return get_utterance(db, utterance_id)
    except EpisodeNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/episodes/{episode_id}/contexts", response_model=EpisodeContextsResponse)
def list_episode_contexts(
    episode_id: str, db: Session = Depends(get_db)
) -> EpisodeContextsResponse:
    try:
        return get_episode_contexts(db, episode_id)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/episodes/{episode_id}/segment", response_model=EpisodeContextsResponse)
def run_episode_segmentation(
    episode_id: str,
    payload: EpisodeSegmentRequest | None = None,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> EpisodeContextsResponse:
    req = payload or EpisodeSegmentRequest()
    try:
        return segment_episode(
            db=db,
            episode_id=episode_id,
            settings=settings,
            skip_sequence_context=req.skip_sequence_context,
            force=req.force,
        )
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except SegmentationError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Sequence segmentation failed (recoverable): {exc}",
        ) from exc


@router.post("/episodes/{episode_id}/sequences/adjust", response_model=EpisodeContextsResponse)
def adjust_episode_sequence_boundary(
    episode_id: str,
    payload: SequenceBoundaryAdjustRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> EpisodeContextsResponse:
    try:
        return adjust_sequence_boundary(
            db=db,
            episode_id=episode_id,
            payload=payload,
            settings=settings,
        )
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except (SegmentationError, LLMAnalysisError, LLMConfigurationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Boundary adjustment context refresh failed: {exc}",
        ) from exc
