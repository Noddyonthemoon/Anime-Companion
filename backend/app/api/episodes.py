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
