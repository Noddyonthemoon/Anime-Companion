from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.session import get_db
from app.models.episode import UserSettings
from app.schemas.settings import UserSettingsOut, UserSettingsUpdate

router = APIRouter(tags=["settings"])

DEFAULT_SETTINGS_ID = "default"


def _get_or_create_settings(db: Session, app_settings: Settings) -> UserSettings:
    record = db.get(UserSettings, DEFAULT_SETTINGS_ID)
    if record is None:
        record = UserSettings(
            id=DEFAULT_SETTINGS_ID,
            jlpt_level="N3",
            furigana_enabled=True,
            show_all_annotations=False,
            preferred_translation_language="en",
            companion_mode_default=False,
            frequency_suppress_threshold=app_settings.default_frequency_suppress_threshold,
            auto_llm_below_level_single_token=False,
        )
        db.add(record)
        db.commit()
        db.refresh(record)
    return record


def _to_out(record: UserSettings) -> UserSettingsOut:
    level = record.jlpt_level if record.jlpt_level in {"N5", "N4", "N3", "N2", "N1"} else "N3"
    return UserSettingsOut(
        jlpt_level=level,  # type: ignore[arg-type]
        furigana_enabled=record.furigana_enabled,
        show_all_annotations=record.show_all_annotations,
        frequency_suppress_threshold=record.frequency_suppress_threshold,
        preferred_translation_language=record.preferred_translation_language,
        companion_mode_default=record.companion_mode_default,
        auto_llm_below_level_single_token=bool(record.auto_llm_below_level_single_token),
    )


@router.get("/settings", response_model=UserSettingsOut)
def read_settings(
    db: Session = Depends(get_db),
    app_settings: Settings = Depends(get_settings),
) -> UserSettingsOut:
    return _to_out(_get_or_create_settings(db, app_settings))


@router.patch("/settings", response_model=UserSettingsOut)
def update_settings(
    payload: UserSettingsUpdate,
    db: Session = Depends(get_db),
    app_settings: Settings = Depends(get_settings),
) -> UserSettingsOut:
    record = _get_or_create_settings(db, app_settings)

    if payload.jlpt_level is not None:
        record.jlpt_level = payload.jlpt_level
    if payload.furigana_enabled is not None:
        record.furigana_enabled = payload.furigana_enabled
    if payload.show_all_annotations is not None:
        record.show_all_annotations = payload.show_all_annotations
    if payload.frequency_suppress_threshold is not None:
        record.frequency_suppress_threshold = payload.frequency_suppress_threshold
    if payload.preferred_translation_language is not None:
        record.preferred_translation_language = payload.preferred_translation_language
    if payload.companion_mode_default is not None:
        record.companion_mode_default = payload.companion_mode_default
    if payload.auto_llm_below_level_single_token is not None:
        record.auto_llm_below_level_single_token = payload.auto_llm_below_level_single_token

    db.commit()
    db.refresh(record)
    return _to_out(record)
