from typing import Literal

from pydantic import BaseModel, Field

JlptLevel = Literal["N5", "N4", "N3", "N2", "N1"]


class UserSettingsOut(BaseModel):
    jlpt_level: JlptLevel = "N3"
    furigana_enabled: bool = True
    show_all_annotations: bool = False
    frequency_suppress_threshold: int = Field(default=2000, ge=0)
    preferred_translation_language: str = "en"
    companion_mode_default: bool = False
    auto_llm_below_level_single_token: bool = False


class UserSettingsUpdate(BaseModel):
    jlpt_level: JlptLevel | None = None
    furigana_enabled: bool | None = None
    show_all_annotations: bool | None = None
    frequency_suppress_threshold: int | None = Field(default=None, ge=0, le=1_000_000)
    preferred_translation_language: str | None = Field(default=None, min_length=2, max_length=16)
    companion_mode_default: bool | None = None
    auto_llm_below_level_single_token: bool | None = None
