from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class EpisodeMetadataGuess(BaseModel):
    anime_title: str
    season_number: int | None = None
    episode_number: int | None = None
    display_title: str | None = None


class EncodingCandidateOut(BaseModel):
    encoding: str
    preview_lines: list[str]
    is_recommended: bool


class EncodingPreviewResponse(BaseModel):
    filename: str
    subtitle_format: str
    detected_encoding: str
    confidence: float
    uncertain: bool
    candidates: list[EncodingCandidateOut]
    guess: EpisodeMetadataGuess


class EpisodeUpdate(BaseModel):
    anime_title: str = Field(min_length=1, max_length=255)
    season_number: int | None = Field(default=None, ge=0, le=999)
    episode_number: int | None = Field(default=None, ge=0, le=9999)
    display_title: str | None = Field(default=None, max_length=255)


class EpisodeOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    anime_title: str
    season_number: int | None
    episode_number: int | None
    display_title: str | None
    source_filename: str
    subtitle_format: str
    encoding_used: str
    language: str
    status: str
    cue_count: int = 0
    utterance_count: int = 0
    sequence_count: int = 0
    parser_version: str
    raw_to_display_transform_version: str
    assembly_version: str
    nlp_version: str
    segmentation_version: str = "seg_v1"
    segmentation_hash: str | None = None
    sequence_status: str = "pending"
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class EpisodeListResponse(BaseModel):
    episodes: list[EpisodeOut]


class EpisodeDeleteResponse(BaseModel):
    deleted: bool
    episode_id: str
