from typing import Literal

from pydantic import BaseModel


class RawSpanRef(BaseModel):
    cue_id: str
    raw_start_utf16: int
    raw_end_utf16: int


class TokenOut(BaseModel):
    """Lightweight token payload for reading view.

    Note: Does NOT embed dictionary senses (fetched on click in later milestones)
    and NEVER includes timestamps or timecodes.
    """

    id: str
    cue_id: str
    utterance_id: str
    token_order: int
    surface: str
    lemma: str
    reading: str | None = None
    pos: str
    jlpt_level_estimate: str | None = None
    frequency_rank: int | None = None
    display_start_utf16: int
    display_end_utf16: int
    utterance_start_utf16: int
    utterance_end_utf16: int
    raw_span: RawSpanRef
    alignment: Literal["ok", "unreliable"]


class CueOffsetMapItem(BaseModel):
    cue_id: str
    utterance_start: int
    utterance_end: int
    cue_local_start: int
    cue_local_end: int


class UtteranceOut(BaseModel):
    """Public utterance payload. Strictly excludes start_ms/end_ms and timecodes."""

    id: str
    episode_id: str
    utterance_order: int
    cue_ids: list[str]
    text: str
    start_cue_id: str
    end_cue_id: str
    cue_offset_map: list[CueOffsetMapItem]
    assembly_strategy: str
    assembly_version: str
    tokens: list[TokenOut]


class EpisodeUtterancesResponse(BaseModel):
    episode_id: str
    status: str
    utterance_count: int
    utterances: list[UtteranceOut]
