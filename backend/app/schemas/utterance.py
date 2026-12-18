from typing import Literal

from pydantic import BaseModel, Field


class RawSpanRef(BaseModel):
    cue_id: str
    raw_start_utf16: int
    raw_end_utf16: int


class TokenOut(BaseModel):
    """Lightweight token payload for reading view.

    Note: Does NOT embed dictionary senses (fetched on click via /api/dictionary/lookup)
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
    conjugation: str | None = None
    jlpt_level_estimate: str | None = None
    jlpt_confidence: Literal["low", "medium", "high"] | None = None
    jlpt_sense_id: str | None = None
    frequency_rank: int | None = None
    frequency_percentile: float | None = None
    dictionary_entry_id: str | None = None
    display_start_utf16: int
    display_end_utf16: int
    utterance_start_utf16: int
    utterance_end_utf16: int
    raw_span: RawSpanRef
    alignment: Literal["ok", "unreliable"]


class GrammarMatchOut(BaseModel):
    pattern_id: str
    pattern: str
    matched_text: str
    function: str
    level_estimate: str
    confidence: Literal["low", "medium", "high"] = "low"
    utterance_start_utf16: int
    utterance_end_utf16: int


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
    sequence_id: str | None = None
    cue_type: str = "dialogue"
    learner_text: str | None = None
    speaker_name: str | None = None
    speaker_cluster: str | None = None
    speaker_attribution: Literal["explicit", "unavailable"] = "unavailable"
    is_offscreen: bool = False
    tokens: list[TokenOut]
    grammar_matches: list[GrammarMatchOut] = Field(default_factory=list)


class EpisodeUtterancesResponse(BaseModel):
    episode_id: str
    status: str
    utterance_count: int
    utterances: list[UtteranceOut]
