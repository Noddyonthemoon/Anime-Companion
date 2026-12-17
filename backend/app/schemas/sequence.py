"""Strict Pydantic schemas for M3 SequenceContext, review, and boundary adjustment."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

FORBIDDEN_SPEAKER_PLACEHOLDER_RE = re.compile(r"\bspeaker_[ab]\b", re.IGNORECASE)


def _assert_no_speaker_placeholder(text: str, field_name: str) -> None:
    if FORBIDDEN_SPEAKER_PLACEHOLDER_RE.search(text):
        raise ValueError(
            f"Invented speaker placeholder ('speaker_a'/'speaker_b') is forbidden in {field_name}."
        )


class SequenceSettingOut(BaseModel):
    value: str | None = None
    evidence: str = Field(min_length=1, max_length=300)

    @field_validator("evidence")
    @classmethod
    def check_evidence(cls, value: str) -> str:
        _assert_no_speaker_placeholder(value, "setting.evidence")
        return value


class SequenceInferenceOut(BaseModel):
    claim: str = Field(min_length=1, max_length=400)
    confidence: Literal["low", "medium", "high"]
    evidence_utterance_ids: list[str] = Field(min_length=1)

    @field_validator("claim")
    @classmethod
    def check_claim(cls, value: str) -> str:
        _assert_no_speaker_placeholder(value, "inferences[].claim")
        return value


class SequenceContextPayload(BaseModel):
    """Schema-validated LLM / MockProvider output for a single SequenceContext."""

    model_config = {"populate_by_name": True}

    sequence_id: str = Field(min_length=1)
    utterance_ids: list[str] = Field(min_length=1)
    summary: str = Field(min_length=1, max_length=600)
    topic: str = Field(min_length=1, max_length=255)
    participants: list[str] | None = None
    speaker_attribution: Literal["unavailable", "explicit"] = "unavailable"
    turn_order: list[str] = Field(min_length=1)
    setting: SequenceSettingOut
    tone: list[str] = Field(default_factory=list)
    register_label: str = Field(alias="register", min_length=1, max_length=64)
    emotional_progression: list[str] = Field(default_factory=list)
    inferences: list[SequenceInferenceOut] = Field(default_factory=list)
    unknowns: list[str] = Field(default_factory=list)
    confidence: Literal["low", "medium", "high"] = "low"

    @field_validator("summary", "topic")
    @classmethod
    def check_text_no_placeholder(cls, value: str, info) -> str:
        _assert_no_speaker_placeholder(value, info.field_name)
        return value

    @field_validator("turn_order")
    @classmethod
    def check_turn_order_items(cls, items: list[str]) -> list[str]:
        for item in items:
            _assert_no_speaker_placeholder(item, "turn_order")
            if not re.fullmatch(r"turn_\d+", item):
                raise ValueError(f"Invalid turn_order index {item!r}; expected 'turn_<n>'.")
        return items

    @field_validator("participants")
    @classmethod
    def check_participants(cls, items: list[str] | None) -> list[str] | None:
        if items is None:
            return None
        for item in items:
            _assert_no_speaker_placeholder(item, "participants")
        return items

    @model_validator(mode="after")
    def validate_structural_grounding(self) -> "SequenceContextPayload":
        if self.speaker_attribution == "unavailable" and self.participants is not None:
            raise ValueError(
                "participants must be null when speaker_attribution is 'unavailable'."
            )
        if self.speaker_attribution == "explicit" and not self.participants:
            raise ValueError(
                "participants must be non-empty when speaker_attribution is 'explicit'."
            )
        if len(self.turn_order) != len(self.utterance_ids):
            raise ValueError(
                f"turn_order length ({len(self.turn_order)}) must match utterance_ids ({len(self.utterance_ids)})."
            )

        valid_utt_ids = set(self.utterance_ids)
        for idx, inf in enumerate(self.inferences):
            missing = [uid for uid in inf.evidence_utterance_ids if uid not in valid_utt_ids]
            if missing:
                raise ValueError(
                    f"inferences[{idx}] cites unknown evidence_utterance_ids {missing} not in sequence."
                )
        return self


class SequenceContextOut(SequenceContextPayload):
    sequence_order: int
    prompt_version: str
    schema_version: str
    segmentation_version: str
    segmentation_hash: str
    is_manual_override: bool = False


class EpisodeContextsResponse(BaseModel):
    """Public sequence contexts response. Strictly excludes timestamps and timecodes."""

    episode_id: str
    status: str
    sequence_status: str
    segmentation_version: str
    segmentation_hash: str | None = None
    sequence_count: int
    error_message: str | None = None
    sequences: list[SequenceContextOut]


class SequenceReviewGroup(BaseModel):
    """Legacy bounded LLM review result: merges adjacent base group IDs and optionally relabels."""

    base_group_ids: list[str] = Field(min_length=1)
    label: str | None = Field(default=None, max_length=255)


class SequenceReviewResponse(BaseModel):
    groups: list[SequenceReviewGroup] = Field(min_length=1)


class SequenceMergeRangeOut(BaseModel):
    """Ordinal-indexed adjacent merge range [start..end] inclusive."""

    start: int = Field(ge=0)
    end: int = Field(ge=0)
    label: str | None = Field(default=None, max_length=255)

    @field_validator("label")
    @classmethod
    def check_label(cls, value: str | None) -> str | None:
        if value is not None:
            _assert_no_speaker_placeholder(value, "merges[].label")
        return value


class SequenceGroupLabelOut(BaseModel):
    """Optional label override for a single unmerged ordinal group."""

    index: int = Field(ge=0)
    label: str = Field(min_length=1, max_length=255)

    @field_validator("label")
    @classmethod
    def check_label(cls, value: str) -> str:
        _assert_no_speaker_placeholder(value, "group_labels[].label")
        return value


class SequenceReviewOrdinalResponse(BaseModel):
    """Compact ordinal-based review response (allows empty merges/labels no-op)."""

    merges: list[SequenceMergeRangeOut] = Field(default_factory=list)
    group_labels: list[SequenceGroupLabelOut] = Field(default_factory=list)


class SequenceBatchContextResponse(BaseModel):
    sequences: list[SequenceContextPayload] = Field(min_length=1)


# ---------------------------------------------------------------------------
# Flat Gemini-compatible structured-output schemas (no constraints/validators).
# Post-parse validation runs through SequenceReviewOrdinalResponse / SequenceBatchContextResponse.
# ---------------------------------------------------------------------------


class GeminiSequenceMergeRangeSchema(BaseModel):
    start: int
    end: int
    label: str | None = None


class GeminiSequenceGroupLabelSchema(BaseModel):
    index: int
    label: str


class GeminiSequenceReviewSchema(BaseModel):
    merges: list[GeminiSequenceMergeRangeSchema]
    group_labels: list[GeminiSequenceGroupLabelSchema]


class GeminiSequenceSettingSchema(BaseModel):
    value: str | None = None
    evidence: str


class GeminiSequenceInferenceSchema(BaseModel):
    claim: str
    confidence: str
    evidence_utterance_ids: list[str]


class GeminiSequenceContextSchema(BaseModel):
    model_config = {"populate_by_name": True}

    sequence_id: str
    utterance_ids: list[str]
    summary: str
    topic: str
    participants: list[str] | None = None
    speaker_attribution: str = "unavailable"
    turn_order: list[str]
    setting: GeminiSequenceSettingSchema
    tone: list[str]
    register_label: str = Field(alias="register")
    emotional_progression: list[str]
    inferences: list[GeminiSequenceInferenceSchema]
    unknowns: list[str]
    confidence: str = "low"


class GeminiSequenceBatchSchema(BaseModel):
    sequences: list[GeminiSequenceContextSchema]


class EpisodeSegmentRequest(BaseModel):
    skip_sequence_context: bool = False
    force: bool = False


class SequenceBoundaryAdjustRequest(BaseModel):
    action: Literal["merge_with_next", "split_at_utterance"]
    sequence_id: str = Field(min_length=1)
    split_utterance_id: str | None = None

    @model_validator(mode="after")
    def validate_split_target(self) -> "SequenceBoundaryAdjustRequest":
        if self.action == "split_at_utterance" and not self.split_utterance_id:
            raise ValueError("split_utterance_id is required when action is 'split_at_utterance'.")
        return self
