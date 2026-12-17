from typing import Literal

from pydantic import BaseModel, Field


class SpanUtf16(BaseModel):
    start: int = Field(ge=0)
    end: int = Field(ge=0)


class AnalysisRequest(BaseModel):
    episode_id: str | None = None
    cue_id: str | None = None
    utterance_id: str | None = None
    selection_type: Literal["word", "phrase", "grammar", "utterance"] = "utterance"
    selected_text: str = Field(min_length=1, max_length=2000)
    start_offset_utf16: int = Field(default=0, ge=0)
    end_offset_utf16: int | None = Field(default=None, ge=0)
    learner_level: Literal["N5", "N4", "N3", "N2", "N1"] = "N3"
    tier: Literal["quick", "deep"] = "quick"


class SelectionInfo(BaseModel):
    text: str
    lemma: str
    reading: str | None = None
    selection_type: Literal["word", "phrase", "grammar", "utterance"]
    utterance_id: str | None = None
    span_utf16: SpanUtf16


class NuanceInfo(BaseModel):
    tone: list[str]
    register_label: str = Field(alias="register")
    pragmatic_function: str
    confidence: Literal["low", "medium", "high"]
    evidence_utterance_ids: list[str]

    model_config = {"populate_by_name": True}


class GrammarItem(BaseModel):
    pattern: str
    function: str
    level_estimate: str
    confidence: Literal["low", "medium", "high"]


class ExampleItem(BaseModel):
    sentence: str
    reading: str | None = None
    translation: str
    usage_note: str
    sense: str
    register_label: str = Field(alias="register")
    source_type: Literal["corpus", "ai_generated"]
    source_name: str
    source_url: str | None = None
    licence: str | None = None

    model_config = {"populate_by_name": True}


class AnalysisResponse(BaseModel):
    id: str
    episode_id: str | None = None
    utterance_id: str | None = None
    provider: str
    model: str
    tier: Literal["quick", "deep"]
    cached: bool = False
    is_mock: bool = False
    selection: SelectionInfo
    contextual_meaning: str
    literal_meaning: str | None = None
    natural_translation: str
    why_this_expression: str
    why_not_alternatives: list[str]
    nuance: NuanceInfo
    grammar: list[GrammarItem]
    examples: list[ExampleItem]
    other_important_uses: list[str]
    related_expressions: list[str]
    disclaimer: str | None = None
