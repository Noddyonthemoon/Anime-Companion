from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


RegisterType = Literal["written", "neutral", "colloquial", "slang"]


class ExampleSourceStatusOut(BaseModel):
    source_name: str
    available: bool
    corpus_version: str
    licence: str | None = None
    attribution: str
    source_url: str | None = None
    entry_count: int = 0
    default_register: RegisterType = "neutral"
    note: str | None = None


class ExampleLinkOut(BaseModel):
    label: str
    url: str
    note: str


class ExampleSentenceOut(BaseModel):
    """Public example sentence payload (architecture §10; strictly no timestamps)."""

    id: str | None = None
    lemma_or_phrase: str | None = None
    sense_id: str | None = None
    sentence: str
    reading: str | None = None
    translation: str
    usage_note: str = ""
    sense: str = "contextual"
    register_label: RegisterType = Field(default="neutral", alias="register")
    source_type: Literal["corpus", "ai_generated"] = "corpus"
    source_name: str
    source_url: str | None = None
    licence: str | None = None
    attribution: str | None = None
    corpus_version: str | None = None
    is_ai_generated: bool = False

    model_config = {"populate_by_name": True}


class ExampleSearchResponse(BaseModel):
    """Response model for GET /api/examples/search (strictly no timestamps)."""

    lemma_or_phrase: str
    reading: str | None = None
    sense_id: str | None = None
    lang_direction: str = "ja->en"
    register_preference: RegisterType | None = None
    requested_count: int
    available_count: int
    count_note: str
    corpus_version: str
    cached: bool = False
    examples: list[ExampleSentenceOut] = Field(default_factory=list)
    other_sense_examples: list[ExampleSentenceOut] = Field(default_factory=list)
    sources: list[ExampleSourceStatusOut] = Field(default_factory=list)
    link_outs: list[ExampleLinkOut] = Field(default_factory=list)
