from typing import Literal

from pydantic import BaseModel


class DictionarySenseOut(BaseModel):
    part_of_speech: list[str]
    glosses: list[str]
    misc: list[str]
    info: list[str]


class DictionaryEntryOut(BaseModel):
    jmdict_id: str
    kanji: list[str]
    kana: list[str]
    is_common: bool
    senses: list[DictionarySenseOut]
    jlpt_level_estimate: str | None = None
    jlpt_confidence: Literal["low", "medium", "high"] | None = None
    frequency_rank: int | None = None
    frequency_percentile: float | None = None


class DictionaryLookupResponse(BaseModel):
    query: str
    reading: str | None = None
    entries: list[DictionaryEntryOut]
    attribution: str
    licence: str
    dataset_version: str
