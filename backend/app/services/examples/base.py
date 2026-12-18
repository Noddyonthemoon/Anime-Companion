"""Replaceable example-sentence source adapter interfaces (architecture §7, §10).

Strict rule: no adapter may define a `scrape()` method or fetch HTML pages.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

RegisterLabel = Literal["written", "neutral", "colloquial", "slang"]
VALID_REGISTERS: frozenset[str] = frozenset({"written", "neutral", "colloquial", "slang"})


def normalize_register(value: str | None, default: RegisterLabel = "neutral") -> RegisterLabel:
    if not value:
        return default
    lowered = value.strip().lower()
    if lowered in VALID_REGISTERS:
        return lowered  # type: ignore[return-value]
    if any(tok in lowered for tok in ("slang", "vulgar", "rough")):
        return "slang"
    if any(tok in lowered for tok in ("colloquial", "casual", "spoken", "informal", "conversational", "anime")):
        return "colloquial"
    if any(tok in lowered for tok in ("written", "formal", "literary", "archaic", "textbook", "book")):
        return "written"
    return default


@dataclass(frozen=True)
class ExampleCandidate:
    lemma_or_phrase: str
    sentence: str
    translation: str | None
    reading: str | None
    sense_id: str | None
    sense_gloss: str | None
    register: RegisterLabel
    source_name: str
    source_url: str | None
    licence: str | None
    attribution: str
    corpus_version: str
    is_ai_generated: bool = False
    jp_id: str | None = None
    en_id: str | None = None
    usage_note: str = ""


@dataclass(frozen=True)
class ExampleSourceStatus:
    source_name: str
    available: bool
    corpus_version: str
    licence: str | None
    attribution: str
    source_url: str | None
    entry_count: int
    default_register: RegisterLabel
    note: str | None = None

    def to_dict(self) -> dict:
        return {
            "source_name": self.source_name,
            "available": self.available,
            "corpus_version": self.corpus_version,
            "licence": self.licence,
            "attribution": self.attribution,
            "source_url": self.source_url,
            "entry_count": self.entry_count,
            "default_register": self.default_register,
            "note": self.note,
        }


@dataclass(frozen=True)
class ExampleLinkOut:
    label: str
    url: str
    note: str

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "url": self.url,
            "note": self.note,
        }


class ExampleSourceAdapter(ABC):
    """Read-only local corpus adapter contract (never scrapes)."""

    source_name: str
    source_url: str | None
    licence: str | None
    attribution: str
    default_register: RegisterLabel

    @property
    @abstractmethod
    def corpus_version(self) -> str:
        """Stable version identifier for the loaded corpus."""

    @property
    @abstractmethod
    def is_available(self) -> bool:
        """Whether this adapter currently has searchable corpus examples."""

    @abstractmethod
    def search(
        self,
        lemma: str,
        reading: str | None = None,
        sense_id: str | None = None,
        sense_gloss: str | None = None,
        limit: int = 24,
    ) -> list[ExampleCandidate]:
        """Return candidate examples matching the resolved lemma/phrase or sense."""

    @abstractmethod
    def status(self) -> ExampleSourceStatus:
        """Return honest source availability, licence, version, and entry count."""
