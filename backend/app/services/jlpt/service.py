"""OpenJLPT vocabulary, grammar, and kanji lookup service (Milestone 2).

Loads all 15 OpenJLPT JSON files once into memory.
Resolution order: sense-level (unavailable in OpenJLPT/JMdict M2; jlpt_sense_id=None)
-> lemma-level (confidence="medium") -> "unclassified" (confidence=None).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Literal

from app.services.japanese_nlp.kana import katakana_to_hiragana

JLPT_LEVELS_ASC = ("N5", "N4", "N3", "N2", "N1")
PAREN_NOTE_RE = re.compile(r"\s*[（(][^）)]*[）)]")


@dataclass(frozen=True)
class JLPTLookupResult:
    level: str
    confidence: Literal["low", "medium", "high"] | None
    sense_id: str | None
    source: str


@dataclass(frozen=True)
class OpenJLPTGrammarEntry:
    pattern: str
    level: str
    meaning: str
    formation: str
    examples: tuple[dict[str, str], ...]
    tags: tuple[str, ...]


def _expand_vocab_headwords(raw_word: str) -> list[str]:
    cleaned = PAREN_NOTE_RE.sub("", raw_word).strip()
    if not cleaned:
        return []
    candidates: list[str] = []
    for slash_part in cleaned.split("/"):
        slash_part = slash_part.strip()
        if not slash_part:
            continue
        for space_part in slash_part.split():
            token = space_part.strip()
            if token and token not in candidates:
                candidates.append(token)
    return candidates


def _expand_readings(raw_reading: str) -> list[str]:
    if not raw_reading:
        return []
    readings: list[str] = []
    for part in raw_reading.split("/"):
        norm = katakana_to_hiragana(part.strip())
        if norm and norm not in readings:
            readings.append(norm)
    return readings


class JLPTService:
    """In-memory index over OpenJLPT JSON files (vocab, grammar, kanji)."""

    dataset_version = "openjlpt_v1"
    attribution = "OpenJLPT (CC BY-SA 4.0) via Jonathan Waller's JLPT lists & EDRDG"

    def __init__(self, jlpt_json_dir: Path) -> None:
        self.jlpt_json_dir = jlpt_json_dir
        self._vocab_by_word_reading: dict[tuple[str, str], str] = {}
        self._vocab_by_word: dict[str, str] = {}
        self._grammar_entries: list[OpenJLPTGrammarEntry] = []
        self._kanji_by_char: dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        if not self.jlpt_json_dir.exists():
            return

        for level in JLPT_LEVELS_ASC:
            fname = f"{level.lower()}.json"

            vocab_path = self.jlpt_json_dir / "vocab" / fname
            if vocab_path.exists():
                entries = json.loads(vocab_path.read_text(encoding="utf-8"))
                for item in entries:
                    item_level = str(item.get("level") or level).upper()
                    words = _expand_vocab_headwords(str(item.get("word", "")))
                    readings = _expand_readings(str(item.get("reading", "")))
                    for word in words:
                        self._vocab_by_word.setdefault(word, item_level)
                        hira_word = katakana_to_hiragana(word)
                        self._vocab_by_word.setdefault(hira_word, item_level)
                        for r in readings:
                            self._vocab_by_word_reading.setdefault((word, r), item_level)
                            self._vocab_by_word_reading.setdefault((hira_word, r), item_level)

            grammar_path = self.jlpt_json_dir / "grammar" / fname
            if grammar_path.exists():
                entries = json.loads(grammar_path.read_text(encoding="utf-8"))
                for item in entries:
                    self._grammar_entries.append(
                        OpenJLPTGrammarEntry(
                            pattern=str(item.get("pattern", "")),
                            level=str(item.get("level") or level).upper(),
                            meaning=str(item.get("meaning", "")),
                            formation=str(item.get("formation", "")),
                            examples=tuple(item.get("examples") or ()),
                            tags=tuple(item.get("tags") or ()),
                        )
                    )

            kanji_path = self.jlpt_json_dir / "kanji" / fname
            if kanji_path.exists():
                entries = json.loads(kanji_path.read_text(encoding="utf-8"))
                for item in entries:
                    ch = str(item.get("character", ""))
                    if ch:
                        self._kanji_by_char.setdefault(ch, item)

    @property
    def grammar_entries(self) -> list[OpenJLPTGrammarEntry]:
        return list(self._grammar_entries)

    def lookup_kanji(self, character: str) -> dict | None:
        return self._kanji_by_char.get(character)

    def lookup_vocab(
        self,
        lemma: str,
        reading: str | None = None,
        surface: str | None = None,
    ) -> JLPTLookupResult:
        hira_reading = katakana_to_hiragana(reading) if reading else None

        if hira_reading:
            for term in (lemma, surface):
                if not term:
                    continue
                lvl = self._vocab_by_word_reading.get((term, hira_reading))
                if lvl:
                    return JLPTLookupResult(
                        level=lvl,
                        confidence="medium",
                        sense_id=None,
                        source=self.dataset_version,
                    )

        for term in (lemma, surface, katakana_to_hiragana(lemma)):
            if not term:
                continue
            lvl = self._vocab_by_word.get(term)
            if lvl:
                return JLPTLookupResult(
                    level=lvl,
                    confidence="medium",
                    sense_id=None,
                    source=self.dataset_version,
                )

        return JLPTLookupResult(
            level="unclassified",
            confidence=None,
            sense_id=None,
            source=self.dataset_version,
        )


@lru_cache(maxsize=4)
def _cached_jlpt_service(resolved_dir: str) -> JLPTService:
    return JLPTService(Path(resolved_dir))


def get_jlpt_service(jlpt_json_dir: Path) -> JLPTService:
    return _cached_jlpt_service(str(jlpt_json_dir.resolve()))
