"""Local JMdict dictionary lookup service (Milestone 2).

Loads `jmdict-eng-*.json` lazily once into an in-memory headword index.
Preserves EDRDG attribution & CC BY-SA 4.0 licence metadata.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from app.services.japanese_nlp.kana import katakana_to_hiragana

if TYPE_CHECKING:
    from app.services.frequency.service import FrequencyService
    from app.services.jlpt.service import JLPTService


@dataclass(frozen=True)
class DictionarySenseData:
    part_of_speech: tuple[str, ...]
    glosses: tuple[str, ...]
    misc: tuple[str, ...]
    info: tuple[str, ...]


@dataclass(frozen=True)
class DictionaryEntryData:
    jmdict_id: str
    kanji: tuple[str, ...]
    kana: tuple[str, ...]
    is_common: bool
    senses: tuple[DictionarySenseData, ...]
    jlpt_level_estimate: str | None = None
    jlpt_confidence: Literal["low", "medium", "high"] | None = None
    frequency_rank: int | None = None
    frequency_percentile: float | None = None


@dataclass(frozen=True)
class DictionaryLookupResult:
    query: str
    reading: str | None
    entries: tuple[DictionaryEntryData, ...]
    attribution: str
    licence: str
    dataset_version: str


class DictionaryService:
    """Lazy, cached JMdict simplified JSON index."""

    attribution = "JMdict / EDICT — Electronic Dictionary Research and Development Group (EDRDG)"
    licence = "CC BY-SA 4.0 (EDRDG)"

    def __init__(self, jmdict_path: Path) -> None:
        self.jmdict_path = jmdict_path
        self._loaded = False
        self._dataset_version = "jmdict-eng-unknown"
        self._words: list[dict] = []
        self._by_term: dict[str, list[int]] = {}

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self.jmdict_path.exists():
            return

        payload = json.loads(self.jmdict_path.read_bytes())
        version = str(payload.get("version") or "unknown")
        self._dataset_version = f"jmdict-eng-{version}"
        words: list[dict] = payload.get("words") or []
        self._words = words

        index: dict[str, list[int]] = defaultdict(list)
        for idx, entry in enumerate(words):
            seen_terms: set[str] = set()
            for k in entry.get("kanji") or ():
                text = k.get("text")
                if text and text not in seen_terms:
                    seen_terms.add(text)
                    index[text].append(idx)
            for r in entry.get("kana") or ():
                text = r.get("text")
                if not text:
                    continue
                if text not in seen_terms:
                    seen_terms.add(text)
                    index[text].append(idx)
                hira = katakana_to_hiragana(text)
                if hira not in seen_terms:
                    seen_terms.add(hira)
                    index[hira].append(idx)
        self._by_term = dict(index)

    @property
    def dataset_version(self) -> str:
        self._ensure_loaded()
        return self._dataset_version

    def _entry_is_common(self, entry: dict) -> bool:
        return any(k.get("common") for k in entry.get("kanji") or ()) or any(
            r.get("common") for r in entry.get("kana") or ()
        )

    def _rank_candidates(
        self, query: str, reading: str | None = None
    ) -> list[tuple[tuple[int, int, int, int], int]]:
        self._ensure_loaded()
        hira_query = katakana_to_hiragana(query)
        hira_reading = katakana_to_hiragana(reading) if reading else None

        candidate_indices: list[int] = []
        seen_idx: set[int] = set()
        for key in (query, hira_query):
            if not key:
                continue
            for idx in self._by_term.get(key, ()):
                if idx not in seen_idx:
                    seen_idx.add(idx)
                    candidate_indices.append(idx)

        scored: list[tuple[tuple[int, int, int, int], int]] = []
        for idx in candidate_indices:
            entry = self._words[idx]
            kanji_texts = [k.get("text", "") for k in entry.get("kanji") or ()]
            kana_texts = [r.get("text", "") for r in entry.get("kana") or ()]
            kana_hira = [katakana_to_hiragana(t) for t in kana_texts]

            exact_match = 1 if (query in kanji_texts or query in kana_texts) else 0
            reading_match = 1 if (hira_reading and hira_reading in kana_hira) else 0
            is_common = 1 if self._entry_is_common(entry) else 0
            scored.append(((exact_match, reading_match, is_common, -idx), idx))

        scored.sort(key=lambda item: item[0], reverse=True)
        return scored

    def find_primary_entry_id(
        self,
        lemma: str,
        reading: str | None = None,
        surface: str | None = None,
    ) -> str | None:
        for term in (lemma, surface):
            if not term:
                continue
            ranked = self._rank_candidates(term, reading=reading)
            if ranked:
                idx = ranked[0][1]
                return str(self._words[idx].get("id"))
        return None

    def lookup(
        self,
        query: str,
        reading: str | None = None,
        limit: int = 10,
        jlpt_service: JLPTService | None = None,
        frequency_service: FrequencyService | None = None,
    ) -> DictionaryLookupResult:
        self._ensure_loaded()
        clean_query = query.strip()
        if not clean_query:
            return DictionaryLookupResult(
                query=query,
                reading=reading,
                entries=(),
                attribution=self.attribution,
                licence=self.licence,
                dataset_version=self._dataset_version,
            )

        ranked = self._rank_candidates(clean_query, reading=reading)[: max(1, limit)]
        results: list[DictionaryEntryData] = []
        for _, idx in ranked:
            raw = self._words[idx]
            kanji_list = tuple(k["text"] for k in (raw.get("kanji") or ()) if k.get("text"))
            kana_list = tuple(r["text"] for r in (raw.get("kana") or ()) if r.get("text"))
            is_common = self._entry_is_common(raw)

            senses: list[DictionarySenseData] = []
            for s in raw.get("sense") or ():
                glosses = tuple(
                    g["text"]
                    for g in (s.get("gloss") or ())
                    if g.get("text") and g.get("lang", "eng") == "eng"
                )
                if not glosses:
                    continue
                senses.append(
                    DictionarySenseData(
                        part_of_speech=tuple(s.get("partOfSpeech") or ()),
                        glosses=glosses,
                        misc=tuple(s.get("misc") or ()),
                        info=tuple(s.get("info") or ()),
                    )
                )

            primary_lemma = kanji_list[0] if kanji_list else (kana_list[0] if kana_list else clean_query)
            primary_reading = kana_list[0] if kana_list else reading

            jlpt_level: str | None = None
            jlpt_conf: Literal["low", "medium", "high"] | None = None
            if jlpt_service is not None:
                jlpt_res = jlpt_service.lookup_vocab(
                    lemma=primary_lemma,
                    reading=primary_reading,
                    surface=clean_query,
                )
                jlpt_level = jlpt_res.level
                jlpt_conf = jlpt_res.confidence

            freq_rank: int | None = None
            freq_pct: float | None = None
            if frequency_service is not None:
                freq_res = frequency_service.lookup(
                    lemma=primary_lemma,
                    reading=primary_reading,
                    surface=clean_query,
                )
                if freq_res is not None:
                    freq_rank = freq_res.rank
                    freq_pct = freq_res.percentile

            results.append(
                DictionaryEntryData(
                    jmdict_id=str(raw.get("id", "")),
                    kanji=kanji_list,
                    kana=kana_list,
                    is_common=is_common,
                    senses=tuple(senses),
                    jlpt_level_estimate=jlpt_level,
                    jlpt_confidence=jlpt_conf,
                    frequency_rank=freq_rank,
                    frequency_percentile=freq_pct,
                )
            )

        return DictionaryLookupResult(
            query=clean_query,
            reading=reading,
            entries=tuple(results),
            attribution=self.attribution,
            licence=self.licence,
            dataset_version=self._dataset_version,
        )


@lru_cache(maxsize=4)
def _cached_dictionary_service(resolved_path: str) -> DictionaryService:
    return DictionaryService(Path(resolved_path))


def get_dictionary_service(jmdict_path: Path) -> DictionaryService:
    return _cached_dictionary_service(str(jmdict_path.resolve()))
