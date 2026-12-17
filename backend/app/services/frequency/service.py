"""Anime-register frequency lookup service backed by Jiten CSV (Milestone 2)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app.services.japanese_nlp.kana import is_kana_only, katakana_to_hiragana


@dataclass(frozen=True)
class FrequencyLookupResult:
    rank: int
    percentile: float
    source: str


class FrequencyService:
    """In-memory index over `jiten-anime-frequency.csv` (`Word`, `Form`, `Rank`).

    `percentile` is computed against `max_rank` as:
    `round(100.0 * (1.0 - (rank - 1) / max_rank), 4)`, so rank 1 -> 100.0 (most frequent)
    and rank `max_rank` -> > 0.
    """

    dataset_version = "jiten_anime_v1"

    def __init__(self, csv_path: Path) -> None:
        self.csv_path = csv_path
        self._by_word_form: dict[tuple[str, str], int] = {}
        self._by_word: dict[str, int] = {}
        self._by_form: dict[str, int] = {}
        self.max_rank: int = 1
        self._load()

    def _load(self) -> None:
        if not self.csv_path.exists():
            return

        max_seen = 1
        with self.csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                word = (row.get("Word") or "").strip()
                form = (row.get("Form") or "").strip()
                rank_str = (row.get("Rank") or "").strip()
                if not word or not rank_str:
                    continue
                try:
                    rank = int(rank_str)
                except ValueError:
                    continue
                if rank <= 0:
                    continue

                if rank > max_seen:
                    max_seen = rank

                prev_word_rank = self._by_word.get(word)
                if prev_word_rank is None or rank < prev_word_rank:
                    self._by_word[word] = rank

                if form:
                    hira_form = katakana_to_hiragana(form)
                    for form_key in (form, hira_form):
                        key = (word, form_key)
                        prev_wf_rank = self._by_word_form.get(key)
                        if prev_wf_rank is None or rank < prev_wf_rank:
                            self._by_word_form[key] = rank
                        prev_f_rank = self._by_form.get(form_key)
                        if prev_f_rank is None or rank < prev_f_rank:
                            self._by_form[form_key] = rank

        self.max_rank = max_seen

    def _to_result(self, rank: int) -> FrequencyLookupResult:
        pct = 100.0 * (1.0 - (rank - 1) / max(self.max_rank, 1))
        pct = max(0.0, min(100.0, round(pct, 4)))
        return FrequencyLookupResult(
            rank=rank,
            percentile=pct,
            source=self.dataset_version,
        )

    def lookup(
        self,
        lemma: str,
        reading: str | None = None,
        surface: str | None = None,
        normalized_form: str | None = None,
    ) -> FrequencyLookupResult | None:
        hira_reading = katakana_to_hiragana(reading) if reading else None
        hira_lemma = katakana_to_hiragana(lemma)

        # 1. Exact (word, form) match on lemma / normalized_form
        if hira_reading:
            rank = self._by_word_form.get((lemma, hira_reading))
            if rank is not None:
                return self._to_result(rank)
        if normalized_form and is_kana_only(lemma):
            rank = self._by_word_form.get((normalized_form, hira_lemma))
            if rank is not None:
                return self._to_result(rank)
        if normalized_form and hira_reading:
            rank = self._by_word_form.get((normalized_form, hira_reading))
            if rank is not None:
                return self._to_result(rank)

        # 2. Word / reading match on lemma (preferring lemma over inflected surface)
        if is_kana_only(lemma):
            candidates = [
                r
                for r in (self._by_word.get(lemma), self._by_form.get(hira_lemma))
                if r is not None
            ]
            if candidates:
                return self._to_result(min(candidates))

        for term in (lemma, normalized_form):
            if not term:
                continue
            rank = self._by_word.get(term)
            if rank is not None:
                return self._to_result(rank)

        # 3. Fallback to surface / reading
        if surface and hira_reading:
            rank = self._by_word_form.get((surface, hira_reading))
            if rank is not None:
                return self._to_result(rank)
        if surface:
            rank = self._by_word.get(surface)
            if rank is not None:
                return self._to_result(rank)
        if hira_reading:
            rank = self._by_form.get(hira_reading)
            if rank is not None:
                return self._to_result(rank)

        return None


@lru_cache(maxsize=4)
def _cached_frequency_service(resolved_path: str) -> FrequencyService:
    return FrequencyService(Path(resolved_path))


def get_frequency_service(csv_path: Path) -> FrequencyService:
    return _cached_frequency_service(str(csv_path.resolve()))
