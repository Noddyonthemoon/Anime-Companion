"""Local Tatoeba Japanese-English TSV pair adapter (no network, no scraping)."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re

from app.services.examples.base import (
    ExampleCandidate,
    ExampleSourceAdapter,
    ExampleSourceStatus,
    RegisterLabel,
)
from app.services.japanese_nlp.kana import katakana_to_hiragana

KANA_OR_CJK_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]")


def _looks_japanese(text: str) -> bool:
    return bool(KANA_OR_CJK_RE.search(text))


class TatoebaAdapter(ExampleSourceAdapter):
    """Loads local Tatoeba JP-EN sentence pair TSV files (2-, 3-, or 4-column).

    Actual 4-column Tatoeba export format (UTF-8 / UTF-8 BOM, CRLF or LF, no header):
        jp_id<TAB>jp_text<TAB>en_id<TAB>en_text

    Also gracefully parses:
        - 3-column: jp_id<TAB>jp_text<TAB>en_text
        - 2-column: jp_text<TAB>en_text
    """

    source_name = "Tatoeba"
    source_url = "https://tatoeba.org/en/downloads"
    licence = "CC-BY 2.0 FR"
    attribution = "Tatoeba Project contributors (CC-BY 2.0 FR)"
    default_register: RegisterLabel = "neutral"

    def __init__(self, tsv_path: Path, fallback_paths: tuple[Path, ...] = ()) -> None:
        self.tsv_path = tsv_path
        self.fallback_paths = fallback_paths
        self._loaded = False
        self._resolved_path: Path | None = None
        self._detected_layout: str = "missing"
        self._version = "tatoeba-missing"
        self._rows: list[tuple[str | None, str, str | None, str]] = []
        self._unique_jp_count = 0

    def _find_path(self) -> Path | None:
        for cand in (self.tsv_path, *self.fallback_paths):
            if cand and cand.exists() and cand.is_file():
                return cand
        return None

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True

        resolved = self._find_path()
        self._resolved_path = resolved
        if resolved is None:
            return

        stat = resolved.stat()
        ver_hash = hashlib.sha256(f"{resolved.name}:{stat.st_size}:{int(stat.st_mtime)}".encode("utf-8")).hexdigest()[:10]
        self._version = f"tatoeba-{ver_hash}"

        rows: list[tuple[str | None, str, str | None, str]] = []
        seen_jp: set[str] = set()
        col_counts: dict[int, int] = {}

        with resolved.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
            for raw_line in handle:
                line = raw_line.rstrip("\r\n")
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                ncols = len(parts)
                col_counts[ncols] = col_counts.get(ncols, 0) + 1

                jp_id: str | None = None
                en_id: str | None = None
                jp_text = ""
                en_text = ""

                if ncols >= 4:
                    jp_id = parts[0].strip() or None
                    jp_text = parts[1].strip()
                    en_id = parts[2].strip() or None
                    en_text = parts[3].strip()
                elif ncols == 3:
                    p0, p1, p2 = parts[0].strip(), parts[1].strip(), parts[2].strip()
                    if p0.isdigit() and _looks_japanese(p1):
                        jp_id = p0
                        jp_text = p1
                        en_text = p2
                    elif _looks_japanese(p0) and p1.isdigit():
                        jp_text = p0
                        en_id = p1
                        en_text = p2
                    else:
                        jp_text = p0
                        en_text = p1
                elif ncols == 2:
                    jp_text = parts[0].strip()
                    en_text = parts[1].strip()
                else:
                    continue

                if not jp_text or not en_text:
                    continue
                if jp_text.lower() in ("jp_text", "sentence", "japanese") and en_text.lower() in (
                    "en_text",
                    "translation",
                    "english",
                ):
                    continue

                rows.append((jp_id, jp_text, en_id, en_text))
                seen_jp.add(jp_text)

        self._rows = rows
        self._unique_jp_count = len(seen_jp)
        if col_counts:
            dominant = max(col_counts.items(), key=lambda kv: kv[1])[0]
            self._detected_layout = f"{dominant}-col-tsv"
        else:
            self._detected_layout = "empty-tsv"

    @property
    def corpus_version(self) -> str:
        self._ensure_loaded()
        return self._version

    @property
    def detected_layout(self) -> str:
        self._ensure_loaded()
        return self._detected_layout

    @property
    def is_available(self) -> bool:
        self._ensure_loaded()
        return len(self._rows) > 0

    def search(
        self,
        lemma: str,
        reading: str | None = None,
        sense_id: str | None = None,
        sense_gloss: str | None = None,
        limit: int = 24,
    ) -> list[ExampleCandidate]:
        self._ensure_loaded()
        if not self._rows:
            return []

        query = lemma.strip()
        if not query:
            return []

        reading_hira = katakana_to_hiragana(reading.strip()) if reading and reading.strip() else None
        query_hira = katakana_to_hiragana(query)
        allow_reading_fallback = bool(
            reading_hira and reading_hira != query and len(reading_hira) >= 2
        )

        # Gather all matching rows (including multiple EN rows per JP sentence so ranker collapses them deterministically).
        # Cap distinct JP sentences scanned per query to keep sorting fast on very common 1-char lemmas.
        max_unique_jp = max(60, limit * 8)
        matched_jp_texts: set[str] = set()
        candidates: list[ExampleCandidate] = []
        exact_matched_rows: list[tuple[str | None, str, str | None, str]] = []
        reading_fallback_rows: list[tuple[str | None, str, str | None, str]] = []

        for row in self._rows:
            _jp_id, jp_text, _en_id, _en_text = row
            if query in jp_text:
                if jp_text not in matched_jp_texts:
                    if len(matched_jp_texts) >= max_unique_jp:
                        continue
                    matched_jp_texts.add(jp_text)
                exact_matched_rows.append(row)
            elif allow_reading_fallback and reading_hira and reading_hira in jp_text:
                if len(reading_fallback_rows) < max_unique_jp * 4:
                    reading_fallback_rows.append(row)
            elif len(query_hira) >= 2 and query_hira != query and query_hira in jp_text:
                if len(reading_fallback_rows) < max_unique_jp * 4:
                    reading_fallback_rows.append(row)

        selected_rows = exact_matched_rows if exact_matched_rows else reading_fallback_rows
        for jp_id, jp_text, en_id, en_text in selected_rows:
            url = f"https://tatoeba.org/en/sentences/show/{jp_id}" if jp_id else self.source_url
            candidates.append(
                ExampleCandidate(
                    lemma_or_phrase=query,
                    sentence=jp_text,
                    translation=en_text,
                    reading=None,
                    sense_id=None,
                    sense_gloss=None,
                    register=self.default_register,
                    source_name=self.source_name,
                    source_url=url,
                    licence=self.licence,
                    attribution=self.attribution,
                    corpus_version=self._version,
                    is_ai_generated=False,
                    jp_id=jp_id,
                    en_id=en_id,
                    usage_note="Tatoeba neutral/textbook example (not anime-colloquial)",
                )
            )
        return candidates

    def status(self) -> ExampleSourceStatus:
        self._ensure_loaded()
        if self._resolved_path is None:
            note = f"No local Tatoeba TSV found at {self.tsv_path.name}."
        else:
            note = (
                f"Loaded {len(self._rows)} JP-EN rows ({self._unique_jp_count} unique JP sentences) "
                f"from {self._resolved_path.name} ({self._detected_layout})."
            )
        return ExampleSourceStatus(
            source_name=self.source_name,
            available=len(self._rows) > 0,
            corpus_version=self._version,
            licence=self.licence,
            attribution=self.attribution,
            source_url=self.source_url,
            entry_count=self._unique_jp_count,
            default_register=self.default_register,
            note=note,
        )
