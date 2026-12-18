"""JMdict/Jitendex sense-linked example sentence adapter (local JSON only, no scraping)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

from app.services.examples.base import (
    ExampleCandidate,
    ExampleSourceAdapter,
    ExampleSourceStatus,
    RegisterLabel,
)
from app.services.japanese_nlp.kana import katakana_to_hiragana


@dataclass(frozen=True)
class _JMdictExampleRecord:
    entry_id: str
    sense_id: str
    sense_gloss: str
    headword: str
    sentence: str
    translation: str | None
    register: RegisterLabel
    usage_note: str


def _infer_register_from_misc(misc_tags: list[str]) -> RegisterLabel:
    tag_set = {str(t).strip().lower() for t in misc_tags}
    if tag_set & {"sl", "m-sl", "chn"}:
        return "slang"
    if tag_set & {"col", "fam", "male", "fem"}:
        return "colloquial"
    if tag_set & {"form", "lit", "arch", "obs"}:
        return "written"
    return "written"


def _extract_gloss_text(sense: dict) -> str:
    glosses: list[str] = []
    for g in sense.get("gloss") or ():
        if isinstance(g, dict):
            text = str(g.get("text") or "").strip()
            if text:
                glosses.append(text)
        elif isinstance(g, str) and g.strip():
            glosses.append(g.strip())
    return "; ".join(glosses)


def _extract_example_pair(raw_ex: dict) -> tuple[str | None, str | None]:
    """Support JMdict-simplified `examples` objects (`sentences: [{land/lang, text}]`)."""
    jp_text: str | None = None
    en_text: str | None = None
    for sent in raw_ex.get("sentences") or ():
        if not isinstance(sent, dict):
            continue
        lang = str(sent.get("land") or sent.get("lang") or "").strip().lower()
        text = str(sent.get("text") or "").strip()
        if not text:
            continue
        if lang in ("jpn", "ja", "jp") and jp_text is None:
            jp_text = text
        elif lang in ("eng", "en") and en_text is None:
            en_text = text
    if jp_text is None and isinstance(raw_ex.get("sentence"), str):
        jp_text = raw_ex["sentence"].strip() or None
    if en_text is None and isinstance(raw_ex.get("translation"), str):
        en_text = raw_ex["translation"].strip() or None
    return jp_text, en_text


class JMdictExamplesAdapter(ExampleSourceAdapter):
    """Reads sense-linked examples embedded in a local JMdict-simplified JSON file.

    Note: Standard `jmdict-eng-3.6.2.json` contains 0 embedded `sense.examples`.
    Dropping in a `jmdict-examples-eng-*.json` file activates sense-linked results
    automatically with zero code changes.
    """

    source_name = "JMdict (EDRDG)"
    source_url = "https://www.edrdg.org/wiki/index.php/JMdict-EDICT_Dictionary_Project"
    licence = "CC BY-SA 4.0 (EDRDG)"
    attribution = "JMdict / EDICT — Electronic Dictionary Research and Development Group (EDRDG)"
    default_register: RegisterLabel = "written"

    def __init__(self, jmdict_path: Path) -> None:
        self.jmdict_path = jmdict_path
        self._loaded = False
        self._version = "jmdict-missing"
        self._records: list[_JMdictExampleRecord] = []
        self._by_term: dict[str, list[int]] = {}
        self._by_entry_id: dict[str, list[int]] = {}

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self.jmdict_path.exists():
            self._version = "jmdict-missing"
            return

        payload = json.loads(self.jmdict_path.read_bytes())
        version = str(payload.get("version") or "unknown")
        self._version = f"jmdict-{version}"

        records: list[_JMdictExampleRecord] = []
        by_term: dict[str, list[int]] = defaultdict(list)
        by_entry_id: dict[str, list[int]] = defaultdict(list)

        for entry in payload.get("words") or ():
            entry_id = str(entry.get("id") or "").strip()
            kanji_terms = [str(k.get("text") or "").strip() for k in (entry.get("kanji") or ()) if k.get("text")]
            kana_terms = [str(r.get("text") or "").strip() for r in (entry.get("kana") or ()) if r.get("text")]
            headword = kanji_terms[0] if kanji_terms else (kana_terms[0] if kana_terms else entry_id)

            indexed_terms: set[str] = set()
            for term in (*kanji_terms, *kana_terms):
                indexed_terms.add(term)
                indexed_terms.add(katakana_to_hiragana(term))

            for s_idx, sense in enumerate(entry.get("sense") or ()):
                raw_examples = sense.get("examples") or ()
                if not raw_examples:
                    continue
                sense_id = f"{entry_id}:s{s_idx}"
                sense_gloss = _extract_gloss_text(sense)
                misc_tags = list(sense.get("misc") or ())
                register = _infer_register_from_misc(misc_tags)

                for raw_ex in raw_examples:
                    if not isinstance(raw_ex, dict):
                        continue
                    jp_text, en_text = _extract_example_pair(raw_ex)
                    if not jp_text:
                        continue
                    ex_text_hint = str(raw_ex.get("text") or "").strip()
                    usage_note = (
                        f"Sense-linked JMdict example ({ex_text_hint})"
                        if ex_text_hint
                        else "Sense-linked JMdict example"
                    )
                    rec_idx = len(records)
                    records.append(
                        _JMdictExampleRecord(
                            entry_id=entry_id,
                            sense_id=sense_id,
                            sense_gloss=sense_gloss,
                            headword=headword,
                            sentence=jp_text,
                            translation=en_text,
                            register=register,
                            usage_note=usage_note,
                        )
                    )
                    if entry_id:
                        by_entry_id[entry_id].append(rec_idx)
                    for term in indexed_terms:
                        by_term[term].append(rec_idx)

        self._records = records
        self._by_term = dict(by_term)
        self._by_entry_id = dict(by_entry_id)

    @property
    def corpus_version(self) -> str:
        self._ensure_loaded()
        return self._version

    @property
    def is_available(self) -> bool:
        self._ensure_loaded()
        return len(self._records) > 0

    def search(
        self,
        lemma: str,
        reading: str | None = None,
        sense_id: str | None = None,
        sense_gloss: str | None = None,
        limit: int = 24,
    ) -> list[ExampleCandidate]:
        self._ensure_loaded()
        if not self._records:
            return []

        matched_indices: list[int] = []
        seen: set[int] = set()

        # Priority 1: entry_id embedded in sense_id (e.g. "1234560:s0")
        if sense_id and ":" in sense_id:
            entry_prefix = sense_id.split(":", 1)[0].strip()
            for idx in self._by_entry_id.get(entry_prefix, ()):
                if idx not in seen:
                    seen.add(idx)
                    matched_indices.append(idx)

        # Priority 2: lemma + reading lookup
        terms: list[str] = [lemma.strip()]
        if reading and reading.strip():
            terms.append(reading.strip())
            terms.append(katakana_to_hiragana(reading.strip()))
        terms.append(katakana_to_hiragana(lemma.strip()))

        for term in terms:
            if not term:
                continue
            for idx in self._by_term.get(term, ()):
                if idx not in seen:
                    seen.add(idx)
                    matched_indices.append(idx)

        candidates: list[ExampleCandidate] = []
        for idx in matched_indices[: max(1, limit * 4)]:
            rec = self._records[idx]
            candidates.append(
                ExampleCandidate(
                    lemma_or_phrase=lemma,
                    sentence=rec.sentence,
                    translation=rec.translation,
                    reading=None,
                    sense_id=rec.sense_id,
                    sense_gloss=rec.sense_gloss,
                    register=rec.register,
                    source_name=self.source_name,
                    source_url=self.source_url,
                    licence=self.licence,
                    attribution=self.attribution,
                    corpus_version=self._version,
                    is_ai_generated=False,
                    usage_note=rec.usage_note,
                )
            )
        return candidates

    def status(self) -> ExampleSourceStatus:
        self._ensure_loaded()
        if not self.jmdict_path.exists():
            note = f"Local JMdict file not found ({self.jmdict_path.name})."
        elif not self._records:
            note = (
                f"{self.jmdict_path.name} contains 0 embedded sense.examples; "
                "replace with a JMdict-examples build to enable sense-linked dictionary examples."
            )
        else:
            note = f"Loaded {len(self._records)} sense-linked examples."
        return ExampleSourceStatus(
            source_name=self.source_name,
            available=len(self._records) > 0,
            corpus_version=self._version,
            licence=self.licence,
            attribution=self.attribution,
            source_url=self.source_url,
            entry_count=len(self._records),
            default_register=self.default_register,
            note=note,
        )
