# Implementation Plan — Milestone 2

> **Scope:** Milestone 2 ONLY — Japanese linguistic preprocessing (SudachiPy adapter), local JMdict dictionary lookup, OpenJLPT vocab/grammar lookup, Jiten anime-register frequency lookup, JLPT + frequency presentation filtering, furigana toggle, difficulty legend, keyboard token navigation, and screen-reader labels.  
> **Out of scope:** Milestones 3–6 (sequence segmentation, real LLM contextual analysis/overlay caching, example corpus retrieval, hardening).

---

## 1. Architecture Non-Negotiables & Pre-Flight Findings

Verified on disk before planning:
1. **SudachiPy (`0.7.0` + `sudachidict_core`)**: `Dictionary(dict="core").tokenizer()` returns Python codepoint character offsets (`m.begin()`, `m.end()`) on `display_text`.
2. **JMdict simplified JSON**: `backend/data/dictionaries/jmdict-eng-3.6.2.json` (`219,524` words; keys `id`, `kanji`, `kana`, `sense`; no embedded JLPT tags on senses).
3. **OpenJLPT JSON** (canonical; `openglpt.sqlite` is 0 bytes and ignored):
   - `vocab/n{1..5}.json` (`word`, `reading`, `meanings`, `level`, `examples`)
   - `grammar/n{1..5}.json` (`pattern`, `level`, `meaning`, `formation`, `examples`, `tags`)
   - `kanji/n{1..5}.json` (`character`, `freq`, `grade`, `kunyomi`, `level`, `meanings`, `onyomi`, `strokes`)
4. **Anime frequency CSV**: `backend/data/frequency/jiten-anime-frequency.csv` (`473,731` rows; columns `Word`, `Form`, `Rank`).

Contract lock-ins (`architecture.md` §0, §5 Stage 3, §6, §8):
- **No timestamps/timecodes** in `GET /api/episodes/{id}/utterances`, `GET /api/utterances/{id}`, `GET /api/dictionary/lookup`, or any reading UI component.
- **No LLM calls during upload or display toggling:** tokenization, JLPT tagging, frequency lookup, grammar pattern detection, furigana toggle, JLPT level filtering, and "show all annotations" are 100% deterministic.
- **UTF-16 provenance (`§6`)**: SudachiPy codepoint offsets `(m.begin(), m.end())` → `display_text` UTF-16 offsets via `cp_span_to_utf16` → verified via `slice_utf16` → mapped to `raw_span` UTF-16 via `map_display_span_to_raw`. If slice/span alignment fails, emit `alignment="unreliable"` instead of dropping or mis-highlighting.
- **JLPT + frequency display rule (`§8.1`)**:
  - Above learner's JLPT level AND `frequency_rank <= threshold` (default `2000`, configurable) → labelled `"common in speech"` and **not colour-flagged** by default.
  - Above learner's JLPT level AND NOT in top-N → colour-flagged (**amber** for 1 level above, **red** for 2+ levels above), always paired with text/tooltip/ARIA labels (never colour-only).
  - At or below learner's level → suppressed by default (shown when `"Show all annotations"` is enabled).
  - Unknown → `"unclassified"` with neutral dotted underline (never fabricated).
  - Grammar JLPT → `confidence: "low"` and rendered on a **separate visual scale** from vocabulary difficulty.

---

## 2. Planned Files & Modules to Create or Modify

### Documentation
- `docs/implementation-plan.md` — This M2 plan.
- `docs/decisions.md` — Add M2 decisions (JMdict lazy/cached index, OpenJLPT schema mapping, `SudachiTokenizerAdapter` split mode & reading normalization).
- `backend/data/jlpt/README.md` — Document verified OpenJLPT JSON schemas (`vocab`, `grammar`, `kanji`) and CC BY-SA 4.0 / EDRDG / Jonathan Waller / Tatoeba attribution from `NOTICE.md`.

### Backend (`backend/`)
- `pyproject.toml` & `requirements.txt`:
  - Add `sudachipy>=0.6.8,<1.0.0` and `sudachidict-core>=20240000` (already installed in `backend/.venv`, documented in handoff).
- `app/core/config.py`:
  - Add configurable paths/defaults for dictionary JSON, OpenJLPT JSON dir, frequency CSV, and `default_frequency_suppress_threshold = 2000`.
- `app/services/japanese_nlp/`:
  - `base.py` — Extend `TokenSpan` dataclass (`reading_hiragana`, `conjugation`, `alignment`) while preserving `TokenizerAdapter` interface.
  - `sudachi_tokenizer.py` — **`SudachiTokenizerAdapter(TokenizerAdapter)`** replacing `M1BasicTokenizer` as the default adapter (`SplitMode.C`, `dictionary_form`, katakana→hiragana `reading_form`, POS, inflection form, UTF-16 offset conversion, and strict alignment verification flagging `"unreliable"` on mismatch).
  - Keep `m1_basic_tokenizer.py` decoupled/unused by default (not coupled to `SudachiTokenizerAdapter`).
- `app/services/jlpt/`:
  - `__init__.py`
  - `service.py` — **`JLPTService`** loading all 15 OpenJLPT JSON files once into memory at startup (`vocab` keyed by `(word, reading)` and `word`, `grammar` patterns, dataset version/source metadata). Resolves sense-level when supported, otherwise lemma-level, otherwise `"unclassified"`.
- `app/services/frequency/`:
  - `__init__.py`
  - `service.py` — **`FrequencyService`** loading `jiten-anime-frequency.csv` once into memory (`by_word_form` and `by_word` min rank, plus `frequency_percentile` computed against `max_rank`).
- `app/services/dictionary/`:
  - `__init__.py`
  - `service.py` — **`DictionaryService`** loading `jmdict-eng-*.json` lazily/once into an in-memory lemma/reading lookup index with EDRDG attribution/licence metadata (`senses`, `pos`, `kanji`, `kana`, `is_common`, `jmdict_id`), plus `lookup(query, reading=None, limit=10)` attaching JLPT & frequency metadata.
- `app/services/grammar_patterns/`:
  - `__init__.py`
  - `detector.py` — **`GrammarPatternDetector`** matching curated patterns and OpenJLPT grammar entries against tokenized utterances, always emitting `confidence="low"` and UTF-16 spans.
- `app/services/episode_service.py`:
  - Wire `SudachiTokenizerAdapter`, `JLPTService`, `FrequencyService`, `DictionaryService` (entry ID / sense-level JLPT check without embedding senses), and `GrammarPatternDetector` into upload preprocessing (`nlp_version = "sudachi_core_v1"`).
- `app/models/episode.py` & `app/schemas/`:
  - `schemas/utterance.py`: Add `conjugation`, `jlpt_confidence`, `jlpt_sense_id`, `frequency_percentile`, `dictionary_entry_id` to `TokenOut`, and `grammar_matches: list[GrammarMatchOut]` to `UtteranceOut` (still **no** embedded dictionary senses and **no** timestamps).
  - `schemas/dictionary.py`: `DictionaryLookupResponse` (`entries`, `attribution`, `licence`, `dataset_version`).
  - `schemas/settings.py`: `UserSettingsOut`, `UserSettingsUpdate` (`jlpt_level`, `furigana_enabled`, `show_all_annotations`, `frequency_suppress_threshold`, `preferred_translation_language`, `companion_mode_default`).
- `app/api/`:
  - `dictionary.py` — `GET /api/dictionary/lookup`
  - `settings.py` — `GET /api/settings`, `PATCH /api/settings`
  - `router.py` — Register `/api/dictionary` and `/api/settings`.

### Frontend (`frontend/`)
- `types/api.ts`:
  - Sync `TokenSpan` (adding `conjugation`, `jlpt_confidence`, `jlpt_sense_id`, `frequency_percentile`, `dictionary_entry_id`), `Utterance` (`grammar_matches`), `DictionaryLookupResponse`, and `UserSettings`.
- `lib/api.ts`:
  - Add `lookupDictionary(query, reading?)`, `fetchSettings()`, `updateSettings(payload)`.
- `lib/difficulty.ts`:
  - Pure presentation logic implementing `architecture.md` §8 (`getTokenDisplayAnnotation(token, settings)` → `suppressed | common_in_speech | one_above | two_plus_above | unclassified` + screen-reader label + visual CSS tokens).
- `components/subtitles/`:
  - `DifficultyLegend.tsx` — Always-visible legend for vocabulary difficulty colours, common-in-speech badge, unclassified dotted underline, and separate grammar pattern scale.
  - `JlptSettings.tsx` — JLPT N5–N1 selector, `"Show all annotations"` toggle, configurable frequency suppression threshold (`default 2000`), and `FuriganaToggle` (pure display toggle, zero LLM calls).
  - `UtteranceLine.tsx` — Token-level click handling, `<ruby>`/`<rt>` furigana rendering when enabled, JLPT+frequency visual styling (never colour-only), separate grammar pattern indicators, arrow-key token navigation (`ArrowLeft`/`ArrowRight`), and screen-reader `aria-label`s.
  - `SubtitleReader.tsx` — Integrates `DifficultyLegend`, `JlptSettings`, and `j`/`k`/`ArrowUp`/`ArrowDown` utterance navigation + token arrow navigation.
- `components/analysis/AnalysisPanel.tsx`:
  - On token click, fetches and renders live local JMdict senses from `GET /api/dictionary/lookup` (with EDRDG attribution, JLPT estimate + confidence, anime frequency rank/percentile + `"common in speech"` badge) alongside the existing M1 mock contextual analysis section.
- `app/page.tsx`:
  - Loads & updates `UserSettings` (`GET`/`PATCH /api/settings`), wires `JlptSettings`, `FuriganaToggle`, and dictionary lookup on token selection.

---

## 3. Verification Plan (M1 Regressions + M2 Tests)

- **Backend `pytest`**:
  - All 7 M1 contract/provenance tests continue to pass (including `test_offset_roundtrip_property` with `SudachiTokenizerAdapter`, `test_cue_api_no_timestamps`, `test_token_spans_align_in_display_text`, etc.).
  - New M2 tests in `backend/tests/test_m2_nlp_and_jlpt.py`:
    - `test_tokenizer_offsets_on_fixture`
    - `test_tokenizer_misalignment_flag`
    - `test_jlpt_lookup_per_level`
    - `test_jlpt_unknown`
    - `test_frequency_lookup`
    - `test_grammar_confidence_low`
    - Plus dictionary lookup & settings API tests.
- **Frontend `npm run typecheck`, `npm run test`, `npm run build`**:
  - Existing `test_subtitle_reader_no_timecode_pattern` passes.
  - New M2 frontend tests (`frontend/tests/DifficultyAndFurigana.test.tsx`):
    - `test_common_in_speech_suppression`
    - `test_above_level_flagged`
    - `test_furigana_no_generation`
    - Plus accessibility (`aria-label`) and `DifficultyLegend` presence check.
