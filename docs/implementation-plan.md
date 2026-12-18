# Implementation Plan — Milestone 5

> **Scope:** Milestone 5 ONLY — Retrieval-first contextual example sentence pipeline, replaceable local source adapters (`JMdictExamplesAdapter`, `TatoebaAdapter`, optional link-out references), sense/register/naturalness/diversity ranking, honest availability counts, AI-generated fallback labeling, level-independent example retrieval caching, `ExampleSentence` data model, `GET /api/examples/search` API, and frontend Examples / Other Uses / Attribution UI.  
> **Out of scope:** Milestone 6 (final security/hardening sweep, full manual walkthrough, final documentation). No scraping anywhere (`scrape()` forbidden). No LLM calls for retrieval. Do NOT start Milestone 6.

---

## 1. Current Repository Findings (Verified on Disk)

1. **Local JMdict (`backend/data/dictionaries/jmdict-eng-3.6.2.json`):**
   - Version `3.6.2` (`dictDate: 2026-12-15`), `219,524` entries.
   - Scanned all `219,524` entries: sense keys are `['antonym', 'appliesToKana', 'appliesToKanji', 'dialect', 'field', 'gloss', 'info', 'languageSource', 'misc', 'partOfSpeech', 'related']`.
   - **Total embedded `examples` arrays: `0`.**
   - `JMdictExamplesAdapter` will still implement full `sense.examples` parsing so replacing the file with `jmdict-examples-eng-*.json` (or testing with a JMdict-with-examples fixture) works out of the box, while honestly reporting `0` embedded examples when loaded with `jmdict-eng-3.6.2.json`.
2. **Local Tatoeba dataset:**
   - Not currently present under `backend/data/`.
   - `TatoebaAdapter` will read a configurable local TSV pair file (`TATOEBA_PATH`, default `backend/data/examples/tatoeba_jpn_eng.tsv`) supporting standard Tatoeba exports (`jp_id\tjp_text\ten_id\ten_text`, plus 2/3-column fallbacks) and handle missing files gracefully with an explicit status message (`available=False`). No network downloads or scraping at runtime.
3. **M4 Quick vs. Deep tier behaviour (verified in `backend/app/schemas/analysis.py:240`):**
   - M4-07 set `max_examples = 0 if tier == "quick" else 2` for **AI-generated** examples to avoid wasting Gemini free-tier output tokens.
   - Because M5 corpus retrieval costs **zero LLM tokens**:
     - **Quick tier:** keeps **0 AI-generated examples** (preserving M4-07 token savings) and attaches up to **2 corpus examples** (`examples_quick_limit = 2`, configurable).
     - **Deep tier:** attaches up to **4 corpus examples** (`examples_deep_limit = 4`, configurable) and retains AI-generated examples (from the cached M4 core payload) **only as fallback when corpus returns `< 2` good examples**. If corpus returns `>= 2` good examples, **zero AI-generated filler** is added.
4. **No scraping baseline:** `grep -rn "scrape" backend/app frontend/components frontend/lib` currently returns 0 matches.

---

## 2. Architecture & Design Decisions

### A. Replaceable Source Adapter Interface (`backend/app/services/examples/`)
No adapter may define a `scrape()` method or make HTTP requests.

- **`base.py`** — Protocol / ABC `ExampleSourceAdapter`:
  - Properties: `source_name`, `source_url`, `licence`, `attribution`, `corpus_version`, `default_register`, `is_available`.
  - Method: `search(lemma: str, reading: str | None, sense_id: str | None, sense_gloss: str | None, limit: int) -> list[ExampleCandidate]`.
  - Method: `status() -> ExampleSourceStatus` (exposes availability, path/filename status without leaking secrets, entry count, corpus version, note e.g. `"JMdict build has no embedded sense.examples"`).
- **`jmdict_adapter.py`** (`JMdictExamplesAdapter`):
  - Reuses the already-loaded `jmdict-*.json` (or `jmdict-examples-*.json`) lazily; indexes `sense.examples` when present by kanji headword, kana reading (normalized with `katakana_to_hiragana`), and `jmdict_id`.
  - Preserves exact `sense_id` (`f"{jmdict_id}:s{sense_idx}"`) and `sense_gloss` from the parent JMdict sense.
  - Default register: `"written"` or `"neutral"` (inferred from JMdict `misc` tags like `col`/`sl`/`uk`/`form`, falling back to `"neutral"`/`"written"`).
  - Source metadata: `name="JMdict (EDRDG)"`, `url="https://www.edrdg.org/wiki/index.php/JMdict-EDICT_Dictionary_Project"`, `licence="CC BY-SA 4.0"`, `attribution="Electronic Dictionary Research and Development Group (EDRDG)"`, `corpus_version=f"jmdict-{version}"`.
- **`tatoeba_adapter.py`** (`TatoebaAdapter`):
  - Lazily parses local Tatoeba TSV (`jp_id\tjp_text\ten_id\ten_text` standard download from Tatoeba/ManyThings-style pair export, or `jp_text\ten_text` / `jp_id\tjp_text\ten_text`). Skips blank/comment lines and malformed rows safely.
  - Optional tokenization/substring indexing: matches by `lemma`, `reading` (hiragana-normalized), and exact phrase boundary (`lemma` present in Japanese sentence or Sudachi-tokenized lemma set for reasonably sized corpora, keeping startup fast).
  - Default register: `"neutral"` (honestly labelled; never pretends textbook Tatoeba sentences are anime slang).
  - Source metadata: `name="Tatoeba"`, `url="https://tatoeba.org"`, `licence="CC BY 2.0 FR"`, `attribution="Tatoeba Project contributors"`, `corpus_version` derived from filename/mtime or explicit config/hash.
- **`linkouts.py`** (optional static references only, never fetched):
  - Generates safe URL-encoded link-out objects for **Jisho** and **Weblio** (`https://jisho.org/search/...`, `https://ejje.weblio.jp/content/...`). Strictly read-only `<a target="_blank" rel="noopener noreferrer">` in UI.

### B. Normalisation, Deduplication, Ranking & Diversity (`backend/app/services/examples/ranker.py`)
1. **Normalisation for dedupe:**
   - Unicode NFKC normalize, strip punctuation (`。、！？…「」『』.,!?()（）` + ASCII/fullwidth quotes), collapse/strip whitespace, convert katakana → hiragana for near-duplicate kana/kanji-variant folding (exact normalized string key + high-overlap containment check for minor trailing punctuation variants).
   - Keep the higher-ranked candidate when duplicates collide.
2. **Sense matching (must come first):**
   - Resolve selected surface → `lemma` / `reading` (already stored on `TokenAnnotation` or tokenized deterministically via `SudachiTokenizerAdapter` if phrase/manual search).
   - Determine contextual sense (`sense_id` / `sense_gloss`) from existing M4 dictionary candidates (`dict_svc.lookup`) + sequence context / `contextual_meaning` when called from analysis.
   - Partition candidates into:
     - **Context-matched examples:** linked `sense_id` matches the target sense, OR gloss/meaning keyword overlap meets threshold, OR unlinked corpus sentence contains the lemma/phrase without conflicting exclusively with a materially different sense.
     - **Other senses / uses (`other_sense_examples`):** examples explicitly linked to a *different* `sense_id` (or clearly matching another distinct JMdict sense gloss). Returned in a separate secondary section below context-matched examples.
3. **Ranking sort key (higher is better):**
   1. **Sense match tier** (exact `sense_id` match > contextual gloss/token match > general lemma match)
   2. **Register match score** (weighted preference against target register from sequence context / utterance nuance, e.g. prefer `colloquial` > `neutral` > `written` when anime scene is `colloquial`, while always labelling each example's true register honestly)
   3. **Naturalness / learner usefulness score** (sweet-spot sentence length ~8–42 chars, complete Japanese punctuation, non-duplicate lexical variety, no noisy markup/URLs)
   - **Normalisation & Multi-EN Collapsing:** Group candidates by normalized Japanese sentence FIRST (`NFKC`, strip punctuation/whitespace, katakana → hiragana). Within each Japanese-sentence group, pick **one** English translation deterministically:
     1. Prefer the shortest English translation that is not a fragment (`>= 3` words, ends in `.`, `?`, `!`, or has no trailing punctuation).
     2. Tie-break by lowest numeric `en_id` (older Tatoeba IDs are typically canonical).
     3. Discard the remaining duplicate translations; `available_count` and diversity count **unique JP sentences** only.
   - **Diversity selection pass (after collapsing unique JP sentences):**
     - When `>= 2` sources have candidates for the contextual sense: Pass 1 selects **at most 1 per `(source_name, sense_id_or_bucket)`** so results span multiple sources when available; Pass 2 fills any remaining slots up to `limit` from any source (still unique JP sentences).
     - When only `1` source has candidates for the contextual sense: allow up to `limit` unique JP examples from that source (never artificially cap to 1).
     - If fewer than `limit` unique good examples exist, return the available number and report **`"{available} of {limit} available"`** honestly.
   - **`other_sense_examples` cap:** Cap to **1 example per materially different sense**, total **`<= 4`**.
4. **Register labelling:**
   - Strict enum: `"written" | "neutral" | "colloquial" | "slang"`.
   - Every example (corpus and AI-generated) carries an explicit valid register value.
   - `JMdictExamplesAdapter`: `"written"` or `"neutral"` (unless JMdict `misc` marks `col`/`sl`); `TatoebaAdapter`: `"neutral"`. Future JESC adapter = `"colloquial"`.
5. **AI-generated fallback rule:**
   - Corpus examples always take priority.
   - If `len(corpus_examples) >= 2`, **strip AI-generated examples** from the merged response (never pad corpus results with AI filler).
   - If `len(corpus_examples) < 2`, AI-generated examples (when present from M4 deep tier) may supplement the gap, strictly marked `source_type="ai_generated"`, `is_ai_generated=True`, `source_name="Gemini (AI-generated example)"` / `"MockProvider (AI-generated example)"`, `source_url=None`, `licence=None`, `attribution="AI-generated fallback (not from a corpus)"`.

### C. Caching Strategy (Important M4 Compatibility Choice)
- **Choice:** **Cache example retrieval SEPARATELY from `ContextualAnalysis.context_hash`.**
- **Why:**
  1. Existing SRT/VTT `ContextualAnalysis.context_hash` keys remain **100% unchanged** — adding or updating a Tatoeba TSV never invalidates already-paid Gemini core analyses.
  2. Changing `learner_level` (JLPT N5–N1) **never** re-runs example retrieval because `learner_level` is not part of the example cache key.
  3. Standalone `GET /api/examples/search` and `POST /api/analysis` share the exact same retrieval cache.
- **Cache key:** SHA-256 over:
  `lemma_or_phrase + reading + sense_id + sense_gloss_normalized + lang_direction ("ja->en") + corpus_version (combined sorted adapter versions) + register_preference + limit`.
- **Persistence (`backend/app/models/episode.py` + `backend/app/db/session.py` SQLite migration):**
  - `ExampleSentence` table (exact `architecture.md` §10 columns):
    `id`, `lemma_or_phrase`, `sense_id` (nullable), `sentence`, `reading` (nullable), `translation` (nullable), `register`, `source_name`, `source_url`, `licence`, `attribution`, `corpus_version`, `is_ai_generated`.
  - `ExampleSearchCache` table:
    `cache_key` (PK), `lemma_or_phrase`, `sense_id` (nullable), `lang_direction`, `corpus_version`, `register_preference`, `limit_requested`, `result_json` (ranked primary IDs/snapshots, `other_sense_examples`, `available_count`, `sources_status`), `created_at`.
  - Safe `Base.metadata.create_all` handles existing SQLite DBs without touching existing tables.
  - Note: Does NOT store subtitle text or timestamps, so episode deletion requires no extra cleanup beyond existing cascades.

### D. API & Schema Changes
1. **New endpoint `GET /api/examples/search` (`backend/app/api/examples.py`, mounted in `router.py`):**
   - Query params: `lemma` (required), `reading` (optional), `sense_id` (optional), `sense_gloss` (optional), `register_preference` (`"written" | "neutral" | "colloquial" | "slang"`, optional), `lang_direction` (default `"ja->en"`), `limit` (default `4`, min `1`, max `10`).
   - Returns `ExampleSearchResponse`:
     - `lemma_or_phrase`, `reading`, `sense_id`, `lang_direction`, `register_preference`
     - `examples: list[ExampleItem]` (ranked context-matched corpus examples)
     - `other_sense_examples: list[ExampleItem]` (materially different senses)
     - `requested_count`, `available_count`, `count_note` (e.g. `"2 of 4 available"` or `"4 of 4 available"`)
     - `sources: list[ExampleSourceStatus]`
     - `link_outs: list[ExampleLinkOut]` (Jisho / Weblio link-out URLs only)
     - `cached: bool`
     - `corpus_version: str`
   - Zero `start_ms` / `end_ms` / timecodes anywhere.
2. **Backwards-compatible extension of `ExampleItem` & `AnalysisResponse` (`backend/app/schemas/analysis.py`):**
   - `ExampleItem` gains optional defaulted fields:
     - `id: str | None = None`
     - `lemma_or_phrase: str | None = None`
     - `sense_id: str | None = None`
     - `attribution: str | None = None`
     - `corpus_version: str | None = None`
     - `is_ai_generated: bool = False`
   - `AnalysisResponse` gains optional defaulted fields:
     - `other_sense_examples: list[ExampleItem] = Field(default_factory=list)`
     - `example_requested_count: int | None = None`
     - `example_available_count: int | None = None`
     - `example_count_note: str | None = None`
     - `example_sources: list[dict] = Field(default_factory=list)`
     - `example_link_outs: list[dict] = Field(default_factory=list)`
   - `_build_response_from_core` / `run_analysis` / `get_analysis_by_id` merge cached retrieval results without altering the core analysis cache key or making any LLM call.

### E. Configuration (`backend/app/core/config.py`)
- `tatoeba_path: Path = PROJECT_ROOT / "backend" / "data" / "examples" / "tatoeba_jpn_eng.tsv"`
- `examples_quick_limit: int = 2`
- `examples_deep_limit: int = 4`
- `examples_min_corpus_before_no_ai: int = 2`

### F. Frontend Changes (`frontend/`)
- **`types/api.ts`:** Update `ExampleItem` / `AnalysisResponse` with the new optional M5 fields + add `ExampleSearchResponse`, `ExampleSourceStatus`, `ExampleLinkOut`.
- **`lib/api.ts`:** Add `searchExamples(...)` helper targeting `GET /api/examples/search`.
- **`components/analysis/AnalysisPanel.tsx`:**
  - Examples section shows:
    - Honest count badge/note when `available < requested` (e.g. `"2 of 4 available"`).
    - Distinct **register badge** (`written` / `neutral` / `colloquial` / `slang`) on every example.
    - **Source attribution + link** (clickable external URL with `rel="noopener noreferrer"` when `source_url` exists, plus `licence` and `corpus_version` tooltip/caption).
    - Visually distinct styling & prominent **`AI-generated example`** badge (amber/violet pill + dashed border) when `source_type === "ai_generated"` or `is_ai_generated === true`, never displaying corpus attribution.
    - Optional compact source status note when corpus files aren't loaded (e.g., Tatoeba missing or JMdict has no embedded examples).
    - Optional Jisho / Weblio external **link-out** links (no scraping).
  - Secondary **"Other important uses (different senses)"** section below context-matched examples displaying `other_sense_examples` (each with its own register badge, source attribution, and sense label) alongside existing deep-tier `other_important_uses` / `related_expressions`.
  - Quick/deep card label updated to reflect corpus example count (zero extra LLM cost).
  - Zero timestamps; furigana, JLPT, speaker badges, and ASS type badges untouched.

---

## 3. Planned Tests (Local Files / MockProvider Only — Zero Network, Zero Live Gemini)

New test file `backend/tests/test_m5_examples.py` + synthetic local fixtures (`backend/tests/fixtures/jmdict_with_examples.json`, `backend/tests/fixtures/tatoeba_sample.tsv`):
1. `test_retrieval_ranks_sense_matched_examples_first`
2. `test_dedupe_removes_near_duplicate_sentences`
3. `test_at_most_one_per_source_per_sense_when_available`
4. `test_register_badge_present_on_every_example`
5. `test_fewer_than_four_examples_shown_honestly`
6. `test_other_senses_separated_below_context_examples`
7. `test_ai_generated_fallback_visibly_labelled_and_not_attributed`
8. `test_example_cache_hit_and_jlpt_toggle_no_reretrieval`
9. `test_no_scrape_method_in_source_adapters` (plus repo-wide check)
10. `test_source_attribution_and_licence_present`
11. `test_jmdict_examples_sense_linked_when_available` (tests both synthetic JMdict with `sense.examples` AND documents/asserts `0` embedded examples in real `jmdict-eng-3.6.2.json`)
12. `test_tatoeba_loader_handles_actual_file_format`
13. `test_examples_api_no_timestamps` (recursive JSON check)
14. `test_examples_source_metadata_fields_present`

Frontend Vitest tests (`frontend/tests/ExamplesSection.test.tsx`):
- Register badges on every example (`written`/`neutral`/`colloquial`/`slang`).
- Source attribution + link + licence rendered for corpus examples.
- Honest count (`"2 of 4 available"`).
- Secondary `"Other important uses"` / different-sense examples separated below context-matched examples.
- AI-generated example visually distinct with `"AI-generated example"` badge and no corpus attribution.
- No timecodes anywhere.

---

## 4. Open Questions / Confirmation Before Coding

1. **Quick-tier corpus examples:** Confirm you want **up to 2 corpus examples** on quick tier (zero LLM cost) while keeping **0 AI-generated examples** on quick tier (preserving M4-07 token savings).
2. **Cache split choice:** Confirm caching example retrieval **separately** from `ContextualAnalysis.context_hash` (so existing M4 SRT/VTT core analysis cache keys stay untouched when corpus files are added/updated).
3. **JMdict & Tatoeba local data:** Since `jmdict-eng-3.6.2.json` on disk has `0` embedded `examples` and no Tatoeba file is present yet, we will build both adapters cleanly, test them with synthetic fixtures matching real formats, report availability honestly in `/api/examples/search` and the UI, and document how to drop in `jmdict-examples-eng` and Tatoeba TSV files in `README.md`.
