# Architecture & Implementation Decisions

## M1-01: Lightweight M1 Tokenizer Adapter (`M1BasicTokenizer`)
- **Context:** `architecture.md` §3 and `creation.md` Milestone 2 specify SudachiPy or fugashi/UniDic for full morphological analysis, dictionary lookups, and JLPT/frequency tagging. Milestone 1 requires `TokenAnnotation` spans (`display_start_utf16`, `display_end_utf16`, `raw_span`) and `test_token_spans_align_in_display_text` without requiring native dictionary setup yet.
- **Decision:** Defined the replaceable `TokenizerAdapter` interface in `backend/app/services/japanese_nlp/base.py` and implemented `M1BasicTokenizer` using deterministic Unicode script-run and punctuation segmentation in `m1_basic_tokenizer.py`.
- **Consequence:** M1 delivers exact UTF-16 token offsets and `raw_span` back-references with zero native NLP dependencies. In Milestone 2, `SudachiTokenizerAdapter` will implement `TokenizerAdapter` and replace `M1BasicTokenizer` cleanly.

## M1-02: UTF-16 Offset Provenance Representation (`raw_to_display_map` v1)
- **Context:** `architecture.md` §6 requires exact UTF-16 offsets at the API boundary and lossless `raw -> display -> token -> raw` round-tripping across SRT/VTT/ASS tags, mixed line endings, full-width/half-width variants, emoji, supplementary-plane characters, and ZWJ sequences.
- **Decision:** `raw_to_display.py` produces a segment list `[{raw_start_utf16, raw_end_utf16, display_start_utf16, display_end_utf16, op}]` (`op` in `keep`, `normalize_eol`, `strip`) without altering Japanese widths, emoji, supplementary-plane characters, or ZWJ sequences.
- **Consequence:** Any `[display_start_utf16, display_end_utf16)` span deterministically maps back to `[raw_start_utf16, raw_end_utf16)` in `raw_text`, and re-transforming that raw slice recovers the exact display token substring.

## M1-03: Utterance Joining Separator
- **Context:** `utterance assembly.txt` specifies joining consecutive cues into an `Utterance` with `cue_offset_map`.
- **Decision:** Consecutive cues within a single `Utterance` are joined with a single `"\n"` separator (1 UTF-16 code unit). `cue_offset_map` records each cue's `[utterance_start, utterance_end)` and `[cue_local_start, cue_local_end)` in UTF-16 code units excluding the separator.
- **Consequence:** Multi-cue utterances preserve line breaks visually while remaining clean single-unit slices per cue.

## M1-04: Frontend Runtime Migration (Deno -> Node.js / npm)
- **Context:** Initial M1 setup used `deno.json` because `node`/`npm` were not yet installed locally. To keep standard Next.js + npm tooling canonical before Milestone 2, Node.js was installed and the frontend was migrated to Node/npm.
- **Decision:** Replaced `frontend/deno.json` with canonical `frontend/package.json` + `package-lock.json` (`dev`, `build`, `start`, `typecheck`, `test` via Vitest) while keeping Next.js, React, Tailwind CSS, and TypeScript versions aligned.
- **Consequence:** Standard `npm install`, `npm run typecheck`, `npm run test`, `npm run build`, and `npm run dev` are the single supported frontend workflow.

## M2 — Sense-level JLPT not available in current data sources

JMdict-simplified has no JLPT tags on senses. OpenJLPT vocab JSON is
lemma-level (`word, reading, meanings, level, examples`), not sense-level.
`TokenAnnotation.jlpt_sense_id` remains nullable and unpopulated in M2.
`jlpt_level_estimate` is lemma-level with `jlpt_confidence` reflecting
source reliability (low for grammar, medium for OpenJLPT vocab, null for
unclassified). Revisit if a sense-level JLPT dataset becomes available.

## M2-01: `SudachiTokenizerAdapter` (`SplitMode.C`) Replacing `M1BasicTokenizer`
- **Context:** Milestone 2 replaces the M1 script-run tokenizer with full Japanese morphological analysis while keeping `TokenizerAdapter` replaceable and preserving exact UTF-16 span provenance.
- **Decision:** Implemented `SudachiTokenizerAdapter` using `sudachipy.Dictionary(dict="core").tokenizer(SplitMode.C)`, skipping `空白` whitespace morphemes, normalizing `補助記号` punctuation to `pos="punctuation"` (and other `補助記号` such as emoji to `pos="symbol"`), converting Sudachi katakana `reading_form()` to hiragana, extracting `cType`/`cForm` into `conjugation`, and verifying `slice_utf16(display_text, start_u16, end_u16) == surface` (emitting `alignment="unreliable"` on any mismatch rather than dropping tokens). `M1BasicTokenizer` remains decoupled in `m1_basic_tokenizer.py`.
- **Consequence:** Conjugated verbs/adjectives resolve cleanly to dictionary lemmas with hiragana readings, while emoji/ZWJ/supplementary-plane UTF-16 provenance remains lossless.

## M2-02: Lazy/Cached In-Memory Local Dictionary & OpenJLPT Schema Normalization
- **Context:** `jmdict-eng-3.6.2.json` contains 219,524 words (~118 MB), `jiten-anime-frequency.csv` contains 473,731 rows, and OpenJLPT `json/` contains 15 files (`vocab`, `grammar`, `kanji`).
- **Decision:** Each dataset is loaded lazily once per resolved path and cached in memory (`@lru_cache`). `DictionaryService` indexes kanji and kana headwords to entry indices without copying all 219k entries eagerly; `JLPTService` normalizes OpenJLPT slash variants (`"いい/よい"`), space-separated headwords, and parenthetical notes, indexing N5→N1 so the most foundational level takes precedence on duplicates; `FrequencyService` indexes `(Word, Form)` and `Word` with hiragana normalization and computes `frequency_percentile = round(100.0 * (1.0 - (rank - 1) / max_rank), 4)`.
- **Consequence:** Zero LLM calls and zero network calls for tokenization, JLPT/frequency tagging, or dictionary lookups; lookup latency is sub-millisecond after first load.

## M2-03: Deterministic Grammar Pattern Detection (`confidence="low"`)
- **Context:** `architecture.md` §5 Stage 3 and §8 specify deterministic grammar pattern detection on tokenized utterances with honest `confidence="low"` and a separate visual scale from vocabulary difficulty.
- **Decision:** `GrammarPatternDetector` matches curated + OpenJLPT N5–N1 grammar patterns against Sudachi-tokenized utterances, storing `grammar_matches` on `Utterance` (with an idempotent SQLite column check in `init_db`) and returning UTF-16 spans in `UtteranceOut.grammar_matches`.
- **Consequence:** Grammar constructions are clickable independently of individual tokens and never mixed into vocabulary difficulty colours.

## M2-04: Kana-Lemma Lookup Fallback & Strict `"common in speech"` Gating
- **Context:** Sudachi returns kana `dictionary_form()` (e.g. `ひらく`) with inflected `reading_form()` (e.g. `ヒラカ`) and kanji `normalized_form()` (e.g. `開く`) for conjugated kana verbs, which caused lemma-only lookups to miss kanji OpenJLPT/Jiten entries or match rare inflected surface homographs (e.g. `ひらか` rank `215270`, `出し` dashi broth). Additionally, `"common in speech"` must apply strictly to above-level tokens.
- **Decision:** `JLPTService` and `FrequencyService` now index reading/form keys (`_vocab_by_reading`, `_by_form`) in addition to word and `(word, reading)` keys, and resolve in order: exact `(lemma, reading)` / `(normalized_form, kana_lemma)` → `lemma` / `normalized_form` → kana-lemma reading index → surface fallback. On the frontend, `isTokenCommonInSpeech` strictly requires `jlpt_level > learner_level` AND `frequency_rank <= threshold`.
- **Consequence:** Kana lemmas like `ひらく` match `開く` (`N4`, Jiten rank `457`) consistently with JMdict lookup, inflected stems resolve to their base verb lemma, and below-level frequent words like `言葉` (`N5`) remain suppressed without a `"common in speech"` badge.

## M3-01: Structural `turn_order` Indexing vs. Explicit Speaker Labels
- **Context:** Most SRT and VTT subtitle files carry no speaker labels. Artificially alternating `turn_1`, `turn_2`, `turn_1` without speaker metadata creates a hallucination vector where an LLM assumes alternating speakers across consecutive lines.
- **Decision:** When the subtitle format provides explicit speaker/voice tags (e.g. VTT `<v Alice>`), `participants` lists the observed speakers, `speaker_attribution` is `"explicit"`, and `turn_order` maps each utterance to its speaker turn index. When no speaker labels exist, `participants` is `null`, `speaker_attribution` is `"unavailable"`, and `turn_order` uses monotonically increasing structural position indices (`["turn_1", "turn_2", ...]`). Prompts explicitly forbid treating structural `turn_order` indices as distinct speakers.
- **Consequence:** Eliminates false speaker-alternation assumptions while keeping `turn_order` deterministic and schema-consistent.

## M3-02: `segmentation_hash` Inputs & Cache Invalidation
- **Context:** Threshold changes (`sequence_max_gap_ms`, `sequence_max_utterances`) alter deterministic base grouping just as algorithm/prompt/schema version bumps do.
- **Decision:** `compute_segmentation_hash` hashes ordered `(utterance_id, utterance.text)` pairs together with `assembly_version`, `segmentation_version`, `sequence_prompt_version`, `sequence_schema_version`, `sequence_max_gap_ms`, and `sequence_max_utterances`. Changing any version or threshold produces a new hash and invalidates downstream `SequenceContext` and `ContextualAnalysis` rows for that episode.
- **Consequence:** Re-processing with identical config/versions is deterministic and avoids redundant LLM calls, while config tuning automatically invalidates stale caches.

## M3-03: Manual Boundary Adjustment & Re-Run Behavior
- **Context:** Users/debuggers need to fix wrong sequence boundaries without code changes (`POST /api/episodes/{id}/sequences/adjust`), and re-runs (`POST /api/episodes/{id}/segment`) must have predictable behavior.
- **Decision:** Manual boundary adjustments (merge adjacent sequences or split at an utterance index) set `is_manual_override = True` on affected sequences, update `episode.segmentation_hash` with a boundary-layout digest (invalidating stale `ContextualAnalysis` caches), and refresh context summaries for the modified sequences. Idempotent re-runs (`force=False`) when `sequence_status == "ready"` preserve manual overrides; explicit re-segmentation (`force=True`) or a version/threshold change overwrites manual adjustments cleanly (Option B).
- **Consequence:** Manual edits remain consistent with downstream analysis caches and never corrupt single-primary-sequence utterance membership.

## M3-04: Structural Validation of Inferences & Bounded Repair Retry
- **Context:** Relying on brittle keyword blacklists in prose fields produces false positives and false negatives, whereas structural invariants reliably enforce evidence grounding.
- **Decision:** Pydantic validators reject literal placeholder strings (`speaker_a` / `speaker_b`), forbid non-null `participants` when `speaker_attribution == "unavailable"`, and require every `SequenceInference` to cite at least one `evidence_utterance_id` belonging to that sequence's `utterance_ids`. On malformed LLM JSON or schema validation failure, `context_generator` performs one bounded repair retry before failing recoverably without persisting partial contexts.
- **Consequence:** Ungrounded inferences and placeholder speaker labels fail fast at validation time without false-positive keyword rejections.

## M4-01: Official `google-genai` SDK (`gemini-3.8-flash`) & Two-Stage Schema Validation
- **Context:** The deprecated `google-generativeai` package cannot be used, and Gemini `response_schema` rejects complex unions, recursive schemas, and custom Python validators.
- **Decision:** Implemented `GeminiProvider` using `google-genai==3.11.1` (`genai.Client`, `types.GenerateContentConfig`, `types.ThinkingConfig`, `types.HttpOptions`, `types.HttpRetryOptions(attempts=1)`), defaulting `GEMINI_MODEL` to `gemini-3.8-flash` with `ThinkingLevel.LOW` (`quick`) and `ThinkingLevel.MEDIUM` (`deep`), `include_thoughts=False`. We pass a flat schema-compatible `GeminiCoreOutputSchema` as `response_schema`, accept both `response.parsed` and `response.text -> model_validate_json`, and then run strict semantic validators (`evidence_utterance_ids` non-empty, no `speaker_a`/`speaker_b`, empty `why_not_alternatives` when unconfusable, no HTML/script tags) in our Pydantic layer (`validate_core_payload`), retrying once with a repair instruction on failure.
- **Consequence:** Full structured-output reliability on Gemini while preserving strict domain invariants across both `GeminiProvider` and `MockProvider`.

## M4-02: Gemini Free-Tier Quota, Fallback, Single-Process Cooldown & Privacy Policy
- **Context:** Free-tier Gemini quotas are per Google Cloud project (RPM/TPM/RPD, resetting midnight Pacific) and RPD may be as low as ~20.
- **Decision:** `GeminiProvider` uses bounded exponential backoff with jitter honouring `Retry-After` for transient `429`/`503`/timeout errors; fails immediately (`LLMConfigurationError` -> HTTP `503`) on `401`/`403` without retry or fallback; tries `GEMINI_FALLBACK_MODELS` once on `404` or exhausted `429`; and maintains an in-process cooldown map `(provider, model) -> cooldown_until` (until next midnight `America/Los_Angeles` for daily quota `429`, or `gemini_rpm_cooldown_seconds` for repeated RPM `429`s) so subsequent requests short-circuit immediately without calling Gemini. Assumes a single-process local deployment (matching MVP single-user architecture). Prompts send only the selected utterance, bounded neighbours, compact sequence summary, top 3 dictionary senses, and learner level (never API keys or user PII); free-tier Google product-improvement/human-review terms are documented in `README.md`.
- **Consequence:** Protects limited free-tier quota from retry storms and keeps the reading view fully usable when quota is exhausted or the key is invalid.

## M4-03: Explicit Core Cache Key (`actual_model`) & Deterministic `LearnerOverlay`
- **Context:** Core analysis must remain level-independent while accurately reflecting fallback models; toggling learner JLPT level must not re-run core LLM generation.
- **Decision:** Core cache key (`ContextualAnalysis.context_hash`) hashes `episode_id + nlp_version + assembly_version + segmentation_hash + sequence_context_hash + utterance_id + selection_type + start_offset_utf16 + end_offset_utf16 + selected_text + prompt_version + schema_version + provider + actual_model + tier`, and `ContextualAnalysis.model` stores `actual_model` (including any fallback model used). On lookup, the service checks cached entries for the primary model and (during cooldown) configured fallback models. `LearnerOverlay` is computed deterministically from the cached core row + utterance token JLPT/frequency annotations + `KnownVocabulary`, keyed on `core_analysis_id + learner_level + known_vocab_hash`.
- **Consequence:** Fallback responses are cached accurately under the model that produced them, and JLPT toggling recomputes only the lightweight overlay with zero LLM calls.

## M4-04: Prompt Budget Trim Hierarchy, Curated Confusables, & Test-Only `MockProvider`
- **Context:** Context assembly must respect a strict token cap without ever corrupting the target utterance or sequence summary, and automated tests must never hit the live Gemini API.
- **Decision:** `prompt_builder.py` trims optional context in strict order: (1) neighbours (`2 -> 1 -> 0`), (2) dictionary senses (`3 -> 2 -> 1 -> 0`), (3) target examples (`quick: 2 -> 1 -> 0`, `deep: 4 -> 2 -> 1 -> 0`), logging a warning whenever trimming occurs and never truncating the selected utterance or sequence context summary mid-text (failing recoverably if still over cap). `ConfusablesService` seeds curated `ConfusableEntry` pairs and gates `why_not_alternatives`. All automated tests run exclusively with `MockProvider` or an injected fake Gemini client.
- **Consequence:** Bounded token costs, zero hallucinated alternative comparisons, and deterministic CI/local tests with zero external API calls.

## M4-05: Zero-LLM Upload & Free-Tier Gemini Segmentation Hardening
- **Context:** Real Gemini free-tier testing on a 229-utterance episode (`Ikoku Nikki - S01E01.ja.srt`) showed synchronous segmentation during `POST /api/episodes` burning ~9.8k input tokens across 6 requests and failing with `503 ServiceUnavailable` / `504 GatewayTimeout` (`Load failed` in the UI with no episode created).
- **Decision:**
  1. `POST /api/episodes` is strictly deterministic and zero-LLM: it runs parsing, utterance assembly, and M2 NLP only, returning `status="ready"` and `sequence_status="pending"` (or `"skipped"` when `skip_sequence_context=True`).
  2. Sequence context generation via `LLMProvider` is explicitly user-triggered via `POST /api/episodes/{id}/segment` (`"Generate sequence context"` / `"Retry sequence context"` in `SequenceNavBar`).
  3. For Gemini segmentation, `gemini_sequence_batch_size` defaults to `4` (vs `8` for `mock`), `sequence_max_batch_prompt_tokens=1600` dynamically compacts/shrinks batches, and `GeminiProvider` uses `ThinkingLevel.LOW` for both `review_base_groups` and `generate_sequence_contexts_batch` (`gemini-3.8-flash` rejects `ThinkingLevel.MINIMAL` with HTTP 400).
  4. `503`/`504`/timeout retries are strictly bounded to max 2 attempts total with short backoff+jitter and do NOT fall back across models (fallback applies only to `404` or exhausted `429`).
  5. When segmentation fails after bounded retries, `segment_episode` rolls back any partial contexts, preserves the episode, utterances, and M2 NLP (`status="ready"`), sets `sequence_status="failed"` with a sanitized `error_message`, and returns HTTP 200 `EpisodeContextsResponse` so the user can keep reading and retry without re-uploading.
- **Consequence:** Subtitle uploads never fail or burn LLM quota, and transient Gemini timeouts remain recoverable in-place.
