# Implementation Plan — Milestone 3

> **Scope:** Milestone 3 ONLY — Hybrid sequence segmentation (deterministic base grouping + bounded LLM merge/relabel review), batched structured `SequenceContext` generation, versioned `segmentation_hash` & cache invalidation, `"skip sequence context"` mode, manual boundary adjustment, `GET /api/episodes/{id}/contexts`, episode status pipeline updates, and subtle sequence grouping + summary navigation in the frontend.  
> **Out of scope:** Milestones 4–6 (real two-tier contextual explanation engine + core/overlay caching, example corpus retrieval, final hardening).

---

## 1. Architecture Non-Negotiables & Contract Lock-Ins

Per `architecture.md` (§0, §5 Stage 4, §6, §10, §11) and `creation.md` (Milestone 3):

1. **Zero timestamps in public APIs & UI (`§0` Rule 1, `§11`):**
   - `start_ms` / `end_ms` are used **internally** during deterministic base grouping and NEVER serialized into `GET /api/episodes/{id}/contexts`, `GET /api/episodes/{id}/utterances`, `GET /api/utterances/{id}`, or any frontend component.
2. **Utterance-linked sequences (`§0` Rule 7, `§5` Stage 4):**
   - `SequenceContext` links strictly to ordered `utterance_ids` (never `cue_ids`).
   - After successful segmentation, every utterance in an episode belongs to **exactly one** primary sequence (`Utterance.sequence_id`).
   - Edge cases: a **0-utterance** episode yields `0` sequences (`sequence_status = "ready"` or `"skipped"`); a **1-utterance** episode yields `1` sequence linked to that utterance.
3. **Hybrid segmentation, made stable (`§5` Stage 4):**
   - **Step 1 (Deterministic base grouping):** Group consecutive utterances using internal temporal gaps (`sequence_max_gap_ms`), cue order, sentence-final punctuation, and bounded group size (`sequence_max_utterances`). Never call the LLM for the initial split.
   - **Step 2 (Bounded LLM review):** The LLM may only **MERGE** adjacent base groups or **RELABEL** them — it may **never** freely split a base group. Any invalid split output from the LLM is rejected by strict validation.
   - **Stability & `segmentation_hash` inputs:** Store `segmentation_version` and `segmentation_hash` computed as SHA-256 over:
     - ordered `(utterance.id, utterance.text)` pairs
     - `assembly_version`
     - `segmentation_version`
     - `sequence_prompt_version`
     - `sequence_schema_version`
     - `sequence_max_gap_ms`
     - `sequence_max_utterances`
     Re-running with unchanged inputs/versions yields the identical `segmentation_hash` and preserves existing contexts; changing any version or threshold yields a new `segmentation_hash` and invalidates downstream `SequenceContext` and `ContextualAnalysis` caches for that episode.
4. **Strict speaker, turn-index & evidence rules (`§5` Stage 4):**
   - **Explicit speaker labels vs unlabelled subtitles:** If the subtitle format explicitly supplies voice/speaker tags (e.g. VTT `<v Alice>`), extract `participants: ["Alice", ...]` with `speaker_attribution: "explicit"` and map `turn_order` by speaker turn. Otherwise (`SRT` and unlabelled `VTT`), set `participants: null`, `speaker_attribution: "unavailable"`, and populate `turn_order` as **strictly structural utterance-position indices** `["turn_1", "turn_2", ...]` (never artificial `turn_1`/`turn_2`/`turn_1` speaker alternation). The LLM prompt explicitly states that `turn_order` indices are structural positions only and must NOT be interpreted as distinct speakers or alternating turns.
   - **Structural rejection of fabricated speakers & ungrounded claims:**
     - Pydantic validators reject literal placeholder strings `speaker_a` / `speaker_b` (case-insensitive) across `participants`, `turn_order`, `summary`, `topic`, and `inferences[*].claim`, while permitting real format-provided names when `speaker_attribution == "explicit"`.
     - Every `SequenceInference` must have **non-empty `evidence_utterance_ids`** (`min_length=1`), and every cited ID must belong to that sequence's `utterance_ids` (structural evidence check rather than a fragile prose keyword blacklist).
     - `SequenceContext` is **level-independent** (never regenerated per learner JLPT level).
5. **Batched LLM calls, injection hardening, & idempotency (`§5`, `§8`, `§9`):**
   - Batch **5–10 sequences per LLM call** with structured JSON output.
   - Wrap subtitle/utterance text inside `<subtitle_context>...</subtitle_context>` delimiters and instruct the model that content inside is quoted media, never instructions.
   - Validate LLM output against strict Pydantic schemas; on malformed output, perform **one bounded repair retry**, then transition to a recoverable error state (`failed`) without persisting partial or malformed contexts.
   - Re-running a failed stage is **idempotent** and never duplicates `SequenceContext` rows.
   - Log model, prompt/schema version, latency, and token usage locally; never log secrets.
6. **"Skip sequence context" mode & manual boundary adjustment:**
   - Upload (`POST /api/episodes`) and segmentation trigger (`POST /api/episodes/{id}/segment`) support `skip_sequence_context: bool = False`. When `skip_sequence_context=True`, `episode.status` transitions `uploaded -> parsing -> assembling -> preprocessing -> ready` directly (skipping `"segmenting"`), with `episode.sequence_status = "skipped"`, while reading view, M2 NLP, and utterance APIs work normally.
   - **Manual boundary adjustment (`POST /api/episodes/{id}/sequences/adjust`):** Supports merging adjacent sequences or splitting/moving boundary utterances between adjacent sequences. Manual adjustments mark affected sequences `is_manual_override=True`, recompute `episode.segmentation_hash` (incorporating the adjusted boundary layout so downstream `ContextualAnalysis` caches invalidate cleanly), and regenerate context fields for affected sequences (unless `sequence_status == "skipped"`).
   - **Re-run behavior:** Idempotent `POST /api/episodes/{id}/segment` (`force=false`) preserves existing ready/manually-adjusted sequences when `segmentation_hash` is valid; explicit `force=true` (or a version/threshold change) performs a clean re-segmentation overwriting manual overrides.
   - **Existing M2-era episodes:** Migrate existing `episodes` rows to `sequence_status="pending"` and surface a visible `"Generate sequence context"` button in `SequenceNavBar` when `sequence_status` is `"pending"`, `"skipped"`, or `"failed"`.

---

## 2. Planned Files & Modules to Create or Modify

### Documentation
- `docs/implementation-plan.md` — This M3 plan.
- `docs/decisions.md` — Record M3 decisions (`M3-01` structural `turn_order` vs explicit speaker labels, `M3-02` `segmentation_hash` inputs including thresholds, `M3-03` manual boundary adjustment + re-run semantics, `M3-04` structural inference-evidence validation & bounded repair retry).

### Backend (`backend/`)
- `app/core/config.py`:
  - Add `segmentation_version = "seg_v1"`, `sequence_prompt_version = "seq_prompt_v1"`, `sequence_schema_version = "seq_schema_v1"`, `sequence_batch_size = 8` (clamped 5–10), `sequence_max_gap_ms = 4000`, `sequence_max_utterances = 12`.
- `app/models/episode.py` & `app/db/session.py`:
  - Add `SequenceContext` ORM model (`id`, `episode_id`, `sequence_order`, `utterance_ids`, `summary`, `topic`, `tone`, `register`, `emotional_progression`, `participants`, `speaker_attribution`, `turn_order`, `setting_json`, `inferences_json`, `unknowns`, `structured_context_json`, `confidence`, `prompt_version`, `schema_version`, `segmentation_version`, `segmentation_hash`, `is_manual_override`, `created_at`, `updated_at`).
  - Add `Episode.segmentation_version`, `Episode.segmentation_hash`, `Episode.sequence_status` (`"pending" | "ready" | "skipped" | "failed"`), plus relationship `sequences` (`cascade="all, delete-orphan"`).
  - Update `Utterance.sequence_id` with FK to `sequence_contexts.id` (`ondelete="SET NULL"`).
  - Add idempotent SQLite column migration checks in `init_db()` so existing M1/M2 `data/app.db` episodes default `sequence_status="pending"`.
- `app/services/subtitles/parser.py` & `app/models/episode.py`:
  - Extract optional VTT voice label `<v Speaker>` cleanly from raw cue text during segmentation/parsing without leaking timestamps, keeping `participants: null` whenever absent.
- `app/schemas/sequence.py`:
  - Strict Pydantic models (`SequenceSettingOut`, `SequenceInferenceOut`, `SequenceContextOut`, `EpisodeContextsResponse`, `SequenceReviewDecision`, `SequenceBatchContextPayload`, `SequenceBoundaryAdjustRequest`, `EpisodeSegmentRequest`) with structural validators rejecting `speaker_a`/`speaker_b`, ungrounded inferences (`evidence_utterance_ids` empty or out-of-sequence), and invalid `participants` when `speaker_attribution == "unavailable"`.
- `app/schemas/episode.py` & `app/schemas/utterance.py`:
  - `EpisodeOut`: add `sequence_status`, `segmentation_version`, `segmentation_hash`, `sequence_count`.
  - `UtteranceOut`: add `sequence_id: str | None = None` (no timestamps).
- `app/services/llm/base.py` & `app/services/llm/mock_provider.py`:
  - Extend `LLMProvider` with `review_base_groups(...)` (merge/relabel only) and `generate_sequence_contexts_batch(...)` (returns structured `SequenceContext` batch + token usage metrics), supporting bounded repair retry on malformed output.
  - Implement deterministic schema-valid M3 responses in `MockProvider` (no API key required).
- `app/services/segmentation/`:
  - `__init__.py`
  - `base_grouper.py` — Deterministic base grouping using internal cue `start_ms`/`end_ms` gaps, punctuation, and `sequence_max_utterances`, plus deterministic `compute_segmentation_hash(...)`.
  - `llm_reviewer.py` — Bounded LLM review enforcing **merge/relabel only** (rejects any attempt to split base groups).
  - `context_generator.py` — Batched generation (`5–10` sequences per call), `<subtitle_context>...</subtitle_context>` prompt wrapping, strict Pydantic validation with 1 repair retry, and local token/latency logging.
  - `service.py` — Orchestrates `segment_episode(...)` (`status`: `uploaded -> parsing -> assembling -> preprocessing -> segmenting -> ready` or `failed`; or direct `preprocessing -> ready` when `skip_sequence_context=True`), idempotent re-run on failed stage, cache invalidation on `segmentation_hash` change, and `adjust_sequence_boundary(...)`.
- `app/services/episode_service.py` & `app/api/episodes.py`:
  - Wire M3 segmentation into `create_episode_from_upload(..., skip_sequence_context: bool = False)`.
  - Expose:
    - `GET /api/episodes/{episode_id}/contexts`
    - `POST /api/episodes/{episode_id}/segment` (idempotent retry / generate / skip / `force`)
    - `POST /api/episodes/{episode_id}/sequences/adjust` (manual boundary adjustment)

### Frontend (`frontend/`)
- `types/api.ts`:
  - Add `SequenceSetting`, `SequenceInference`, `SequenceContext`, `EpisodeContextsResponse`, `SequenceBoundaryAdjustRequest`, and sync `Episode` + `Utterance.sequence_id`.
- `lib/api.ts`:
  - Add `fetchEpisodeContexts(episodeId)`, `triggerEpisodeSegmentation(episodeId, options)`, `adjustSequenceBoundary(episodeId, payload)`.
- `components/episode/EpisodeUpload.tsx`:
  - Add `"Skip sequence context (save tokens)"` checkbox on upload.
- `components/subtitles/SequenceNavBar.tsx`:
  - Compact strip: `"Sequence X of Y · <summary>"` with Prev/Next controls, tone/register/topic tags, visible `"Generate sequence context"` / `"Retry sequence context"` button when `sequence_status` is `"pending"`, `"skipped"`, or `"failed"`, and collapsible debug boundary-adjustment controls (`Merge with next` / `Split at utterance`). Zero timecodes.
- `components/subtitles/SubtitleReader.tsx`:
  - Subtly group utterances visually by `sequence_id` with compact sequence headers (`Sequence X · <summary>`), integrating `SequenceNavBar` and summary-based navigation.
- `app/page.tsx`:
  - Fetch and manage `EpisodeContextsResponse` alongside utterances, handle sequence navigation, `"Generate sequence context"` / retry / skip, and manual boundary adjustment.

---

## 3. Verification Plan (M1/M2 Regressions + M3 Tests)

- **Backend `pytest` (`backend/tests/test_m3_segmentation.py` + M1/M2 suites):**
  - All 24 existing M1/M2 tests pass unchanged (`test_cue_api_no_timestamps`, `test_offset_roundtrip_property`, `test_token_spans_align_in_display_text`, M2 JLPT/frequency/grammar/dictionary/settings tests).
  - New M3 tests:
    1. `test_deterministic_base_grouping_splits_and_merges`
    2. `test_every_utterance_has_single_primary_sequence`
    3. `test_empty_and_single_utterance_episodes`
    4. `test_sequence_context_links_to_exact_utterance_ids`
    5. `test_schema_rejects_invented_speaker_and_ungrounded_inferences`
    6. `test_segmentation_hash_stability_and_version_invalidation`
    7. `test_idempotent_rerun_after_failed_stage_no_duplicates`
    8. `test_batched_llm_calls_and_partial_failure_repair_retry`
    9. `test_skip_sequence_context_mode_keeps_reading_and_nlp_intact`
    10. `test_mock_provider_returns_schema_valid_sequence_contexts`
    11. `test_contexts_api_no_timestamps` (recursive JSON check on `GET /api/episodes/{id}/contexts`)
    12. `test_manual_boundary_adjustment_preserves_utterance_membership`
- **Frontend (`npm run typecheck`, `npm run test`, `npm run build`):**
  - Existing `SubtitleReader.test.tsx` (1) and `DifficultyAndFurigana.test.tsx` (5) pass.
  - New `frontend/tests/SequenceNavigation.test.tsx`: verifies subtle sequence grouping, `"Sequence X of Y · <summary>"` navigation strip, `"Generate sequence context"` CTA for `pending`/`skipped` episodes, and zero timecode leakage.
