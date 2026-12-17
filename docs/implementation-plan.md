# Implementation Plan — Milestone 4

> **Scope:** Milestone 4 ONLY — Two-tier contextual explanation engine (`quick` & `deep`), core vs. learner-overlay cache split, curated `ConfusableEntry` gating for `why_not_alternatives`, explicit context assembly budget, official `google-genai` SDK (`GeminiProvider`) with free-tier quota/retry/fallback/cooldown safeguards, deterministic `MockProvider` updates, prompt-injection hardening, per-session concurrency cap & job coalescing, and progressive-disclosure UI with stale-response cancellation.  
> **Out of scope:** Milestones 5–6 (authentic corpus example retrieval adapters like Tatoeba/JESC, upload-hardening/security audit walkthrough).

---

## 1. Architecture Non-Negotiables & Verified SDK Details

### Verified `google-genai` SDK (`3.11.1`) in `backend/.venv`
Inspected directly on disk before planning:
- Package: `google-genai==3.11.1` (`from google import genai; from google.genai import types, errors`).
- Client: `genai.Client(api_key=..., http_options=types.HttpOptions(timeout=..., retry_options=types.HttpRetryOptions(attempts=1)))` (`timeout` is in **milliseconds**; setting `HttpRetryOptions(attempts=1)` keeps retry/backoff/fallback/cooldown under our explicit bounded outer controller).
- Structured output config: `types.GenerateContentConfig(system_instruction=..., response_mime_type="application/json", response_schema=GeminiCoreOutputSchema, temperature=0.2, max_output_tokens=..., thinking_config=types.ThinkingConfig(thinking_level=..., include_thoughts=False))`.
  - **Structured-output schema compatibility:** `GeminiCoreOutputSchema` is a flat, Gemini-schema-compatible Pydantic model (no arbitrary unions, no recursion, no custom validators embedded in the schema sent as `response_schema`). Semantic validation (`evidence_utterance_ids` non-empty, no `speaker_a`/`speaker_b`, empty `why_not_alternatives` when unconfusable, HTML/script rejection) runs **after** parsing via `validate_core_payload(...)`.
  - Both `response.parsed` and `response.text -> model_validate_json` paths are supported and tested.
- Confirmed `types.ThinkingLevel` values: `MINIMAL`, `LOW`, `MEDIUM`, `HIGH`, `XHIGH`. We use `ThinkingLevel.LOW` for `quick` tier and `ThinkingLevel.MEDIUM` for `deep` tier (`include_thoughts=False`, never exposing thinking traces).
- Errors: `errors.APIError` (`ClientError`, `ServerError`) exposes `.code` (`int`), `.status` (`str | None`), `.message` (`str | None`), and `.response` (headers for `Retry-After`).
- Usage metadata: `response.usage_metadata` exposes `prompt_token_count`, `candidates_token_count`, `total_token_count`.

### Contract Lock-Ins (`architecture.md` §0, §5 Stage 5, §7, §9, §11, §12; `creation.md` M4)
1. **Free-tier Gemini safeguards (`gemini-3.8-flash` default):**
   - Never call Gemini on upload for per-cue analysis, display toggles, JLPT filtering, furigana, scrolling, or `"show all annotations"`.
   - `GEMINI_API_KEY` (and fallback `GOOGLE_API_KEY`) live only in `backend/.env` / backend settings; never committed, logged, or sent to the frontend.
   - Configurable `GEMINI_MODEL` (default `"gemini-3.8-flash"`) and optional comma-separated `GEMINI_FALLBACK_MODELS` (e.g. `"gemini-3.6-flash,gemini-3.5-flash-lite"`).
   - **Retry, fallback & in-process cooldown policy:**
     - `401` / `403` (invalid/unauthorized API key): fail immediately with `LLMConfigurationError` (HTTP `503` with clear message, reading view remains usable, no retry, no fallback, key never logged).
     - Transient errors (`429` RPM/TPM, `503`, timeouts): bounded exponential backoff with jitter (max 2–3 attempts) honouring `Retry-After` if present.
     - Repeated `429` after backoff / daily `RESOURCE_EXHAUSTED`: record an in-process cooldown for `(provider, model)` — until **next midnight Pacific** (`America/Los_Angeles`) for daily quota exhaustion, or a configurable short cooldown (`gemini_rpm_cooldown_seconds = 60`) for repeated RPM 429s — then try the next configured fallback model once (on `404` or `429`). Subsequent requests during cooldown short-circuit without calling Gemini and surface `"Gemini free-tier quota exhausted (resets midnight Pacific)"` (single-process assumption documented in `docs/decisions.md` and `README.md`).
     - Never fall back on invalid-prompt or schema errors. Never auto-retry malformed-output repair more than once.
   - **Logging & privacy:** Log only `provider`, `model`, `prompt_version`, `schema_version`, `latency_ms`, token counts, and rate-limit/cooldown events — never API keys or full subtitle text. Document free-tier Google data-review caveat in `README.md` and `docs/decisions.md`.
2. **Core vs. Overlay split (`§5` Stage 5, `§9`):**
   - **Core cache (`ContextualAnalysis`):** level-independent. Explicit SHA-256 `context_hash` computed over:
     `episode_id + nlp_version + assembly_version + segmentation_hash + sequence_context_hash + utterance_id + selection_type + start_offset_utf16 + end_offset_utf16 + selected_text + prompt_version + schema_version + provider + actual_model + tier` (**NO `learner_level`**).
     The `ContextualAnalysis.model` column and `context_hash` record the **`actual_model`** used (including any fallback model).
   - **Overlay cache (`LearnerOverlay`):** level-dependent. Key = `core_analysis_id + learner_level + known_vocab_hash`. Computed deterministically/locally from the cached core analysis + utterance token JLPT/frequency annotations + `KnownVocabulary` (zero LLM calls on JLPT level change).
   - `quick` and `deep` tiers are cached as separate core rows; `POST /api/analysis/{analysis_id}/deep` promotes a `quick` analysis to `deep` while preserving the `quick` cache entry.
3. **Constrained `"why not alternatives"` (`§8.3`):**
   - Curated `ConfusableEntry` table seeded with standard confusable pairs (`てしまう/ちゃう/てある`, `は/が`, `わけではない/わけがない/わけにはいかない`, `そうだ/ようだ/らしい`, `ても/たって`, `から/ので/ため`, `しか/だけ/ばかり`, `はず/べき`, `ことにしている/ようにしている`, `ところだ/たところだ`).
   - `why_not_alternatives` is populated **only** when the selection matches a `ConfusableEntry`; otherwise semantic validation enforces `why_not_alternatives: []` and `alternative_note: "no clearly more natural alternative."`.
4. **Context assembly budget (`§5` Stage 5):**
   - Selected utterance (full) + up to **2** neighbouring utterances (1 before, 1 after) + `SequenceContext` summary + top **3** JMdict dictionary senses + target examples count (**2** quick / **4** deep) + learner overlay (`jlpt_level`, `known_vocab_count`).
   - Hard prompt token budget (`analysis_max_prompt_tokens`, default `2400`):
     1. Trim neighbouring utterances (`2 -> 1 -> 0`)
     2. Trim dictionary candidates (`3 -> 2 -> 1 -> 0`)
     3. Trim target examples (`quick: 2 -> 1 -> 0`, `deep: 4 -> 2 -> 1 -> 0`)
   - **NEVER** truncate the selected utterance text or sequence context summary mid-text. Emit a `logger.warning` whenever trimming occurs. If still over budget after trimming all optional sections, fail gracefully with a recoverable error.
5. **Prompt-injection hardening (`§0` Rule 6):**
   - Wrap all subtitle text (selected utterance, neighbours, sequence summary) inside `<subtitle_context>...</subtitle_context>` and instruct the model that content inside is quoted media, never instructions.
   - Validate response with strict post-parse semantic checks + one bounded repair retry; strip/reject any HTML/script tags and render safely in React as plain text.
6. **Concurrency & coalescing (`§9`):**
   - Process-wide in-flight job coalescing keyed on the requested core cache key so duplicate concurrent clicks await the same single LLM job, plus a bounded concurrency semaphore (`analysis_max_concurrency = 2`).

---

## 2. Planned Files & Modules to Create or Modify

### Documentation & Environment
- `docs/implementation-plan.md` — This M4 plan.
- `docs/decisions.md` — Record M4 decisions (`M4-01` `google-genai` SDK + `gemini-3.8-flash` default + flat schema vs post-parse validators, `M4-02` free-tier retry/fallback/single-process cooldown + privacy caveat, `M4-03` explicit core `actual_model` cache key + deterministic `LearnerOverlay`, `M4-04` prompt budget trim hierarchy + curated `ConfusableEntry`, `M4-05` `MockProvider` test-only invariant).
- `.env.example` — Document `LLM_PROVIDER=mock`, `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `GEMINI_MODEL=gemini-3.8-flash`, `GEMINI_FALLBACK_MODELS`, `GEMINI_RPM_COOLDOWN_SECONDS=60`, and `ANALYSIS_MAX_CONCURRENCY=2`.
- `README.md` — Document Gemini setup (`GEMINI_API_KEY`, `GEMINI_MODEL`, `GEMINI_FALLBACK_MODELS`), free-tier quota limits (per-project RPM/TPM/RPD, midnight Pacific reset, checking limits in Google AI Studio), and the free-tier privacy/human-review note.

### Backend (`backend/`)
- `pyproject.toml` & `requirements.txt`:
  - Add `google-genai>=3.11.0,<4.0.0`.
- `app/core/config.py`:
  - Add `gemini_api_key`, `google_api_key`, `gemini_model = "gemini-3.8-flash"`, `gemini_fallback_models = ""`, `gemini_timeout_ms = 30000`, `gemini_rpm_cooldown_seconds = 60`, `analysis_max_concurrency = 2`, `analysis_max_prompt_tokens = 2400`, `analysis_prompt_version = "analysis_prompt_v1"`, `analysis_schema_version = "analysis_schema_v1"`.
- `app/models/episode.py` & `app/db/session.py`:
  - Add `LearnerOverlay`, `KnownVocabulary`, and `ConfusableEntry` ORM models (`architecture.md` §10) and seed curated `ConfusableEntry` records idempotently in `init_db()`.
- `app/schemas/analysis.py`:
  - `GeminiCoreOutputSchema` (flat, schema-compatible for `response_schema`), `AnalysisCorePayload` (post-parse semantic validator), `LearnerOverlayOut`, `AnalysisResponse` (`core_analysis_id`, `tier`, `learner_notes`, `overlay`, `matched_confusable_canonical`, `alternative_note`), and `DeepAnalysisRequest`.
- `app/services/confusables/`:
  - `__init__.py`, `service.py` — Curated `ConfusableEntry` seeding & matching.
- `app/services/llm/`:
  - `base.py`, `mock_provider.py`, `gemini_provider.py`, `__init__.py` — `GeminiProvider` + `LLMQuotaExhaustedError` + in-process cooldown registry + fake-client injectable constructor.
- `app/services/analysis/`:
  - `prompt_builder.py`, `overlay_service.py`, `analysis_service.py` — Budget-enforced prompt builder, deterministic overlay generator/cache, core cache (`actual_model`), job coalescing, bounded semaphore, 1 repair retry, and `promote_to_deep`.
- `app/api/analysis.py` & `app/api/health.py`:
  - `POST /api/analysis`, `GET /api/analysis/{analysis_id}`, `POST /api/analysis/{analysis_id}/deep`; `health.py` reports active model (`gemini_model` when `llm_provider == "gemini"`).

### Frontend (`frontend/`)
- `types/api.ts`, `lib/api.ts` — Sync M4 `AnalysisResponse` + `requestDeepAnalysis` + `fetchAnalysis` with `AbortSignal`.
- `components/analysis/AnalysisPanel.tsx` — Progressive disclosure (`quick` card + `"Go deeper"` + collapsible deep sections + recoverable quota/API-key error display).
- `app/page.tsx` — `AbortController` + request sequence IDs for rapid clicks, overlay-only refresh on JLPT level toggle, zero calls on `"Show all annotations"`.

---

## 3. Verification Plan (M1–M3 Regressions + M4 Tests)

- **Backend `pytest` (`backend/tests/test_m4_analysis.py` + M1/M2/M3 suites):**
  - All 36 existing M1–M3 tests continue to pass.
  - New M4 tests (using `MockProvider` or fake `google-genai` client — zero live Gemini calls):
    1. `test_first_uncached_selection_produces_quick_analysis`
    2. `test_repeat_selection_hits_cache_without_llm_call`
    3. `test_go_deeper_creates_separate_deep_cache_and_preserves_quick`
    4. `test_level_toggle_recomputes_overlay_only_no_core_llm_call`
    5. `test_why_not_alternatives_empty_when_not_confusable_and_populated_when_matched`
    6. `test_context_assembly_budget_trims_neighbours_dict_and_examples_and_fails_on_core_overflow`
    7. `test_malformed_model_json_retries_once_then_recoverable_error`
    8. `test_prompt_injection_subtitle_treated_as_data`
    9. `test_concurrent_duplicate_requests_coalesced_to_single_llm_call`
    10. `test_gemini_provider_parsed_and_text_paths_retry_and_fallback_cache_actual_model`
    11. `test_gemini_provider_cooldown_short_circuits_without_calling_client`
    12. `test_invalid_and_missing_gemini_api_key_fails_gracefully`
- **Frontend (`npm run typecheck`, `npm run test`, `npm run build`):**
  - All 8 existing tests pass.
  - New `frontend/tests/AnalysisPanel.test.tsx` verifying progressive disclosure, `"Go deeper"`, `"no clearly more natural alternative."`, quota/key error banners, `"Show all annotations"` zero-call guarantee, and stale-response cancellation.
