# Anime Japanese Learning Companion

A desktop-first web application for studying Japanese through anime or any Japanese-language media subtitles. Upload `.srt`, `.vtt`, `.ass`, `.ssa`, or subtitle `.txt` files, read clean utterance-grouped lines **without timestamp clutter**, inspect local JMdict definitions and JLPT/anime-frequency tags, explore corpus-backed example sentences, and request two-tier contextual explanations.

> **Current status:** Milestones 0–4 complete; local example retrieval from Milestone 5 is integrated.  
> **Deployment model:** Single-user, single-process local personal tool (no multi-tenant auth).

---

## Architecture

```mermaid
flowchart TD

node_learner(("Learner"))

subgraph group_frontend["Study interface — Next.js"]
    node_app["Study workspace<br/>[page.tsx]"]
    node_upload["Subtitle upload<br/>[EpisodeUpload.tsx]"]
    node_reader["Subtitle reader<br/>[SubtitleReader.tsx]"]
    node_utterance["Utterance display<br/>[UtteranceLine.tsx]"]
    node_analysis_panel["Analysis panel<br/>[AnalysisPanel.tsx]"]
    node_difficulty["JLPT / difficulty logic<br/>[difficulty.ts]"]
    node_api_client["API client<br/>[api.ts]"]
end

subgraph group_api["FastAPI — HTTP layer"]
    node_router["API router<br/>[router.py]"]
    node_episode_api["Episode and sequence routes<br/>[episodes.py]"]
    node_analysis_api["Analysis routes<br/>[analysis.py]"]
    node_dictionary_api["Dictionary routes<br/>[dictionary.py]"]
    node_examples_api["Example search route<br/>[examples.py]"]
    node_settings_api["Settings routes<br/>[settings.py]"]
end

subgraph group_ingestion["Subtitle ingestion and preprocessing"]
    node_episode_service["Episode lifecycle<br/>[episode_service.py]"]
    node_validator["Format and upload validation<br/>[validator.py]"]
    node_encoding["Encoding detection<br/>[encoding.py]"]
    node_parser["Subtitle parser / format dispatch<br/>[parser.py]"]

    node_srt["SRT / WebVTT parsing"]
    node_ass_parser["ASS / SSA event parser<br/>[ass_parser.py]"]
    node_ass_semantics["ASS semantic extraction<br/>[ass_semantics.py]"]
    node_transform["Raw-to-display transformation<br/>[raw_to_display.py]"]

    node_cue_input["Normalized cue records<br/>+ UTF-16 offset provenance"]
    node_assembler["Utterance assembly<br/>[assembler.py]"]
end

subgraph group_language["Japanese NLP and deterministic annotations"]
    node_tokenizer["Sudachi tokenizer<br/>[sudachi_tokenizer.py]"]
    node_dictionary["Local JMdict dictionary<br/>[dictionary/service.py]"]
    node_jlpt["JLPT tagging<br/>[jlpt/service.py]"]
    node_frequency["Anime frequency ranking<br/>[frequency/service.py]"]
    node_grammar["Grammar pattern detection<br/>[grammar_patterns/detector.py]"]
end

subgraph group_learning["Context, segmentation and analysis"]
    node_segmentation["Segmentation orchestration<br/>[segmentation/service.py]"]
    node_base_groups["Deterministic base grouping<br/>[base_grouper.py]"]
    node_reviewer["LLM merge / relabel review<br/>[llm_reviewer.py]"]
    node_context_generator["Batched sequence context generation<br/>[context_generator.py]"]
    node_sequence_store["SequenceContext"]

    node_analysis_service["Contextual analysis<br/>[analysis_service.py]"]
    node_context_selection["Adaptive context selection<br/>Fragmentary lookback + scene entities"]
    node_prompt_builder["Prompt construction<br/>[prompt_builder.py]"]
    node_overlay["Learner overlay<br/>[overlay_service.py]"]
    node_confusables["Confusable expressions<br/>[confusables/service.py]"]
    node_llm["LLM providers<br/>Mock / Gemini"]
end

subgraph group_examples["Corpus-backed example retrieval — M5"]
    node_example_service["Example retrieval service<br/>[examples/service.py]"]
    node_tatoeba["Tatoeba adapter<br/>[tatoeba_adapter.py]"]
    node_jmdict_examples["JMdict example adapter<br/>[jmdict_adapter.py]"]
    node_example_ranker["Example normalization and ranking<br/>[ranker.py]"]
    node_example_linkouts["Static dictionary link-outs<br/>[linkouts.py]"]
    node_tatoeba_data[("Local Tatoeba TSV")]
    node_jmdict_data[("Local JMdict JSON")]
end

subgraph group_storage["Persistence and local storage"]
    node_database[("SQLite<br/>[models/episode.py]")]

    node_episode_records["Episode / SubtitleCue<br/>Utterance / TokenAnnotation"]
    node_learning_records["SequenceContext<br/>ContextualAnalysis / UserSettings"]
    node_example_records["ExampleSentence<br/>ExampleSearchCache"]

    node_upload_storage[("Private subtitle files<br/>data/uploads/")]
end

%% User interface
node_learner --> node_app
node_app --> node_upload
node_app --> node_reader
node_app --> node_analysis_panel
node_app --> node_api_client
node_reader --> node_utterance
node_utterance --> node_difficulty
node_analysis_panel --> node_difficulty

%% Frontend API calls
node_api_client -->|"upload / episodes / contexts"| node_episode_api
node_api_client -->|"quick / deep analysis"| node_analysis_api
node_api_client -->|"local dictionary lookup"| node_dictionary_api
node_api_client -->|"example search"| node_examples_api
node_api_client -->|"learner preferences"| node_settings_api

%% API registration
node_router --> node_episode_api
node_router --> node_analysis_api
node_router --> node_dictionary_api
node_router --> node_examples_api
node_router --> node_settings_api

%% Subtitle ingestion
node_episode_api --> node_episode_service
node_episode_service --> node_validator
node_validator --> node_encoding
node_encoding --> node_parser

node_parser --> node_srt
node_parser --> node_ass_parser
node_ass_parser --> node_ass_semantics

node_srt --> node_transform
node_ass_semantics --> node_transform
node_transform --> node_cue_input
node_ass_semantics -.->|"cue metadata"| node_cue_input

node_cue_input --> node_assembler
node_episode_service --> node_assembler

%% Utterance annotation
node_assembler --> node_tokenizer
node_episode_service --> node_tokenizer
node_tokenizer --> node_dictionary
node_tokenizer --> node_jlpt
node_tokenizer --> node_frequency
node_tokenizer --> node_grammar

node_dictionary --> node_jlpt
node_dictionary --> node_frequency

%% Episode persistence
node_episode_service --> node_database
node_assembler --> node_database
node_tokenizer --> node_database
node_grammar --> node_database
node_database --> node_episode_records

%% Sequence segmentation
node_episode_api -->|"segment / adjust boundaries"| node_segmentation
node_segmentation --> node_base_groups
node_base_groups --> node_reviewer
node_reviewer -->|"reviewed groups or deterministic fallback"| node_context_generator
node_context_generator --> node_llm
node_context_generator --> node_sequence_store
node_sequence_store --> node_database

%% Contextual analysis
node_analysis_api --> node_analysis_service
node_analysis_service --> node_context_selection
node_context_selection --> node_prompt_builder
node_context_selection --> node_sequence_store
node_context_selection --> node_database

node_prompt_builder --> node_llm
node_analysis_service --> node_overlay
node_analysis_service --> node_confusables
node_analysis_service --> node_database

%% Examples
node_examples_api --> node_example_service
node_analysis_service -->|"corpus examples + optional AI fallback"| node_example_service

node_example_service --> node_tatoeba
node_example_service --> node_jmdict_examples
node_tatoeba --> node_tatoeba_data
node_jmdict_examples --> node_jmdict_data

node_tatoeba --> node_example_ranker
node_jmdict_examples --> node_example_ranker
node_example_ranker --> node_example_service
node_example_service --> node_example_linkouts
node_example_service --> node_database
node_database --> node_example_records

%% Shared persistence and providers
node_analysis_service --> node_llm
node_analysis_service --> node_database
node_settings_api --> node_database
node_database --> node_learning_records
node_database --> node_sequence_store

node_episode_service --> node_upload_storage

%% File navigation
click node_app "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/frontend/app/page.tsx"
click node_upload "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/frontend/components/episode/EpisodeUpload.tsx"
click node_reader "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/frontend/components/subtitles/SubtitleReader.tsx"
click node_utterance "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/frontend/components/subtitles/UtteranceLine.tsx"
click node_analysis_panel "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/frontend/components/analysis/AnalysisPanel.tsx"
click node_api_client "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/frontend/lib/api.ts"

click node_router "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/backend/app/api/router.py"
click node_episode_api "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/backend/app/api/episodes.py"
click node_analysis_api "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/backend/app/api/analysis.py"
click node_dictionary_api "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/backend/app/api/dictionary.py"
click node_examples_api "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/backend/app/api/examples.py"
click node_settings_api "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/backend/app/api/settings.py"

click node_episode_service "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/backend/app/services/episode_service.py"
click node_validator "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/backend/app/services/subtitles/validator.py"
click node_encoding "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/backend/app/services/subtitles/encoding.py"
click node_parser "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/backend/app/services/subtitles/parser.py"
click node_ass_parser "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/backend/app/services/subtitles/ass_parser.py"
click node_ass_semantics "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/backend/app/services/subtitles/ass_semantics.py"
click node_transform "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/backend/app/services/subtitles/raw_to_display.py"
click node_assembler "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/backend/app/services/utterances/assembler.py"

click node_tokenizer "https://github.com/Noddyonthemoon/Anime-Companion/tree/main/backend/app/services/japanese_nlp"
click node_dictionary "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/backend/app/services/dictionary/service.py"
click node_jlpt "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/backend/app/services/jlpt/service.py"
click node_grammar "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/backend/app/services/grammar_patterns/detector.py"

click node_segmentation "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/backend/app/services/segmentation/service.py"
click node_base_groups "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/backend/app/services/segmentation/base_grouper.py"
click node_reviewer "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/backend/app/services/segmentation/llm_reviewer.py"
click node_context_generator "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/backend/app/services/segmentation/context_generator.py"

click node_analysis_service "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/backend/app/services/analysis/analysis_service.py"
click node_prompt_builder "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/backend/app/services/analysis/prompt_builder.py"
click node_overlay "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/backend/app/services/analysis/overlay_service.py"
click node_confusables "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/backend/app/services/confusables/service.py"

click node_example_service "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/backend/app/services/examples/service.py"
click node_tatoeba "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/backend/app/services/examples/tatoeba_adapter.py"
click node_jmdict_examples "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/backend/app/services/examples/jmdict_adapter.py"
click node_example_ranker "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/backend/app/services/examples/ranker.py"
click node_llm "https://github.com/Noddyonthemoon/Anime-Companion/tree/main/backend/app/services/llm"
click node_database "https://github.com/Noddyonthemoon/Anime-Companion/blob/main/backend/app/models/episode.py"

classDef toneNeutral fill:#f8fafc,stroke:#334155,stroke-width:1.5px,color:#0f172a
classDef toneBlue fill:#dbeafe,stroke:#2563eb,stroke-width:1.5px,color:#172554
classDef toneAmber fill:#fef3c7,stroke:#d97706,stroke-width:1.5px,color:#78350f
classDef toneMint fill:#dcfce7,stroke:#16a34a,stroke-width:1.5px,color:#14532d
classDef toneRose fill:#ffe4e6,stroke:#e11d48,stroke-width:1.5px,color:#881337
classDef toneIndigo fill:#e0e7ff,stroke:#4f46e5,stroke-width:1.5px,color:#312e81
classDef toneTeal fill:#ccfbf1,stroke:#0f766e,stroke-width:1.5px,color:#134e4a

class node_app,node_upload,node_reader,node_utterance,node_analysis_panel,node_difficulty,node_api_client toneBlue
class node_router,node_episode_api,node_analysis_api,node_dictionary_api,node_examples_api,node_settings_api toneAmber
class node_episode_service,node_validator,node_encoding,node_parser,node_srt,node_ass_parser,node_ass_semantics,node_transform,node_cue_input,node_assembler toneMint
class node_tokenizer,node_dictionary,node_jlpt,node_frequency,node_grammar toneTeal
class node_segmentation,node_base_groups,node_reviewer,node_context_generator,node_sequence_store,node_analysis_service,node_context_selection,node_prompt_builder,node_overlay,node_confusables,node_llm toneRose
class node_example_service,node_tatoeba,node_jmdict_examples,node_example_ranker,node_example_linkouts toneMint
class node_learner toneIndigo
class node_database,node_episode_records,node_learning_records,node_example_records,node_upload_storage toneNeutral
```

---

## Architecture Highlights (M0–M5)

- **No timestamps in public reading payloads or UI:** `start_ms` / `end_ms` are stored internally in SQLite on `SubtitleCue` for cue ordering, utterance/sequence grouping, and future audio sync, and excluded from `/api/episodes/{id}/utterances`, `/api/utterances/{id}`, `/api/episodes/{id}/contexts`, and the subtitle reader UI.
- **Lossless UTF-16 offset provenance:** `raw_to_display` (`v1`) strips SRT/VTT/ASS markup and normalizes line endings while preserving full-width/half-width variants, emoji, supplementary-plane characters, and ZWJ sequences, with a bidirectional UTF-16 segment map.
- **ASS/SSA semantic processing:** ASS/SSA files receive format-aware parsing, Japanese track selection, presentation-duplicate filtering, and inline metadata extraction. The semantic layer classifies cues such as dialogue, lyrics, broadcast, phone, sound effects and on-screen text, while retaining useful speaker hints, continuation information and learner-facing text.
- **Deterministic Japanese NLP & Local Dictionary (M2):** `SudachiTokenizerAdapter` (`SplitMode.C`), OpenJLPT lemma-level JLPT tagging (`N5`–`N1` or `unclassified`), Jiten anime-register frequency ranking (`"common in speech"` suppression for above-level frequent items), curated grammar pattern detection (`confidence="low"`), and local JMdict lookup (`/api/dictionary/lookup`).
- **Hybrid Sequence Segmentation (M3):** Deterministic temporal/punctuation base grouping + bounded LLM merge/relabel review, versioned `segmentation_hash`, batched `SequenceContext` generation, `"skip sequence context"` mode, and manual boundary adjustment.
- **Two-Tier Analysis & Core/Overlay Cache Split (M4):**
  - `quick` and `deep` tiers cached separately under an explicit level-independent core key (including `actual_model`).
  - `LearnerOverlay` is computed deterministically from cached core + JLPT/frequency/known-vocab without re-calling the LLM on level toggles.
  - `why_not_alternatives` is gated by a curated `ConfusableEntry` table.
  - Fragmentary selections use adaptive contextual lookback (up to six preceding utterances when needed), with sequence-derived entity hints and prompt-budget-aware trimming.
- **Corpus-backed Example Retrieval (M5):**
  - Local Tatoeba Japanese–English TSV and optional sense-linked JMdict examples are loaded through replaceable adapters; no scraping or runtime corpus downloads.
  - Candidates are normalized, deduplicated, sense-aware and register-ranked before caching in SQLite.
  - Corpus examples are distinguished from optional AI-generated fallbacks; Jisho and Weblio are static outbound links only.
- **Private storage:** Uploaded subtitle files live in `data/uploads/` outside any public static folder and are purged together with DB rows and cached analyses on `DELETE /api/episodes/{id}`.

---

## Prerequisites (macOS)

- **Python 3.11+** (verified with Python 3.15.2)
- **Node.js 20+ & npm** (verified with Node.js 26.x)

---

## Setup & Run Instructions (macOS)

### 1. Configure Environment

```bash
cp .env.example .env
```

By default, `.env.example` uses `LLM_PROVIDER=mock` so the entire workflow runs deterministically without any API key.

### 2. Optional: Live Gemini API Setup (Free Tier & Paid)

To enable live contextual explanations using the official `google-genai` SDK:

1. Create or copy your key into `backend/.env` (never commit `.env` or expose keys to `frontend/`):
   ```dotenv
   LLM_PROVIDER=gemini
   GEMINI_API_KEY=your-real-key-here
   GEMINI_MODEL=gemini-3.8-flash
   GEMINI_FALLBACK_MODELS=gemini-3.6-flash,gemini-3.5-flash-lite
   ```
   (`GOOGLE_API_KEY` is also supported as a fallback variable.)

2. **Gemini Free-Tier Quota & Safeguards:**
   - Free-tier quotas are enforced **per Google Cloud project** (not per API key), measured in **RPM**, **TPM**, and **RPD** (daily quota resets at **midnight Pacific Time**, `America/Los_Angeles`).
   - Google no longer publishes fixed per-model RPD numbers in public docs; check your live project limits and current usage in **Google AI Studio** (`aistudio.google.com`).
   - Because free-tier RPD on `gemini-3.8-flash` can be tight (reportedly as low as ~20 RPD depending on project/time), this app:
     - **Zero-LLM upload & local-first defaults:** `POST /api/episodes` runs deterministic parsing, utterance assembly, and M2 NLP only (`sequence_status="pending"` or `"skipped"`), returning immediately with zero Gemini calls. Clicking an at/below-level single word opens the local JMdict + JLPT + frequency card immediately (`Explain with Gemini` button triggers LLM on demand unless `"Auto-explain easy words"` is enabled). Sequence context generation is explicitly user-triggered via `"Generate sequence context"` (`POST /api/episodes/{id}/segment`) with non-fatal ordinal review fallback, compact batches (`batch_size=4`, prompt cap `1200`), and bounded 503/504 retries.
     - **Per-tier model routing & slim token budgets:** `GEMINI_QUICK_MODEL` (`gemini-3.5-flash-lite`, `MINIMAL` thinking, `max_output_tokens=1024`, `0` AI examples), `GEMINI_DEEP_MODEL` (`gemini-3.5-flash-lite`, `LOW` thinking, `max_output_tokens=2560`), and `GEMINI_SEGMENTATION_MODEL` (`gemini-3.5-flash-lite`, `1024` review / `3072` batch) avoid quota waste and eliminate fallback retry loops via an in-process last-healthy-model cache. All prompts map UUIDs to short local ordinals (`[0]`, `s1`, `u0`, `u1`) server-side.
     - Never calls Gemini on upload for per-cue analysis, display toggles, JLPT filtering, furigana, scrolling, or `"Show all annotations"`.
     - Coalesces concurrent duplicate selections into one job and caps concurrency (`ANALYSIS_MAX_CONCURRENCY=2`).
     - Backs off on transient `429`/`503`/timeouts (honouring `Retry-After`), falls back once across `GEMINI_FALLBACK_MODELS` on `404` or exhausted `429` only, does **not** retry/fallback on `400`/`401`/`403` or `MAX_TOKENS`, and places exhausted models into an **in-process cooldown** (until midnight Pacific for daily quota `429`, or `GEMINI_RPM_COOLDOWN_SECONDS` for repeated RPM `429`s; single-process deployment assumption).
     - Keeps the subtitle reading view and local JMdict dictionary usable even if quota is exhausted or the key is invalid.

3. **Diagnostic Probe (`gemini_probe.py`):**
   - To inspect which models your key can access and verify plain JSON + thinking + Pydantic schema behavior without burning bulk quota or printing secrets:
     ```bash
     cd backend
     .venv/bin/python scripts/gemini_probe.py --with-low-schema
     ```
   - Add `--test-minimal` if you want to check whether a model accepts `ThinkingLevel.MINIMAL`.

4. **Gemini Free-Tier Privacy Notice:**
   - On the **Gemini API free tier**, Google may use prompts and responses to improve its products, and human reviewers may read them.
   - This app sends the selected utterance, normally up to two neighbouring utterances, and for short or fragmentary selections up to six preceding utterances when needed. It may also send compact sequence summaries, topic/entity hints, relevant dictionary senses, and learner-level metadata. Never place API keys, personal secrets, or sensitive PII in subtitle files or prompts.

### Gemini Troubleshooting Table

| Error / Symptom | Meaning & Provider Action | What to Do |
| :--- | :--- | :--- |
| **`HTTP 400`** (`GeminiConfigurationError`) | Invalid request parameter (e.g., unsupported `ThinkingLevel`) or rejected `response_schema`. Schema-400 automatically falls back once to plain `response_mime_type="application/json"`; non-schema `400` never retries or loops across models. | Check the sanitized error message in logs/banner, run `scripts/gemini_probe.py --with-low-schema`, or adjust `GEMINI_SEQUENCE_THINKING_LEVEL` / `GEMINI_MODEL`. |
| **`HTTP 401 / 403`** (`GeminiConfigurationError` -> `503`) | Missing, expired, or unauthorized API key. Fails immediately without retries or fallback. | Verify `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) in `backend/.env` and restart the backend; the reading view remains usable meanwhile. |
| **`HTTP 404`** (`model_unavailable`) | Configured model ID does not exist or is unavailable for this key/project. Marks model unavailable and falls back once across `GEMINI_FALLBACK_MODELS`. | Run `scripts/gemini_probe.py` to list reachable models and set `GEMINI_MODEL` / `GEMINI_FALLBACK_MODELS` accordingly. |
| **`HTTP 429`** (`RESOURCE_EXHAUSTED`) | Transient RPM/TPM uses bounded backoff+jitter (`Retry-After` honoured) before `GEMINI_RPM_COOLDOWN_SECONDS` + fallback. Daily RPD exhaustion sets a cooldown until midnight Pacific (`America/Los_Angeles`) and tries fallback once. | Wait for cooldown / midnight Pacific reset, reduce batch/selection rate, or inspect your project limits in Google AI Studio. |
| **`HTTP 503 / 504` / Timeout** | Upstream service unavailable or deadline exceeded under load. Bounded retry (`max 2` attempts total) on the same model only; no cross-model fallback storm. | Retry in the UI (`Retry sequence context` / `Retry Analysis`); increase `GEMINI_TIMEOUT_MS` (default `60000`) if needed. |
| **`MAX_TOKENS`** (`finish_reason=MAX_TOKENS`) | Thinking tokens + JSON output filled `max_output_tokens` and truncated the JSON. Never retries at the same low cap. | Raise `GEMINI_SEQUENCE_BATCH_MAX_OUTPUT_TOKENS` / `GEMINI_QUICK_MAX_OUTPUT_TOKENS` / `GEMINI_DEEP_MAX_OUTPUT_TOKENS` or lower `thinking_level`. |

### 3. Backend Setup & Run (FastAPI + SQLite)

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Verify health:

```bash
curl http://127.0.0.1:8000/api/health
```

### 4. Frontend Setup & Run (Next.js + TypeScript)

```bash
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:3000`.

---

## Running Tests & Checks

All automated tests run strictly against `MockProvider` or fake SDK clients and never call the live Gemini API.

### Backend (`pytest`)

```bash
cd backend
.venv/bin/pytest -v
```

### Frontend Typecheck, Test & Build

```bash
cd frontend
npm run typecheck
npm run test
npm run build
```

---

## Environment Variables

See [`.env.example`](.env.example):

- `LLM_PROVIDER`: `mock` (default) or `gemini`
- `LLM_MODEL`: `mock-companion-v1`
- `GEMINI_API_KEY` / `GOOGLE_API_KEY`: backend-only secret key when `LLM_PROVIDER=gemini`
- `GEMINI_MODEL`: `gemini-3.8-flash` (legacy/shared fallback)
- `GEMINI_QUICK_MODEL`: `gemini-3.5-flash-lite`
- `GEMINI_DEEP_MODEL`: `gemini-3.5-flash-lite`
- `GEMINI_SEGMENTATION_MODEL`: `gemini-3.5-flash-lite`
- `GEMINI_FALLBACK_MODELS`: optional comma-separated fallback list (e.g. `gemini-3.6-flash,gemini-3.5-flash-lite`)
- `GEMINI_TIMEOUT_MS`: `60000`
- `GEMINI_RPM_COOLDOWN_SECONDS`: `60`
- `GEMINI_SEQUENCE_REVIEW_MAX_OUTPUT_TOKENS`: `1024`
- `GEMINI_SEQUENCE_BATCH_MAX_OUTPUT_TOKENS`: `3072`
- `GEMINI_QUICK_MAX_OUTPUT_TOKENS`: `1024`
- `GEMINI_DEEP_MAX_OUTPUT_TOKENS`: `2560`
- `GEMINI_SEQUENCE_THINKING_LEVEL`: `MINIMAL` (automatically uses `LOW` on `gemini-3.8-flash`)
- `GEMINI_QUICK_THINKING_LEVEL`: `MINIMAL`
- `GEMINI_DEEP_THINKING_LEVEL`: `LOW`
- `GEMINI_CHECK_MODELS_ON_STARTUP`: `true` (runs `models.list()` once at boot outside tests; zero token burn)
- `ANALYSIS_MAX_CONCURRENCY`: `2`
- `ANALYSIS_QUICK_MAX_PROMPT_TOKENS`: `800`
- `ANALYSIS_DEEP_MAX_PROMPT_TOKENS`: `1400`
- `DATABASE_URL`: `sqlite:///../data/app.db`
- `UPLOAD_DIR`: `../data/uploads`
- `MAX_UPLOAD_BYTES`: `5242880` (5 MiB)
- `UTTERANCE_MAX_GAP_MS`: `500`
- `UTTERANCE_MAX_CUES`: `3`
- `TATOEBA_PATH`: `backend/data/examples/jpn-eng_sentences.tsv` (also falls back to `tatoeba_jpn_eng.tsv`)
- `EXAMPLES_QUICK_LIMIT`: `2` (corpus examples only; 0 AI-generated on quick tier)
- `EXAMPLES_DEEP_LIMIT`: `4` (corpus examples; AI fallback only when corpus `< 2`)
- `NEXT_PUBLIC_API_BASE_URL`: `http://127.0.0.1:8000`

---

## Local Example Sentence Corpora (Milestone 5)

Example retrieval is strictly **local-file-only** (no scraping, no runtime downloads, zero LLM calls).

- **Tatoeba Japanese–English pairs (`CC-BY 2.0 FR`):**
  - Place a Tatoeba TSV export at `backend/data/examples/jpn-eng_sentences.tsv` (or `tatoeba_jpn_eng.tsv`, or point `TATOEBA_PATH` at it).
  - Supports 4-column exports (`jp_id\tjp_text\ten_id\ten_text`, UTF-8 / UTF-8 BOM, CRLF or LF, no header) as well as 3- and 2-column TSV fallbacks.
  - Duplicate English translations for the same Japanese sentence are automatically collapsed to one shortest clean non-fragment translation (tie-broken by lowest numeric `en_id`).
  - Tagged honestly as `neutral` register (not anime-colloquial).
- **JMdict sense-linked examples (`CC BY-SA 4.0`, EDRDG):**
  - Standard `jmdict-eng-3.6.2.json` contains **0 embedded `sense.examples`** (reported honestly by `/api/examples/search`).
  - Replacing `JMDICT_PATH` with a `jmdict-examples-eng-*.json` build enables sense-linked dictionary examples automatically without code changes.
- **External link-outs only:** Jisho and Weblio links are generated as static outbound URLs and are never fetched or scraped.
