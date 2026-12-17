# Implementation Plan — Milestones 0 and 1

> **Scope:** Milestone 0 (Project scaffold and local development) and Milestone 1 (Subtitle upload, parsing, offset-provenance contract, naive utterance assembly, persistence, and timestamp-free reading view with analysis placeholder).  
> **Out of scope for this phase:** Milestones 2–6 (SudachiPy/JMdict/JLPT/frequency enrichment, sequence segmentation, real LLM contextual analysis/overlay caching, example corpus retrieval, hardening beyond M1).

---

## 1. Architecture Non-Negotiables Checked

Before implementation, this plan locks in `architecture.md` §0 and §6:

1. **No timestamps in subtitle UI or public cue/utterance API responses:** `start_ms` and `end_ms` are stored on `SubtitleCue` in SQLite for ordering and future audio sync, and excluded from `GET /api/episodes/{id}/utterances`, `GET /api/utterances/{id}`, and all frontend reading components.
2. **No LLM call per visible cue during upload:** Upload runs deterministic encoding detection, parsing, `raw_to_display` mapping, `deterministic_v1` utterance assembly, and lightweight token span mapping only.
3. **Replaceable LLM adapter with deterministic mock:** `LLM_PROVIDER=mock` is the default in `.env.example`, powering a schema-valid `POST /api/analysis` smoke endpoint in M0/M1 without external API keys.
4. **Text-span provenance (`§6`) in UTF-16 code units:**
   - Every `SubtitleCue` preserves `raw_text` verbatim and stores `display_text` + versioned `raw_to_display_map` (`transform_version = "v1"`).
   - Segments in `raw_to_display_map` track `(raw_start_utf16, raw_end_utf16, display_start_utf16, display_end_utf16, op)` where `op` is `keep`, `normalize_eol` (`\r\n`/`\r` → `\n`), or `strip` (SRT/VTT/ASS markup tags).
   - Japanese text, full-width/half-width variants, emoji, supplementary-plane characters, and ZWJ sequences are preserved untouched in `display_text`, ensuring `raw → display → token → raw` round-trips losslessly.
   - `Utterance` stores `cue_offset_map` in UTF-16 code units: `[{cue_id, utterance_start, utterance_end, cue_local_start, cue_local_end}]`.
   - `TokenAnnotation` stores `display_start_utf16`, `display_end_utf16`, and `raw_span` back-references (`raw_start_utf16`, `raw_end_utf16`, `cue_id`).
5. **Security & cleanup:** Uploaded files live in `data/uploads/` outside any public static directory, subtitle text is rendered as escaped text nodes (never raw HTML), and `DELETE /api/episodes/{id}` deletes the uploaded file, DB rows, and cached analysis records.

---

## 2. Planned Repository Structure (Files and Modules)

```text
.
├── .env.example                                  # Env template with LLM_PROVIDER=mock default
├── .gitignore                                    # Excludes .env, data/, .venv/, node_modules/, .next/, caches
├── README.md                                     # macOS setup, run commands, env vars, local-only notes
├── docs/
│   ├── implementation-plan.md                    # This plan
│   └── decisions.md                              # Architecture trade-offs / M1 tokenizer & runtime notes
├── data/                                         # Gitignored runtime directory
│   ├── uploads/                                  # Private raw subtitle files
│   └── app.db                                    # SQLite database
├── backend/
│   ├── pyproject.toml                            # Backend dependencies & pytest config
│   ├── requirements.txt                          # Pinned/compatible runtime & test dependencies
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py                               # FastAPI app, CORS, lifespan DB init, routers
│   │   ├── core/
│   │   │   ├── __init__.py
│   │   │   ├── config.py                         # Pydantic settings (DATA_DIR, DATABASE_URL, LLM_PROVIDER, limits)
│   │   │   └── utf16.py                          # UTF-16 code-unit length, slicing, and cp<->utf16 helpers
│   │   ├── db/
│   │   │   ├── __init__.py
│   │   │   ├── base.py                           # SQLAlchemy DeclarativeBase
│   │   │   └── session.py                        # SQLite engine, session dependency, init_db()
│   │   ├── models/
│   │   │   ├── __init__.py
│   │   │   └── episode.py                        # Episode, SubtitleCue, Utterance, TokenAnnotation, ContextualAnalysis, UserSettings
│   │   ├── schemas/
│   │   │   ├── __init__.py
│   │   │   ├── health.py                         # HealthResponse
│   │   │   ├── episode.py                        # EpisodeCreate/Preview/Update/Detail, EncodingPreviewResponse
│   │   │   ├── utterance.py                      # Public Utterance, CueOffsetMapItem, TokenSpan (NO timestamps)
│   │   │   └── analysis.py                       # AnalysisRequest & schema-valid Mock/Core response for M0/M1 smoke
│   │   ├── services/
│   │   │   ├── __init__.py
│   │   │   ├── subtitles/
│   │   │   │   ├── __init__.py
│   │   │   │   ├── encoding.py                   # BOM -> UTF-8 -> UTF-16 -> detector -> preview/manual choice
│   │   │   │   ├── validator.py                  # Content-based SRT/VTT validation & size limits
│   │   │   │   ├── parser.py                     # SRT/VTT parser handling all Stage 1 quirks
│   │   │   │   └── raw_to_display.py             # Versioned raw->display transform + UTF-16 offset provenance map
│   │   │   ├── utterances/
│   │   │   │   ├── __init__.py
│   │   │   │   └── assembler.py                  # deterministic_v1 cue->utterance grouping + UTF-16 cue_offset_map
│   │   │   ├── japanese_nlp/
│   │   │   │   ├── __init__.py
│   │   │   │   ├── base.py                       # Replaceable TokenizerAdapter interface
│   │   │   │   └── m1_basic_tokenizer.py         # Deterministic M1 Japanese span tokenizer (no external dict yet)
│   │   │   ├── llm/
│   │   │   │   ├── __init__.py
│   │   │   │   ├── base.py                       # Replaceable LLMProvider interface
│   │   │   │   └── mock_provider.py              # Deterministic MockProvider returning schema-valid analysis
│   │   │   ├── analysis/
│   │   │   │   ├── __init__.py
│   │   │   │   └── smoke_service.py              # M0/M1 analysis smoke service + DB cache persistence
│   │   │   └── episode_service.py                # Filename metadata guess, upload/preview orchestration, delete cleanup
│   │   └── api/
│   │       ├── __init__.py
│   │       ├── router.py                         # Aggregates /api routes
│   │       ├── health.py                         # GET /api/health
│   │       ├── episodes.py                       # POST /api/episodes/preview, POST/GET/PATCH/DELETE /api/episodes, GET /utterances
│   │       └── analysis.py                       # POST /api/analysis (M0/M1 smoke endpoint)
│   └── tests/
│       ├── conftest.py                           # Isolated temp SQLite DB, temp uploads dir, FastAPI TestClient
│       ├── fixtures/
│       │   ├── synthetic_jp.srt                  # Synthetic JP SRT (multi-line, tags, sentence spanning cues)
│       │   └── synthetic_jp.vtt                  # Synthetic JP VTT (WEBVTT, NOTE, STYLE, settings, inline tags, spanning cues)
│       ├── test_health_and_smoke.py              # M0 health + mock analysis smoke test
│       ├── test_subtitle_parser.py               # Parser quirks + test_parser_stores_timestamps
│       ├── test_offset_provenance.py             # test_offset_roundtrip_property + test_token_spans_align_in_display_text
│       ├── test_utterance_assembly.py            # test_utterance_assembly_and_offset_map
│       └── test_episodes_api.py                  # test_cue_api_no_timestamps, test_delete_episode_removes_timestamps_and_text, encoding & malformed upload tests
└── frontend/
    ├── package.json                              # Next.js, React, TypeScript, Tailwind CSS
    ├── tsconfig.json                             # Strict TypeScript config
    ├── next.config.ts                            # Next.js config (API proxy/env support)
    ├── postcss.config.mjs                        # Tailwind PostCSS setup
    ├── app/
    │   ├── layout.tsx                            # Root layout & typography
    │   ├── globals.css                           # Tailwind base styles
    │   └── page.tsx                              # Main desktop-first 2-column companion workspace
    ├── types/
    │   └── api.ts                                # Typed models synced with FastAPI schemas (no timestamps on cues/utterances)
    ├── lib/
    │   ├── api.ts                                # Typed fetch client for /api/health, /api/episodes, /api/analysis
    │   └── utf16.ts                              # UTF-16 span helpers aligned with backend provenance contract
    ├── components/
    │   ├── episode/
    │   │   ├── EpisodeUpload.tsx                 # SRT/VTT upload, encoding preview/confirm, editable metadata guess
    │   │   └── EpisodeList.tsx                   # Episode switcher + delete episode control
    │   ├── subtitles/
    │   │   ├── SubtitleReader.tsx                # Timestamp-free ordered utterance reader + empty/loading/error states
    │   │   └── UtteranceLine.tsx                 # Single utterance display, clickable tokens/line selection, safe text rendering
    │   └── analysis/
    │       └── AnalysisPanel.tsx                 # M1 placeholder + M0 mock analysis smoke view + backend health indicator
    └── tests/
        └── SubtitleReader.test.tsx               # test_subtitle_reader_no_timecode_pattern
```

---

## 3. Planned Dependencies & Environment Notes

### Backend (Python 3.15.2 detected)
Every added dependency and its reason:
- `fastapi` + `uvicorn[standard]`: REST API framework and ASGI server (`architecture.md` §3).
- `pydantic` + `pydantic-settings`: Request/response schema validation and `.env` configuration.
- `sqlalchemy`: SQLite 2.x ORM and persistence (`architecture.md` §3).
- `python-multipart`: Required by FastAPI for `.srt`/`.vtt` `UploadFile` handling.
- `charset-normalizer`: Fallback encoding detection for Shift_JIS/CP932/EUC-JP/ISO-2022-JP subtitles when BOM/UTF-8/UTF-16 fail (`architecture.md` §4.1).
- `pytest` + `httpx`: Backend test runner and FastAPI `TestClient` transport.
- `hypothesis`: Property-based testing for `test_offset_roundtrip_property` (`creation.md` M1).

### Frontend (Runtime Check Note)
- Planned stack: **Next.js (App Router) + React + TypeScript + Tailwind CSS** (`architecture.md` §3), plus **Vitest + React Testing Library** (or Deno test runner if Deno is used) for `test_subtitle_reader_no_timecode_pattern`.
- **Local environment observation:** `python3` (`3.15.2`) and `deno` (`2.9.8`, with TypeScript `6.0.3`) are installed, while `node` and `npm` were not found on `PATH`.
- Before installing frontend packages, please confirm whether you would like me to:
  1. Install `node` (e.g. via Homebrew) so Next.js + `tsc --noEmit` + Vitest run natively with `npm`, **or**
  2. Run the Next.js/TypeScript toolchain via `deno` (`deno install` / `deno check` / `deno task`), if you prefer not to install Node.js globally.

---

## 4. Verification Plan for M0 + M1

All 7 tests from `creation.md` §11 will exist and be verified before handoff:
1. `test_parser_stores_timestamps` (`backend/tests/test_subtitle_parser.py`)
2. `test_cue_api_no_timestamps` (`backend/tests/test_episodes_api.py`)
3. `test_subtitle_reader_no_timecode_pattern` (`frontend/tests/SubtitleReader.test.tsx`)
4. `test_offset_roundtrip_property` (`backend/tests/test_offset_provenance.py`)
5. `test_token_spans_align_in_display_text` (`backend/tests/test_offset_provenance.py`)
6. `test_utterance_assembly_and_offset_map` (`backend/tests/test_utterance_assembly.py`)
7. `test_delete_episode_removes_timestamps_and_text` (`backend/tests/test_episodes_api.py`)

Checks to run before handoff:
- `pytest` in `backend/`
- Frontend TypeScript typecheck (`tsc --noEmit` / `deno check`) and frontend test runner for `test_subtitle_reader_no_timecode_pattern`.
