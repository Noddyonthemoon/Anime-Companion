# Anime Japanese Learning Companion

A desktop-first web application for studying Japanese through anime subtitles. Upload `.srt` or `.vtt` subtitle files, read clean utterance-grouped lines **without timestamp clutter**, inspect local JMdict definitions and JLPT/anime-frequency tags, and request two-tier contextual explanations.

> **Current status:** Milestones 0–4 complete.  
> **Deployment model:** Single-user, single-process local personal tool (no multi-tenant auth).

---

## Architecture Highlights (M0–M4)

- **No timestamps in public reading payloads or UI:** `start_ms` / `end_ms` are stored internally in SQLite on `SubtitleCue` for cue ordering, utterance/sequence grouping, and future audio sync, and excluded from `/api/episodes/{id}/utterances`, `/api/utterances/{id}`, `/api/episodes/{id}/contexts`, and the subtitle reader UI.
- **Lossless UTF-16 offset provenance:** `raw_to_display` (`v1`) strips SRT/VTT/ASS markup and normalizes line endings while preserving full-width/half-width variants, emoji, supplementary-plane characters, and ZWJ sequences, with a bidirectional UTF-16 segment map.
- **Deterministic Japanese NLP & Local Dictionary (M2):** `SudachiTokenizerAdapter` (`SplitMode.C`), OpenJLPT lemma-level JLPT tagging (`N5`–`N1` or `unclassified`), Jiten anime-register frequency ranking (`"common in speech"` suppression for above-level frequent items), curated grammar pattern detection (`confidence="low"`), and local JMdict lookup (`/api/dictionary/lookup`).
- **Hybrid Sequence Segmentation (M3):** Deterministic temporal/punctuation base grouping + bounded LLM merge/relabel review, versioned `segmentation_hash`, batched `SequenceContext` generation, `"skip sequence context"` mode, and manual boundary adjustment.
- **Two-Tier Analysis & Core/Overlay Cache Split (M4):**
  - `quick` and `deep` tiers cached separately under an explicit level-independent core key (including `actual_model`).
  - `LearnerOverlay` is computed deterministically from cached core + JLPT/frequency/known-vocab without re-calling the LLM on level toggles.
  - `why_not_alternatives` is gated by a curated `ConfusableEntry` table.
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
     - **Zero-LLM upload by default:** `POST /api/episodes` runs deterministic parsing, utterance assembly, and M2 NLP only (`sequence_status="pending"` or `"skipped"`), returning immediately with zero Gemini calls. Sequence context generation is explicitly user-triggered via `"Generate sequence context"` (`POST /api/episodes/{id}/segment`) with small Gemini batches (`batch_size=4`, `ThinkingLevel.LOW`) and bounded 503/504 retries (max 2 attempts).
     - Never calls Gemini on upload for per-cue analysis, display toggles, JLPT filtering, furigana, scrolling, or `"Show all annotations"`.
     - Coalesces concurrent duplicate selections into one job and caps concurrency (`ANALYSIS_MAX_CONCURRENCY=2`).
     - Backs off on transient `429`/`503`/timeouts (honouring `Retry-After`), falls back once across `GEMINI_FALLBACK_MODELS` on `404` or exhausted `429`, and places exhausted models into an **in-process cooldown** (until midnight Pacific for daily quota `429`, or `GEMINI_RPM_COOLDOWN_SECONDS` for repeated RPM `429`s; single-process deployment assumption).
     - Keeps the subtitle reading view and local JMdict dictionary usable even if quota is exhausted or the key is invalid.

3. **Gemini Free-Tier Privacy Notice:**
   - On the **Gemini API free tier**, Google may use prompts and responses to improve its products, and human reviewers may read them.
   - This app sends only the selected utterance, up to 2 neighbouring utterances, the compact sequence summary, top 3 dictionary senses, and learner-level metadata. Never place API keys, personal secrets, or sensitive PII in subtitle files or prompts.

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
- `GEMINI_MODEL`: `gemini-3.8-flash` (default)
- `GEMINI_FALLBACK_MODELS`: optional comma-separated fallback list (e.g. `gemini-3.6-flash,gemini-3.5-flash-lite`)
- `GEMINI_TIMEOUT_MS`: `30000`
- `GEMINI_RPM_COOLDOWN_SECONDS`: `60`
- `ANALYSIS_MAX_CONCURRENCY`: `2`
- `ANALYSIS_MAX_PROMPT_TOKENS`: `2400`
- `DATABASE_URL`: `sqlite:///../data/app.db`
- `UPLOAD_DIR`: `../data/uploads`
- `MAX_UPLOAD_BYTES`: `5242880` (5 MiB)
- `UTTERANCE_MAX_GAP_MS`: `500`
- `UTTERANCE_MAX_CUES`: `3`
- `NEXT_PUBLIC_API_BASE_URL`: `http://127.0.0.1:8000`
