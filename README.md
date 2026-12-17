# Anime Japanese Learning Companion

A desktop-first web application for studying Japanese through anime subtitles. Upload `.srt` or `.vtt` subtitle files, read clean utterance-grouped lines **without timestamp clutter**, and inspect expressions in context.

> **Current status:** Milestone 0 & Milestone 1 complete.  
> **Deployment model:** Single-user, local-only personal tool (no multi-tenant auth).

---

## Architecture Highlights (M0 & M1)

- **No timestamps in public reading payloads or UI:** `start_ms` / `end_ms` are stored internally in SQLite on `SubtitleCue` for cue ordering and future audio sync, and excluded from `/api/episodes/{id}/utterances`, `/api/utterances/{id}`, and the subtitle reader UI.
- **Lossless UTF-16 offset provenance:** `raw_to_display` (`v1`) strips SRT/VTT/ASS markup and normalizes line endings while preserving full-width/half-width variants, emoji, supplementary-plane characters, and ZWJ sequences, with a bidirectional UTF-16 segment map.
- **Deterministic utterance assembly (`deterministic_v1`):** Groups consecutive cues when `gap < 500 ms`, no sentence-final punctuation, and `cue_count <= 3`, emitting a UTF-16 `cue_offset_map`.
- **No external API key required:** Defaults to `LLM_PROVIDER=mock` in `.env.example`, returning schema-valid deterministic mock responses from `POST /api/analysis`.
- **Private storage:** Uploaded subtitle files live in `data/uploads/` outside any public static folder and are purged together with DB rows and cached analyses on `DELETE /api/episodes/{id}`.

---

## Prerequisites (macOS)

- **Python 3.11+** (verified with Python 3.15.2)
- **Node.js 20+ & npm** (verified with Node.js 26.x)

> **Future native NLP note (Milestone 2+):** Milestone 1 uses a zero-dependency deterministic span tokenizer (`M1BasicTokenizer`) behind `TokenizerAdapter`. Milestone 2 will add SudachiPy (`sudachipy` + `sudachidict_core`) or fugashi/UniDic.

---

## Setup & Run Instructions (macOS)

### 1. Configure Environment

```bash
cp .env.example .env
```

`.env.example` uses `LLM_PROVIDER=mock` and stores runtime data in `data/` (gitignored).

### 2. Backend Setup & Run (FastAPI + SQLite)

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

### 3. Frontend Setup & Run (Next.js + TypeScript)

```bash
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:3000`.

---

## Running Tests & Checks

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

- `LLM_PROVIDER`: `mock` (default)
- `LLM_MODEL`: `mock-companion-v1`
- `DATABASE_URL`: `sqlite:///../data/app.db`
- `UPLOAD_DIR`: `../data/uploads`
- `MAX_UPLOAD_BYTES`: `5242880` (5 MiB)
- `UTTERANCE_MAX_GAP_MS`: `500`
- `UTTERANCE_MAX_CUES`: `3`
- `NEXT_PUBLIC_API_BASE_URL`: `http://127.0.0.1:8000`
