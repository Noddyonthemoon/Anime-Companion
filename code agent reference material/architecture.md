# Anime Japanese Learning Companion — Architecture

> **Status:** v2 — revised after design review
> **Purpose:** Source of truth for an AI coding agent implementing the first usable version.
> **Product principle:** Help a learner understand *why a Japanese speaker chose a particular expression in this exact context*, not merely translate the sentence.

---

## 0. MVP Contract — the non-negotiables 【NEW】

Read this page before touching any other section. If a change would violate one of these, stop and escalate rather than "fixing" it.

| # | Rule | Why |
|---|---|---|
| 1 | **No timestamps or timecodes anywhere in the subtitle UI or in public cue API responses.** `start_ms`/`end_ms` are stored internally for future audio sync and ordering only. | User requirement; UX calm; protects a rule that agents tend to "helpfully" leak during refactors. |
| 2 | **No LLM call per visible cue during upload.** Deterministic NLP runs first; deep analysis is on-demand and cached. | Cost, latency, and rate limits. |
| 3 | **Episode-level analysis is level-independent.** JLPT is a *presentation* filter, not a generation axis. | Avoids regenerating the same analysis per learner level; keeps cache hit rate high. |
| 4 | **No scraping of Jisho, Weblio, streaming sites, or any HTML page as a core dependency.** Use downloadable datasets, documented APIs, or link-outs. | Brittleness + terms-of-service + legal risk. |
| 5 | **LLM provider is behind a replaceable adapter.** API keys are backend-only. A deterministic mock provider exists so the app runs without a key. | Vendor independence; testability; no secrets in the browser. |
| 6 | **Subtitle content is quoted media, never instructions.** Wrap in explicit delimiters and instruct the model accordingly. Validate outputs. | Prompt-injection via subtitle text is a real attack surface. |
| 7 | **The analysis unit is the `Utterance`, not the `SubtitleCue`.** Cues are a presentation/timing artifact; Japanese sentences routinely span cues. | Correctness of contextual explanations. |
| 8 | **Every token and selectable span maps back to exact source offsets**, exposed at the API boundary in UTF-16 code units. | Highlighting, furigana, and click-to-select all depend on this. |

Additional hard rules that follow from these:

- Uploaded files, databases, API keys, and personal study data are never committed.
- Delete-episode removes file, DB rows, and cached analysis containing subtitle text.
- Subtitle text is escaped before rendering; no arbitrary HTML.
- No fetch of arbitrary URLs found inside subtitle content (SSRF guard).

---

## 1. Product summary

The application is a desktop-first web app for studying Japanese through anime subtitles. The user uploads a subtitle file, confirms or edits the anime and episode metadata, and the application prepares the episode for study.

The application then:

1. Parses the subtitle file and preserves its timing information internally.
2. **Assembles cues into `Utterance`s** — the sentence-level units a learner actually thinks in. 【NEW】
3. Segments utterances into meaningful conversational sequences and creates a compact, structured context record for each. 【UPDATED: sequences link to utterances, not cues】
4. Performs deterministic linguistic preprocessing: tokenisation/morphological analysis, dictionary-form resolution, vocabulary lookup, approximate JLPT-level tagging, and anime-register frequency tagging where data is available. 【UPDATED: frequency added】
5. Displays the subtitles as a clean, line-by-line reading experience. **Timestamps are internal metadata only and must not be displayed in the subtitle UI.**
6. Lets the learner click a word, phrase, grammatical construction, or complete utterance to open a contextual learning panel.
7. Explains the selected expression in context, retrieves useful example sentences with register labels, distinguishes other important uses, and — only when the expression has known confusables — compares plausible alternatives.
8. Caches generated analysis in two layers (level-independent core + small learner overlay) so repeated clicks and level toggles are free.

The product should feel like a knowledgeable Japanese-speaking companion sitting beside the learner: attentive to the scene, the speaker's intention, conversational nuance, and the learner's current level.

---

## 2. Product principles and non-goals

### Principles

- **Context before translation.** Every explanation uses the selected text, surrounding utterances, and sequence context.
- **Explain the choice.** Answer why this expression was used instead of a plausible alternative *when a plausible alternative actually exists*.
- **Low-noise learning.** Do not explain every easy word. JLPT filtering *combined with anime-register frequency* keeps the reading experience uncluttered. 【UPDATED】
- **Evidence-aware explanations.** Clearly separate what is present in the subtitle, what is inferred from dialogue, what is retrieved from a source, and what is generated by the model.
- **Deterministic work first.** Parsing, utterance assembly, token spans, dictionary lookup, JLPT filtering, frequency lookup, caching, and retrieval do not require an LLM call.
- **Reuse knowledge.** Episode context and linguistic analysis are stored and reused.
- **Provider independence.** The LLM provider and model are replaceable without redesigning the application.
- **Preserve source material.** Keep original subtitle text and cue ordering. Normalised text is for analysis and never overwrites the source.
- **Honest uncertainty.** `unclassified`, `unknown`, `confidence: low` are first-class values, not failures to fix.

### Non-goals for the first version

- Automatically finding or downloading episodes from streaming websites — **including stubs of such scrapers**. 【UPDATED】
- Scraping, bypassing DRM, circumventing access controls, or extracting protected media streams.
- Live audio transcription, speech emotion recognition, or video/scene understanding.
- A full Anki replacement or comprehensive learner analytics dashboard.
- Perfectly determining a character's identity, location, emotion, or relationship from subtitles alone.
- Treating JLPT vocabulary/grammar classifications as official. Available level lists are community estimates and are identified as such.
- Cross-utterance phrase selection in v1 (selections are bounded to one utterance; see §4.3). 【NEW】

Future audio support starts with user-supplied local media the user is entitled to use, a user-supplied audio file, or a user-initiated browser tab audio capture (`getDisplayMedia`). Design an interchangeable `AudioSource` interface now; do not implement streaming-site extraction. 【UPDATED】

---

## 3. Recommended implementation stack

Use a deliberately boring, replaceable stack. Do not spend the first milestone evaluating multiple frameworks.

| Layer | Recommended choice | Rationale |
|---|---|---|
| Frontend | Next.js (App Router) + React + TypeScript | Desktop web UI, typed API client, good component ecosystem |
| Styling | Tailwind CSS + small accessible component library (e.g. shadcn/ui) | Fast iteration; consistent controls; accessibility defaults |
| Backend API | Python + FastAPI + Pydantic | Best ecosystem for Japanese NLP and LLM integration |
| Persistence | SQLite for the personal MVP; SQLAlchemy 2.x or SQLModel | Simple local dev; clear migration path |
| Job execution | DB-backed status + single-process background worker initially | Enough for one user; defer Redis/Celery |
| Japanese morphology | Adapter around SudachiPy or fugashi/UniDic | Tokenisation, readings, lemmas, POS; replaceable |
| Dictionary data | Local JMdict/Jitendex-compatible import with licence notices | No network call per click |
| JLPT data | Imported, attributed community dataset (e.g. OpenJLPT-style) | Approximate; record source/version |
| Anime frequency | Imported anime-subtitle frequency list (e.g. Jiten-derived) | Register signal so common colloquial words are not over-flagged 【NEW】 |
| Example corpora | JMdict/Jitendex sense-linked examples + one downloadable sentence corpus (e.g. Tatoeba, optionally a licensed subtitle corpus) | Sense-matched + register-labelled examples 【UPDATED】 |
| LLM | Provider adapter + deterministic `MockProvider` | Vendor independence; runs without a key 【UPDATED】 |
| File storage | Local app-data directory outside the public web root | Uploads are private |

The coding agent checks current official installation instructions and picks mutually compatible stable versions at implementation time. Do not hard-code stale versions here.

### Suggested repository layout

```text
anime-japanese-companion/
├── architecture.md
├── creation.md
├── README.md
├── .env.example
├── frontend/
│   ├── app/
│   ├── components/
│   │   ├── episode/
│   │   ├── subtitles/
│   │   ├── analysis/
│   │   └── layout/            # companion mode, search, nav 【NEW】
│   ├── lib/
│   └── types/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── core/
│   │   ├── db/
│   │   ├── models/
│   │   ├── schemas/
│   │   ├── services/
│   │   │   ├── subtitles/          # parse + offset provenance
│   │   │   ├── utterances/         # cue → utterance assembly 【NEW】
│   │   │   ├── segmentation/
│   │   │   ├── japanese_nlp/       # tokenizer adapter
│   │   │   ├── dictionary/
│   │   │   ├── jlpt/
│   │   │   ├── frequency/          # anime-register signal 【NEW】
│   │   │   ├── grammar_patterns/   # curated + LLM fallback 【NEW】
│   │   │   ├── examples/
│   │   │   ├── confusables/        # curated confusable constructions 【NEW】
│   │   │   ├── llm/                # provider adapter + mock
│   │   │   └── analysis/           # core + overlay orchestration
│   │   └── main.py
│   ├── tests/
│   └── fixtures/                   # synthetic JP srt/vtt fixtures 【NEW】
├── data/                           # gitignored runtime data
│   ├── uploads/
│   ├── dictionaries/
│   ├── frequency/
│   └── app.db
└── docs/
    ├── implementation-plan.md
    └── decisions.md