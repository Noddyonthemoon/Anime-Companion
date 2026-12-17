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
