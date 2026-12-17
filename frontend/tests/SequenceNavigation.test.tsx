import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, test } from "vitest";
import { SubtitleReader } from "../components/subtitles/SubtitleReader";
import { DEFAULT_USER_SETTINGS } from "../lib/difficulty";
import type { SequenceContext, Utterance } from "../types/api";

const UTTERANCES: Utterance[] = [
  {
    id: "utt-1",
    episode_id: "ep-1",
    utterance_order: 0,
    cue_ids: ["cue-1"],
    text: "おはよう。",
    start_cue_id: "cue-1",
    end_cue_id: "cue-1",
    cue_offset_map: [
      {
        cue_id: "cue-1",
        utterance_start: 0,
        utterance_end: 5,
        cue_local_start: 0,
        cue_local_end: 5,
      },
    ],
    assembly_strategy: "deterministic_v1",
    assembly_version: "v1",
    sequence_id: "seq-1",
    tokens: [],
    grammar_matches: [],
  },
  {
    id: "utt-2",
    episode_id: "ep-1",
    utterance_order: 1,
    cue_ids: ["cue-2"],
    text: "今日は寒いですね。",
    start_cue_id: "cue-2",
    end_cue_id: "cue-2",
    cue_offset_map: [
      {
        cue_id: "cue-2",
        utterance_start: 0,
        utterance_end: 9,
        cue_local_start: 0,
        cue_local_end: 9,
      },
    ],
    assembly_strategy: "deterministic_v1",
    assembly_version: "v1",
    sequence_id: "seq-2",
    tokens: [],
    grammar_matches: [],
  },
];

const SEQUENCES: SequenceContext[] = [
  {
    sequence_id: "seq-1",
    sequence_order: 0,
    utterance_ids: ["utt-1"],
    summary: "Brief morning greeting.",
    topic: "Greeting",
    participants: null,
    speaker_attribution: "unavailable",
    turn_order: ["turn_1"],
    setting: { value: null, evidence: "not available from subtitles" },
    tone: ["conversational"],
    register: "casual",
    emotional_progression: ["greeting"],
    inferences: [
      {
        claim: "Casual morning greeting.",
        confidence: "low",
        evidence_utterance_ids: ["utt-1"],
      },
    ],
    unknowns: ["speaker identities"],
    confidence: "low",
    prompt_version: "seq_prompt_v1",
    schema_version: "seq_schema_v1",
    segmentation_version: "seg_v1",
    segmentation_hash: "abc123",
    is_manual_override: false,
  },
  {
    sequence_id: "seq-2",
    sequence_order: 1,
    utterance_ids: ["utt-2"],
    summary: "Commenting on today's cold weather.",
    topic: "Weather remark",
    participants: null,
    speaker_attribution: "unavailable",
    turn_order: ["turn_1"],
    setting: { value: null, evidence: "not available from subtitles" },
    tone: ["reflective"],
    register: "polite",
    emotional_progression: ["observation"],
    inferences: [
      {
        claim: "Polite weather observation.",
        confidence: "low",
        evidence_utterance_ids: ["utt-2"],
      },
    ],
    unknowns: ["speaker identities"],
    confidence: "low",
    prompt_version: "seq_prompt_v1",
    schema_version: "seq_schema_v1",
    segmentation_version: "seg_v1",
    segmentation_hash: "abc123",
    is_manual_override: false,
  },
];

test("test_sequence_navigation_and_subtle_grouping_no_timecodes", () => {
  const html = renderToStaticMarkup(
    <SubtitleReader
      episodeId="ep-1"
      episodeTitle="Test Episode"
      utterances={UTTERANCES}
      sequences={SEQUENCES}
      sequenceStatus="ready"
      activeSequenceIndex={0}
      isLoading={false}
      error={null}
      selectedSelection={null}
      settings={DEFAULT_USER_SETTINGS}
      onSelectSequence={() => {}}
      onSelect={() => {}}
    />
  );

  expect(html).toContain("Sequence 1 of 2 · Brief morning greeting.");
  expect(html).toContain('aria-label="Previous sequence"');
  expect(html).toContain('aria-label="Next sequence"');
  expect(html).toContain('data-sequence-id="seq-1"');
  expect(html).toContain('data-sequence-id="seq-2"');
  expect(html).toContain("Sequence 1 · Greeting");
  expect(html).toContain("Sequence 2 · Weather remark");
  expect(html).not.toMatch(/\b\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d{3})?\b/);
});

test("test_pending_or_skipped_sequence_shows_generate_button", () => {
  const html = renderToStaticMarkup(
    <SubtitleReader
      episodeId="ep-1"
      episodeTitle="Legacy M2 Episode"
      utterances={UTTERANCES}
      sequences={[]}
      sequenceStatus="pending"
      isLoading={false}
      error={null}
      selectedSelection={null}
      settings={DEFAULT_USER_SETTINGS}
      onGenerateSequenceContext={() => {}}
      onSelect={() => {}}
    />
  );

  expect(html).toContain("Generate sequence context");
  expect(html).toContain("おはよう。");
  expect(html).toContain("今日は寒いですね。");
});

test("test_failed_sequence_shows_recoverable_error_and_retry_keeps_reading_usable", () => {
  const html = renderToStaticMarkup(
    <SubtitleReader
      episodeId="ep-1"
      episodeTitle="Failed Segmentation Episode"
      utterances={UTTERANCES}
      sequences={[]}
      sequenceStatus="failed"
      sequenceError="Gemini API temporarily unavailable or timed out (HTTP 504)."
      isLoading={false}
      error={null}
      selectedSelection={null}
      settings={DEFAULT_USER_SETTINGS}
      onGenerateSequenceContext={() => {}}
      onSelect={() => {}}
    />
  );

  expect(html).toContain("Retry sequence context");
  expect(html).toContain("HTTP 504");
  expect(html).toContain("おはよう。");
  expect(html).toContain("今日は寒いですね。");
});
