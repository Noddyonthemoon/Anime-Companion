import { readFile } from "node:fs/promises";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { test } from "vitest";
import { SubtitleReader } from "../components/subtitles/SubtitleReader";
import type { Utterance } from "../types/api";

function assert(condition: unknown, message: string): asserts condition {
  if (!condition) {
    throw new Error(message);
  }
}

function stripHtml(html: string): string {
  return html
    .replace(/<\/?(?:div|p|section|aside|h[1-6]|li|br)\b[^>]*>/gi, "\n")
    .replace(/<[^>]+>/g, "");
}

const SYNTHETIC_UTTERANCES: Utterance[] = [
  {
    id: "utt-1",
    episode_id: "ep-1",
    utterance_order: 0,
    cue_ids: ["cue-1", "cue-2"],
    text: "今日の天気は\n本当にいいな\nでも、仕方ないよね。",
    start_cue_id: "cue-1",
    end_cue_id: "cue-2",
    cue_offset_map: [
      {
        cue_id: "cue-1",
        utterance_start: 0,
        utterance_end: 13,
        cue_local_start: 0,
        cue_local_end: 13,
      },
      {
        cue_id: "cue-2",
        utterance_start: 14,
        utterance_end: 24,
        cue_local_start: 0,
        cue_local_end: 10,
      },
    ],
    assembly_strategy: "deterministic_v1",
    assembly_version: "v1",
    sequence_id: null,
    tokens: [
      {
        id: "tok-1",
        cue_id: "cue-1",
        utterance_id: "utt-1",
        token_order: 0,
        surface: "今日",
        lemma: "今日",
        reading: "きょう",
        pos: "名詞-普通名詞",
        conjugation: null,
        jlpt_level_estimate: "N5",
        jlpt_confidence: "medium",
        jlpt_sense_id: null,
        frequency_rank: 97,
        frequency_percentile: 99.98,
        dictionary_entry_id: "1579110",
        display_start_utf16: 0,
        display_end_utf16: 2,
        utterance_start_utf16: 0,
        utterance_end_utf16: 2,
        raw_span: { cue_id: "cue-1", raw_start_utf16: 8, raw_end_utf16: 10 },
        alignment: "ok",
      },
      {
        id: "tok-2",
        cue_id: "cue-2",
        utterance_id: "utt-1",
        token_order: 1,
        surface: "仕方ない",
        lemma: "仕方ない",
        reading: "しかたない",
        pos: "形容詞-一般",
        conjugation: "形容詞 / 終止形-一般",
        jlpt_level_estimate: "N2",
        jlpt_confidence: "medium",
        jlpt_sense_id: null,
        frequency_rank: 1126,
        frequency_percentile: 99.73,
        dictionary_entry_id: "1305440",
        display_start_utf16: 3,
        display_end_utf16: 7,
        utterance_start_utf16: 17,
        utterance_end_utf16: 21,
        raw_span: { cue_id: "cue-2", raw_start_utf16: 25, raw_end_utf16: 29 },
        alignment: "ok",
      },
    ],
    grammar_matches: [],
  },
  {
    id: "utt-2",
    episode_id: "ep-1",
    utterance_order: 1,
    cue_ids: ["cue-3"],
    text: "「synthetic_jp.srt」テスト用の台詞です！\n𠮷野家で😀食べよう。",
    start_cue_id: "cue-3",
    end_cue_id: "cue-3",
    cue_offset_map: [
      {
        cue_id: "cue-3",
        utterance_start: 0,
        utterance_end: 32,
        cue_local_start: 0,
        cue_local_end: 32,
      },
    ],
    assembly_strategy: "deterministic_v1",
    assembly_version: "v1",
    sequence_id: null,
    tokens: [],
    grammar_matches: [],
  },
];

test("test_subtitle_reader_no_timecode_pattern", async () => {
  // Confirm synthetic fixtures exist and contain raw timecodes that must NEVER appear in SubtitleReader
  const srtRaw = await readFile("../backend/tests/fixtures/synthetic_jp.srt", "utf-8");
  const vttRaw = await readFile("../backend/tests/fixtures/synthetic_jp.vtt", "utf-8");
  assert(srtRaw.includes("00:00:01,000"), "Expected synthetic_jp.srt fixture to contain timecodes");
  assert(vttRaw.includes("00:00:01.000"), "Expected synthetic_jp.vtt fixture to contain timecodes");

  const html = renderToStaticMarkup(
    <SubtitleReader
      episodeId="ep-1"
      episodeTitle="Synthetic Episode"
      utterances={SYNTHETIC_UTTERANCES}
      isLoading={false}
      error={null}
      selectedSelection={null}
      onSelect={() => {}}
    />
  );

  const visibleText = stripHtml(html);
  const canonicalText = stripHtml(html.replace(/<rt\b[^>]*>[\s\S]*?<\/rt>/gi, ""));
  const lines = visibleText
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean);

  for (const line of lines) {
    assert(
      !/^\d{1,2}:\d{2}/.test(line),
      `Timecode prefix pattern leaked into rendered subtitle text: ${line}`
    );
    assert(
      !/\b\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d{3})?\b/.test(line),
      `Embedded timecode pattern leaked into rendered subtitle text: ${line}`
    );
  }

  assert(canonicalText.includes("今日の天気は"), "Expected subtitle text to render");
  assert(canonicalText.includes("仕方ない"), "Expected token text to render");
  assert(visibleText.includes("2 cues"), "Expected multi-cue indicator without timestamps");
  assert(!visibleText.includes("start_ms"), "Internal timestamp field name leaked");
  assert(!visibleText.includes("end_ms"), "Internal timestamp field name leaked");
});
