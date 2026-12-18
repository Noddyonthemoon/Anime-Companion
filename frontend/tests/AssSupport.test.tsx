import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, test } from "vitest";
import { SubtitleReader } from "../components/subtitles/SubtitleReader";
import { DEFAULT_USER_SETTINGS } from "../lib/difficulty";
import type { Utterance } from "../types/api";

const ASS_UTTERANCES: Utterance[] = [
  {
    id: "u-1",
    episode_id: "ep-ass",
    utterance_order: 0,
    cue_ids: ["c-1"],
    text: "♬「青い空の下で」",
    start_cue_id: "c-1",
    end_cue_id: "c-1",
    cue_offset_map: [
      { cue_id: "c-1", utterance_start: 0, utterance_end: 10, cue_local_start: 0, cue_local_end: 10 },
    ],
    assembly_strategy: "deterministic_ass_v1",
    assembly_version: "ass_v1",
    sequence_id: null,
    cue_type: "song_lyrics",
    learner_text: "「青い空の下で」",
    speaker_name: null,
    speaker_cluster: "cluster_1",
    speaker_attribution: "unavailable",
    is_offscreen: false,
    tokens: [],
    grammar_matches: [],
  },
  {
    id: "u-2",
    episode_id: "ep-ass",
    utterance_order: 1,
    cue_ids: ["c-2"],
    text: "（ミナ）おはよう。",
    start_cue_id: "c-2",
    end_cue_id: "c-2",
    cue_offset_map: [
      { cue_id: "c-2", utterance_start: 0, utterance_end: 9, cue_local_start: 0, cue_local_end: 9 },
    ],
    assembly_strategy: "deterministic_ass_v1",
    assembly_version: "ass_v1",
    sequence_id: null,
    cue_type: "dialogue",
    learner_text: "おはよう。",
    speaker_name: "ミナ",
    speaker_cluster: null,
    speaker_attribution: "explicit",
    is_offscreen: true,
    tokens: [],
    grammar_matches: [],
  },
];

test("renders ASS cue-type badges, offscreen, explicit speaker, cluster hint, and filter toggle", () => {
  const html = renderToStaticMarkup(
    <SubtitleReader
      episodeId="ep-ass"
      episodeTitle="ASS Test"
      utterances={ASS_UTTERANCES}
      isLoading={false}
      error={null}
      selectedSelection={null}
      settings={DEFAULT_USER_SETTINGS}
      onUpdateSettings={() => {}}
      onSelect={() => {}}
    />
  );

  expect(html).toContain("Lyrics");
  expect(html).toContain("cluster 1");
  expect(html).toContain("Off-screen");
  expect(html).toContain("ミナ");
  expect(html).toContain("Hide non-dialogue");
  expect(html).toContain('data-speaker-attribution="explicit"');
  expect(html).toContain('data-speaker-attribution="cluster"');
});
