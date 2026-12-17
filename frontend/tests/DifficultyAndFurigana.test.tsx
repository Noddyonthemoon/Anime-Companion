import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, test } from "vitest";
import { AnalysisPanel } from "../components/analysis/AnalysisPanel";
import { SubtitleReader } from "../components/subtitles/SubtitleReader";
import {
  DEFAULT_USER_SETTINGS,
  getTokenDisplayAnnotation,
  isTokenCommonInSpeech,
} from "../lib/difficulty";
import type { TokenSpan, UserSettings, Utterance } from "../types/api";

function makeToken(overrides: Partial<TokenSpan>): TokenSpan {
  return {
    id: "tok-1",
    cue_id: "cue-1",
    utterance_id: "utt-1",
    token_order: 0,
    surface: "仕方ない",
    lemma: "仕方ない",
    reading: "しかたない",
    pos: "形容詞-一般",
    conjugation: null,
    jlpt_level_estimate: "N2",
    jlpt_confidence: "medium",
    jlpt_sense_id: null,
    frequency_rank: 1126,
    frequency_percentile: 99.73,
    dictionary_entry_id: "1305440",
    display_start_utf16: 0,
    display_end_utf16: 4,
    utterance_start_utf16: 0,
    utterance_end_utf16: 4,
    raw_span: { cue_id: "cue-1", raw_start_utf16: 0, raw_end_utf16: 4 },
    alignment: "ok",
    ...overrides,
  };
}

function makeUtterance(tokens: TokenSpan[], text: string): Utterance {
  return {
    id: "utt-1",
    episode_id: "ep-1",
    utterance_order: 0,
    cue_ids: ["cue-1"],
    text,
    start_cue_id: "cue-1",
    end_cue_id: "cue-1",
    cue_offset_map: [
      {
        cue_id: "cue-1",
        utterance_start: 0,
        utterance_end: text.length,
        cue_local_start: 0,
        cue_local_end: text.length,
      },
    ],
    assembly_strategy: "deterministic_v1",
    assembly_version: "v1",
    sequence_id: null,
    tokens,
    grammar_matches: [
      {
        pattern_id: "n5_te_iru",
        pattern: "〜ている",
        matched_text: "ている",
        function: "progressive action or resultant state",
        level_estimate: "N5",
        confidence: "low",
        utterance_start_utf16: 0,
        utterance_end_utf16: 0,
      },
    ],
  };
}

test("test_common_in_speech_suppression", () => {
  const n2CommonToken = makeToken({
    surface: "仕方ない",
    jlpt_level_estimate: "N2",
    frequency_rank: 1126,
  });
  const settings: UserSettings = {
    ...DEFAULT_USER_SETTINGS,
    jlpt_level: "N3",
    frequency_suppress_threshold: 2000,
  };

  const ann = getTokenDisplayAnnotation(n2CommonToken, settings);
  expect(ann.category).toBe("common_in_speech");
  expect(ann.isColourFlagged).toBe(false);
  expect(ann.isCommonInSpeech).toBe(true);
  expect(ann.badgeText).toBe("common");
  expect(ann.ariaLabel).toContain("common in speech");
  expect(ann.className).not.toContain("amber");
  expect(ann.className).not.toContain("rose");
});

test("test_above_level_flagged", () => {
  const settings: UserSettings = {
    ...DEFAULT_USER_SETTINGS,
    jlpt_level: "N3",
    frequency_suppress_threshold: 2000,
    show_all_annotations: false,
  };

  const n2Rare = makeToken({
    id: "tok-n2",
    surface: "曖昧",
    reading: "あいまい",
    jlpt_level_estimate: "N2",
    frequency_rank: 8500,
  });
  const n1Rare = makeToken({
    id: "tok-n1",
    surface: "躊躇",
    reading: "ちゅうちょ",
    jlpt_level_estimate: "N1",
    frequency_rank: 12000,
  });
  const n4Known = makeToken({
    id: "tok-n4",
    surface: "天気",
    reading: "てんき",
    jlpt_level_estimate: "N4",
    frequency_rank: 500,
  });
  const unclassified = makeToken({
    id: "tok-unk",
    surface: "未知語",
    reading: "みちご",
    jlpt_level_estimate: "unclassified",
    jlpt_confidence: null,
    frequency_rank: null,
  });

  const n2Ann = getTokenDisplayAnnotation(n2Rare, settings);
  expect(n2Ann.category).toBe("one_above");
  expect(n2Ann.isColourFlagged).toBe(true);
  expect(n2Ann.className).toContain("amber");

  const n1Ann = getTokenDisplayAnnotation(n1Rare, settings);
  expect(n1Ann.category).toBe("two_plus_above");
  expect(n1Ann.isColourFlagged).toBe(true);
  expect(n1Ann.className).toContain("rose");

  const n4Ann = getTokenDisplayAnnotation(n4Known, settings);
  expect(n4Ann.category).toBe("suppressed");
  expect(n4Ann.isColourFlagged).toBe(false);

  const n4ShowAll = getTokenDisplayAnnotation(n4Known, {
    ...settings,
    show_all_annotations: true,
  });
  expect(n4ShowAll.category).toBe("at_or_below");
  expect(n4ShowAll.badgeText).toBe("N4");

  const unkAnn = getTokenDisplayAnnotation(unclassified, settings);
  expect(unkAnn.category).toBe("unclassified");
  expect(unkAnn.isColourFlagged).toBe(false);
  expect(unkAnn.className).toContain("border-dotted");
});

test("test_furigana_no_generation", () => {
  const token = makeToken({
    surface: "仕方ない",
    reading: "しかたない",
    display_start_utf16: 0,
    display_end_utf16: 4,
    utterance_start_utf16: 0,
    utterance_end_utf16: 4,
  });
  const utterance = makeUtterance([token], "仕方ない");

  const originalFetch = globalThis.fetch;
  let fetchCalled = 0;
  globalThis.fetch = (() => {
    fetchCalled += 1;
    return Promise.reject(new Error("Should not call fetch when rendering furigana"));
  }) as typeof fetch;

  try {
    const htmlOn = renderToStaticMarkup(
      <SubtitleReader
        episodeId="ep-1"
        episodeTitle="Test"
        utterances={[utterance]}
        isLoading={false}
        error={null}
        selectedSelection={null}
        settings={{ ...DEFAULT_USER_SETTINGS, furigana_enabled: true }}
        onUpdateSettings={() => {}}
        onSelect={() => {}}
      />
    );
    const htmlOff = renderToStaticMarkup(
      <SubtitleReader
        episodeId="ep-1"
        episodeTitle="Test"
        utterances={[utterance]}
        isLoading={false}
        error={null}
        selectedSelection={null}
        settings={{ ...DEFAULT_USER_SETTINGS, furigana_enabled: false }}
        onUpdateSettings={() => {}}
        onSelect={() => {}}
      />
    );

    expect(htmlOn).toContain("<ruby>仕方ない<rt");
    expect(htmlOn).toContain("しかたない</rt></ruby>");
    expect(htmlOff).not.toContain("<ruby>");
    expect(htmlOff).not.toContain("<rt");
    expect(htmlOff).toContain("仕方ない");
    expect(fetchCalled).toBe(0);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("test_accessibility_aria_labels_and_legend", () => {
  const token = makeToken({
    surface: "躊躇",
    reading: "ちゅうちょ",
    jlpt_level_estimate: "N1",
    frequency_rank: 15000,
    display_start_utf16: 0,
    display_end_utf16: 2,
    utterance_start_utf16: 0,
    utterance_end_utf16: 2,
  });
  const utterance = makeUtterance([token], "躊躇");

  const html = renderToStaticMarkup(
    <SubtitleReader
      episodeId="ep-1"
      episodeTitle="Test"
      utterances={[utterance]}
      isLoading={false}
      error={null}
      selectedSelection={null}
      settings={{ ...DEFAULT_USER_SETTINGS, jlpt_level: "N3" }}
      onUpdateSettings={() => {}}
      onSelect={() => {}}
    />
  );

  expect(html).toContain('aria-label="Difficulty and annotation legend"');
  expect(html).toContain("Grammar scale:");
  expect(html).toContain("pattern · low confidence");
  expect(html).toContain('aria-label="N1 vocabulary, 2+ levels above N3: 躊躇, reading ちゅうちょ"');
  expect(html).toContain("N5 · low");
});

test("test_below_level_frequent_suppressed", () => {
  const settings: UserSettings = {
    ...DEFAULT_USER_SETTINGS,
    jlpt_level: "N2",
    frequency_suppress_threshold: 2000,
    show_all_annotations: false,
  };

  // Below-level (N5) and high-frequency (rank 235 <= 2000) word must be suppressed, NOT common
  const belowLevelFrequent = makeToken({
    id: "tok-kotoba",
    surface: "言葉",
    lemma: "言葉",
    reading: "ことば",
    jlpt_level_estimate: "N5",
    frequency_rank: 235,
    display_start_utf16: 0,
    display_end_utf16: 2,
    utterance_start_utf16: 0,
    utterance_end_utf16: 2,
  });

  const ann = getTokenDisplayAnnotation(belowLevelFrequent, settings);
  expect(ann.category).toBe("suppressed");
  expect(ann.isCommonInSpeech).toBe(false);
  expect(ann.isColourFlagged).toBe(false);
  expect(ann.badgeText).toBeNull();
  expect(ann.ariaLabel).not.toContain("common in speech");
  expect(isTokenCommonInSpeech(belowLevelFrequent, settings)).toBe(false);

  // Unclassified high-frequency word must also NOT be tagged "common in speech"
  const unclassifiedFrequent = makeToken({
    id: "tok-part",
    surface: "を",
    lemma: "を",
    reading: "を",
    jlpt_level_estimate: "unclassified",
    jlpt_confidence: null,
    frequency_rank: 4,
  });
  const unkAnn = getTokenDisplayAnnotation(unclassifiedFrequent, settings);
  expect(unkAnn.category).toBe("unclassified");
  expect(unkAnn.isCommonInSpeech).toBe(false);
  expect(unkAnn.ariaLabel).not.toContain("common in speech");

  const utterance = makeUtterance([belowLevelFrequent], "言葉");
  const readerHtml = renderToStaticMarkup(
    <SubtitleReader
      episodeId="ep-1"
      episodeTitle="Test"
      utterances={[utterance]}
      isLoading={false}
      error={null}
      selectedSelection={null}
      settings={settings}
      onUpdateSettings={() => {}}
      onSelect={() => {}}
    />
  );
  expect(readerHtml).toContain('data-difficulty-category="suppressed"');
  expect(readerHtml).not.toContain(">common<");

  const panelHtml = renderToStaticMarkup(
    <AnalysisPanel
      health={null}
      learnerLevel="N2"
      frequencyThreshold={2000}
      selection={{
        episodeId: "ep-1",
        utterance,
        selectionType: "word",
        selectedText: "言葉",
        startOffsetUtf16: 0,
        endOffsetUtf16: 2,
        token: belowLevelFrequent,
      }}
      analysis={null}
      isLoading={false}
      error={null}
      onRunSmokeAnalysis={() => {}}
    />
  );
  expect(panelHtml).not.toContain("common in speech");
});
