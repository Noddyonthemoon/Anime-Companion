import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, test } from "vitest";
import { AnalysisPanel } from "../components/analysis/AnalysisPanel";
import { JlptSettings } from "../components/subtitles/JlptSettings";
import { DEFAULT_USER_SETTINGS } from "../lib/difficulty";
import type { AnalysisResponse, SelectionTarget, Utterance } from "../types/api";

const UTTERANCE: Utterance = {
  id: "utt-1",
  episode_id: "ep-1",
  utterance_order: 0,
  cue_ids: ["cue-1"],
  text: "でも、仕方ないよね。",
  start_cue_id: "cue-1",
  end_cue_id: "cue-1",
  cue_offset_map: [
    {
      cue_id: "cue-1",
      utterance_start: 0,
      utterance_end: 10,
      cue_local_start: 0,
      cue_local_end: 10,
    },
  ],
  assembly_strategy: "deterministic_v1",
  assembly_version: "v1",
  sequence_id: "seq-1",
  tokens: [],
  grammar_matches: [],
};

const SELECTION: SelectionTarget = {
  episodeId: "ep-1",
  utterance: UTTERANCE,
  selectionType: "phrase",
  selectedText: "仕方ない",
  startOffsetUtf16: 3,
  endOffsetUtf16: 7,
};

function makeAnalysis(tier: "quick" | "deep", alternatives: string[] = []): AnalysisResponse {
  return {
    id: `an-${tier}`,
    core_analysis_id: `an-${tier}`,
    episode_id: "ep-1",
    utterance_id: "utt-1",
    provider: "mock",
    model: "mock-companion-v1",
    tier,
    cached: false,
    is_mock: true,
    selection: {
      text: "仕方ない",
      lemma: "仕方ない",
      reading: "しかたない",
      selection_type: "phrase",
      utterance_id: "utt-1",
      span_utf16: { start: 3, end: 7 },
    },
    contextual_meaning: "There is nothing that can be done about it.",
    literal_meaning: "There is no method.",
    natural_translation: "It can't be helped.",
    why_this_expression: "Conversational acceptance.",
    why_not_alternatives: alternatives,
    alternative_note:
      alternatives.length > 0 ? null : "no clearly more natural alternative.",
    nuance: {
      tone: ["resigned"],
      register: "casual",
      pragmatic_function: "Expresses resignation.",
      confidence: "medium",
      evidence_utterance_ids: ["utt-1"],
    },
    grammar: [
      {
        pattern: "仕方ない",
        function: "idiomatic adjective",
        level_estimate: "N2",
        confidence: "medium",
      },
    ],
    examples: [
      {
        sentence: "仕方ないよ。",
        reading: "しかたないよ。",
        translation: "It can't be helped.",
        usage_note: "Casual.",
        sense: "resignation",
        register: "colloquial",
        source_type: "ai_generated",
        source_name: "MockProvider",
        source_url: null,
        licence: null,
      },
    ],
    other_important_uses: tier === "deep" ? ["Used as a polite refusal."] : [],
    related_expressions: tier === "deep" ? ["しょうがない"] : [],
    learner_notes: ["Above N3 focus: 仕方ない (N2)."],
    overlay: {
      learner_level: "N3",
      known_vocab_hash: "abc",
      above_level_items: [],
      suppressed_items: [],
      learner_notes: ["Above N3 focus: 仕方ない (N2)."],
      overlay_cached: false,
    },
    disclaimer: null,
  };
}

test("test_quick_tier_shows_go_deeper_and_progressive_disclosure", () => {
  const htmlQuick = renderToStaticMarkup(
    <AnalysisPanel
      health={{
        status: "ok",
        app_env: "test",
        llm_provider: "mock",
        llm_model: "mock-companion-v1",
        database_ok: true,
      }}
      learnerLevel="N3"
      selection={SELECTION}
      analysis={makeAnalysis("quick")}
      isLoading={false}
      error={null}
      onRunSmokeAnalysis={() => {}}
      onGoDeeper={() => {}}
    />
  );

  expect(htmlQuick).toContain("quick tier");
  expect(htmlQuick).toContain("Go deeper (alternatives, nuance &amp; up to 4 corpus examples)");
  expect(htmlQuick).toContain("Why Not Alternatives (0)");
  expect(htmlQuick).toContain("Nuance &amp; Pragmatics (casual)");

  const htmlDeep = renderToStaticMarkup(
    <AnalysisPanel
      health={null}
      learnerLevel="N3"
      selection={SELECTION}
      analysis={makeAnalysis("deep", ["しょうがない — more colloquial contraction"])}
      isLoading={false}
      error={null}
      onRunSmokeAnalysis={() => {}}
      onGoDeeper={() => {}}
    />
  );
  expect(htmlDeep).toContain("deep tier");
  expect(htmlDeep).toContain("Why Not Alternatives (1)");
  expect(htmlDeep).toContain("Other important uses &amp; Related Expressions");
  expect(htmlDeep).not.toContain("Go deeper");
});

test("test_quota_exhausted_and_config_errors_render_recoverable_banner", () => {
  const quotaHtml = renderToStaticMarkup(
    <AnalysisPanel
      health={null}
      learnerLevel="N3"
      selection={SELECTION}
      analysis={null}
      isLoading={false}
      error="Gemini free-tier quota exhausted (resets midnight Pacific)."
      onRunSmokeAnalysis={() => {}}
    />
  );
  expect(quotaHtml).toContain("Free-tier quota reached");
  expect(quotaHtml).toContain("resets midnight Pacific");
  expect(quotaHtml).toContain("subtitle reading view and local JMdict dictionary remain fully usable");
  expect(quotaHtml).toContain("Retry Analysis");

  const configHtml = renderToStaticMarkup(
    <AnalysisPanel
      health={null}
      learnerLevel="N3"
      selection={SELECTION}
      analysis={null}
      isLoading={false}
      error="GEMINI_API_KEY (or GOOGLE_API_KEY) is required when LLM_PROVIDER=gemini."
      onRunSmokeAnalysis={() => {}}
    />
  );
  expect(configHtml).toContain("LLM provider configuration needed");
});

test("test_show_all_annotations_toggle_makes_zero_fetch_calls", () => {
  const originalFetch = globalThis.fetch;
  let calls = 0;
  globalThis.fetch = (() => {
    calls += 1;
    return Promise.reject(new Error("Must not fetch on presentation toggle"));
  }) as typeof fetch;

  try {
    const html = renderToStaticMarkup(
      <JlptSettings
        settings={{ ...DEFAULT_USER_SETTINGS, show_all_annotations: true }}
        onChange={() => {}}
      />
    );
    expect(html).toContain("Show all annotations");
    expect(calls).toBe(0);

    // JLPT toggle + furigana toggle also make zero fetch calls during render
    const htmlN2 = renderToStaticMarkup(
      <JlptSettings
        settings={{
          ...DEFAULT_USER_SETTINGS,
          jlpt_level: "N2",
          furigana_enabled: false,
          show_all_annotations: true,
        }}
        onChange={() => {}}
      />
    );
    expect(htmlN2).toContain("Furigana: Off");
    expect(calls).toBe(0);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("test_below_level_single_token_local_gate_no_auto_llm_unless_button", async () => {
  const { shouldAutoTriggerQuickAnalysis } = await import("../lib/difficulty");
  const baseToken = {
    id: "tok-1",
    utterance_id: "utt-1",
    surface: "言葉",
    lemma: "言葉",
    reading: "ことば",
    pos: "名詞",
    conjugation: null,
    utterance_start_utf16: 0,
    utterance_end_utf16: 2,
    token_order: 0,
    jlpt_level_estimate: "N4",
    jlpt_confidence: "medium" as const,
    frequency_rank: 500,
    frequency_percentile: 99,
    dictionary_entry_id: "1",
    alignment: "exact" as const,
  };

  expect(
    shouldAutoTriggerQuickAnalysis(
      {
        episodeId: "ep-1",
        utterance: UTTERANCE,
        selectionType: "word",
        selectedText: "言葉",
        startOffsetUtf16: 0,
        endOffsetUtf16: 2,
        token: baseToken,
      },
      { jlpt_level: "N2", auto_llm_below_level_single_token: false }
    )
  ).toBe(false);

  expect(
    shouldAutoTriggerQuickAnalysis(
      {
        episodeId: "ep-1",
        utterance: UTTERANCE,
        selectionType: "word",
        selectedText: "言葉",
        startOffsetUtf16: 0,
        endOffsetUtf16: 2,
        token: baseToken,
      },
      { jlpt_level: "N2", auto_llm_below_level_single_token: true }
    )
  ).toBe(true);

  expect(
    shouldAutoTriggerQuickAnalysis(SELECTION, {
      jlpt_level: "N2",
      auto_llm_below_level_single_token: false,
    })
  ).toBe(true);

  expect(
    shouldAutoTriggerQuickAnalysis(
      {
        episodeId: "ep-1",
        utterance: UTTERANCE,
        selectionType: "word",
        selectedText: "難解",
        startOffsetUtf16: 0,
        endOffsetUtf16: 2,
        token: { ...baseToken, surface: "難解", lemma: "難解", jlpt_level_estimate: "N1" },
      },
      { jlpt_level: "N2", auto_llm_below_level_single_token: false }
    )
  ).toBe(true);

  const localHtml = renderToStaticMarkup(
    <AnalysisPanel
      health={null}
      learnerLevel="N2"
      selection={{
        episodeId: "ep-1",
        utterance: UTTERANCE,
        selectionType: "word",
        selectedText: "言葉",
        startOffsetUtf16: 0,
        endOffsetUtf16: 2,
        token: baseToken,
      }}
      analysis={null}
      isLoading={false}
      error={null}
      onRunSmokeAnalysis={() => {}}
    />
  );
  expect(localHtml).toContain("Explain with Gemini");
  expect(localHtml).toContain("zero LLM quota used");
});

test("test_rapid_selection_stale_guard_ignores_out_of_order_responses", async () => {
  // Simulates page.tsx activeAnalysisReqId guard on rapid clicks
  let activeReqId = 0;
  let applied: string | null = null;

  async function selectLine(label: string, delayMs: number): Promise<void> {
    const reqId = ++activeReqId;
    await new Promise((resolve) => setTimeout(resolve, delayMs));
    if (reqId === activeReqId) {
      applied = label;
    }
  }

  const slowFirst = selectLine("utterance-1", 40);
  const fastSecond = selectLine("utterance-2", 5);
  await Promise.all([slowFirst, fastSecond]);

  expect(applied).toBe("utterance-2");
});
