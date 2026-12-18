import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, test } from "vitest";
import { AnalysisPanel } from "../components/analysis/AnalysisPanel";
import type { AnalysisResponse } from "../types/api";

const MOCK_ANALYSIS: AnalysisResponse = {
  id: "a-1",
  core_analysis_id: "a-1",
  episode_id: "ep-1",
  utterance_id: "utt-1",
  provider: "mock",
  model: "mock-v1",
  tier: "deep",
  cached: false,
  is_mock: true,
  selection: {
    text: "かける",
    lemma: "かける",
    reading: "かける",
    selection_type: "word",
    utterance_id: "utt-1",
    span_utf16: { start: 0, end: 3 },
  },
  contextual_meaning: "to make a phone call",
  literal_meaning: null,
  natural_translation: "call someone",
  why_this_expression: "Common verb phrase.",
  why_not_alternatives: [],
  alternative_note: "no clearly more natural alternative.",
  nuance: {
    tone: ["casual"],
    register: "colloquial",
    pragmatic_function: "everyday action",
    confidence: "low",
    evidence_utterance_ids: ["utt-1"],
  },
  grammar: [],
  examples: [
    {
      id: "ex-1",
      sentence: "後で電話をかけるよ。",
      reading: null,
      translation: "I will call you later.",
      usage_note: "Phone call sense",
      sense: "to make a phone call",
      register: "neutral",
      source_type: "corpus",
      source_name: "Tatoeba",
      source_url: "https://tatoeba.org/en/sentences/show/101",
      licence: "CC-BY 2.0 FR",
      attribution: "Tatoeba Project contributors (CC-BY 2.0 FR)",
      corpus_version: "tatoeba-abc123",
      is_ai_generated: false,
    },
    {
      id: "ex-ai",
      sentence: "今すぐかけるね。",
      reading: null,
      translation: "I'll call right now.",
      usage_note: "Fallback",
      sense: "contextual",
      register: "colloquial",
      source_type: "ai_generated",
      source_name: "MockProvider (AI-generated example)",
      source_url: null,
      licence: null,
      attribution: "AI-generated fallback (not from a corpus)",
      corpus_version: null,
      is_ai_generated: true,
    },
  ],
  other_sense_examples: [
    {
      id: "ex-other",
      sentence: "上着を壁にかける。",
      reading: null,
      translation: "Hang your jacket on the wall.",
      usage_note: "Different sense",
      sense: "to hang on a hook",
      register: "written",
      source_type: "corpus",
      source_name: "JMdict (EDRDG)",
      source_url: "https://www.edrdg.org",
      licence: "CC BY-SA 4.0",
      attribution: "EDRDG",
      corpus_version: "jmdict-3.6.2",
      is_ai_generated: false,
    },
  ],
  example_requested_count: 4,
  example_available_count: 1,
  example_count_note: "1 of 4 available",
  example_link_outs: [
    { label: "Jisho", url: "https://jisho.org/search/かける", note: "Link-out only" },
  ],
  other_important_uses: [],
  related_expressions: [],
  disclaimer: null,
};

test("renders register badges, attribution, honest count, AI distinction, and other senses", () => {
  const html = renderToStaticMarkup(
    <AnalysisPanel
      health={null}
      learnerLevel="N3"
      selection={null}
      analysis={MOCK_ANALYSIS}
      isLoading={false}
      error={null}
      onRunSmokeAnalysis={() => {}}
    />
  );

  expect(html).toContain("1 of 4 available");
  expect(html).toContain('data-register-badge="neutral"');
  expect(html).toContain('data-register-badge="colloquial"');
  expect(html).toContain('data-example-source-type="corpus"');
  expect(html).toContain('data-example-source-type="ai_generated"');
  expect(html).toContain("AI-generated example");
  expect(html).toContain("Tatoeba Project contributors");
  expect(html).toContain("CC-BY 2.0 FR");
  expect(html).toContain("Jisho");
  expect(html).toContain("Other important uses");
  expect(html).toContain("1 different senses");
  expect(html).not.toMatch(/\b\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d{2,3})\b/);
});
