"use client";

import React, { useState } from "react";
import { isTokenCommonInSpeech } from "../../lib/difficulty";
import type {
  AnalysisResponse,
  DictionaryLookupResponse,
  ExampleItem,
  HealthResponse,
  LearnerLevel,
  SelectionTarget,
} from "../../types/api";

interface AnalysisPanelProps {
  health: HealthResponse | null;
  learnerLevel: LearnerLevel;
  frequencyThreshold?: number;
  selection: SelectionTarget | null;
  analysis: AnalysisResponse | null;
  isLoading: boolean;
  error: string | null;
  dictionaryResult?: DictionaryLookupResponse | null;
  dictionaryLoading?: boolean;
  dictionaryError?: string | null;
  onRunSmokeAnalysis: () => void;
  onGoDeeper?: () => void;
}

type SectionKey = "alternatives" | "nuance" | "grammar" | "examples" | "more_uses";

const DEFAULT_EXPANDED: Record<SectionKey, boolean> = {
  alternatives: false,
  nuance: false,
  grammar: false,
  examples: true,
  more_uses: false,
};

const REGISTER_BADGE_STYLES: Record<string, string> = {
  written: "border-slate-300 bg-slate-100 text-slate-700",
  neutral: "border-sky-200 bg-sky-50 text-sky-700",
  colloquial: "border-emerald-200 bg-emerald-50 text-emerald-700",
  slang: "border-rose-200 bg-rose-50 text-rose-700",
};

function ExampleCard({ ex }: { ex: ExampleItem }) {
  const isAi = ex.source_type === "ai_generated" || Boolean(ex.is_ai_generated);
  const regKey = (ex.register || "neutral").toLowerCase();
  const regClass = REGISTER_BADGE_STYLES[regKey] ?? REGISTER_BADGE_STYLES.neutral;

  return (
    <div
      data-example-source-type={isAi ? "ai_generated" : "corpus"}
      className={`rounded-md p-2 text-xs space-y-1 ${
        isAi
          ? "border border-dashed border-violet-300 bg-violet-50/60"
          : "border border-slate-200 bg-slate-50"
      }`}
    >
      <div className="flex flex-wrap items-start justify-between gap-1.5">
        <p className="font-medium text-slate-900">{ex.sentence}</p>
        <div className="flex flex-wrap items-center gap-1 shrink-0">
          <span
            data-register-badge={regKey}
            className={`rounded border px-1.5 py-0.5 text-[10px] font-medium ${regClass}`}
          >
            {regKey}
          </span>
          {isAi && (
            <span
              data-ai-badge="true"
              className="rounded border border-violet-300 bg-violet-100 px-1.5 py-0.5 text-[10px] font-semibold text-violet-800"
            >
              AI-generated example
            </span>
          )}
        </div>
      </div>

      {ex.reading && <p className="text-[11px] text-slate-500">{ex.reading}</p>}
      <p className="text-slate-700">{ex.translation}</p>

      <div className="flex flex-wrap items-center gap-x-1.5 gap-y-0.5 text-[10px] text-slate-500">
        {isAi ? (
          <span>AI-generated fallback (not from a corpus)</span>
        ) : (
          <>
            {ex.source_url ? (
              <a
                href={ex.source_url}
                target="_blank"
                rel="noopener noreferrer"
                className="font-medium text-indigo-700 underline decoration-indigo-300 hover:text-indigo-900"
              >
                {ex.attribution || ex.source_name}
              </a>
            ) : (
              <span className="font-medium text-slate-600">
                {ex.attribution || ex.source_name}
              </span>
            )}
            {ex.licence && <span>· {ex.licence}</span>}
            {ex.corpus_version && <span className="font-mono text-[9px]">({ex.corpus_version})</span>}
          </>
        )}
      </div>
    </div>
  );
}

export function AnalysisPanel({
  health,
  learnerLevel,
  frequencyThreshold = 2000,
  selection,
  analysis,
  isLoading,
  error,
  dictionaryResult = null,
  dictionaryLoading = false,
  dictionaryError = null,
  onRunSmokeAnalysis,
  onGoDeeper,
}: AnalysisPanelProps) {
  const [expandedBySelection, setExpandedBySelection] = useState<
    Record<string, Record<SectionKey, boolean>>
  >({});

  const selectionKey = selection
    ? `${selection.utterance.id}:${selection.selectionType}:${selection.startOffsetUtf16}-${selection.endOffsetUtf16}`
    : "standalone";
  const expanded = expandedBySelection[selectionKey] ?? DEFAULT_EXPANDED;

  function toggleSection(section: SectionKey) {
    setExpandedBySelection((prev) => {
      const current = prev[selectionKey] ?? DEFAULT_EXPANDED;
      return {
        ...prev,
        [selectionKey]: {
          ...current,
          [section]: !current[section],
        },
      };
    });
  }

  const token = selection?.token;
  const tokenCommonInSpeech = token
    ? isTokenCommonInSpeech(token, {
        jlpt_level: learnerLevel,
        frequency_suppress_threshold: frequencyThreshold,
      })
    : false;

  const isQuotaError =
    error !== null &&
    (error.toLowerCase().includes("quota") || error.includes("429"));
  const isConfigError =
    error !== null &&
    (error.includes("GEMINI_API_KEY") ||
      error.toLowerCase().includes("api key") ||
      error.includes("503"));

  return (
    <aside
      aria-label="Contextual analysis panel"
      className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs space-y-4 lg:sticky lg:top-6 lg:max-h-[calc(100vh-3rem)] lg:overflow-y-auto"
    >
      <div className="flex items-center justify-between border-b border-slate-100 pb-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">Contextual Companion</h2>
          <p className="text-xs text-slate-500">
            Two-tier analysis + local JMdict · Level {learnerLevel}
          </p>
        </div>
        {health && (
          <span className="rounded-full bg-emerald-50 border border-emerald-200 px-2.5 py-0.5 text-[11px] font-medium text-emerald-700">
            {health.llm_provider} · {health.llm_model}
          </span>
        )}
      </div>

      {!selection ? (
        <div className="rounded-xl bg-slate-50 border border-slate-200 p-4 space-y-3">
          <p className="text-sm text-slate-700">
            Select any utterance, grammar pattern, or word on the left to inspect local JMdict
            senses and run a two-tier contextual explanation.
          </p>
          <button
            type="button"
            onClick={onRunSmokeAnalysis}
            disabled={isLoading}
            className="rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-50"
          >
            {isLoading ? "Running analysis..." : "Run Sample Quick Analysis"}
          </button>
        </div>
      ) : (
        <div className="space-y-3">
          <div className="rounded-xl bg-indigo-50/70 border border-indigo-200 p-3 space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-semibold uppercase tracking-wide text-indigo-700">
                {selection.selectionType} selection
              </span>
              <span className="text-[11px] font-mono text-indigo-600">
                UTF-16 [{selection.startOffsetUtf16}, {selection.endOffsetUtf16})
              </span>
            </div>
            <p className="text-lg font-medium text-slate-900 break-words">
              {selection.selectedText}
            </p>
            {token && (
              <div className="space-y-1 text-xs text-slate-600">
                <p>
                  Lemma: <span className="font-medium text-slate-900">{token.lemma}</span>
                  {token.reading ? ` (${token.reading})` : ""} · POS: {token.pos}
                  {token.conjugation ? ` · ${token.conjugation}` : ""}
                </p>
                <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
                  <span className="rounded bg-white border border-slate-200 px-1.5 py-0.5 text-[11px]">
                    JLPT:{" "}
                    <strong>{token.jlpt_level_estimate ?? "unclassified"}</strong>
                    {token.jlpt_confidence ? ` (${token.jlpt_confidence} confidence)` : ""}
                  </span>
                  {token.frequency_rank !== null && (
                    <span className="rounded bg-white border border-slate-200 px-1.5 py-0.5 text-[11px]">
                      Anime rank #{token.frequency_rank.toLocaleString()}
                      {token.frequency_percentile !== null
                        ? ` (top ${(100 - token.frequency_percentile).toFixed(1)}%)`
                        : ""}
                    </span>
                  )}
                  {tokenCommonInSpeech && (
                    <span className="rounded bg-slate-200 px-1.5 py-0.5 text-[11px] font-medium text-slate-800">
                      common in speech
                    </span>
                  )}
                  {token.alignment === "unreliable" && (
                    <span className="rounded bg-amber-100 px-1.5 py-0.5 text-[11px] font-medium text-amber-900">
                      alignment unreliable
                    </span>
                  )}
                </div>
              </div>
            )}
            {selection.grammarMatch && (
              <div className="space-y-1 text-xs text-teal-900 pt-1">
                <p className="font-medium">
                  Pattern: {selection.grammarMatch.pattern} ({selection.grammarMatch.level_estimate}{" "}
                  · {selection.grammarMatch.confidence} confidence)
                </p>
                <p className="text-slate-700">{selection.grammarMatch.function}</p>
              </div>
            )}
          </div>

          {selection.selectionType === "word" && (
            <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-3 space-y-2">
              <div className="flex items-center justify-between">
                <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-600">
                  Local Dictionary (JMdict)
                </h3>
                {dictionaryResult && (
                  <span className="text-[10px] text-slate-500">
                    {dictionaryResult.dataset_version}
                  </span>
                )}
              </div>

              {dictionaryLoading && (
                <p className="text-xs text-slate-500">Looking up JMdict entries...</p>
              )}

              {dictionaryError && (
                <p className="text-xs text-amber-700">
                  Dictionary lookup unavailable ({dictionaryError}).
                </p>
              )}

              {!dictionaryLoading && !dictionaryError && dictionaryResult && (
                <>
                  {dictionaryResult.entries.length === 0 ? (
                    <p className="text-xs text-slate-500">
                      No JMdict entries found for &ldquo;{dictionaryResult.query}&rdquo;.
                    </p>
                  ) : (
                    <div className="space-y-2 max-h-52 overflow-y-auto pr-1">
                      {dictionaryResult.entries.slice(0, 3).map((entry) => (
                        <div
                          key={entry.jmdict_id}
                          className="rounded-lg border border-slate-200 bg-white p-2.5 text-xs space-y-1"
                        >
                          <div className="flex flex-wrap items-center justify-between gap-1">
                            <span className="font-semibold text-slate-900">
                              {entry.kanji.length > 0 ? entry.kanji.join("・") : entry.kana.join("・")}
                              {entry.kanji.length > 0 && entry.kana.length > 0
                                ? ` 【${entry.kana.join("・")}】`
                                : ""}
                            </span>
                            <div className="flex items-center gap-1">
                              {entry.is_common && (
                                <span className="rounded bg-emerald-50 border border-emerald-200 px-1.5 py-0.5 text-[10px] font-medium text-emerald-700">
                                  common
                                </span>
                              )}
                              {entry.jlpt_level_estimate && entry.jlpt_level_estimate !== "unclassified" && (
                                <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-medium text-slate-700">
                                  {entry.jlpt_level_estimate}
                                </span>
                              )}
                            </div>
                          </div>

                          <ol className="list-decimal list-inside space-y-0.5 text-slate-700">
                            {entry.senses.slice(0, 4).map((sense, sIdx) => (
                              <li key={sIdx}>
                                {sense.part_of_speech.length > 0 && (
                                  <span className="mr-1 text-[10px] font-mono text-slate-500">
                                    [{sense.part_of_speech.join(", ")}]
                                  </span>
                                )}
                                <span>{sense.glosses.join("; ")}</span>
                              </li>
                            ))}
                          </ol>
                        </div>
                      ))}
                    </div>
                  )}

                  <p className="text-[10px] text-slate-400">
                    {dictionaryResult.attribution} · {dictionaryResult.licence}
                  </p>
                </>
              )}
            </div>
          )}
        </div>
      )}

      {selection && !analysis && !isLoading && !error && (
        <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 space-y-2">
          <p className="text-xs text-slate-600">
            Local-first card (JMdict + JLPT + anime frequency) loaded with zero LLM quota used.
          </p>
          <button
            type="button"
            onClick={onRunSmokeAnalysis}
            className="rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800"
          >
            Explain with Gemini
          </button>
        </div>
      )}

      {isLoading && (
        <div
          aria-label="Loading contextual analysis"
          className="rounded-xl border border-slate-200 bg-slate-50 p-3 space-y-2 animate-pulse"
        >
          <div className="h-4 w-2/3 rounded bg-slate-200" />
          <div className="h-3 w-full rounded bg-slate-200" />
          <div className="h-3 w-5/6 rounded bg-slate-200" />
        </div>
      )}

      {error && (
        <div
          role="alert"
          className="rounded-xl border border-amber-300 bg-amber-50 p-3 text-xs text-amber-900 space-y-2"
        >
          <p className="font-semibold">
            {isQuotaError
              ? "Free-tier quota reached"
              : isConfigError
                ? "LLM provider configuration needed"
                : "Contextual analysis temporarily unavailable"}
          </p>
          <p>{error}</p>
          <p className="text-[11px] text-amber-800">
            The subtitle reading view and local JMdict dictionary remain fully usable.
          </p>
          <button
            type="button"
            onClick={onRunSmokeAnalysis}
            disabled={isLoading}
            className="rounded-md border border-amber-400 bg-white px-2.5 py-1 text-[11px] font-medium text-amber-900 hover:bg-amber-100 disabled:opacity-50"
          >
            Retry Analysis
          </button>
        </div>
      )}

      {analysis && (
        <div className="space-y-3 border-t border-slate-100 pt-3 text-sm">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-sm font-semibold text-slate-900">
              {analysis.natural_translation}
            </span>
            <div className="flex items-center gap-1.5">
              <span className="rounded bg-indigo-50 border border-indigo-200 px-2 py-0.5 text-[10px] font-semibold uppercase text-indigo-700">
                {analysis.tier} tier
              </span>
              <span className="rounded bg-slate-100 px-2 py-0.5 text-[11px] text-slate-600">
                {analysis.cached ? "cached" : "fresh"} · {analysis.provider}/{analysis.model}
              </span>
            </div>
          </div>

          <div className="space-y-2">
            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                Contextual Meaning
              </h3>
              <p className="mt-0.5 text-xs leading-relaxed text-slate-800">
                {analysis.contextual_meaning}
              </p>
            </div>

            {analysis.literal_meaning && (
              <div>
                <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                  Literal Meaning
                </h3>
                <p className="mt-0.5 text-xs text-slate-600">{analysis.literal_meaning}</p>
              </div>
            )}

            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                Why This Expression
              </h3>
              <p className="mt-0.5 text-xs leading-relaxed text-slate-700">
                {analysis.why_this_expression}
              </p>
            </div>
          </div>

          {analysis.learner_notes && analysis.learner_notes.length > 0 && (
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5 text-xs space-y-1">
              <h3 className="text-[11px] font-semibold uppercase tracking-wide text-slate-600">
                Learner Overlay ({analysis.overlay?.learner_level ?? learnerLevel})
              </h3>
              <ul className="list-disc list-inside space-y-0.5 text-slate-700">
                {analysis.learner_notes.map((note, idx) => (
                  <li key={idx}>{note}</li>
                ))}
              </ul>
            </div>
          )}

          {analysis.tier === "quick" && onGoDeeper && (
            <button
              type="button"
              onClick={onGoDeeper}
              disabled={isLoading}
              className="w-full rounded-lg bg-indigo-600 px-3 py-2 text-xs font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
            >
              {isLoading ? "Loading deep tier..." : "Go deeper (alternatives, nuance & up to 4 corpus examples)"}
            </button>
          )}

          <div className="space-y-1.5 pt-1">
            {/* Examples section */}
            <div className="rounded-lg border border-slate-200">
              <button
                type="button"
                aria-expanded={expanded.examples}
                onClick={() => toggleSection("examples")}
                className="flex w-full items-center justify-between px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
              >
                <span>
                  Examples ({analysis.examples.length})
                  {analysis.example_count_note ? ` · ${analysis.example_count_note}` : ""}
                </span>
                <span>{expanded.examples ? "−" : "+"}</span>
              </button>
              {expanded.examples && (
                <div className="border-t border-slate-100 p-2.5 space-y-2">
                  {analysis.examples.length === 0 ? (
                    <p className="text-xs text-slate-500 italic">
                      No corpus examples available for this selection yet.
                    </p>
                  ) : (
                    analysis.examples.map((ex, idx) => <ExampleCard key={ex.id ?? idx} ex={ex} />)
                  )}

                  {analysis.example_sources &&
                    analysis.example_sources.some((s) => !s.available) && (
                      <div className="space-y-0.5 text-[10px] text-slate-400 pt-1 border-t border-slate-100">
                        {analysis.example_sources
                          .filter((s) => !s.available && s.note)
                          .map((s) => (
                            <p key={s.source_name}>
                              {s.source_name}: {s.note}
                            </p>
                          ))}
                      </div>
                    )}

                  {analysis.example_link_outs && analysis.example_link_outs.length > 0 && (
                    <div className="flex flex-wrap items-center gap-2 pt-1 text-[11px] text-slate-500">
                      <span>More sentences (link-out):</span>
                      {analysis.example_link_outs.map((lo) => (
                        <a
                          key={lo.label}
                          href={lo.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          title={lo.note}
                          className="text-indigo-700 underline decoration-indigo-300 hover:text-indigo-900"
                        >
                          {lo.label}
                        </a>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* Alternatives section */}
            <div className="rounded-lg border border-slate-200">
              <button
                type="button"
                aria-expanded={expanded.alternatives}
                onClick={() => toggleSection("alternatives")}
                className="flex w-full items-center justify-between px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
              >
                <span>
                  Why Not Alternatives ({analysis.why_not_alternatives.length})
                </span>
                <span>{expanded.alternatives ? "−" : "+"}</span>
              </button>
              {expanded.alternatives && (
                <div className="border-t border-slate-100 p-2.5 text-xs text-slate-700 space-y-1">
                  {analysis.why_not_alternatives.length > 0 ? (
                    <ul className="list-disc list-inside space-y-1">
                      {analysis.why_not_alternatives.map((alt, idx) => (
                        <li key={idx}>{alt}</li>
                      ))}
                    </ul>
                  ) : (
                    <p className="text-slate-500 italic">
                      {analysis.alternative_note || "no clearly more natural alternative."}
                    </p>
                  )}
                </div>
              )}
            </div>

            {/* Nuance & Pragmatics section */}
            <div className="rounded-lg border border-slate-200">
              <button
                type="button"
                aria-expanded={expanded.nuance}
                onClick={() => toggleSection("nuance")}
                className="flex w-full items-center justify-between px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
              >
                <span>Nuance &amp; Pragmatics ({analysis.nuance.register})</span>
                <span>{expanded.nuance ? "−" : "+"}</span>
              </button>
              {expanded.nuance && (
                <div className="border-t border-slate-100 p-2.5 text-xs text-slate-700 space-y-1">
                  <p>
                    Tone: {analysis.nuance.tone.join(", ")} · Confidence:{" "}
                    {analysis.nuance.confidence}
                  </p>
                  <p>{analysis.nuance.pragmatic_function}</p>
                </div>
              )}
            </div>

            {/* Grammar section */}
            {analysis.grammar.length > 0 && (
              <div className="rounded-lg border border-slate-200">
                <button
                  type="button"
                  aria-expanded={expanded.grammar}
                  onClick={() => toggleSection("grammar")}
                  className="flex w-full items-center justify-between px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                >
                  <span>Grammar Notes ({analysis.grammar.length})</span>
                  <span>{expanded.grammar ? "−" : "+"}</span>
                </button>
                {expanded.grammar && (
                  <div className="border-t border-slate-100 p-2.5 text-xs text-slate-700 space-y-1.5">
                    {analysis.grammar.map((g, idx) => (
                      <div key={idx}>
                        <p className="font-medium text-slate-900">
                          {g.pattern} ({g.level_estimate} · {g.confidence} confidence)
                        </p>
                        <p className="text-slate-600">{g.function}</p>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}

            {/* Other Uses & Related Expressions (Deep tier + different-sense corpus examples) */}
            {(analysis.other_important_uses.length > 0 ||
              analysis.related_expressions.length > 0 ||
              (analysis.other_sense_examples && analysis.other_sense_examples.length > 0)) && (
              <div className="rounded-lg border border-slate-200">
                <button
                  type="button"
                  aria-expanded={expanded.more_uses}
                  onClick={() => toggleSection("more_uses")}
                  className="flex w-full items-center justify-between px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                >
                  <span>
                    Other important uses
                    {analysis.other_sense_examples && analysis.other_sense_examples.length > 0
                      ? ` (${analysis.other_sense_examples.length} different senses)`
                      : " & Related Expressions"}
                  </span>
                  <span>{expanded.more_uses ? "−" : "+"}</span>
                </button>
                {expanded.more_uses && (
                  <div className="border-t border-slate-100 p-2.5 text-xs text-slate-700 space-y-2">
                    {analysis.other_sense_examples && analysis.other_sense_examples.length > 0 && (
                      <div className="space-y-1.5">
                        <p className="font-semibold text-slate-800">Different senses</p>
                        {analysis.other_sense_examples.map((ex, idx) => (
                          <div key={ex.id ?? idx} className="space-y-0.5">
                            {ex.sense && (
                              <p className="text-[10px] font-medium text-slate-500">
                                Sense: {ex.sense}
                              </p>
                            )}
                            <ExampleCard ex={ex} />
                          </div>
                        ))}
                      </div>
                    )}
                    {analysis.other_important_uses.length > 0 && (
                      <div>
                        <p className="font-semibold text-slate-800">Other uses</p>
                        <ul className="list-disc list-inside space-y-0.5">
                          {analysis.other_important_uses.map((u, idx) => (
                            <li key={idx}>{u}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                    {analysis.related_expressions.length > 0 && (
                      <div>
                        <p className="font-semibold text-slate-800">Related</p>
                        <p>{analysis.related_expressions.join(" · ")}</p>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>

          {analysis.disclaimer && (
            <p className="text-[11px] text-slate-500 italic">{analysis.disclaimer}</p>
          )}
        </div>
      )}
    </aside>
  );
}
