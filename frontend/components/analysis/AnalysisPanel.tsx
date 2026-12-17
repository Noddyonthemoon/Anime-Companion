"use client";

import React from "react";
import { isTokenCommonInSpeech } from "../../lib/difficulty";
import type {
  AnalysisResponse,
  DictionaryLookupResponse,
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
}: AnalysisPanelProps) {
  const token = selection?.token;
  const tokenCommonInSpeech = token
    ? isTokenCommonInSpeech(token, {
        jlpt_level: learnerLevel,
        frequency_suppress_threshold: frequencyThreshold,
      })
    : false;

  return (
    <aside
      aria-label="Contextual analysis panel"
      className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs space-y-4 sticky top-6"
    >
      <div className="flex items-center justify-between border-b border-slate-100 pb-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">Contextual Companion</h2>
          <p className="text-xs text-slate-500">
            Local dictionary + NLP · Display filter {learnerLevel}
          </p>
        </div>
        {health && (
          <span className="rounded-full bg-emerald-50 border border-emerald-200 px-2.5 py-0.5 text-[11px] font-medium text-emerald-700">
            {health.llm_provider} mode
          </span>
        )}
      </div>

      {!selection ? (
        <div className="rounded-xl bg-slate-50 border border-slate-200 p-4 space-y-3">
          <p className="text-sm text-slate-700">
            Select any utterance, grammar pattern, or word on the left to inspect local JMdict
            senses, JLPT/frequency estimates, and run a{" "}
            <code className="rounded bg-slate-200/70 px-1 py-0.5 text-xs">LLM_PROVIDER=mock</code>{" "}
            smoke analysis.
          </p>
          <button
            type="button"
            onClick={onRunSmokeAnalysis}
            disabled={isLoading}
            className="rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-50"
          >
            {isLoading ? "Running smoke check..." : "Run M0 Mock Smoke Check"}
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
                    <div className="space-y-2.5 max-h-64 overflow-y-auto pr-1">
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

          <button
            type="button"
            onClick={onRunSmokeAnalysis}
            disabled={isLoading}
            className="w-full rounded-lg bg-indigo-600 px-3 py-2 text-xs font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
          >
            {isLoading ? "Analyzing..." : "Analyze Selection (Mock Provider)"}
          </button>
        </div>
      )}

      {error && (
        <div role="alert" className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-800">
          Analysis unavailable ({error}). The subtitle reading view remains fully usable.
        </div>
      )}

      {analysis && (
        <div className="space-y-3 border-t border-slate-100 pt-3 text-sm">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-slate-700">
              {analysis.natural_translation}
            </span>
            <span className="rounded bg-slate-100 px-2 py-0.5 text-[11px] text-slate-600">
              {analysis.cached ? "cached" : "fresh"} · {analysis.provider}
            </span>
          </div>

          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Contextual Meaning
            </h3>
            <p className="mt-1 text-xs leading-relaxed text-slate-800">
              {analysis.contextual_meaning}
            </p>
          </div>

          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Why This Expression
            </h3>
            <p className="mt-1 text-xs leading-relaxed text-slate-700">
              {analysis.why_this_expression}
            </p>
          </div>

          {analysis.examples.length > 0 && (
            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                Mock Example
              </h3>
              <div className="mt-1 rounded-lg bg-slate-50 border border-slate-200 p-2.5 text-xs space-y-1">
                <p className="font-medium text-slate-900">{analysis.examples[0].sentence}</p>
                <p className="text-slate-600">{analysis.examples[0].translation}</p>
                <p className="text-[11px] text-slate-500">
                  {analysis.examples[0].source_name} · {analysis.examples[0].register}
                </p>
              </div>
            </div>
          )}

          {analysis.disclaimer && (
            <p className="text-[11px] text-slate-500 italic">{analysis.disclaimer}</p>
          )}
        </div>
      )}
    </aside>
  );
}
