"use client";

import React from "react";
import type { AnalysisResponse, HealthResponse, LearnerLevel, SelectionTarget } from "../../types/api";

interface AnalysisPanelProps {
  health: HealthResponse | null;
  learnerLevel: LearnerLevel;
  selection: SelectionTarget | null;
  analysis: AnalysisResponse | null;
  isLoading: boolean;
  error: string | null;
  onRunSmokeAnalysis: () => void;
}

export function AnalysisPanel({
  health,
  learnerLevel,
  selection,
  analysis,
  isLoading,
  error,
  onRunSmokeAnalysis,
}: AnalysisPanelProps) {
  return (
    <aside
      aria-label="Contextual analysis panel"
      className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs space-y-4 sticky top-6"
    >
      <div className="flex items-center justify-between border-b border-slate-100 pb-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">Contextual Companion</h2>
          <p className="text-xs text-slate-500">
            Milestone 1 placeholder · Display filter {learnerLevel}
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
            Select any utterance or word on the left to inspect its UTF-16 span and run a{" "}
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
            {selection.token && (
              <p className="text-xs text-slate-600">
                POS: {selection.token.pos} · Alignment: {selection.token.alignment} · Raw span:{" "}
                [{selection.token.raw_span.raw_start_utf16},{" "}
                {selection.token.raw_span.raw_end_utf16})
              </p>
            )}
          </div>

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
