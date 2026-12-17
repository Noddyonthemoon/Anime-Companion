"use client";

import React, { useState } from "react";
import type {
  SelectionTarget,
  SequenceBoundaryAdjustRequest,
  SequenceContext,
} from "../../types/api";

interface SequenceNavBarProps {
  sequences: SequenceContext[];
  activeSequenceIndex: number;
  sequenceStatus: string;
  sequenceError?: string | null;
  isBusy?: boolean;
  selectedSelection?: SelectionTarget | null;
  onSelectSequence: (index: number) => void;
  onGenerateSequenceContext?: (options?: { skipSequenceContext?: boolean; force?: boolean }) => void;
  onAdjustBoundary?: (payload: SequenceBoundaryAdjustRequest) => void;
}

export function SequenceNavBar({
  sequences,
  activeSequenceIndex,
  sequenceStatus,
  sequenceError = null,
  isBusy = false,
  selectedSelection = null,
  onSelectSequence,
  onGenerateSequenceContext,
  onAdjustBoundary,
}: SequenceNavBarProps) {
  const [showBoundaryControls, setShowBoundaryControls] = useState(false);

  if (sequences.length === 0) {
    const statusLabel =
      sequenceStatus === "skipped"
        ? "Sequence context skipped (reading & NLP active)."
        : sequenceStatus === "failed"
          ? "Sequence context generation failed (recoverable — reading & NLP active)."
          : "Sequence context has not been generated yet (upload is deterministic & zero-LLM).";

    return (
      <section
        aria-label="Sequence navigation"
        className={`rounded-xl border px-3.5 py-2.5 text-xs space-y-1.5 ${
          sequenceStatus === "failed"
            ? "border-amber-300 bg-amber-50 text-amber-900"
            : "border-slate-200 bg-white text-slate-700"
        }`}
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span>{statusLabel}</span>
          {onGenerateSequenceContext && (
            <button
              type="button"
              disabled={isBusy}
              onClick={() => onGenerateSequenceContext({ skipSequenceContext: false, force: false })}
              className="rounded-md bg-indigo-600 px-2.5 py-1 text-xs font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
            >
              {isBusy
                ? "Generating..."
                : sequenceStatus === "failed"
                  ? "Retry sequence context"
                  : "Generate sequence context"}
            </button>
          )}
        </div>
        {sequenceError && (
          <p className="text-[11px] text-amber-800 break-words">{sequenceError}</p>
        )}
      </section>
    );
  }

  const safeIndex = Math.max(0, Math.min(sequences.length - 1, activeSequenceIndex));
  const active = sequences[safeIndex];

  const selectedUttId = selectedSelection?.utterance.id ?? null;
  const canSplitAtSelected =
    selectedUttId !== null &&
    active.utterance_ids.includes(selectedUttId) &&
    active.utterance_ids.indexOf(selectedUttId) > 0;

  return (
    <section
      aria-label="Sequence navigation"
      className="rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-xs text-slate-700 space-y-2"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0 flex-1">
          <div className="flex items-center gap-1 shrink-0">
            <button
              type="button"
              disabled={safeIndex <= 0}
              onClick={() => onSelectSequence(safeIndex - 1)}
              aria-label="Previous sequence"
              className="rounded border border-slate-300 px-2 py-0.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40"
            >
              Prev
            </button>
            <button
              type="button"
              disabled={safeIndex >= sequences.length - 1}
              onClick={() => onSelectSequence(safeIndex + 1)}
              aria-label="Next sequence"
              className="rounded border border-slate-300 px-2 py-0.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40"
            >
              Next
            </button>
          </div>

          <p className="truncate font-medium text-slate-900">
            Sequence {safeIndex + 1} of {sequences.length} · {active.summary}
          </p>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[11px] text-slate-700">
            {active.register}
          </span>
          {active.tone.slice(0, 2).map((t) => (
            <span
              key={t}
              className="rounded bg-indigo-50 px-1.5 py-0.5 text-[11px] text-indigo-800"
            >
              {t}
            </span>
          ))}
          {active.is_manual_override && (
            <span className="rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-medium text-amber-900">
              manual
            </span>
          )}
          {onAdjustBoundary && (
            <button
              type="button"
              onClick={() => setShowBoundaryControls((v) => !v)}
              className="rounded border border-slate-200 px-2 py-0.5 text-[11px] text-slate-600 hover:bg-slate-50"
            >
              {showBoundaryControls ? "Hide boundaries" : "Boundaries"}
            </button>
          )}
        </div>
      </div>

      {showBoundaryControls && onAdjustBoundary && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-2 text-[11px] text-slate-600">
          <span>
            Debug boundary adjustment ({active.utterance_ids.length} utterances in sequence)
          </span>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={isBusy || safeIndex >= sequences.length - 1}
              onClick={() =>
                onAdjustBoundary({
                  action: "merge_with_next",
                  sequence_id: active.sequence_id,
                })
              }
              className="rounded border border-slate-300 bg-white px-2 py-0.5 font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40"
            >
              Merge with next
            </button>
            <button
              type="button"
              disabled={isBusy || !canSplitAtSelected}
              onClick={() => {
                if (selectedUttId) {
                  onAdjustBoundary({
                    action: "split_at_utterance",
                    sequence_id: active.sequence_id,
                    split_utterance_id: selectedUttId,
                  });
                }
              }}
              className="rounded border border-slate-300 bg-white px-2 py-0.5 font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40"
            >
              {canSplitAtSelected
                ? `Split before #${(selectedSelection?.utterance.utterance_order ?? 0) + 1}`
                : "Select a non-first utterance to split"}
            </button>
            {onGenerateSequenceContext && (
              <button
                type="button"
                disabled={isBusy}
                onClick={() => onGenerateSequenceContext({ skipSequenceContext: true })}
                className="rounded border border-slate-300 bg-white px-2 py-0.5 text-slate-600 hover:bg-slate-50 disabled:opacity-40"
              >
                Skip context
              </button>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
