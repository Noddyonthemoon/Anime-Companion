"use client";

import React from "react";
import type { SelectionTarget, Utterance } from "../../types/api";
import { UtteranceLine } from "./UtteranceLine";

interface SubtitleReaderProps {
  episodeId: string | null;
  episodeTitle: string | null;
  utterances: Utterance[];
  isLoading: boolean;
  error: string | null;
  selectedSelection: SelectionTarget | null;
  onSelect: (target: SelectionTarget) => void;
}

export function SubtitleReader({
  episodeId,
  episodeTitle,
  utterances,
  isLoading,
  error,
  selectedSelection,
  onSelect,
}: SubtitleReaderProps) {
  if (!episodeId) {
    return (
      <section
        aria-label="Subtitle reader"
        className="rounded-2xl border border-dashed border-slate-300 bg-white p-10 text-center"
      >
        <p className="text-base font-medium text-slate-800">Select or upload an episode</p>
        <p className="mt-1 text-sm text-slate-500">
          Subtitles appear here as clean utterances with no timecodes.
        </p>
      </section>
    );
  }

  if (isLoading) {
    return (
      <section
        aria-label="Subtitle reader"
        className="rounded-2xl border border-slate-200 bg-white p-8 space-y-3"
      >
        <div className="h-5 w-48 animate-pulse rounded bg-slate-200" />
        <div className="h-14 w-full animate-pulse rounded-xl bg-slate-100" />
        <div className="h-14 w-full animate-pulse rounded-xl bg-slate-100" />
        <div className="h-14 w-full animate-pulse rounded-xl bg-slate-100" />
      </section>
    );
  }

  if (error) {
    return (
      <section
        aria-label="Subtitle reader"
        role="alert"
        className="rounded-2xl border border-red-200 bg-red-50 p-6 text-sm text-red-700"
      >
        Failed to load subtitles: {error}
      </section>
    );
  }

  if (utterances.length === 0) {
    return (
      <section
        aria-label="Subtitle reader"
        className="rounded-2xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-500"
      >
        No utterances found for this episode.
      </section>
    );
  }

  return (
    <section aria-label="Subtitle reader" className="space-y-3">
      <div className="flex items-center justify-between px-1">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            {episodeTitle || "Episode Reader"}
          </h2>
          <p className="text-xs text-slate-500">
            Click a word or an entire utterance line to inspect it on the right.
          </p>
        </div>
        <span className="rounded-full bg-slate-100 px-2.5 py-1 text-xs font-medium text-slate-600">
          {utterances.length} utterances
        </span>
      </div>

      <div className="space-y-2.5">
        {utterances.map((utt) => (
          <UtteranceLine
            key={utt.id}
            episodeId={episodeId}
            utterance={utt}
            isSelected={selectedSelection?.utterance.id === utt.id}
            selectedTokenId={
              selectedSelection?.utterance.id === utt.id
                ? (selectedSelection.token?.id ?? null)
                : null
            }
            onSelect={onSelect}
          />
        ))}
      </div>
    </section>
  );
}
