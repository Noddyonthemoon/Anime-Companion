"use client";

import React, { useState } from "react";
import { DEFAULT_USER_SETTINGS } from "../../lib/difficulty";
import type {
  SelectionTarget,
  SequenceBoundaryAdjustRequest,
  SequenceContext,
  UserSettings,
  UserSettingsUpdate,
  Utterance,
} from "../../types/api";
import { DifficultyLegend } from "./DifficultyLegend";
import { JlptSettings } from "./JlptSettings";
import { SequenceNavBar } from "./SequenceNavBar";
import { UtteranceLine } from "./UtteranceLine";

interface SubtitleReaderProps {
  episodeId: string | null;
  episodeTitle: string | null;
  utterances: Utterance[];
  sequences?: SequenceContext[];
  sequenceStatus?: string;
  sequenceError?: string | null;
  activeSequenceIndex?: number;
  sequenceBusy?: boolean;
  isLoading: boolean;
  error: string | null;
  selectedSelection: SelectionTarget | null;
  settings?: UserSettings;
  onUpdateSettings?: (patch: UserSettingsUpdate) => void;
  onSelectSequence?: (index: number) => void;
  onGenerateSequenceContext?: (options?: { skipSequenceContext?: boolean; force?: boolean }) => void;
  onAdjustBoundary?: (payload: SequenceBoundaryAdjustRequest) => void;
  onSelect: (target: SelectionTarget) => void;
}

export function SubtitleReader({
  episodeId,
  episodeTitle,
  utterances,
  sequences = [],
  sequenceStatus = "pending",
  sequenceError = null,
  activeSequenceIndex = 0,
  sequenceBusy = false,
  isLoading,
  error,
  selectedSelection,
  settings = DEFAULT_USER_SETTINGS,
  onUpdateSettings,
  onSelectSequence,
  onGenerateSequenceContext,
  onAdjustBoundary,
  onSelect,
}: SubtitleReaderProps) {
  const [hideNonDialogue, setHideNonDialogue] = useState(false);

  const nonDialogueTypes = new Set(["song_lyrics", "sfx", "label", "onscreen_text", "broadcast", "phone"]);
  const hasNonDialogueLines = utterances.some((u) =>
    nonDialogueTypes.has(u.cue_type ?? "dialogue")
  );
  const visibleUtterances = hideNonDialogue
    ? utterances.filter((u) => !nonDialogueTypes.has(u.cue_type ?? "dialogue"))
    : utterances;

  function handleReaderKeyDown(event: React.KeyboardEvent<HTMLElement>) {
    if (!episodeId || visibleUtterances.length === 0) {
      return;
    }
    const target = event.target as HTMLElement | null;
    if (
      target &&
      (target.tagName === "INPUT" ||
        target.tagName === "SELECT" ||
        target.tagName === "TEXTAREA")
    ) {
      return;
    }

    const key = event.key;
    if (key !== "j" && key !== "k" && key !== "ArrowDown" && key !== "ArrowUp") {
      return;
    }

    event.preventDefault();
    const currentIdx = selectedSelection
      ? visibleUtterances.findIndex((u) => u.id === selectedSelection.utterance.id)
      : -1;
    const delta = key === "j" || key === "ArrowDown" ? 1 : -1;
    const nextIdx =
      currentIdx === -1
        ? delta > 0
          ? 0
          : visibleUtterances.length - 1
        : Math.max(0, Math.min(visibleUtterances.length - 1, currentIdx + delta));
    const nextUtterance = visibleUtterances[nextIdx];
    if (nextUtterance) {
      onSelect({
        episodeId,
        utterance: nextUtterance,
        selectionType: "utterance",
        selectedText: nextUtterance.text,
        startOffsetUtf16: 0,
        endOffsetUtf16: nextUtterance.text.length,
      });
    }
  }

  if (!episodeId) {
    return (
      <section
        aria-label="Subtitle reader"
        className="rounded-2xl border border-dashed border-slate-300 bg-white p-10 text-center space-y-4"
      >
        <div>
          <p className="text-base font-medium text-slate-800">Select or upload an episode</p>
          <p className="mt-1 text-sm text-slate-500">
            Subtitles appear here as clean utterances with no timecodes.
          </p>
        </div>
        <DifficultyLegend
          learnerLevel={settings.jlpt_level}
          frequencyThreshold={settings.frequency_suppress_threshold}
        />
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

  const utterancesById = new Map(visibleUtterances.map((u) => [u.id, u]));
  const hasGroupedSequences = sequences.length > 0;
  const activeSequence = hasGroupedSequences
    ? sequences[Math.max(0, Math.min(sequences.length - 1, activeSequenceIndex))]
    : null;

  return (
    <section
      aria-label="Subtitle reader"
      onKeyDown={handleReaderKeyDown}
      className="space-y-3"
    >
      <div className="flex items-center justify-between px-1">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            {episodeTitle || "Episode Reader"}
          </h2>
          <p className="text-xs text-slate-500">
            Click a word, grammar pattern, or utterance · ArrowLeft/Right moves between tokens · j/k moves between lines.
          </p>
        </div>
        <span className="rounded-full bg-slate-100 px-2.5 py-1 text-xs font-medium text-slate-600">
          {hideNonDialogue && visibleUtterances.length !== utterances.length
            ? `${visibleUtterances.length} of ${utterances.length} utterances`
            : `${utterances.length} utterances`}
        </span>
      </div>

      <SequenceNavBar
        sequences={sequences}
        activeSequenceIndex={activeSequenceIndex}
        sequenceStatus={sequenceStatus}
        sequenceError={sequenceError}
        isBusy={sequenceBusy}
        selectedSelection={selectedSelection}
        onSelectSequence={onSelectSequence ?? (() => {})}
        onGenerateSequenceContext={onGenerateSequenceContext}
        onAdjustBoundary={onAdjustBoundary}
      />

      {onUpdateSettings && (
        <JlptSettings
          settings={settings}
          onChange={onUpdateSettings}
          hideNonDialogue={hideNonDialogue}
          onToggleHideNonDialogue={setHideNonDialogue}
          hasNonDialogueLines={hasNonDialogueLines}
        />
      )}

      <DifficultyLegend
        learnerLevel={settings.jlpt_level}
        frequencyThreshold={settings.frequency_suppress_threshold}
      />

      {hasGroupedSequences ? (
        <div className="space-y-3">
          {sequences.map((seq, seqIdx) => {
            const seqUtterances = seq.utterance_ids
              .map((uid) => utterancesById.get(uid))
              .filter((u): u is Utterance => u !== undefined);
            if (seqUtterances.length === 0) {
              return null;
            }
            const isActiveSeq = activeSequence?.sequence_id === seq.sequence_id;
            return (
              <div
                key={seq.sequence_id}
                data-sequence-id={seq.sequence_id}
                aria-label={`Sequence ${seqIdx + 1}: ${seq.topic}`}
                className={`rounded-2xl border p-2.5 space-y-2 transition-colors ${
                  isActiveSeq
                    ? "border-indigo-200 bg-indigo-50/20"
                    : "border-slate-200/80 bg-slate-100/40"
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2 px-1.5 pt-0.5 text-[11px] text-slate-600">
                  <button
                    type="button"
                    onClick={() => onSelectSequence?.(seqIdx)}
                    className="font-semibold text-slate-700 hover:text-indigo-700 text-left"
                  >
                    Sequence {seqIdx + 1} · {seq.topic}
                  </button>
                  <span className="text-slate-500">
                    {seqUtterances.length} utterances · {seq.register}
                  </span>
                </div>

                {seqUtterances.map((utt) => (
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
                    selectedGrammarPatternId={
                      selectedSelection?.utterance.id === utt.id
                        ? (selectedSelection.grammarMatch?.pattern_id ?? null)
                        : null
                    }
                    settings={settings}
                    onSelect={onSelect}
                  />
                ))}
              </div>
            );
          })}
        </div>
      ) : (
        <div className="space-y-2.5">
          {visibleUtterances.map((utt) => (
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
              selectedGrammarPatternId={
                selectedSelection?.utterance.id === utt.id
                  ? (selectedSelection.grammarMatch?.pattern_id ?? null)
                  : null
              }
              settings={settings}
              onSelect={onSelect}
            />
          ))}
        </div>
      )}
    </section>
  );
}
