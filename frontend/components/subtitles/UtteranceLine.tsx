"use client";

import React, { useRef } from "react";
import {
  DEFAULT_USER_SETTINGS,
  getTokenDisplayAnnotation,
  shouldShowFurigana,
} from "../../lib/difficulty";
import { sliceUtf16 } from "../../lib/utf16";
import type {
  GrammarMatch,
  SelectionTarget,
  TokenSpan,
  UserSettings,
  Utterance,
} from "../../types/api";

interface UtteranceLineProps {
  episodeId: string;
  utterance: Utterance;
  isSelected: boolean;
  selectedTokenId: string | null;
  selectedGrammarPatternId?: string | null;
  settings?: UserSettings;
  onSelect: (target: SelectionTarget) => void;
}

interface TextSegment {
  key: string;
  text: string;
  token?: TokenSpan;
}

function buildSegments(utterance: Utterance): TextSegment[] {
  const segments: TextSegment[] = [];
  const text = utterance.text;
  let cursor = 0;

  const sortedTokens = [...utterance.tokens].sort(
    (a, b) => a.utterance_start_utf16 - b.utterance_start_utf16
  );

  for (const tok of sortedTokens) {
    if (tok.utterance_start_utf16 < cursor || tok.utterance_end_utf16 > text.length) {
      continue;
    }
    if (tok.utterance_start_utf16 > cursor) {
      segments.push({
        key: `gap-${cursor}-${tok.utterance_start_utf16}`,
        text: sliceUtf16(text, cursor, tok.utterance_start_utf16),
      });
    }
    segments.push({
      key: tok.id,
      text: sliceUtf16(text, tok.utterance_start_utf16, tok.utterance_end_utf16) || tok.surface,
      token: tok,
    });
    cursor = tok.utterance_end_utf16;
  }

  if (cursor < text.length) {
    segments.push({
      key: `tail-${cursor}-${text.length}`,
      text: sliceUtf16(text, cursor, text.length),
    });
  }

  return segments;
}

const CUE_TYPE_BADGES: Record<string, { label: string; className: string }> = {
  song_lyrics: {
    label: "Lyrics",
    className: "bg-violet-50 text-violet-700 border border-violet-200",
  },
  inner_monologue: {
    label: "Monologue",
    className: "bg-sky-50 text-sky-700 border border-sky-200",
  },
  broadcast: {
    label: "Broadcast",
    className: "bg-amber-50 text-amber-800 border border-amber-200",
  },
  phone: {
    label: "Phone",
    className: "bg-emerald-50 text-emerald-700 border border-emerald-200",
  },
  sfx: {
    label: "SFX",
    className: "bg-slate-100 text-slate-600 border border-slate-200",
  },
  label: {
    label: "Label",
    className: "bg-slate-100 text-slate-600 border border-slate-200",
  },
  onscreen_text: {
    label: "On-screen",
    className: "bg-cyan-50 text-cyan-700 border border-cyan-200",
  },
  unknown: {
    label: "Unknown",
    className: "bg-slate-100 text-slate-500 border border-slate-200",
  },
};

export function UtteranceLine({
  episodeId,
  utterance,
  isSelected,
  selectedTokenId,
  selectedGrammarPatternId = null,
  settings = DEFAULT_USER_SETTINGS,
  onSelect,
}: UtteranceLineProps) {
  const segments = buildSegments(utterance);
  const tokenButtonRefs = useRef<Array<HTMLButtonElement | null>>([]);
  tokenButtonRefs.current = [];

  const cueType = utterance.cue_type ?? "dialogue";
  const cueTypeBadge = cueType !== "dialogue" ? CUE_TYPE_BADGES[cueType] : undefined;
  const hasExplicitSpeaker =
    utterance.speaker_attribution === "explicit" && Boolean(utterance.speaker_name);
  const speakerHintText = hasExplicitSpeaker
    ? utterance.speaker_name
    : utterance.speaker_cluster
      ? utterance.speaker_cluster.replace("_", " ")
      : null;

  function selectWholeUtterance() {
    onSelect({
      episodeId,
      utterance,
      selectionType: "utterance",
      selectedText: utterance.text,
      startOffsetUtf16: 0,
      endOffsetUtf16: utterance.text.length,
    });
  }

  function selectToken(token: TokenSpan, event: React.MouseEvent | React.KeyboardEvent) {
    event.stopPropagation();
    onSelect({
      episodeId,
      utterance,
      selectionType: "word",
      selectedText: sliceUtf16(
        utterance.text,
        token.utterance_start_utf16,
        token.utterance_end_utf16
      ),
      startOffsetUtf16: token.utterance_start_utf16,
      endOffsetUtf16: token.utterance_end_utf16,
      token,
    });
  }

  function selectGrammar(match: GrammarMatch, event: React.MouseEvent) {
    event.stopPropagation();
    onSelect({
      episodeId,
      utterance,
      selectionType: "grammar",
      selectedText: sliceUtf16(
        utterance.text,
        match.utterance_start_utf16,
        match.utterance_end_utf16
      ),
      startOffsetUtf16: match.utterance_start_utf16,
      endOffsetUtf16: match.utterance_end_utf16,
      grammarMatch: match,
    });
  }

  function handleTokenKeyDown(
    buttonIndex: number,
    event: React.KeyboardEvent<HTMLButtonElement>
  ) {
    const buttons = tokenButtonRefs.current.filter(
      (el): el is HTMLButtonElement => el !== null
    );
    if (buttons.length === 0) {
      return;
    }

    if (event.key === "ArrowRight") {
      event.preventDefault();
      event.stopPropagation();
      const next = buttons[(buttonIndex + 1) % buttons.length];
      next?.focus();
    } else if (event.key === "ArrowLeft") {
      event.preventDefault();
      event.stopPropagation();
      const prev = buttons[(buttonIndex - 1 + buttons.length) % buttons.length];
      prev?.focus();
    }
  }

  let clickableIdx = 0;

  return (
    <div
      role="article"
      tabIndex={0}
      aria-label={`Utterance ${utterance.utterance_order + 1}`}
      onClick={selectWholeUtterance}
      onKeyDown={(e) => {
        if (e.target === e.currentTarget && (e.key === "Enter" || e.key === " ")) {
          e.preventDefault();
          selectWholeUtterance();
        }
      }}
      className={`group rounded-xl border px-4 py-3 transition-colors cursor-pointer focus:outline-none focus:ring-2 focus:ring-indigo-400 ${
        isSelected
          ? "border-indigo-500 bg-indigo-50/60 shadow-xs"
          : "border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50/70"
      }`}
    >
      <div className="flex items-start justify-between gap-3">
        <div className="flex-1 text-lg leading-loose text-slate-900 whitespace-pre-wrap break-words">
          {segments.map((seg) => {
            if (!seg.token) {
              return <span key={seg.key}>{seg.text}</span>;
            }
            const tok = seg.token;
            if (tok.pos === "punctuation" || tok.pos === "symbol") {
              return <span key={seg.key}>{seg.text}</span>;
            }

            const isTokSelected = tok.id === selectedTokenId;
            const annotation = getTokenDisplayAnnotation(tok, settings);
            const showRuby = shouldShowFurigana(tok, settings.furigana_enabled);
            const currentIdx = clickableIdx++;

            return (
              <button
                key={seg.key}
                ref={(el) => {
                  tokenButtonRefs.current[currentIdx] = el;
                }}
                type="button"
                onClick={(e) => selectToken(tok, e)}
                onKeyDown={(e) => handleTokenKeyDown(currentIdx, e)}
                data-difficulty-category={annotation.category}
                data-alignment={tok.alignment}
                title={annotation.ariaLabel}
                aria-label={annotation.ariaLabel}
                className={`inline-flex items-baseline gap-0.5 rounded px-0.5 mx-[1px] transition-colors focus:outline-none focus:ring-2 focus:ring-indigo-500 ${
                  isTokSelected
                    ? "bg-indigo-600 text-white"
                    : annotation.className
                }`}
              >
                {showRuby ? (
                  <ruby>
                    {seg.text}
                    <rt
                      className={`text-[10px] font-normal select-none ${
                        isTokSelected ? "text-indigo-100" : "text-slate-500"
                      }`}
                    >
                      {tok.reading}
                    </rt>
                  </ruby>
                ) : (
                  <span>{seg.text}</span>
                )}
                {annotation.badgeText && (
                  <span
                    aria-hidden="true"
                    className={`ml-0.5 rounded px-1 text-[9px] font-semibold leading-tight uppercase ${
                      isTokSelected
                        ? "bg-indigo-500 text-white"
                        : annotation.category === "one_above"
                          ? "bg-amber-200/80 text-amber-950"
                          : annotation.category === "two_plus_above"
                            ? "bg-rose-200/80 text-rose-950"
                            : "bg-slate-200/80 text-slate-700"
                    }`}
                  >
                    {annotation.badgeText}
                  </span>
                )}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-1.5 shrink-0 pt-1">
          {cueTypeBadge && (
            <span
              data-cue-type-badge={cueType}
              className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${cueTypeBadge.className}`}
            >
              {cueTypeBadge.label}
            </span>
          )}
          {utterance.is_offscreen && (
            <span className="rounded-full border border-slate-200 bg-slate-50 px-2 py-0.5 text-[10px] font-medium text-slate-600">
              Off-screen
            </span>
          )}
          {speakerHintText && (
            <span
              data-speaker-attribution={hasExplicitSpeaker ? "explicit" : "cluster"}
              title={
                hasExplicitSpeaker
                  ? `Explicit subtitle speaker label: ${speakerHintText}`
                  : "Anonymous subtitle colour cluster (not an identified character)"
              }
              className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                hasExplicitSpeaker
                  ? "border border-indigo-200 bg-indigo-50 text-indigo-700"
                  : "border border-slate-200 bg-slate-50 text-slate-500"
              }`}
            >
              {speakerHintText}
            </span>
          )}
          {utterance.cue_ids.length > 1 && (
            <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600">
              {utterance.cue_ids.length} cues
            </span>
          )}
          <span className="text-[11px] font-mono text-slate-400">
            #{utterance.utterance_order + 1}
          </span>
        </div>
      </div>

      {utterance.grammar_matches && utterance.grammar_matches.length > 0 && (
        <div
          aria-label="Detected grammar patterns"
          className="mt-2 flex flex-wrap items-center gap-1.5 border-t border-slate-100 pt-2"
        >
          <span className="text-[10px] font-semibold uppercase tracking-wide text-teal-800">
            Grammar:
          </span>
          {utterance.grammar_matches.map((gm) => {
            const isGrammarSelected =
              isSelected && selectedGrammarPatternId === gm.pattern_id;
            return (
              <button
                key={`${gm.pattern_id}-${gm.utterance_start_utf16}-${gm.utterance_end_utf16}`}
                type="button"
                onClick={(e) => selectGrammar(gm, e)}
                aria-label={`Grammar pattern ${gm.pattern} (${gm.level_estimate}, ${gm.confidence} confidence): ${gm.function}`}
                className={`inline-flex items-center gap-1 rounded-full border border-dashed px-2 py-0.5 text-[11px] transition-colors focus:outline-none focus:ring-2 focus:ring-teal-500 ${
                  isGrammarSelected
                    ? "border-teal-700 bg-teal-600 text-white"
                    : "border-teal-500 bg-teal-50/80 text-teal-900 hover:bg-teal-100"
                }`}
              >
                <span className="font-medium">{gm.pattern}</span>
                <span className="opacity-80">
                  ({gm.level_estimate} · {gm.confidence})
                </span>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
