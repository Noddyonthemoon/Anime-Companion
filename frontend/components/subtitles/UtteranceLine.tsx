"use client";

import React from "react";
import { sliceUtf16 } from "../../lib/utf16";
import type { SelectionTarget, TokenSpan, Utterance } from "../../types/api";

interface UtteranceLineProps {
  episodeId: string;
  utterance: Utterance;
  isSelected: boolean;
  selectedTokenId: string | null;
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

export function UtteranceLine({
  episodeId,
  utterance,
  isSelected,
  selectedTokenId,
  onSelect,
}: UtteranceLineProps) {
  const segments = buildSegments(utterance);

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

  return (
    <div
      role="article"
      aria-label={`Utterance ${utterance.utterance_order + 1}`}
      onClick={selectWholeUtterance}
      className={`group rounded-xl border px-4 py-3 transition-colors cursor-pointer ${
        isSelected
          ? "border-indigo-500 bg-indigo-50/60 shadow-xs"
          : "border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50/70"
      }`}
    >
      <div className="flex items-start justify-between gap-3">
        <div className="flex-1 text-lg leading-relaxed text-slate-900 whitespace-pre-wrap break-words">
          {segments.map((seg) => {
            if (!seg.token) {
              return <span key={seg.key}>{seg.text}</span>;
            }
            const tok = seg.token;
            const isTokSelected = tok.id === selectedTokenId;
            if (tok.pos === "punctuation") {
              return <span key={seg.key}>{seg.text}</span>;
            }
            return (
              <button
                key={seg.key}
                type="button"
                onClick={(e) => selectToken(tok, e)}
                className={`inline rounded px-0.5 transition-colors focus:outline-none focus:ring-2 focus:ring-indigo-400 ${
                  isTokSelected
                    ? "bg-indigo-600 text-white"
                    : "hover:bg-indigo-100 hover:text-indigo-950"
                }`}
                aria-label={`${tok.surface}`}
              >
                {seg.text}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-1.5 shrink-0 pt-1">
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
    </div>
  );
}
