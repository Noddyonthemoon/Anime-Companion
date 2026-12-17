"use client";

import React from "react";

interface DifficultyLegendProps {
  learnerLevel: string;
  frequencyThreshold: number;
}

export function DifficultyLegend({
  learnerLevel,
  frequencyThreshold,
}: DifficultyLegendProps) {
  return (
    <section
      aria-label="Difficulty and annotation legend"
      className="rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-xs text-slate-700"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
          <span className="font-semibold text-slate-600">Vocab ({learnerLevel}):</span>

          <span className="inline-flex items-center gap-1">
            <span className="rounded bg-amber-50 border-b-2 border-amber-500 px-1.5 py-0.5 font-medium text-amber-950">
              +1 level
            </span>
            <span className="text-[11px] text-slate-500">1 above</span>
          </span>

          <span className="inline-flex items-center gap-1">
            <span className="rounded bg-rose-50 border-b-2 border-rose-600 px-1.5 py-0.5 font-medium text-rose-950">
              +2 levels
            </span>
            <span className="text-[11px] text-slate-500">2+ above</span>
          </span>

          <span className="inline-flex items-center gap-1">
            <span className="rounded bg-slate-100 border-b border-dashed border-slate-400 px-1.5 py-0.5 font-medium text-slate-800">
              common in speech
            </span>
            <span className="text-[11px] text-slate-500">
              top {frequencyThreshold.toLocaleString()} anime
            </span>
          </span>

          <span className="inline-flex items-center gap-1">
            <span className="border-b-2 border-dotted border-slate-400 px-1 py-0.5 text-slate-700">
              unclassified
            </span>
          </span>
        </div>

        <div className="flex items-center gap-1.5 border-l border-slate-200 pl-3">
          <span className="font-semibold text-slate-600">Grammar scale:</span>
          <span className="inline-flex items-center gap-1 rounded-full border border-dashed border-teal-500 bg-teal-50 px-2 py-0.5 text-[11px] font-medium text-teal-900">
            pattern · low confidence
          </span>
        </div>
      </div>
    </section>
  );
}
