"use client";

import React from "react";
import type { LearnerLevel, UserSettings, UserSettingsUpdate } from "../../types/api";

const LEARNER_LEVELS: LearnerLevel[] = ["N5", "N4", "N3", "N2", "N1"];

interface FuriganaToggleProps {
  enabled: boolean;
  onToggle: (enabled: boolean) => void;
}

export function FuriganaToggle({ enabled, onToggle }: FuriganaToggleProps) {
  return (
    <button
      type="button"
      aria-pressed={enabled}
      onClick={() => onToggle(!enabled)}
      className={`rounded-lg border px-2.5 py-1 text-xs font-medium transition-colors ${
        enabled
          ? "border-indigo-500 bg-indigo-50 text-indigo-800 hover:bg-indigo-100"
          : "border-slate-300 bg-white text-slate-700 hover:bg-slate-50"
      }`}
    >
      Furigana: {enabled ? "On" : "Off"}
    </button>
  );
}

interface JlptSettingsProps {
  settings: UserSettings;
  onChange: (patch: UserSettingsUpdate) => void;
  hideNonDialogue?: boolean;
  onToggleHideNonDialogue?: (hide: boolean) => void;
  hasNonDialogueLines?: boolean;
}

export function JlptSettings({
  settings,
  onChange,
  hideNonDialogue = false,
  onToggleHideNonDialogue,
  hasNonDialogueLines = false,
}: JlptSettingsProps) {
  return (
    <div
      aria-label="Reading display settings"
      className="flex flex-wrap items-center gap-3 rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-xs text-slate-700"
    >
      <label className="flex items-center gap-1.5">
        <span className="font-medium text-slate-600">JLPT level:</span>
        <select
          aria-label="Target JLPT level"
          value={settings.jlpt_level}
          onChange={(e) => onChange({ jlpt_level: e.target.value as LearnerLevel })}
          className="rounded-md border border-slate-300 bg-white px-2 py-1 text-xs font-medium text-slate-800"
        >
          {LEARNER_LEVELS.map((lvl) => (
            <option key={lvl} value={lvl}>
              {lvl}
            </option>
          ))}
        </select>
      </label>

      <FuriganaToggle
        enabled={settings.furigana_enabled}
        onToggle={(furigana_enabled) => onChange({ furigana_enabled })}
      />

      <label className="flex items-center gap-1.5 cursor-pointer select-none">
        <input
          type="checkbox"
          checked={settings.show_all_annotations}
          onChange={(e) => onChange({ show_all_annotations: e.target.checked })}
          className="h-3.5 w-3.5 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
        />
        <span>Show all annotations</span>
      </label>

      <label className="flex items-center gap-1.5 cursor-pointer select-none">
        <input
          type="checkbox"
          checked={Boolean(settings.auto_llm_below_level_single_token)}
          onChange={(e) => onChange({ auto_llm_below_level_single_token: e.target.checked })}
          className="h-3.5 w-3.5 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
        />
        <span>Auto-explain easy words</span>
      </label>

      {onToggleHideNonDialogue && hasNonDialogueLines && (
        <label className="flex items-center gap-1.5 cursor-pointer select-none">
          <input
            type="checkbox"
            checked={hideNonDialogue}
            onChange={(e) => onToggleHideNonDialogue(e.target.checked)}
            className="h-3.5 w-3.5 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
          />
          <span>Hide non-dialogue</span>
        </label>
      )}

      <label className="flex items-center gap-1.5">
        <span className="text-slate-600">Common speech top-N:</span>
        <input
          type="number"
          min={0}
          max={100000}
          step={250}
          aria-label="Common speech frequency threshold"
          value={settings.frequency_suppress_threshold}
          onChange={(e) => {
            const parsed = Number.parseInt(e.target.value, 10);
            if (!Number.isNaN(parsed) && parsed >= 0) {
              onChange({ frequency_suppress_threshold: parsed });
            }
          }}
          className="w-20 rounded-md border border-slate-300 bg-white px-2 py-1 text-xs font-mono text-slate-800"
        />
      </label>
    </div>
  );
}
