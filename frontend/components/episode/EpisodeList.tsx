"use client";

import React, { useState } from "react";
import type { Episode, EpisodeUpdate } from "../../types/api";

interface EpisodeListProps {
  episodes: Episode[];
  selectedEpisodeId: string | null;
  onSelect: (episodeId: string) => void;
  onUpdate: (episodeId: string, payload: EpisodeUpdate) => Promise<void>;
  onDelete: (episodeId: string) => Promise<void>;
}

export function EpisodeList({
  episodes,
  selectedEpisodeId,
  onSelect,
  onUpdate,
  onDelete,
}: EpisodeListProps) {
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editTitle, setEditTitle] = useState("");
  const [editDisplayTitle, setEditDisplayTitle] = useState("");
  const [busyId, setBusyId] = useState<string | null>(null);

  function startEdit(ep: Episode) {
    setEditingId(ep.id);
    setEditTitle(ep.anime_title);
    setEditDisplayTitle(ep.display_title ?? "");
  }

  async function saveEdit(ep: Episode) {
    setBusyId(ep.id);
    try {
      await onUpdate(ep.id, {
        anime_title: editTitle.trim() || ep.anime_title,
        season_number: ep.season_number,
        episode_number: ep.episode_number,
        display_title: editDisplayTitle.trim() || null,
      });
      setEditingId(null);
    } finally {
      setBusyId(null);
    }
  }

  async function handleDelete(episodeId: string) {
    setBusyId(episodeId);
    try {
      await onDelete(episodeId);
    } finally {
      setBusyId(null);
    }
  }

  if (episodes.length === 0) {
    return (
      <div className="rounded-xl border border-dashed border-slate-300 bg-white p-4 text-xs text-slate-500">
        No episodes uploaded yet. Upload a Japanese .srt or .vtt file above to start reading.
      </div>
    );
  }

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-3 shadow-xs space-y-2">
      <h2 className="text-xs font-semibold uppercase tracking-wide text-slate-500 px-1">
        Episodes ({episodes.length})
      </h2>
      <ul className="space-y-1.5">
        {episodes.map((ep) => {
          const isSelected = ep.id === selectedEpisodeId;
          const isEditing = ep.id === editingId;
          return (
            <li
              key={ep.id}
              className={`rounded-lg border p-2.5 transition-colors ${
                isSelected
                  ? "border-indigo-500 bg-indigo-50/50"
                  : "border-slate-200 hover:bg-slate-50"
              }`}
            >
              {isEditing ? (
                <div className="space-y-2">
                  <input
                    type="text"
                    value={editTitle}
                    onChange={(e) => setEditTitle(e.target.value)}
                    aria-label="Edit anime title"
                    className="w-full rounded border border-slate-300 px-2 py-1 text-xs"
                  />
                  <input
                    type="text"
                    value={editDisplayTitle}
                    onChange={(e) => setEditDisplayTitle(e.target.value)}
                    aria-label="Edit display title"
                    placeholder="Display label"
                    className="w-full rounded border border-slate-300 px-2 py-1 text-xs"
                  />
                  <div className="flex gap-2">
                    <button
                      type="button"
                      disabled={busyId === ep.id}
                      onClick={() => saveEdit(ep)}
                      className="rounded bg-slate-900 px-2 py-1 text-[11px] font-medium text-white"
                    >
                      Save
                    </button>
                    <button
                      type="button"
                      onClick={() => setEditingId(null)}
                      className="rounded border border-slate-300 px-2 py-1 text-[11px] text-slate-700"
                    >
                      Cancel
                    </button>
                  </div>
                </div>
              ) : (
                <div className="flex items-start justify-between gap-2">
                  <button
                    type="button"
                    onClick={() => onSelect(ep.id)}
                    className="text-left flex-1 min-w-0"
                  >
                    <p className="text-sm font-medium text-slate-900 truncate">
                      {ep.display_title || ep.anime_title}
                    </p>
                    <p className="text-[11px] text-slate-500 truncate">
                      {ep.subtitle_format.toUpperCase()} · {ep.utterance_count} utterances ·{" "}
                      {ep.cue_count} cues
                    </p>
                  </button>
                  <div className="flex items-center gap-1 shrink-0">
                    <button
                      type="button"
                      onClick={() => startEdit(ep)}
                      className="rounded px-1.5 py-1 text-[11px] text-slate-600 hover:bg-slate-200/70"
                    >
                      Edit
                    </button>
                    <button
                      type="button"
                      disabled={busyId === ep.id}
                      onClick={() => handleDelete(ep.id)}
                      className="rounded px-1.5 py-1 text-[11px] text-red-600 hover:bg-red-50"
                    >
                      Delete
                    </button>
                  </div>
                </div>
              )}
            </li>
          );
        })}
      </ul>
    </div>
  );
}
