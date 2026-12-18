"use client";

import React, { useState } from "react";
import { ApiError, previewUpload, uploadEpisode } from "../../lib/api";
import type { EncodingPreviewResponse, Episode } from "../../types/api";

interface EpisodeUploadProps {
  onUploaded: (episode: Episode) => void;
}

export function EpisodeUpload({ onUploaded }: EpisodeUploadProps) {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<EncodingPreviewResponse | null>(null);
  const [selectedEncoding, setSelectedEncoding] = useState<string>("");
  const [animeTitle, setAnimeTitle] = useState("");
  const [seasonNumber, setSeasonNumber] = useState("");
  const [episodeNumber, setEpisodeNumber] = useState("");
  const [displayTitle, setDisplayTitle] = useState("");
  const [skipSequenceContext, setSkipSequenceContext] = useState(false);
  const [isPreviewing, setIsPreviewing] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleFileChange(event: React.ChangeEvent<HTMLInputElement>) {
    const picked = event.target.files?.[0] ?? null;
    setFile(picked);
    setError(null);
    setPreview(null);
    if (!picked) {
      return;
    }

    setIsPreviewing(true);
    try {
      const result = await previewUpload(picked);
      setPreview(result);
      setSelectedEncoding(result.detected_encoding);
      setAnimeTitle(result.guess.anime_title);
      setSeasonNumber(result.guess.season_number !== null ? String(result.guess.season_number) : "");
      setEpisodeNumber(
        result.guess.episode_number !== null ? String(result.guess.episode_number) : ""
      );
      setDisplayTitle(result.guess.display_title ?? "");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not preview subtitle file.");
    } finally {
      setIsPreviewing(false);
    }
  }

  async function handleEncodingChange(encoding: string) {
    setSelectedEncoding(encoding);
    if (!file) return;
    setIsPreviewing(true);
    setError(null);
    try {
      const result = await previewUpload(file, encoding);
      setPreview(result);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Selected encoding failed to decode file.");
    } finally {
      setIsPreviewing(false);
    }
  }

  async function handleSubmit(event: React.FormEvent) {
    event.preventDefault();
    if (!file) {
      setError("Choose a .srt, .vtt, .ass, .ssa, or subtitle .txt file first.");
      return;
    }

    setIsUploading(true);
    setError(null);
    try {
      const created = await uploadEpisode({
        file,
        animeTitle: animeTitle.trim() || file.name,
        seasonNumber: seasonNumber.trim() ? Number(seasonNumber) : null,
        episodeNumber: episodeNumber.trim() ? Number(episodeNumber) : null,
        displayTitle: displayTitle.trim() || null,
        encoding: selectedEncoding || undefined,
        skipSequenceContext,
      });
      onUploaded(created);
      setFile(null);
      setPreview(null);
      setAnimeTitle("");
      setSeasonNumber("");
      setEpisodeNumber("");
      setDisplayTitle("");
      setSkipSequenceContext(false);
    } catch (err) {
      if (err instanceof ApiError && typeof err.detail === "object" && err.detail !== null) {
        const detailObj = err.detail as { code?: string; preview?: EncodingPreviewResponse };
        if (detailObj.code === "encoding_uncertain" && detailObj.preview) {
          setPreview(detailObj.preview);
          setSelectedEncoding(detailObj.preview.detected_encoding);
          setError("Encoding confidence is low. Please confirm the readable preview below.");
          return;
        }
      }
      setError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setIsUploading(false);
    }
  }

  return (
    <form
      onSubmit={handleSubmit}
      className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-3"
    >
      <div className="flex items-center justify-between">
        <h2 className="text-sm font-semibold text-slate-900">
          Upload Subtitle (.srt / .vtt / .ass / .ssa)
        </h2>
        {isPreviewing && <span className="text-xs text-slate-500">Inspecting file...</span>}
      </div>

      <div>
        <label className="block text-xs font-medium text-slate-600 mb-1" htmlFor="subtitle-file">
          Subtitle file
        </label>
        <input
          id="subtitle-file"
          type="file"
          accept=".srt,.vtt,.ass,.ssa,.txt,text/vtt,application/x-subrip"
          onChange={handleFileChange}
          className="block w-full text-xs text-slate-700 file:mr-3 file:rounded-md file:border-0 file:bg-slate-100 file:px-3 file:py-1.5 file:text-xs file:font-medium file:text-slate-800 hover:file:bg-slate-200"
        />
      </div>

      {preview && (
        <div className="space-y-3 border-t border-slate-100 pt-3">
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
            <div>
              <label className="block text-xs font-medium text-slate-600 mb-1" htmlFor="anime-title">
                Anime title
              </label>
              <input
                id="anime-title"
                type="text"
                value={animeTitle}
                onChange={(e) => setAnimeTitle(e.target.value)}
                required
                className="w-full rounded-md border border-slate-300 px-2.5 py-1.5 text-sm text-slate-900"
              />
            </div>
            <div>
              <label
                className="block text-xs font-medium text-slate-600 mb-1"
                htmlFor="display-title"
              >
                Display label
              </label>
              <input
                id="display-title"
                type="text"
                value={displayTitle}
                onChange={(e) => setDisplayTitle(e.target.value)}
                className="w-full rounded-md border border-slate-300 px-2.5 py-1.5 text-sm text-slate-900"
              />
            </div>
            <div>
              <label
                className="block text-xs font-medium text-slate-600 mb-1"
                htmlFor="season-number"
              >
                Season
              </label>
              <input
                id="season-number"
                type="number"
                min={0}
                value={seasonNumber}
                onChange={(e) => setSeasonNumber(e.target.value)}
                placeholder="Optional"
                className="w-full rounded-md border border-slate-300 px-2.5 py-1.5 text-sm text-slate-900"
              />
            </div>
            <div>
              <label
                className="block text-xs font-medium text-slate-600 mb-1"
                htmlFor="episode-number"
              >
                Episode
              </label>
              <input
                id="episode-number"
                type="number"
                min={0}
                value={episodeNumber}
                onChange={(e) => setEpisodeNumber(e.target.value)}
                placeholder="Optional"
                className="w-full rounded-md border border-slate-300 px-2.5 py-1.5 text-sm text-slate-900"
              />
            </div>
          </div>

          <div>
            <div className="flex items-center justify-between mb-1">
              <label className="text-xs font-medium text-slate-600" htmlFor="encoding-select">
                Encoding ({preview.detected_encoding}, {Math.round(preview.confidence * 100)}% confidence)
              </label>
              {preview.uncertain && (
                <span className="rounded bg-amber-100 px-1.5 py-0.5 text-[11px] font-medium text-amber-800">
                  Confirm encoding
                </span>
              )}
            </div>
            <select
              id="encoding-select"
              value={selectedEncoding}
              onChange={(e) => handleEncodingChange(e.target.value)}
              className="w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-900"
            >
              {preview.candidates.map((cand) => (
                <option key={cand.encoding} value={cand.encoding}>
                  {cand.encoding} {cand.is_recommended ? "(recommended)" : ""}
                </option>
              ))}
            </select>
            <div className="mt-2 rounded-md bg-slate-50 p-2 text-xs text-slate-700 border border-slate-200 max-h-24 overflow-y-auto">
              {(
                preview.candidates.find((c) => c.encoding === selectedEncoding)?.preview_lines ??
                preview.candidates[0]?.preview_lines ??
                []
              )
                .filter((line) => !line.includes("-->"))
                .slice(0, 4)
                .map((line, i) => (
                  <p key={i} className="truncate">
                    {line}
                  </p>
                ))}
            </div>
          </div>

          <label className="flex items-center gap-2 text-xs text-slate-700 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={skipSequenceContext}
              onChange={(e) => setSkipSequenceContext(e.target.checked)}
              className="h-3.5 w-3.5 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
            />
            <span>Skip sequence context (mark skipped; reading &amp; NLP work immediately)</span>
          </label>

          <button
            type="submit"
            disabled={isUploading || isPreviewing}
            className="w-full rounded-md bg-slate-900 px-3 py-2 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-50"
          >
            {isUploading ? "Parsing & Assembling Utterances..." : "Confirm & Open Episode"}
          </button>
        </div>
      )}

      {error && (
        <div role="alert" className="rounded-md bg-red-50 border border-red-200 p-2 text-xs text-red-700">
          {error}
        </div>
      )}
    </form>
  );
}
