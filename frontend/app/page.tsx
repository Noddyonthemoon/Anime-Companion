"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { AnalysisPanel } from "../components/analysis/AnalysisPanel";
import { EpisodeList } from "../components/episode/EpisodeList";
import { EpisodeUpload } from "../components/episode/EpisodeUpload";
import { SubtitleReader } from "../components/subtitles/SubtitleReader";
import {
  deleteEpisode,
  fetchEpisodeUtterances,
  fetchHealth,
  listEpisodes,
  requestAnalysis,
  updateEpisodeMetadata,
} from "../lib/api";
import type {
  AnalysisResponse,
  Episode,
  EpisodeUpdate,
  HealthResponse,
  LearnerLevel,
  SelectionTarget,
  Utterance,
} from "../types/api";

const LEARNER_LEVELS: LearnerLevel[] = ["N5", "N4", "N3", "N2", "N1"];

export default function CompanionPage() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  const [episodes, setEpisodes] = useState<Episode[]>([]);
  const [selectedEpisodeId, setSelectedEpisodeId] = useState<string | null>(null);
  const [utterances, setUtterances] = useState<Utterance[]>([]);
  const [loadingUtterances, setLoadingUtterances] = useState(false);
  const [readerError, setReaderError] = useState<string | null>(null);

  const [learnerLevel, setLearnerLevel] = useState<LearnerLevel>("N3");
  const [selection, setSelection] = useState<SelectionTarget | null>(null);
  const [analysis, setAnalysis] = useState<AnalysisResponse | null>(null);
  const [analysisLoading, setAnalysisLoading] = useState(false);
  const [analysisError, setAnalysisError] = useState<string | null>(null);

  const activeAnalysisReqId = useRef(0);

  const loadEpisodes = useCallback(async () => {
    try {
      const items = await listEpisodes();
      setEpisodes(items);
      if (items.length > 0 && !selectedEpisodeId) {
        setSelectedEpisodeId(items[0].id);
      }
    } catch (err) {
      setReaderError(err instanceof Error ? err.message : "Failed to load episodes.");
    }
  }, [selectedEpisodeId]);

  useEffect(() => {
    fetchHealth()
      .then((res) => {
        setHealth(res);
        setHealthError(null);
      })
      .catch((err) => {
        setHealthError(err instanceof Error ? err.message : "Backend health check failed.");
      });
    loadEpisodes();
  }, [loadEpisodes]);

  useEffect(() => {
    if (!selectedEpisodeId) {
      setUtterances([]);
      return;
    }
    let cancelled = false;
    setLoadingUtterances(true);
    setReaderError(null);
    setSelection(null);
    setAnalysis(null);

    fetchEpisodeUtterances(selectedEpisodeId)
      .then((res) => {
        if (!cancelled) {
          setUtterances(res.utterances);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setReaderError(err instanceof Error ? err.message : "Failed to load utterances.");
        }
      })
      .finally(() => {
        if (!cancelled) {
          setLoadingUtterances(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [selectedEpisodeId]);

  const runAnalysisFor = useCallback(
    async (target: SelectionTarget | null) => {
      const reqId = ++activeAnalysisReqId.current;
      setAnalysisLoading(true);
      setAnalysisError(null);

      try {
        const res = await requestAnalysis(
          target
            ? {
                episode_id: target.episodeId,
                utterance_id: target.utterance.id,
                selection_type: target.selectionType,
                selected_text: target.selectedText,
                start_offset_utf16: target.startOffsetUtf16,
                end_offset_utf16: target.endOffsetUtf16,
                learner_level: learnerLevel,
                tier: "quick",
              }
            : {
                selection_type: "utterance",
                selected_text: "仕方ない",
                start_offset_utf16: 0,
                end_offset_utf16: 4,
                learner_level: learnerLevel,
                tier: "quick",
              }
        );
        if (reqId === activeAnalysisReqId.current) {
          setAnalysis(res);
        }
      } catch (err) {
        if (reqId === activeAnalysisReqId.current) {
          setAnalysisError(err instanceof Error ? err.message : "Analysis request failed.");
        }
      } finally {
        if (reqId === activeAnalysisReqId.current) {
          setAnalysisLoading(false);
        }
      }
    },
    [learnerLevel]
  );

  function handleSelect(target: SelectionTarget) {
    setSelection(target);
    runAnalysisFor(target);
  }

  function handleUploaded(ep: Episode) {
    setEpisodes((prev) => [ep, ...prev]);
    setSelectedEpisodeId(ep.id);
  }

  async function handleUpdateEpisode(episodeId: string, payload: EpisodeUpdate) {
    const updated = await updateEpisodeMetadata(episodeId, payload);
    setEpisodes((prev) => prev.map((ep) => (ep.id === episodeId ? updated : ep)));
  }

  async function handleDeleteEpisode(episodeId: string) {
    await deleteEpisode(episodeId);
    setEpisodes((prev) => {
      const remaining = prev.filter((ep) => ep.id !== episodeId);
      if (selectedEpisodeId === episodeId) {
        setSelectedEpisodeId(remaining[0]?.id ?? null);
      }
      return remaining;
    });
  }

  const selectedEpisode = episodes.find((e) => e.id === selectedEpisodeId) ?? null;

  return (
    <div className="min-h-screen bg-slate-50">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3 sm:px-6">
          <div>
            <h1 className="text-lg font-bold text-slate-900">
              Anime Japanese Learning Companion
            </h1>
            <p className="text-xs text-slate-500">
              Utterance-focused subtitle reading · Milestone 1
            </p>
          </div>

          <div className="flex items-center gap-3">
            <label className="flex items-center gap-1.5 text-xs text-slate-600">
              <span>JLPT filter:</span>
              <select
                value={learnerLevel}
                onChange={(e) => setLearnerLevel(e.target.value as LearnerLevel)}
                className="rounded-md border border-slate-300 bg-white px-2 py-1 text-xs font-medium text-slate-800"
              >
                {LEARNER_LEVELS.map((lvl) => (
                  <option key={lvl} value={lvl}>
                    {lvl}
                  </option>
                ))}
              </select>
            </label>

            {health ? (
              <span className="rounded-full bg-emerald-50 border border-emerald-200 px-2.5 py-1 text-xs font-medium text-emerald-700">
                API {health.status} ({health.llm_provider})
              </span>
            ) : (
              <span className="rounded-full bg-red-50 border border-red-200 px-2.5 py-1 text-xs font-medium text-red-700">
                {healthError ? "API offline" : "Checking API..."}
              </span>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="lg:col-span-7 space-y-5">
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              <EpisodeUpload onUploaded={handleUploaded} />
              <EpisodeList
                episodes={episodes}
                selectedEpisodeId={selectedEpisodeId}
                onSelect={setSelectedEpisodeId}
                onUpdate={handleUpdateEpisode}
                onDelete={handleDeleteEpisode}
              />
            </div>

            <SubtitleReader
              episodeId={selectedEpisodeId}
              episodeTitle={
                selectedEpisode
                  ? selectedEpisode.display_title || selectedEpisode.anime_title
                  : null
              }
              utterances={utterances}
              isLoading={loadingUtterances}
              error={readerError}
              selectedSelection={selection}
              onSelect={handleSelect}
            />
          </div>

          <div className="lg:col-span-5">
            <AnalysisPanel
              health={health}
              learnerLevel={learnerLevel}
              selection={selection}
              analysis={analysis}
              isLoading={analysisLoading}
              error={analysisError}
              onRunSmokeAnalysis={() => runAnalysisFor(selection)}
            />
          </div>
        </div>
      </main>
    </div>
  );
}
