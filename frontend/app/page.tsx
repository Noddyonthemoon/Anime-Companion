"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { AnalysisPanel } from "../components/analysis/AnalysisPanel";
import { EpisodeList } from "../components/episode/EpisodeList";
import { EpisodeUpload } from "../components/episode/EpisodeUpload";
import { SubtitleReader } from "../components/subtitles/SubtitleReader";
import {
  adjustSequenceBoundary,
  deleteEpisode,
  fetchEpisodeContexts,
  fetchEpisodeUtterances,
  fetchHealth,
  fetchSettings,
  listEpisodes,
  lookupDictionary,
  requestAnalysis,
  triggerEpisodeSegmentation,
  updateEpisodeMetadata,
  updateSettings,
} from "../lib/api";
import { DEFAULT_USER_SETTINGS } from "../lib/difficulty";
import type {
  AnalysisResponse,
  DictionaryLookupResponse,
  Episode,
  EpisodeUpdate,
  HealthResponse,
  LearnerLevel,
  SelectionTarget,
  SequenceBoundaryAdjustRequest,
  SequenceContext,
  UserSettings,
  UserSettingsUpdate,
  Utterance,
} from "../types/api";

const LEARNER_LEVELS: LearnerLevel[] = ["N5", "N4", "N3", "N2", "N1"];

export default function CompanionPage() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  const [episodes, setEpisodes] = useState<Episode[]>([]);
  const [selectedEpisodeId, setSelectedEpisodeId] = useState<string | null>(null);
  const [utterances, setUtterances] = useState<Utterance[]>([]);
  const [sequences, setSequences] = useState<SequenceContext[]>([]);
  const [sequenceStatus, setSequenceStatus] = useState<string>("pending");
  const [activeSequenceIndex, setActiveSequenceIndex] = useState<number>(0);
  const [sequenceBusy, setSequenceBusy] = useState<boolean>(false);
  const [loadingUtterances, setLoadingUtterances] = useState(false);
  const [readerError, setReaderError] = useState<string | null>(null);

  const [userSettings, setUserSettings] = useState<UserSettings>(DEFAULT_USER_SETTINGS);
  const [selection, setSelection] = useState<SelectionTarget | null>(null);
  const [analysis, setAnalysis] = useState<AnalysisResponse | null>(null);
  const [analysisLoading, setAnalysisLoading] = useState(false);
  const [analysisError, setAnalysisError] = useState<string | null>(null);

  const [dictionaryResult, setDictionaryResult] = useState<DictionaryLookupResponse | null>(null);
  const [dictionaryLoading, setDictionaryLoading] = useState(false);
  const [dictionaryError, setDictionaryError] = useState<string | null>(null);

  const activeAnalysisReqId = useRef(0);
  const activeDictReqId = useRef(0);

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
    fetchSettings()
      .then((res) => setUserSettings(res))
      .catch(() => {
        // Keep local defaults if backend is offline
      });
    loadEpisodes();
  }, [loadEpisodes]);

  const loadEpisodeData = useCallback(async (epId: string) => {
    const [uttRes, ctxRes] = await Promise.all([
      fetchEpisodeUtterances(epId),
      fetchEpisodeContexts(epId),
    ]);
    return { uttRes, ctxRes };
  }, []);

  useEffect(() => {
    if (!selectedEpisodeId) {
      setUtterances([]);
      setSequences([]);
      setSequenceStatus("pending");
      setActiveSequenceIndex(0);
      return;
    }
    let cancelled = false;
    setLoadingUtterances(true);
    setReaderError(null);
    setSelection(null);
    setAnalysis(null);
    setDictionaryResult(null);
    setActiveSequenceIndex(0);

    loadEpisodeData(selectedEpisodeId)
      .then(({ uttRes, ctxRes }) => {
        if (!cancelled) {
          setUtterances(uttRes.utterances);
          setSequences(ctxRes.sequences);
          setSequenceStatus(ctxRes.sequence_status);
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
  }, [selectedEpisodeId, loadEpisodeData]);

  const handleUpdateSettings = useCallback(async (patch: UserSettingsUpdate) => {
    setUserSettings((prev) => ({ ...prev, ...patch }));
    try {
      const saved = await updateSettings(patch);
      setUserSettings(saved);
    } catch {
      // Keep optimistic UI state; reading view remains usable
    }
  }, []);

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
                learner_level: userSettings.jlpt_level,
                tier: "quick",
              }
            : {
                selection_type: "utterance",
                selected_text: "仕方ない",
                start_offset_utf16: 0,
                end_offset_utf16: 4,
                learner_level: userSettings.jlpt_level,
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
    [userSettings.jlpt_level]
  );

  const runDictionaryLookupFor = useCallback(async (target: SelectionTarget) => {
    if (target.selectionType !== "word") {
      setDictionaryResult(null);
      setDictionaryError(null);
      setDictionaryLoading(false);
      return;
    }

    const reqId = ++activeDictReqId.current;
    setDictionaryLoading(true);
    setDictionaryError(null);

    const query = target.token?.lemma || target.selectedText;
    const reading = target.token?.reading ?? null;
    try {
      const res = await lookupDictionary(query, reading, 5);
      if (reqId === activeDictReqId.current) {
        setDictionaryResult(res);
      }
    } catch (err) {
      if (reqId === activeDictReqId.current) {
        setDictionaryError(err instanceof Error ? err.message : "Dictionary lookup failed.");
      }
    } finally {
      if (reqId === activeDictReqId.current) {
        setDictionaryLoading(false);
      }
    }
  }, []);

  function handleSelect(target: SelectionTarget) {
    setSelection(target);
    if (target.utterance.sequence_id) {
      const seqIdx = sequences.findIndex(
        (s) => s.sequence_id === target.utterance.sequence_id
      );
      if (seqIdx >= 0) {
        setActiveSequenceIndex(seqIdx);
      }
    }
    runDictionaryLookupFor(target);
    runAnalysisFor(target);
  }

  function handleSelectSequence(index: number) {
    const safeIdx = Math.max(0, Math.min(sequences.length - 1, index));
    setActiveSequenceIndex(safeIdx);
    const seq = sequences[safeIdx];
    if (!seq || !selectedEpisodeId) {
      return;
    }
    const firstUtt = utterances.find((u) => u.id === seq.utterance_ids[0]);
    if (firstUtt) {
      setSelection({
        episodeId: selectedEpisodeId,
        utterance: firstUtt,
        selectionType: "utterance",
        selectedText: firstUtt.text,
        startOffsetUtf16: 0,
        endOffsetUtf16: firstUtt.text.length,
      });
    }
  }

  async function handleGenerateSequenceContext(options?: {
    skipSequenceContext?: boolean;
    force?: boolean;
  }) {
    if (!selectedEpisodeId) {
      return;
    }
    setSequenceBusy(true);
    setReaderError(null);
    try {
      const ctxRes = await triggerEpisodeSegmentation(selectedEpisodeId, options);
      const uttRes = await fetchEpisodeUtterances(selectedEpisodeId);
      setSequences(ctxRes.sequences);
      setSequenceStatus(ctxRes.sequence_status);
      setUtterances(uttRes.utterances);
      setActiveSequenceIndex(0);
      loadEpisodes();
    } catch (err) {
      setReaderError(
        err instanceof Error ? err.message : "Failed to generate sequence context."
      );
    } finally {
      setSequenceBusy(false);
    }
  }

  async function handleAdjustBoundary(payload: SequenceBoundaryAdjustRequest) {
    if (!selectedEpisodeId) {
      return;
    }
    setSequenceBusy(true);
    setReaderError(null);
    try {
      const ctxRes = await adjustSequenceBoundary(selectedEpisodeId, payload);
      const uttRes = await fetchEpisodeUtterances(selectedEpisodeId);
      setSequences(ctxRes.sequences);
      setSequenceStatus(ctxRes.sequence_status);
      setUtterances(uttRes.utterances);
      setActiveSequenceIndex((prev) =>
        Math.max(0, Math.min(ctxRes.sequences.length - 1, prev))
      );
      loadEpisodes();
    } catch (err) {
      setReaderError(
        err instanceof Error ? err.message : "Failed to adjust sequence boundary."
      );
    } finally {
      setSequenceBusy(false);
    }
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
              Utterance-focused subtitle reading · Milestone 3
            </p>
          </div>

          <div className="flex items-center gap-3">
            <label className="flex items-center gap-1.5 text-xs text-slate-600">
              <span>JLPT filter:</span>
              <select
                value={userSettings.jlpt_level}
                onChange={(e) =>
                  handleUpdateSettings({ jlpt_level: e.target.value as LearnerLevel })
                }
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
              sequences={sequences}
              sequenceStatus={sequenceStatus}
              activeSequenceIndex={activeSequenceIndex}
              sequenceBusy={sequenceBusy}
              isLoading={loadingUtterances}
              error={readerError}
              selectedSelection={selection}
              settings={userSettings}
              onUpdateSettings={handleUpdateSettings}
              onSelectSequence={handleSelectSequence}
              onGenerateSequenceContext={handleGenerateSequenceContext}
              onAdjustBoundary={handleAdjustBoundary}
              onSelect={handleSelect}
            />
          </div>

          <div className="lg:col-span-5">
            <AnalysisPanel
              health={health}
              learnerLevel={userSettings.jlpt_level}
              frequencyThreshold={userSettings.frequency_suppress_threshold}
              selection={selection}
              analysis={analysis}
              isLoading={analysisLoading}
              error={analysisError}
              dictionaryResult={dictionaryResult}
              dictionaryLoading={dictionaryLoading}
              dictionaryError={dictionaryError}
              onRunSmokeAnalysis={() => runAnalysisFor(selection)}
            />
          </div>
        </div>
      </main>
    </div>
  );
}
