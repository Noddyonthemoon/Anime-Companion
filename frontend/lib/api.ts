import type {
  AnalysisRequest,
  AnalysisResponse,
  DictionaryLookupResponse,
  EncodingPreviewResponse,
  Episode,
  EpisodeContextsResponse,
  EpisodeUpdate,
  EpisodeUtterancesResponse,
  ExampleSearchResponse,
  HealthResponse,
  SequenceBoundaryAdjustRequest,
  UserSettings,
  UserSettingsUpdate,
} from "../types/api";

const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE_URL?.replace(/\/$/, "") ?? "http://127.0.0.1:8000";

export class ApiError extends Error {
  status: number;
  detail: unknown;

  constructor(message: string, status: number, detail: unknown) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function parseResponse<T>(res: Response): Promise<T> {
  const text = await res.text();
  let data: unknown = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = { detail: text };
    }
  }
  if (!res.ok) {
    const detail = (data as { detail?: unknown } | null)?.detail ?? res.statusText;
    const msg =
      typeof detail === "string"
        ? detail
        : typeof detail === "object" && detail !== null && "message" in detail
          ? String((detail as { message: unknown }).message)
          : `Request failed (${res.status})`;
    throw new ApiError(msg, res.status, detail);
  }
  return data as T;
}

async function requestJson<T>(input: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(input, init);
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw err;
    }
    const rawMsg = err instanceof Error ? err.message : "";
    const friendly =
      rawMsg === "Load failed" || rawMsg === "Failed to fetch"
        ? "Could not reach backend API (connection interrupted or server offline)."
        : rawMsg || "Network error while contacting backend API.";
    throw new ApiError(friendly, 0, null);
  }
  return parseResponse<T>(res);
}

export async function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>(`${API_BASE}/api/health`, { cache: "no-store" });
}

export async function listEpisodes(): Promise<Episode[]> {
  const data = await requestJson<{ episodes: Episode[] }>(`${API_BASE}/api/episodes`, {
    cache: "no-store",
  });
  return data.episodes;
}

export async function previewUpload(
  file: File,
  encoding?: string
): Promise<EncodingPreviewResponse> {
  const form = new FormData();
  form.append("file", file);
  if (encoding) {
    form.append("encoding", encoding);
  }
  return requestJson<EncodingPreviewResponse>(`${API_BASE}/api/episodes/preview`, {
    method: "POST",
    body: form,
  });
}

export async function uploadEpisode(params: {
  file: File;
  animeTitle: string;
  seasonNumber?: number | null;
  episodeNumber?: number | null;
  displayTitle?: string | null;
  encoding?: string;
  skipSequenceContext?: boolean;
}): Promise<Episode> {
  const form = new FormData();
  form.append("file", params.file);
  form.append("anime_title", params.animeTitle);
  if (params.seasonNumber !== undefined && params.seasonNumber !== null) {
    form.append("season_number", String(params.seasonNumber));
  }
  if (params.episodeNumber !== undefined && params.episodeNumber !== null) {
    form.append("episode_number", String(params.episodeNumber));
  }
  if (params.displayTitle) {
    form.append("display_title", params.displayTitle);
  }
  if (params.encoding) {
    form.append("encoding", params.encoding);
  }
  if (params.skipSequenceContext !== undefined) {
    form.append("skip_sequence_context", String(params.skipSequenceContext));
  }
  return requestJson<Episode>(`${API_BASE}/api/episodes`, {
    method: "POST",
    body: form,
  });
}

export async function updateEpisodeMetadata(
  episodeId: string,
  payload: EpisodeUpdate
): Promise<Episode> {
  const res = await fetch(`${API_BASE}/api/episodes/${encodeURIComponent(episodeId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseResponse<Episode>(res);
}

export async function deleteEpisode(episodeId: string): Promise<void> {
  const res = await fetch(`${API_BASE}/api/episodes/${encodeURIComponent(episodeId)}`, {
    method: "DELETE",
  });
  await parseResponse<{ deleted: boolean }>(res);
}

export async function fetchEpisodeUtterances(
  episodeId: string
): Promise<EpisodeUtterancesResponse> {
  const res = await fetch(
    `${API_BASE}/api/episodes/${encodeURIComponent(episodeId)}/utterances`,
    { cache: "no-store" }
  );
  return parseResponse<EpisodeUtterancesResponse>(res);
}

export async function requestAnalysis(
  payload: AnalysisRequest,
  signal?: AbortSignal
): Promise<AnalysisResponse> {
  const res = await fetch(`${API_BASE}/api/analysis`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
  return parseResponse<AnalysisResponse>(res);
}

export async function fetchAnalysis(
  analysisId: string,
  learnerLevel: string,
  signal?: AbortSignal
): Promise<AnalysisResponse> {
  const params = new URLSearchParams({ learner_level: learnerLevel });
  const res = await fetch(
    `${API_BASE}/api/analysis/${encodeURIComponent(analysisId)}?${params.toString()}`,
    { cache: "no-store", signal }
  );
  return parseResponse<AnalysisResponse>(res);
}

export async function requestDeepAnalysis(
  analysisId: string,
  learnerLevel: string,
  signal?: AbortSignal
): Promise<AnalysisResponse> {
  const res = await fetch(
    `${API_BASE}/api/analysis/${encodeURIComponent(analysisId)}/deep`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ learner_level: learnerLevel }),
      signal,
    }
  );
  return parseResponse<AnalysisResponse>(res);
}

export async function lookupDictionary(
  query: string,
  reading?: string | null,
  limit = 10
): Promise<DictionaryLookupResponse> {
  const params = new URLSearchParams({ query, limit: String(limit) });
  if (reading) {
    params.set("reading", reading);
  }
  const res = await fetch(`${API_BASE}/api/dictionary/lookup?${params.toString()}`, {
    cache: "no-store",
  });
  return parseResponse<DictionaryLookupResponse>(res);
}

export async function searchExamples(options: {
  lemma: string;
  reading?: string | null;
  senseId?: string | null;
  senseGloss?: string | null;
  registerPreference?: "written" | "neutral" | "colloquial" | "slang" | null;
  langDirection?: string;
  limit?: number;
}): Promise<ExampleSearchResponse> {
  const params = new URLSearchParams({
    lemma: options.lemma,
    limit: String(options.limit ?? 4),
    lang_direction: options.langDirection ?? "ja->en",
  });
  if (options.reading) params.set("reading", options.reading);
  if (options.senseId) params.set("sense_id", options.senseId);
  if (options.senseGloss) params.set("sense_gloss", options.senseGloss);
  if (options.registerPreference) params.set("register_preference", options.registerPreference);

  const res = await fetch(`${API_BASE}/api/examples/search?${params.toString()}`, {
    cache: "no-store",
  });
  return parseResponse<ExampleSearchResponse>(res);
}

export async function fetchSettings(): Promise<UserSettings> {
  const res = await fetch(`${API_BASE}/api/settings`, { cache: "no-store" });
  return parseResponse<UserSettings>(res);
}

export async function updateSettings(payload: UserSettingsUpdate): Promise<UserSettings> {
  const res = await fetch(`${API_BASE}/api/settings`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseResponse<UserSettings>(res);
}

export async function fetchEpisodeContexts(
  episodeId: string
): Promise<EpisodeContextsResponse> {
  const res = await fetch(
    `${API_BASE}/api/episodes/${encodeURIComponent(episodeId)}/contexts`,
    { cache: "no-store" }
  );
  return parseResponse<EpisodeContextsResponse>(res);
}

export async function triggerEpisodeSegmentation(
  episodeId: string,
  options?: { skipSequenceContext?: boolean; force?: boolean }
): Promise<EpisodeContextsResponse> {
  return requestJson<EpisodeContextsResponse>(
    `${API_BASE}/api/episodes/${encodeURIComponent(episodeId)}/segment`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        skip_sequence_context: options?.skipSequenceContext ?? false,
        force: options?.force ?? false,
      }),
    }
  );
}

export async function adjustSequenceBoundary(
  episodeId: string,
  payload: SequenceBoundaryAdjustRequest
): Promise<EpisodeContextsResponse> {
  return requestJson<EpisodeContextsResponse>(
    `${API_BASE}/api/episodes/${encodeURIComponent(episodeId)}/sequences/adjust`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }
  );
}
