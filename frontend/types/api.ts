export interface HealthResponse {
  status: string;
  app_env: string;
  llm_provider: string;
  llm_model: string;
  database_ok: boolean;
  llm_model_available?: boolean | null;
  llm_status_detail?: string | null;
}

export interface EpisodeMetadataGuess {
  anime_title: string;
  season_number: number | null;
  episode_number: number | null;
  display_title: string | null;
}

export interface EncodingCandidate {
  encoding: string;
  preview_lines: string[];
  is_recommended: boolean;
}

export interface EncodingPreviewResponse {
  filename: string;
  subtitle_format: string;
  detected_encoding: string;
  confidence: number;
  uncertain: boolean;
  candidates: EncodingCandidate[];
  guess: EpisodeMetadataGuess;
}

export interface Episode {
  id: string;
  anime_title: string;
  season_number: number | null;
  episode_number: number | null;
  display_title: string | null;
  source_filename: string;
  subtitle_format: string;
  encoding_used: string;
  language: string;
  status: string;
  cue_count: number;
  utterance_count: number;
  sequence_count: number;
  parser_version: string;
  raw_to_display_transform_version: string;
  assembly_version: string;
  nlp_version: string;
  segmentation_version: string;
  segmentation_hash: string | null;
  sequence_status: string;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface EpisodeUpdate {
  anime_title: string;
  season_number: number | null;
  episode_number: number | null;
  display_title: string | null;
}

export interface RawSpanRef {
  cue_id: string;
  raw_start_utf16: number;
  raw_end_utf16: number;
}

export interface TokenSpan {
  id: string;
  cue_id: string;
  utterance_id: string;
  token_order: number;
  surface: string;
  lemma: string;
  reading: string | null;
  pos: string;
  conjugation: string | null;
  jlpt_level_estimate: string | null;
  jlpt_confidence: "low" | "medium" | "high" | null;
  jlpt_sense_id: string | null;
  frequency_rank: number | null;
  frequency_percentile: number | null;
  dictionary_entry_id: string | null;
  display_start_utf16: number;
  display_end_utf16: number;
  utterance_start_utf16: number;
  utterance_end_utf16: number;
  raw_span: RawSpanRef;
  alignment: "ok" | "unreliable";
}

export interface GrammarMatch {
  pattern_id: string;
  pattern: string;
  matched_text: string;
  function: string;
  level_estimate: string;
  confidence: "low" | "medium" | "high";
  utterance_start_utf16: number;
  utterance_end_utf16: number;
}

export interface CueOffsetMapItem {
  cue_id: string;
  utterance_start: number;
  utterance_end: number;
  cue_local_start: number;
  cue_local_end: number;
}

/** Public Utterance shape. Strictly excludes start_ms/end_ms and timecodes. */
export interface Utterance {
  id: string;
  episode_id: string;
  utterance_order: number;
  cue_ids: string[];
  text: string;
  start_cue_id: string;
  end_cue_id: string;
  cue_offset_map: CueOffsetMapItem[];
  assembly_strategy: string;
  assembly_version: string;
  sequence_id: string | null;
  cue_type?: string;
  learner_text?: string | null;
  speaker_name?: string | null;
  speaker_cluster?: string | null;
  speaker_attribution?: "explicit" | "unavailable";
  is_offscreen?: boolean;
  tokens: TokenSpan[];
  grammar_matches: GrammarMatch[];
}

export interface EpisodeUtterancesResponse {
  episode_id: string;
  status: string;
  utterance_count: number;
  utterances: Utterance[];
}

export type SelectionType = "word" | "phrase" | "grammar" | "utterance";
export type LearnerLevel = "N5" | "N4" | "N3" | "N2" | "N1";
export type AnalysisTier = "quick" | "deep";

export interface AnalysisRequest {
  episode_id?: string;
  cue_id?: string;
  utterance_id?: string;
  selection_type: SelectionType;
  selected_text: string;
  start_offset_utf16: number;
  end_offset_utf16?: number;
  learner_level?: LearnerLevel;
  tier?: AnalysisTier;
}

export interface OverlayTokenItem {
  surface: string;
  lemma: string;
  reading: string | null;
  jlpt_level_estimate: string | null;
  frequency_rank: number | null;
  common_in_speech: boolean;
}

export interface LearnerOverlay {
  learner_level: LearnerLevel;
  known_vocab_hash: string;
  above_level_items: OverlayTokenItem[];
  suppressed_items: string[];
  learner_notes: string[];
  overlay_cached: boolean;
}

export type ExampleRegister = "written" | "neutral" | "colloquial" | "slang";

export interface ExampleSourceStatus {
  source_name: string;
  available: boolean;
  corpus_version: string;
  licence: string | null;
  attribution: string;
  source_url: string | null;
  entry_count: number;
  default_register: ExampleRegister;
  note: string | null;
}

export interface ExampleLinkOut {
  label: string;
  url: string;
  note: string;
}

export interface ExampleItem {
  id?: string | null;
  lemma_or_phrase?: string | null;
  sense_id?: string | null;
  sentence: string;
  reading: string | null;
  translation: string;
  usage_note: string;
  sense: string;
  register: string;
  source_type: "corpus" | "ai_generated";
  source_name: string;
  source_url: string | null;
  licence: string | null;
  attribution?: string | null;
  corpus_version?: string | null;
  is_ai_generated?: boolean;
}

export interface ExampleSearchResponse {
  lemma_or_phrase: string;
  reading: string | null;
  sense_id: string | null;
  lang_direction: string;
  register_preference: ExampleRegister | null;
  requested_count: number;
  available_count: number;
  count_note: string;
  corpus_version: string;
  cached: boolean;
  examples: ExampleItem[];
  other_sense_examples: ExampleItem[];
  sources: ExampleSourceStatus[];
  link_outs: ExampleLinkOut[];
}

export interface AnalysisResponse {
  id: string;
  core_analysis_id?: string | null;
  episode_id: string | null;
  utterance_id: string | null;
  provider: string;
  model: string;
  tier: AnalysisTier;
  cached: boolean;
  is_mock: boolean;
  selection: {
    text: string;
    lemma: string;
    reading: string | null;
    selection_type: SelectionType;
    utterance_id: string | null;
    span_utf16: { start: number; end: number };
  };
  contextual_meaning: string;
  literal_meaning: string | null;
  natural_translation: string;
  why_this_expression: string;
  why_not_alternatives: string[];
  alternative_note?: string | null;
  matched_confusable_canonical?: string | null;
  nuance: {
    tone: string[];
    register: string;
    pragmatic_function: string;
    confidence: "low" | "medium" | "high";
    evidence_utterance_ids: string[];
  };
  grammar: Array<{
    pattern: string;
    function: string;
    level_estimate: string;
    confidence: "low" | "medium" | "high";
  }>;
  examples: ExampleItem[];
  other_sense_examples?: ExampleItem[];
  example_requested_count?: number | null;
  example_available_count?: number | null;
  example_count_note?: string | null;
  example_sources?: ExampleSourceStatus[];
  example_link_outs?: ExampleLinkOut[];
  other_important_uses: string[];
  related_expressions: string[];
  learner_notes?: string[];
  overlay?: LearnerOverlay | null;
  disclaimer: string | null;
}

export interface SelectionTarget {
  episodeId: string;
  utterance: Utterance;
  selectionType: SelectionType;
  selectedText: string;
  startOffsetUtf16: number;
  endOffsetUtf16: number;
  token?: TokenSpan;
  grammarMatch?: GrammarMatch;
}

export interface DictionarySense {
  part_of_speech: string[];
  glosses: string[];
  misc: string[];
  info: string[];
}

export interface DictionaryEntry {
  jmdict_id: string;
  kanji: string[];
  kana: string[];
  is_common: boolean;
  senses: DictionarySense[];
  jlpt_level_estimate: string | null;
  jlpt_confidence: "low" | "medium" | "high" | null;
  frequency_rank: number | null;
  frequency_percentile: number | null;
}

export interface DictionaryLookupResponse {
  query: string;
  reading: string | null;
  entries: DictionaryEntry[];
  attribution: string;
  licence: string;
  dataset_version: string;
}

export interface UserSettings {
  jlpt_level: LearnerLevel;
  furigana_enabled: boolean;
  show_all_annotations: boolean;
  frequency_suppress_threshold: number;
  preferred_translation_language: string;
  companion_mode_default: boolean;
  auto_llm_below_level_single_token?: boolean;
}

export type UserSettingsUpdate = Partial<UserSettings>;

export interface SequenceSetting {
  value: string | null;
  evidence: string;
}

export interface SequenceInference {
  claim: string;
  confidence: "low" | "medium" | "high";
  evidence_utterance_ids: string[];
}

/** Public SequenceContext shape. Strictly excludes timestamps and timecodes. */
export interface SequenceContext {
  sequence_id: string;
  sequence_order: number;
  utterance_ids: string[];
  summary: string;
  topic: string;
  participants: string[] | null;
  speaker_attribution: "unavailable" | "explicit";
  turn_order: string[];
  setting: SequenceSetting;
  tone: string[];
  register: string;
  emotional_progression: string[];
  inferences: SequenceInference[];
  unknowns: string[];
  confidence: "low" | "medium" | "high";
  prompt_version: string;
  schema_version: string;
  segmentation_version: string;
  segmentation_hash: string;
  is_manual_override: boolean;
}

export interface EpisodeContextsResponse {
  episode_id: string;
  status: string;
  sequence_status: string;
  segmentation_version: string;
  segmentation_hash: string | null;
  sequence_count: number;
  error_message?: string | null;
  sequences: SequenceContext[];
}

export interface SequenceBoundaryAdjustRequest {
  action: "merge_with_next" | "split_at_utterance";
  sequence_id: string;
  split_utterance_id?: string | null;
}
