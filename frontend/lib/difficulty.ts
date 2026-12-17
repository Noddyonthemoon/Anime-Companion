import type { LearnerLevel, SelectionTarget, TokenSpan, UserSettings } from "../types/api";

export const DEFAULT_USER_SETTINGS: UserSettings = {
  jlpt_level: "N3",
  furigana_enabled: true,
  show_all_annotations: false,
  frequency_suppress_threshold: 2000,
  preferred_translation_language: "en",
  companion_mode_default: false,
  auto_llm_below_level_single_token: false,
};

const JLPT_NUMERIC_RANK: Record<LearnerLevel, number> = {
  N5: 5,
  N4: 4,
  N3: 3,
  N2: 2,
  N1: 1,
};

export type TokenDifficultyCategory =
  | "none"
  | "suppressed"
  | "at_or_below"
  | "common_in_speech"
  | "one_above"
  | "two_plus_above"
  | "unclassified";

export interface TokenDisplayAnnotation {
  category: TokenDifficultyCategory;
  isColourFlagged: boolean;
  isCommonInSpeech: boolean;
  badgeText: string | null;
  className: string;
  ariaLabel: string;
}

const KANJI_RE = /[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff\u3005]/;

export function hasKanji(text: string): boolean {
  return KANJI_RE.test(text);
}

export function shouldShowFurigana(token: TokenSpan, furiganaEnabled: boolean): boolean {
  if (!furiganaEnabled) {
    return false;
  }
  if (!token.reading || token.pos === "punctuation" || token.pos === "symbol") {
    return false;
  }
  return hasKanji(token.surface) && token.reading !== token.surface;
}

export function isCommonInSpeech(
  frequencyRank: number | null | undefined,
  threshold: number
): boolean {
  return (
    frequencyRank !== null &&
    frequencyRank !== undefined &&
    threshold > 0 &&
    frequencyRank <= threshold
  );
}

function parseJlptRank(level: string | null | undefined): number | null {
  if (!level) {
    return null;
  }
  const upper = level.toUpperCase() as LearnerLevel;
  return upper in JLPT_NUMERIC_RANK ? JLPT_NUMERIC_RANK[upper] : null;
}

export function isTokenCommonInSpeech(
  token: Pick<TokenSpan, "pos" | "jlpt_level_estimate" | "frequency_rank">,
  settings: Pick<UserSettings, "jlpt_level" | "frequency_suppress_threshold">
): boolean {
  if (token.pos === "punctuation" || token.pos === "symbol") {
    return false;
  }
  const tokenRank = parseJlptRank(token.jlpt_level_estimate);
  if (tokenRank === null) {
    return false;
  }
  const learnerRank = JLPT_NUMERIC_RANK[settings.jlpt_level] ?? 3;
  const levelsAbove = learnerRank - tokenRank;
  if (levelsAbove < 1) {
    return false;
  }
  return isCommonInSpeech(token.frequency_rank, settings.frequency_suppress_threshold);
}

export function getTokenDisplayAnnotation(
  token: TokenSpan,
  settings: Pick<
    UserSettings,
    "jlpt_level" | "show_all_annotations" | "frequency_suppress_threshold"
  >
): TokenDisplayAnnotation {
  const readingNote = token.reading ? `, reading ${token.reading}` : "";

  if (token.pos === "punctuation" || token.pos === "symbol") {
    return {
      category: "none",
      isColourFlagged: false,
      isCommonInSpeech: false,
      badgeText: null,
      className: "",
      ariaLabel: token.surface,
    };
  }

  const tokenRank = parseJlptRank(token.jlpt_level_estimate);

  if (tokenRank === null) {
    return {
      category: "unclassified",
      isColourFlagged: false,
      isCommonInSpeech: false,
      badgeText: settings.show_all_annotations ? "?" : null,
      className: "border-b-2 border-dotted border-slate-400 hover:bg-slate-100",
      ariaLabel: `Unclassified vocabulary: ${token.surface}${readingNote}`,
    };
  }

  const levelLabel = token.jlpt_level_estimate!.toUpperCase();
  const learnerRank = JLPT_NUMERIC_RANK[settings.jlpt_level] ?? 3;
  const levelsAbove = learnerRank - tokenRank;

  if (levelsAbove <= 0) {
    if (settings.show_all_annotations) {
      return {
        category: "at_or_below",
        isColourFlagged: false,
        isCommonInSpeech: false,
        badgeText: levelLabel,
        className: "border-b border-slate-300 text-slate-900 hover:bg-slate-100",
        ariaLabel: `${levelLabel} vocabulary (at or below ${settings.jlpt_level}): ${token.surface}${readingNote}`,
      };
    }
    return {
      category: "suppressed",
      isColourFlagged: false,
      isCommonInSpeech: false,
      badgeText: null,
      className: "hover:bg-indigo-100 hover:text-indigo-950",
      ariaLabel: `${levelLabel} vocabulary: ${token.surface}${readingNote}`,
    };
  }

  if (isCommonInSpeech(token.frequency_rank, settings.frequency_suppress_threshold)) {
    return {
      category: "common_in_speech",
      isColourFlagged: false,
      isCommonInSpeech: true,
      badgeText: "common",
      className:
        "border-b border-dashed border-slate-400 bg-slate-100/70 text-slate-900 hover:bg-slate-200/70",
      ariaLabel: `${levelLabel} vocabulary, common in speech: ${token.surface}${readingNote}`,
    };
  }

  if (levelsAbove === 1) {
    return {
      category: "one_above",
      isColourFlagged: true,
      isCommonInSpeech: false,
      badgeText: levelLabel,
      className:
        "bg-amber-50 border-b-2 border-amber-500 text-amber-950 hover:bg-amber-100",
      ariaLabel: `${levelLabel} vocabulary, 1 level above ${settings.jlpt_level}: ${token.surface}${readingNote}`,
    };
  }

  return {
    category: "two_plus_above",
    isColourFlagged: true,
    isCommonInSpeech: false,
    badgeText: levelLabel,
    className:
      "bg-rose-50 border-b-2 border-rose-600 text-rose-950 hover:bg-rose-100",
    ariaLabel: `${levelLabel} vocabulary, 2+ levels above ${settings.jlpt_level}: ${token.surface}${readingNote}`,
  };
}

const SINGLE_TOKEN_CONFUSABLE_LEMMAS = new Set<string>([
  "仕方ない",
  "しかたない",
  "しょうがない",
  "つもり",
  "はず",
  "べき",
  "らしい",
  "みたい",
  "みたいだ",
]);

export function shouldAutoTriggerQuickAnalysis(
  target: SelectionTarget,
  settings: Pick<UserSettings, "jlpt_level" | "auto_llm_below_level_single_token">
): boolean {
  if (settings.auto_llm_below_level_single_token) {
    return true;
  }
  if (target.selectionType !== "word") {
    return true;
  }
  const token = target.token;
  if (!token) {
    return true;
  }

  // Overlap with detected grammar pattern -> auto-explain
  const matches = target.utterance.grammar_matches ?? [];
  if (
    matches.some(
      (gm) =>
        gm.utterance_end_utf16 > target.startOffsetUtf16 &&
        gm.utterance_start_utf16 < target.endOffsetUtf16
    )
  ) {
    return true;
  }

  if (SINGLE_TOKEN_CONFUSABLE_LEMMAS.has(token.lemma) || SINGLE_TOKEN_CONFUSABLE_LEMMAS.has(token.surface)) {
    return true;
  }

  const tokenRank = parseJlptRank(token.jlpt_level_estimate);
  if (tokenRank === null) {
    return true;
  }
  const learnerRank = JLPT_NUMERIC_RANK[settings.jlpt_level] ?? 3;
  // Above learner level -> auto-explain; at/below learner level -> local-first card until user clicks button
  return learnerRank - tokenRank >= 1;
}
