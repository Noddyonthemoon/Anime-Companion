"""Normalization, multi-EN collapsing, sense/register ranking, and diversity rules for M5."""

from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata

from app.services.examples.base import ExampleCandidate, RegisterLabel
from app.services.japanese_nlp.kana import katakana_to_hiragana

STRIP_PUNCT_RE = re.compile(
    r"[\s\u3000。、，．・！？…〜～ー「」『』（）\(\)\[\]【】《》〈〉\"'`.,!?;:／/\\\-–—]+"
)
EN_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")
STOPWORDS_EN = frozenset(
    {
        "a", "an", "the", "to", "of", "in", "on", "at", "for", "with", "by", "from",
        "as", "is", "are", "be", "or", "and", "it", "this", "that", "one", "up", "out",
    }
)

REGISTER_PREFERENCE_SCORES: dict[RegisterLabel, dict[RegisterLabel, int]] = {
    "colloquial": {"colloquial": 4, "slang": 2, "neutral": 2, "written": 0},
    "slang": {"slang": 4, "colloquial": 3, "neutral": 1, "written": 0},
    "neutral": {"neutral": 4, "colloquial": 2, "written": 2, "slang": 0},
    "written": {"written": 4, "neutral": 2, "colloquial": 0, "slang": 0},
}


@dataclass(frozen=True)
class RankedExamplesResult:
    examples: list[ExampleCandidate]
    other_sense_examples: list[ExampleCandidate]
    requested_count: int
    available_count: int
    count_note: str
    collapsed_duplicate_count: int


def normalize_japanese_sentence(sentence: str) -> str:
    """Normalize a JP sentence for near-duplicate detection (NFKC, strip punct/ws, fold kana)."""
    nfkc = unicodedata.normalize("NFKC", sentence or "")
    hira = katakana_to_hiragana(nfkc)
    return STRIP_PUNCT_RE.sub("", hira).lower()


def _parse_numeric_id(raw_id: str | None) -> tuple[int, int, str]:
    if not raw_id:
        return (1, 0, "")
    s = raw_id.strip()
    if s.isdigit():
        return (0, int(s), s)
    return (1, 0, s)


def _is_clean_non_fragment_english(text: str | None) -> bool:
    if not text:
        return False
    stripped = text.strip()
    words = EN_WORD_RE.findall(stripped)
    if len(words) < 3:
        return False
    last_char = stripped[-1]
    if last_char in (".", "?", "!"):
        return True
    if last_char in (",", ";", ":", "-", "—", "…", "("):
        return False
    return True


def _english_choice_sort_key(cand: ExampleCandidate) -> tuple:
    """Deterministic key (lower is better) for picking ONE EN translation per unique JP sentence."""
    has_sense = 0 if cand.sense_id else 1
    en_text = (cand.translation or "").strip()
    has_translation = 0 if en_text else 1
    is_clean = 0 if _is_clean_non_fragment_english(en_text) else 1
    en_len = len(en_text) if en_text else 999999
    en_id_key = _parse_numeric_id(cand.en_id)
    return (has_sense, has_translation, is_clean, en_len, en_id_key, cand.source_name)


def collapse_duplicate_sentences(
    candidates: list[ExampleCandidate],
) -> tuple[list[ExampleCandidate], int]:
    """Group by normalized Japanese sentence FIRST and pick one canonical EN translation per group."""
    groups: dict[str, list[ExampleCandidate]] = {}
    order: list[str] = []
    for cand in candidates:
        norm = normalize_japanese_sentence(cand.sentence)
        if not norm:
            continue
        if norm not in groups:
            groups[norm] = []
            order.append(norm)
        groups[norm].append(cand)

    collapsed: list[ExampleCandidate] = []
    removed = 0
    for key in order:
        bucket = groups[key]
        if len(bucket) == 1:
            collapsed.append(bucket[0])
        else:
            bucket_sorted = sorted(bucket, key=_english_choice_sort_key)
            collapsed.append(bucket_sorted[0])
            removed += len(bucket) - 1
    return collapsed, removed


def _extract_keywords(text: str | None) -> set[str]:
    if not text:
        return set()
    return {
        w.lower()
        for w in EN_WORD_RE.findall(text)
        if len(w) >= 3 and w.lower() not in STOPWORDS_EN
    }


def _sense_match_score(
    cand: ExampleCandidate,
    target_sense_id: str | None,
    target_sense_gloss: str | None,
) -> tuple[int, bool]:
    """Return `(score, is_other_sense)`.

    Score:
      3 = exact target sense_id match
      2 = gloss keyword overlap with target sense_gloss
      1 = unlinked general lemma match (no conflicting sense_id)
      0 = materially different linked sense (routed to `other_sense_examples`)
    """
    if target_sense_id:
        if cand.sense_id == target_sense_id:
            return (3, False)
        if cand.sense_id is not None and cand.sense_id != target_sense_id:
            return (0, True)

    target_kw = _extract_keywords(target_sense_gloss)
    if target_kw:
        cand_kw = _extract_keywords(cand.sense_gloss) | _extract_keywords(cand.translation)
        if cand.sense_id is not None and cand_kw:
            if target_kw & cand_kw:
                return (2, False)
            return (0, True)
        if cand.sense_id is None and (target_kw & _extract_keywords(cand.translation)):
            return (2, False)

    return (1, False)


def _naturalness_score(cand: ExampleCandidate) -> float:
    jp_len = len((cand.sentence or "").strip())
    score = 0.0
    if 8 <= jp_len <= 42:
        score += 2.0
    elif 4 <= jp_len <= 64:
        score += 1.0
    else:
        score -= 0.5

    if (cand.sentence or "").strip().endswith(("。", "？", "！", "?", "!")):
        score += 0.5
    if cand.translation and _is_clean_non_fragment_english(cand.translation):
        score += 1.0
    if "http://" in cand.sentence or "https://" in cand.sentence:
        score -= 3.0
    return score


def _register_score(cand: ExampleCandidate, register_preference: RegisterLabel | None) -> int:
    if not register_preference:
        return 0
    return REGISTER_PREFERENCE_SCORES.get(register_preference, {}).get(cand.register, 0)


def rank_and_select_examples(
    candidates: list[ExampleCandidate],
    *,
    limit: int = 4,
    target_sense_id: str | None = None,
    target_sense_gloss: str | None = None,
    register_preference: RegisterLabel | None = None,
    other_sense_cap: int = 4,
) -> RankedExamplesResult:
    """Collapse multi-EN duplicates, partition senses, rank, and apply source-diversity selection."""
    bounded_limit = max(0, limit)
    unique_candidates, collapsed_removed = collapse_duplicate_sentences(candidates)

    context_scored: list[tuple[tuple, ExampleCandidate]] = []
    other_scored: list[tuple[tuple, ExampleCandidate]] = []

    for cand in unique_candidates:
        s_score, is_other = _sense_match_score(cand, target_sense_id, target_sense_gloss)
        r_score = _register_score(cand, register_preference)
        n_score = _naturalness_score(cand)
        jp_id_tie = _parse_numeric_id(cand.jp_id)
        sort_key = (-s_score, -r_score, -n_score, jp_id_tie, cand.source_name, cand.sentence)
        if is_other:
            other_scored.append((sort_key, cand))
        else:
            context_scored.append((sort_key, cand))

    context_scored.sort(key=lambda item: item[0])
    other_scored.sort(key=lambda item: item[0])

    ordered_context = [item[1] for item in context_scored]
    distinct_sources = {c.source_name for c in ordered_context}

    # Diversity pass (AFTER collapsing to unique JP sentences):
    # - When >= 2 sources exist: apply 1-per-source-per-sense first, then fill remaining slots.
    # - When only 1 source exists: allow up to `limit` unique JP examples from that source.
    selected: list[ExampleCandidate] = []
    selected_norms: set[str] = set()

    if bounded_limit > 0:
        if len(distinct_sources) >= 2:
            used_source_sense: set[tuple[str, str]] = set()
            # Pass 1: enforce diversity across sources per sense bucket
            for cand in ordered_context:
                if len(selected) >= bounded_limit:
                    break
                sense_bucket = cand.sense_id or "_general_"
                pair = (cand.source_name, sense_bucket)
                if pair in used_source_sense:
                    continue
                norm = normalize_japanese_sentence(cand.sentence)
                if norm in selected_norms:
                    continue
                used_source_sense.add(pair)
                selected_norms.add(norm)
                selected.append(cand)

            # Pass 2: fill remaining slots from any source (still unique JP sentences)
            if len(selected) < bounded_limit:
                for cand in ordered_context:
                    if len(selected) >= bounded_limit:
                        break
                    norm = normalize_japanese_sentence(cand.sentence)
                    if norm in selected_norms:
                        continue
                    selected_norms.add(norm)
                    selected.append(cand)
        else:
            for cand in ordered_context:
                if len(selected) >= bounded_limit:
                    break
                norm = normalize_japanese_sentence(cand.sentence)
                if norm in selected_norms:
                    continue
                selected_norms.add(norm)
                selected.append(cand)

    # Secondary section: materially different senses — capped to 1 example per sense, total <= other_sense_cap
    other_selected: list[ExampleCandidate] = []
    seen_other_senses: set[str] = set()
    for _, cand in other_scored:
        if len(other_selected) >= max(0, other_sense_cap):
            break
        sense_key = cand.sense_id or (cand.sense_gloss or "_other_")
        if sense_key in seen_other_senses:
            continue
        norm = normalize_japanese_sentence(cand.sentence)
        if norm in selected_norms:
            continue
        seen_other_senses.add(sense_key)
        selected_norms.add(norm)
        other_selected.append(cand)

    available = len(selected)
    if bounded_limit == 0:
        count_note = "0 requested"
    elif available < bounded_limit:
        count_note = f"{available} of {bounded_limit} available"
    else:
        count_note = f"{available} of {bounded_limit} available"

    return RankedExamplesResult(
        examples=selected,
        other_sense_examples=other_selected,
        requested_count=bounded_limit,
        available_count=available,
        count_note=count_note,
        collapsed_duplicate_count=collapsed_removed,
    )
