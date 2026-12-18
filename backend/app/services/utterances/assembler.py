"""Deterministic utterance assembly (architecture Stage 2).

Groups consecutive cues into sentence-level Utterance units when:
- gap between consecutive cues < max_gap_ms (default 500 ms)
- previous cue does not end with sentence-final punctuation
- combined cue count <= max_cues (default 3)
"""

from __future__ import annotations

from dataclasses import dataclass

from app.core.utf16 import utf16_len

ASSEMBLY_STRATEGY = "deterministic_v1"
ASS_ASSEMBLY_STRATEGY = "deterministic_ass_v1"
ASSEMBLY_VERSION = "v1"
ASS_ASSEMBLY_VERSION = "ass_v1"
UTTERANCE_JOIN_SEPARATOR = "\n"
SENTENCE_FINAL_PUNCTUATION = ("。", "！", "？", "…", "!", "?")


@dataclass(frozen=True)
class CueInput:
    id: str
    cue_order: int
    start_ms: int
    end_ms: int
    display_text: str
    cue_type: str = "dialogue"
    learner_text: str | None = None
    speaker_name: str | None = None
    speaker_cluster: str | None = None
    speaker_attribution: str = "unavailable"
    is_offscreen: bool = False
    has_continuation: bool = False
    visual_lane: str | None = None
    pos_x: float | None = None
    pos_y: float | None = None


@dataclass(frozen=True)
class CueOffsetEntry:
    cue_id: str
    utterance_start: int
    utterance_end: int
    cue_local_start: int
    cue_local_end: int

    def to_dict(self) -> dict:
        return {
            "cue_id": self.cue_id,
            "utterance_start": self.utterance_start,
            "utterance_end": self.utterance_end,
            "cue_local_start": self.cue_local_start,
            "cue_local_end": self.cue_local_end,
        }


@dataclass(frozen=True)
class AssembledUtterance:
    utterance_order: int
    cue_ids: list[str]
    text: str
    start_cue_id: str
    end_cue_id: str
    cue_offset_map: list[CueOffsetEntry]
    assembly_strategy: str
    assembly_version: str
    cue_type: str = "dialogue"
    learner_text: str | None = None
    speaker_name: str | None = None
    speaker_cluster: str | None = None
    speaker_attribution: str = "unavailable"
    is_offscreen: bool = False


def _ends_with_sentence_punctuation(text: str) -> bool:
    stripped = text.rstrip()
    if not stripped:
        return False
    return stripped.endswith(SENTENCE_FINAL_PUNCTUATION)


def assemble_utterances_v1(
    cues: list[CueInput],
    max_gap_ms: int = 500,
    max_cues: int = 3,
) -> list[AssembledUtterance]:
    """Group ordered cues into Utterance units and emit UTF-16 cue_offset_map."""
    if not cues:
        return []

    groups: list[list[CueInput]] = []
    current_group: list[CueInput] = [cues[0]]

    for next_cue in cues[1:]:
        prev_cue = current_group[-1]
        gap_ms = next_cue.start_ms - prev_cue.end_ms
        can_join = (
            gap_ms < max_gap_ms
            and not _ends_with_sentence_punctuation(prev_cue.display_text)
            and len(current_group) < max_cues
        )
        if can_join:
            current_group.append(next_cue)
        else:
            groups.append(current_group)
            current_group = [next_cue]

    if current_group:
        groups.append(current_group)

    sep_u16_len = utf16_len(UTTERANCE_JOIN_SEPARATOR)
    assembled: list[AssembledUtterance] = []

    for order, group in enumerate(groups):
        offset_entries: list[CueOffsetEntry] = []
        cursor = 0
        texts: list[str] = []
        for idx, cue in enumerate(group):
            if idx > 0:
                cursor += sep_u16_len
            cue_u16_len = utf16_len(cue.display_text)
            offset_entries.append(
                CueOffsetEntry(
                    cue_id=cue.id,
                    utterance_start=cursor,
                    utterance_end=cursor + cue_u16_len,
                    cue_local_start=0,
                    cue_local_end=cue_u16_len,
                )
            )
            texts.append(cue.display_text)
            cursor += cue_u16_len

        assembled.append(
            AssembledUtterance(
                utterance_order=order,
                cue_ids=[c.id for c in group],
                text=UTTERANCE_JOIN_SEPARATOR.join(texts),
                start_cue_id=group[0].id,
                end_cue_id=group[-1].id,
                cue_offset_map=offset_entries,
                assembly_strategy=ASSEMBLY_STRATEGY,
                assembly_version=ASSEMBLY_VERSION,
            )
        )

    return assembled


def _ass_stream_key(cue: CueInput) -> tuple[str | None, str | None, str]:
    return (cue.visual_lane, cue.speaker_cluster, cue.cue_type)


def _is_stacked_ass_pair(prev_cue: CueInput, next_cue: CueInput) -> bool:
    if abs(next_cue.start_ms - prev_cue.start_ms) > 100 or abs(next_cue.end_ms - prev_cue.end_ms) > 100:
        return False
    if prev_cue.pos_y is not None and next_cue.pos_y is not None:
        return next_cue.pos_y > prev_cue.pos_y and abs((next_cue.pos_x or 0.0) - (prev_cue.pos_x or 0.0)) < 260.0
    return True


def _can_join_ass(
    prev_cue: CueInput,
    next_cue: CueInput,
    group_len: int,
    max_gap_ms: int,
    max_cues: int,
) -> bool:
    if prev_cue.cue_type != next_cue.cue_type:
        return False
    if prev_cue.cue_type in ("sfx", "label", "onscreen_text"):
        return False
    if prev_cue.speaker_cluster != next_cue.speaker_cluster:
        return False
    if prev_cue.visual_lane != next_cue.visual_lane:
        return False
    if (
        prev_cue.speaker_name
        and next_cue.speaker_name
        and prev_cue.speaker_name != next_cue.speaker_name
    ):
        return False
    if prev_cue.is_offscreen != next_cue.is_offscreen and not prev_cue.has_continuation:
        return False

    prev_check_text = prev_cue.learner_text if prev_cue.learner_text is not None else prev_cue.display_text
    if _ends_with_sentence_punctuation(prev_check_text):
        return False

    effective_max_cues = max(max_cues + 2, 5) if prev_cue.has_continuation else max_cues
    if group_len >= effective_max_cues:
        return False

    gap_ms = next_cue.start_ms - prev_cue.end_ms
    if _is_stacked_ass_pair(prev_cue, next_cue):
        return True
    if gap_ms < 0:
        return False
    effective_gap = max(max_gap_ms, 1500) if prev_cue.has_continuation else max_gap_ms
    return gap_ms < effective_gap


def assemble_utterances_ass(
    cues: list[CueInput],
    max_gap_ms: int = 500,
    max_cues: int = 3,
) -> list[AssembledUtterance]:
    """ASS-aware utterance assembly respecting speaker streams, visual lanes, arrows, and overlaps."""
    if not cues:
        return []

    groups: list[list[CueInput]] = []
    latest_group_by_stream: dict[tuple[str | None, str | None, str], int] = {}

    for cue in cues:
        stream_key = _ass_stream_key(cue)
        target_group_idx: int | None = None
        if stream_key in latest_group_by_stream:
            cand_idx = latest_group_by_stream[stream_key]
            # Only merge into recent open group of this exact stream (avoid long-distance interleaving)
            if len(groups) - cand_idx <= 4:
                cand_group = groups[cand_idx]
                if _can_join_ass(cand_group[-1], cue, len(cand_group), max_gap_ms, max_cues):
                    target_group_idx = cand_idx

        if target_group_idx is not None:
            groups[target_group_idx].append(cue)
        else:
            groups.append([cue])
            latest_group_by_stream[stream_key] = len(groups) - 1

    sep_u16_len = utf16_len(UTTERANCE_JOIN_SEPARATOR)
    assembled: list[AssembledUtterance] = []

    for order, group in enumerate(groups):
        offset_entries: list[CueOffsetEntry] = []
        cursor = 0
        texts: list[str] = []
        learner_parts: list[str] = []
        for idx, cue in enumerate(group):
            if idx > 0:
                cursor += sep_u16_len
            cue_u16_len = utf16_len(cue.display_text)
            offset_entries.append(
                CueOffsetEntry(
                    cue_id=cue.id,
                    utterance_start=cursor,
                    utterance_end=cursor + cue_u16_len,
                    cue_local_start=0,
                    cue_local_end=cue_u16_len,
                )
            )
            texts.append(cue.display_text)
            learner_parts.append(cue.learner_text if cue.learner_text is not None else cue.display_text)
            cursor += cue_u16_len

        joined_text = UTTERANCE_JOIN_SEPARATOR.join(texts)
        joined_learner = UTTERANCE_JOIN_SEPARATOR.join(learner_parts)
        learner_out = joined_learner if joined_learner != joined_text else None

        explicit_names = [c.speaker_name for c in group if c.speaker_name and c.speaker_attribution == "explicit"]
        speaker_name = explicit_names[0] if explicit_names else None
        speaker_attribution = "explicit" if speaker_name else "unavailable"
        clusters = [c.speaker_cluster for c in group if c.speaker_cluster]
        speaker_cluster = clusters[0] if clusters else None

        assembled.append(
            AssembledUtterance(
                utterance_order=order,
                cue_ids=[c.id for c in group],
                text=joined_text,
                start_cue_id=group[0].id,
                end_cue_id=group[-1].id,
                cue_offset_map=offset_entries,
                assembly_strategy=ASS_ASSEMBLY_STRATEGY,
                assembly_version=ASS_ASSEMBLY_VERSION,
                cue_type=group[0].cue_type,
                learner_text=learner_out,
                speaker_name=speaker_name,
                speaker_cluster=speaker_cluster,
                speaker_attribution=speaker_attribution,
                is_offscreen=any(c.is_offscreen for c in group),
            )
        )

    return assembled
