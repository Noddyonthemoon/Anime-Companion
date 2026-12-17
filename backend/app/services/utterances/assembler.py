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
ASSEMBLY_VERSION = "v1"
UTTERANCE_JOIN_SEPARATOR = "\n"
SENTENCE_FINAL_PUNCTUATION = ("。", "！", "？", "…", "!", "?")


@dataclass(frozen=True)
class CueInput:
    id: str
    cue_order: int
    start_ms: int
    end_ms: int
    display_text: str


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
