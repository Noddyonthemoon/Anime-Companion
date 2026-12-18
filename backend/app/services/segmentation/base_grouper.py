"""Deterministic base grouping and segmentation_hash calculation (Milestone 3)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re

from app.models.episode import SubtitleCue, Utterance

SENTENCE_END_CHARS = frozenset("。！？!?」』")
VTT_VOICE_TAG_RE = re.compile(r"<v(?:\.[^>\s]+)?\s+([^>]+)>", re.IGNORECASE)


@dataclass(frozen=True)
class BaseGroup:
    base_group_id: str
    utterances: tuple[Utterance, ...]
    gap_before_ms: int | None
    speaker_labels: tuple[str | None, ...]


def extract_utterance_speaker(utterance: Utterance, cues_by_id: dict[str, SubtitleCue]) -> str | None:
    """Return explicit speaker label if present (VTT `<v Speaker>` or explicit ASS label), else None.

    Anonymous ASS color clusters (`speaker_cluster`) are intentionally excluded here so they
    never fabricate explicit participants or speaker identities.
    """
    for cue_id in utterance.cue_ids:
        cue = cues_by_id.get(cue_id)
        if cue is None:
            continue
        match = VTT_VOICE_TAG_RE.search(cue.raw_text)
        if match:
            speaker = match.group(1).strip()
            if speaker:
                return speaker
    if getattr(utterance, "speaker_attribution", "unavailable") == "explicit":
        explicit_name = getattr(utterance, "speaker_name", None)
        if explicit_name and explicit_name.strip():
            return explicit_name.strip()
    return None


def _utterance_time_bounds(
    utterance: Utterance, cues_by_id: dict[str, SubtitleCue]
) -> tuple[int, int]:
    starts: list[int] = []
    ends: list[int] = []
    for cue_id in utterance.cue_ids:
        cue = cues_by_id.get(cue_id)
        if cue is not None:
            starts.append(cue.start_ms)
            ends.append(cue.end_ms)
    if not starts:
        return 0, 0
    return min(starts), max(ends)


def compute_segmentation_hash(
    utterances: list[Utterance],
    assembly_version: str,
    segmentation_version: str,
    sequence_prompt_version: str,
    sequence_schema_version: str,
    sequence_max_gap_ms: int,
    sequence_max_utterances: int,
    boundary_layout: list[list[str]] | None = None,
) -> str:
    """Deterministic SHA-256 over utterances, versions, thresholds, and optional manual boundaries."""
    payload = {
        "utterances": [[u.id, u.text] for u in utterances],
        "assembly_version": assembly_version,
        "segmentation_version": segmentation_version,
        "sequence_prompt_version": sequence_prompt_version,
        "sequence_schema_version": sequence_schema_version,
        "sequence_max_gap_ms": sequence_max_gap_ms,
        "sequence_max_utterances": sequence_max_utterances,
        "boundary_layout": boundary_layout,
    }
    has_ass_semantics = any(
        getattr(u, "cue_type", "dialogue") != "dialogue"
        or getattr(u, "speaker_name", None) is not None
        or getattr(u, "speaker_cluster", None) is not None
        or bool(getattr(u, "is_offscreen", False))
        for u in utterances
    )
    if has_ass_semantics:
        payload["ass_semantics"] = [
            [
                u.id,
                getattr(u, "cue_type", "dialogue"),
                getattr(u, "speaker_name", None),
                getattr(u, "speaker_cluster", None),
                bool(getattr(u, "is_offscreen", False)),
            ]
            for u in utterances
        ]
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def build_base_groups(
    utterances: list[Utterance],
    cues_by_id: dict[str, SubtitleCue],
    max_gap_ms: int = 4000,
    max_utterances: int = 12,
) -> list[BaseGroup]:
    """Deterministically group consecutive utterances using temporal gaps, punctuation, and size."""
    if not utterances:
        return []

    ordered = sorted(utterances, key=lambda u: u.utterance_order)
    groups: list[BaseGroup] = []

    current: list[Utterance] = [ordered[0]]
    current_speakers: list[str | None] = [extract_utterance_speaker(ordered[0], cues_by_id)]
    current_gap_before: int | None = None

    _, prev_end_ms = _utterance_time_bounds(ordered[0], cues_by_id)

    for utt in ordered[1:]:
        curr_start_ms, curr_end_ms = _utterance_time_bounds(utt, cues_by_id)
        gap_ms = max(0, curr_start_ms - prev_end_ms)
        prev_text = current[-1].text.rstrip()
        ends_sentence = bool(prev_text) and prev_text[-1] in SENTENCE_END_CHARS

        prev_type = getattr(current[-1], "cue_type", "dialogue")
        curr_type = getattr(utt, "cue_type", "dialogue")
        stream_shift = (
            (prev_type in ("song_lyrics", "broadcast", "onscreen_text") or curr_type in ("song_lyrics", "broadcast", "onscreen_text"))
            and prev_type != curr_type
        )

        should_split = (
            len(current) >= max_utterances
            or gap_ms > max_gap_ms
            or (gap_ms > (max_gap_ms // 2) and ends_sentence)
            or stream_shift
        )

        if should_split:
            groups.append(
                BaseGroup(
                    base_group_id=f"bg_{len(groups)}",
                    utterances=tuple(current),
                    gap_before_ms=current_gap_before,
                    speaker_labels=tuple(current_speakers),
                )
            )
            current = [utt]
            current_speakers = [extract_utterance_speaker(utt, cues_by_id)]
            current_gap_before = gap_ms
        else:
            current.append(utt)
            current_speakers.append(extract_utterance_speaker(utt, cues_by_id))

        prev_end_ms = max(prev_end_ms, curr_end_ms)

    groups.append(
        BaseGroup(
            base_group_id=f"bg_{len(groups)}",
            utterances=tuple(current),
            gap_before_ms=current_gap_before,
            speaker_labels=tuple(current_speakers),
        )
    )
    return groups
