"""SRT and WebVTT parser handling Stage 1 quirks (architecture §5 Stage 1)."""

from __future__ import annotations

from dataclasses import dataclass
import re

from app.services.subtitles.ass_parser import ASSParseError, ASSParseStats, parse_ass_events
from app.services.subtitles.ass_semantics import extract_ass_semantics
from app.services.subtitles.raw_to_display import RawToDisplayResult, transform_raw_to_display

PARSER_VERSION = "v1"

SRT_TIMING_LINE_RE = re.compile(
    r"^\s*(\d{1,2}:\d{2}:\d{2}[,\.]\d{3})\s*-->\s*(\d{1,2}:\d{2}:\d{2}[,\.]\d{3})(?:\s+.*)?$"
)
VTT_TIMING_LINE_RE = re.compile(
    r"^\s*((?:\d{1,2}:)?\d{2}:\d{2}\.\d{3})\s*-->\s*((?:\d{1,2}:)?\d{2}:\d{2}\.\d{3})(?:\s+.*)?$"
)


class SubtitleParseError(ValueError):
    """Raised when subtitle syntax cannot be parsed into valid cues."""


@dataclass(frozen=True)
class ParsedCue:
    cue_order: int
    start_ms: int
    end_ms: int
    raw_text: str
    display_text: str
    plain_text: str
    raw_to_display_map: dict
    cue_type: str = "dialogue"
    learner_text: str | None = None
    speaker_name: str | None = None
    speaker_cluster: str | None = None
    speaker_attribution: str = "unavailable"
    is_offscreen: bool = False
    has_continuation: bool = False
    ass_metadata: dict | None = None


def _parse_timestamp_ms(ts: str) -> int:
    normalized = ts.strip().replace(",", ".")
    parts = normalized.split(":")
    if len(parts) == 3:
        hours_str, mins_str, sec_ms_str = parts
    elif len(parts) == 2:
        hours_str = "0"
        mins_str, sec_ms_str = parts
    else:
        raise SubtitleParseError(f"Invalid timestamp '{ts}'")

    sec_str, ms_str = sec_ms_str.split(".")
    hours = int(hours_str)
    mins = int(mins_str)
    secs = int(sec_str)
    ms = int(ms_str)
    if mins >= 60 or secs >= 60:
        raise SubtitleParseError(f"Timestamp component out of range in '{ts}'")
    return ((hours * 3600) + (mins * 60) + secs) * 1000 + ms


def _split_blocks_preserving_eols(text: str) -> list[list[str]]:
    """Split text into blank-line-delimited blocks while preserving each line's original EOL."""
    clean = text.lstrip("\ufeff")
    lines = clean.splitlines(keepends=True)
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if line.strip("\r\n \t") == "":
            if current:
                blocks.append(current)
                current = []
        else:
            current.append(line)
    if current:
        blocks.append(current)
    return blocks


def _join_raw_payload(payload_lines: list[str]) -> str:
    joined = "".join(payload_lines)
    # Trim trailing line ending of the cue block itself, preserving internal EOLs
    if joined.endswith("\r\n"):
        return joined[:-2]
    if joined.endswith(("\n", "\r")):
        return joined[:-1]
    return joined


def _build_parsed_cue(source_index: int, start_ms: int, end_ms: int, raw_text: str) -> ParsedCue | None:
    if end_ms < start_ms:
        raise SubtitleParseError(
            f"Cue at block {source_index + 1} has end time earlier than start time."
        )
    if raw_text == "":
        return None
    transformed: RawToDisplayResult = transform_raw_to_display(raw_text)
    if transformed.display_text.strip() == "":
        # Empty cue after stripping markup (e.g., tag-only cue)
        return None
    return ParsedCue(
        cue_order=source_index,
        start_ms=start_ms,
        end_ms=end_ms,
        raw_text=raw_text,
        display_text=transformed.display_text,
        plain_text=transformed.plain_text,
        raw_to_display_map=transformed.to_map_dict(),
    )


def parse_srt(text: str, max_cues: int = 5000) -> list[ParsedCue]:
    blocks = _split_blocks_preserving_eols(text)
    cues: list[tuple[int, int, int, ParsedCue]] = []

    for idx, block in enumerate(blocks):
        first_stripped = block[0].strip()
        timing_idx = 0
        if first_stripped.isdigit():
            if len(block) < 2:
                # Cue number with empty payload
                continue
            timing_idx = 1

        timing_line = block[timing_idx].strip("\r\n")
        match = SRT_TIMING_LINE_RE.match(timing_line)
        if not match:
            raise SubtitleParseError(f"Malformed SRT timing line in block {idx + 1}: {timing_line!r}")

        start_ms = _parse_timestamp_ms(match.group(1))
        end_ms = _parse_timestamp_ms(match.group(2))
        payload_lines = block[timing_idx + 1 :]
        if not payload_lines:
            continue
        raw_text = _join_raw_payload(payload_lines)
        cue = _build_parsed_cue(idx, start_ms, end_ms, raw_text)
        if cue is not None:
            cues.append((start_ms, end_ms, idx, cue))
            if len(cues) > max_cues:
                raise SubtitleParseError(f"Subtitle exceeds maximum allowed cue count ({max_cues}).")

    if not cues:
        raise SubtitleParseError("No valid subtitle cues found in SRT file.")

    # Preserve deterministic ordering even for overlapping cues
    cues.sort(key=lambda item: (item[0], item[1], item[2]))
    return [
        ParsedCue(
            cue_order=order,
            start_ms=item[3].start_ms,
            end_ms=item[3].end_ms,
            raw_text=item[3].raw_text,
            display_text=item[3].display_text,
            plain_text=item[3].plain_text,
            raw_to_display_map=item[3].raw_to_display_map,
        )
        for order, item in enumerate(cues)
    ]


def parse_vtt(text: str, max_cues: int = 5000) -> list[ParsedCue]:
    blocks = _split_blocks_preserving_eols(text)
    if not blocks:
        raise SubtitleParseError("Empty WebVTT file.")

    header_line = blocks[0][0].strip()
    if not header_line.startswith("WEBVTT"):
        raise SubtitleParseError("Invalid WebVTT file: missing WEBVTT header.")

    cues: list[tuple[int, int, int, ParsedCue]] = []
    for idx, block in enumerate(blocks[1:], start=1):
        first_stripped = block[0].strip()
        if first_stripped.startswith(("NOTE", "STYLE", "REGION")):
            continue

        timing_idx = None
        for line_i, line in enumerate(block[:2]):
            if "-->" in line:
                timing_idx = line_i
                break

        if timing_idx is None:
            raise SubtitleParseError(f"Malformed WebVTT block {idx + 1}: missing '-->' timing line.")

        timing_line = block[timing_idx].strip("\r\n")
        match = VTT_TIMING_LINE_RE.match(timing_line)
        if not match:
            raise SubtitleParseError(f"Malformed WebVTT timing line in block {idx + 1}: {timing_line!r}")

        start_ms = _parse_timestamp_ms(match.group(1))
        end_ms = _parse_timestamp_ms(match.group(2))
        payload_lines = block[timing_idx + 1 :]
        if not payload_lines:
            continue
        raw_text = _join_raw_payload(payload_lines)
        cue = _build_parsed_cue(idx, start_ms, end_ms, raw_text)
        if cue is not None:
            cues.append((start_ms, end_ms, idx, cue))
            if len(cues) > max_cues:
                raise SubtitleParseError(f"Subtitle exceeds maximum allowed cue count ({max_cues}).")

    if not cues:
        raise SubtitleParseError("No valid subtitle cues found in WebVTT file.")

    cues.sort(key=lambda item: (item[0], item[1], item[2]))
    return [
        ParsedCue(
            cue_order=order,
            start_ms=item[3].start_ms,
            end_ms=item[3].end_ms,
            raw_text=item[3].raw_text,
            display_text=item[3].display_text,
            plain_text=item[3].plain_text,
            raw_to_display_map=item[3].raw_to_display_map,
        )
        for order, item in enumerate(cues)
    ]


def parse_ass_with_stats(
    text: str, subtitle_format: str = "ass", max_cues: int = 5000
) -> tuple[list[ParsedCue], ASSParseStats]:
    try:
        parsed_ass = parse_ass_events(text, subtitle_format=subtitle_format, max_cues=max_cues)
    except ASSParseError as exc:
        raise SubtitleParseError(str(exc)) from exc

    semantic_cues = extract_ass_semantics(parsed_ass.events)
    cues: list[ParsedCue] = []
    for order, sem in enumerate(semantic_cues):
        ev = sem.event
        cues.append(
            ParsedCue(
                cue_order=order,
                start_ms=ev.start_ms,
                end_ms=ev.end_ms,
                raw_text=ev.transformed.raw_text,
                display_text=ev.transformed.display_text,
                plain_text=ev.transformed.plain_text,
                raw_to_display_map=ev.transformed.to_map_dict(),
                cue_type=sem.cue_type,
                learner_text=sem.learner_text,
                speaker_name=sem.speaker_name,
                speaker_cluster=sem.speaker_cluster,
                speaker_attribution=sem.speaker_attribution,
                is_offscreen=sem.is_offscreen,
                has_continuation=sem.has_continuation,
                ass_metadata={
                    "style": ev.style,
                    "visual_lane": ev.visual_lane,
                    "alignment": ev.alignment,
                    "layer": ev.layer,
                    "pos_x": ev.pos_x,
                    "pos_y": ev.pos_y,
                    "margin_l": ev.margin_l,
                    "margin_r": ev.margin_r,
                    "margin_v": ev.margin_v,
                    "dominant_color": ev.dominant_color,
                    "color_spans": [cs.to_dict() for cs in ev.color_spans],
                    "has_karaoke": ev.has_karaoke,
                    "has_blur": ev.has_blur,
                    "has_animation": ev.has_animation,
                },
            )
        )
    return cues, parsed_ass.stats


def parse_ass(text: str, subtitle_format: str = "ass", max_cues: int = 5000) -> list[ParsedCue]:
    cues, _ = parse_ass_with_stats(text, subtitle_format=subtitle_format, max_cues=max_cues)
    return cues


def parse_subtitles(text: str, subtitle_format: str, max_cues: int = 5000) -> list[ParsedCue]:
    if subtitle_format == "srt":
        return parse_srt(text, max_cues=max_cues)
    if subtitle_format == "vtt":
        return parse_vtt(text, max_cues=max_cues)
    if subtitle_format in ("ass", "ssa"):
        return parse_ass(text, subtitle_format=subtitle_format, max_cues=max_cues)
    raise SubtitleParseError(f"Unsupported subtitle format: {subtitle_format}")
