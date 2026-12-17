"""Versioned raw-to-display text transform with UTF-16 offset provenance (architecture §6)."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Literal

from app.core.utf16 import char_utf16_len, slice_utf16, utf16_len

TRANSFORM_VERSION = "v1"

# Subtitle markup tags stripped during raw -> display transform.
# Preserves literal Japanese text, widths, emoji, supplementary-plane characters, and ZWJ.
SUBTITLE_TAG_RE = re.compile(
    r"""
    \{\\[^}\r\n]*\}                                   # ASS override tags e.g. {\an8}, {\pos(10,20)}
    | <(?:\d{1,2}:)?\d{2}:\d{2}\.\d{3}>               # VTT inline timestamps e.g. <00:00:01.000>
    | </?(?:i|b|u|s|em|strong|ruby|rt|rp)\b[^>]*>     # Inline HTML/VTT formatting tags
    | </?font(?:\s+[^>]*)?>                           # SRT font tags e.g. <font color="#fff">
    | <v(?:\.[^>\s]+)*(?:\s+[^>]*)?>                  # VTT voice opening tag e.g. <v Speaker>
    | </v>                                            # VTT voice closing tag
    | <c(?:\.[^>\s]+)*>                               # VTT class opening tag e.g. <c.cyan>
    | </c>                                            # VTT class closing tag
    | <lang(?:\s+[^>]*)?>                             # VTT lang opening tag
    | </lang>                                         # VTT lang closing tag
    """,
    re.IGNORECASE | re.VERBOSE,
)


@dataclass(frozen=True)
class OffsetSegment:
    raw_start_utf16: int
    raw_end_utf16: int
    display_start_utf16: int
    display_end_utf16: int
    op: Literal["keep", "normalize_eol", "strip"]

    def to_dict(self) -> dict:
        return {
            "raw_start_utf16": self.raw_start_utf16,
            "raw_end_utf16": self.raw_end_utf16,
            "display_start_utf16": self.display_start_utf16,
            "display_end_utf16": self.display_end_utf16,
            "op": self.op,
        }


@dataclass(frozen=True)
class RawToDisplayResult:
    raw_text: str
    display_text: str
    plain_text: str
    transform_version: str
    raw_utf16_length: int
    display_utf16_length: int
    segments: list[OffsetSegment]

    def to_map_dict(self) -> dict:
        return {
            "version": self.transform_version,
            "raw_utf16_length": self.raw_utf16_length,
            "display_utf16_length": self.display_utf16_length,
            "segments": [seg.to_dict() for seg in self.segments],
        }


def _emit_literal_with_eol_normalization(
    chunk: str,
    raw_utf16_cursor: int,
    display_utf16_cursor: int,
    segments: list[OffsetSegment],
    display_parts: list[str],
) -> tuple[int, int]:
    """Emit `keep` and `normalize_eol` segments for literal text without markup tags."""
    i = 0
    n = len(chunk)
    keep_chars: list[str] = []
    keep_raw_start = raw_utf16_cursor
    keep_disp_start = display_utf16_cursor
    keep_u16_len = 0

    def flush_keep() -> None:
        nonlocal keep_chars, keep_raw_start, keep_disp_start, keep_u16_len
        if keep_chars:
            text_part = "".join(keep_chars)
            display_parts.append(text_part)
            segments.append(
                OffsetSegment(
                    raw_start_utf16=keep_raw_start,
                    raw_end_utf16=keep_raw_start + keep_u16_len,
                    display_start_utf16=keep_disp_start,
                    display_end_utf16=keep_disp_start + keep_u16_len,
                    op="keep",
                )
            )
            keep_chars = []
            keep_u16_len = 0

    while i < n:
        ch = chunk[i]
        if ch == "\r":
            flush_keep()
            if i + 1 < n and chunk[i + 1] == "\n":
                raw_eol_len = 2
                i += 2
            else:
                raw_eol_len = 1
                i += 1
            display_parts.append("\n")
            segments.append(
                OffsetSegment(
                    raw_start_utf16=raw_utf16_cursor,
                    raw_end_utf16=raw_utf16_cursor + raw_eol_len,
                    display_start_utf16=display_utf16_cursor,
                    display_end_utf16=display_utf16_cursor + 1,
                    op="normalize_eol",
                )
            )
            raw_utf16_cursor += raw_eol_len
            display_utf16_cursor += 1
            keep_raw_start = raw_utf16_cursor
            keep_disp_start = display_utf16_cursor
        else:
            u16 = char_utf16_len(ch)
            keep_chars.append(ch)
            keep_u16_len += u16
            raw_utf16_cursor += u16
            display_utf16_cursor += u16
            i += 1

    flush_keep()
    return raw_utf16_cursor, display_utf16_cursor


def transform_raw_to_display(raw_text: str) -> RawToDisplayResult:
    """Strip SRT/VTT/ASS markup and normalize line endings with an exact UTF-16 offset map."""
    segments: list[OffsetSegment] = []
    display_parts: list[str] = []
    raw_utf16_cursor = 0
    display_utf16_cursor = 0
    cp_cursor = 0

    for match in SUBTITLE_TAG_RE.finditer(raw_text):
        start_cp, end_cp = match.span()
        if start_cp > cp_cursor:
            literal = raw_text[cp_cursor:start_cp]
            raw_utf16_cursor, display_utf16_cursor = _emit_literal_with_eol_normalization(
                literal, raw_utf16_cursor, display_utf16_cursor, segments, display_parts
            )
        tag_text = raw_text[start_cp:end_cp]
        tag_u16_len = utf16_len(tag_text)
        segments.append(
            OffsetSegment(
                raw_start_utf16=raw_utf16_cursor,
                raw_end_utf16=raw_utf16_cursor + tag_u16_len,
                display_start_utf16=display_utf16_cursor,
                display_end_utf16=display_utf16_cursor,
                op="strip",
            )
        )
        raw_utf16_cursor += tag_u16_len
        cp_cursor = end_cp

    if cp_cursor < len(raw_text):
        literal = raw_text[cp_cursor:]
        raw_utf16_cursor, display_utf16_cursor = _emit_literal_with_eol_normalization(
            literal, raw_utf16_cursor, display_utf16_cursor, segments, display_parts
        )

    display_text = "".join(display_parts)
    plain_text = " ".join(line.strip() for line in display_text.split("\n") if line.strip())

    return RawToDisplayResult(
        raw_text=raw_text,
        display_text=display_text,
        plain_text=plain_text,
        transform_version=TRANSFORM_VERSION,
        raw_utf16_length=raw_utf16_cursor,
        display_utf16_length=display_utf16_cursor,
        segments=segments,
    )


def map_display_span_to_raw(
    raw_to_display_map: dict,
    display_start_utf16: int,
    display_end_utf16: int,
) -> tuple[int, int]:
    """Map `[display_start_utf16, display_end_utf16)` back to `[raw_start_utf16, raw_end_utf16)`."""
    total_disp = int(raw_to_display_map["display_utf16_length"])
    if display_start_utf16 < 0 or display_end_utf16 < display_start_utf16 or display_end_utf16 > total_disp:
        raise ValueError(
            f"Display UTF-16 span [{display_start_utf16}, {display_end_utf16}) out of bounds [0, {total_disp}]"
        )

    if display_start_utf16 == display_end_utf16:
        # Zero-width boundary lookup
        for seg in raw_to_display_map["segments"]:
            if seg["op"] == "strip":
                continue
            if seg["display_start_utf16"] <= display_start_utf16 <= seg["display_end_utf16"]:
                if seg["op"] == "keep":
                    pos = seg["raw_start_utf16"] + (display_start_utf16 - seg["display_start_utf16"])
                else:
                    pos = (
                        seg["raw_start_utf16"]
                        if display_start_utf16 == seg["display_start_utf16"]
                        else seg["raw_end_utf16"]
                    )
                return pos, pos
        return 0, 0

    raw_start: int | None = None
    raw_end: int | None = None
    for seg in raw_to_display_map["segments"]:
        if seg["op"] == "strip":
            continue
        s_disp_start = seg["display_start_utf16"]
        s_disp_end = seg["display_end_utf16"]
        if s_disp_end <= display_start_utf16 or s_disp_start >= display_end_utf16:
            continue

        if raw_start is None:
            if seg["op"] == "keep":
                raw_start = seg["raw_start_utf16"] + (display_start_utf16 - s_disp_start)
            else:
                raw_start = seg["raw_start_utf16"]

        if seg["op"] == "keep":
            local_end = min(display_end_utf16, s_disp_end) - s_disp_start
            raw_end = seg["raw_start_utf16"] + local_end
        else:
            raw_end = seg["raw_end_utf16"]

    if raw_start is None or raw_end is None:
        raise ValueError(f"Could not map display span [{display_start_utf16}, {display_end_utf16}) to raw.")
    return raw_start, raw_end


def verify_token_roundtrip(
    raw_text: str,
    display_text: str,
    raw_to_display_map: dict,
    display_start_utf16: int,
    display_end_utf16: int,
) -> tuple[str, tuple[int, int], str]:
    """Verify `raw -> display -> token -> raw` roundtrip for a span and return `(disp_slice, raw_span, roundtrip_disp)`."""
    disp_slice = slice_utf16(display_text, display_start_utf16, display_end_utf16)
    raw_start, raw_end = map_display_span_to_raw(raw_to_display_map, display_start_utf16, display_end_utf16)
    raw_slice = slice_utf16(raw_text, raw_start, raw_end)
    roundtrip_display = transform_raw_to_display(raw_slice).display_text
    return disp_slice, (raw_start, raw_end), roundtrip_display
