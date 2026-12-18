"""Content-based subtitle file validation (not just filename extension)."""

from __future__ import annotations

import re

SRT_TIMING_RE = re.compile(
    r"^\d{1,2}:\d{2}:\d{2}[,\.]\d{3}\s*-->\s*\d{1,2}:\d{2}:\d{2}[,\.]\d{3}",
    re.MULTILINE,
)

ASS_SECTION_RE = re.compile(
    r"^\s*\[(?:Script Info|V4\+? Styles|Events)\]\s*$",
    re.IGNORECASE | re.MULTILINE,
)
ASS_DIALOGUE_LINE_RE = re.compile(
    r"^\s*(?:Dialogue|Comment)\s*:\s*[^,\r\n]*,\s*\d+:\d{2}:\d{2}\.\d{1,3}\s*,",
    re.IGNORECASE | re.MULTILINE,
)
SSA_V4_SECTION_RE = re.compile(r"^\s*\[V4 Styles\]\s*$", re.IGNORECASE | re.MULTILINE)
ASS_V4PLUS_SECTION_RE = re.compile(r"^\s*\[V4\+ Styles\]\s*$", re.IGNORECASE | re.MULTILINE)
ASS_SCRIPT_TYPE_RE = re.compile(r"^\s*ScriptType\s*:\s*([^\r\n]+)$", re.IGNORECASE | re.MULTILINE)

BINARY_SIGNATURES = (
    b"\x89PNG\r\n\x1a\n",
    b"PK\x03\x04",
    b"%PDF-",
    b"\xff\xd8\xff",
    b"GIF87a",
    b"GIF89a",
    b"\x7fELF",
)

SUPPORTED_UPLOAD_EXTENSIONS = ("srt", "vtt", "ass", "ssa", "txt")


class SubtitleValidationError(ValueError):
    """Raised when uploaded file fails size or content validation."""


def validate_upload_bytes(raw_bytes: bytes, filename: str, max_bytes: int) -> None:
    if not raw_bytes:
        raise SubtitleValidationError("Uploaded subtitle file is empty.")
    if len(raw_bytes) > max_bytes:
        raise SubtitleValidationError(
            f"Uploaded file exceeds the maximum allowed size of {max_bytes} bytes."
        )

    for sig in BINARY_SIGNATURES:
        if raw_bytes.startswith(sig):
            raise SubtitleValidationError("Uploaded file appears to be binary media or an archive, not subtitles.")

    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in SUPPORTED_UPLOAD_EXTENSIONS:
        raise SubtitleValidationError(
            "Only .srt, .vtt, .ass, .ssa, or subtitle .txt files are supported."
        )


def _detect_ass_or_ssa_variant(stripped: str, ext: str) -> str:
    if ASS_V4PLUS_SECTION_RE.search(stripped):
        return "ass"
    script_type_match = ASS_SCRIPT_TYPE_RE.search(stripped)
    if script_type_match:
        st = script_type_match.group(1).strip().lower()
        if st.startswith("v4.00+"):
            return "ass"
        if st.startswith("v4"):
            return "ssa"
    if SSA_V4_SECTION_RE.search(stripped):
        return "ssa"
    if ext == "ssa":
        return "ssa"
    return "ass"


def detect_subtitle_format(text: str, filename: str) -> str:
    """Detect subtitle format from decoded content (not relying blindly on filename extension)."""
    stripped = text.lstrip("\ufeff \t\r\n")
    lowered_prefix = stripped[:256].lower()
    if lowered_prefix.startswith("<!doctype html") or lowered_prefix.startswith("<html"):
        raise SubtitleValidationError("Uploaded file appears to be HTML rather than a subtitle file.")

    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if stripped.startswith("WEBVTT"):
        return "vtt"

    if ASS_SECTION_RE.search(stripped) and (
        ASS_DIALOGUE_LINE_RE.search(stripped) or re.search(r"^\s*\[Events\]", stripped, re.IGNORECASE | re.MULTILINE)
    ):
        return _detect_ass_or_ssa_variant(stripped, ext)

    if ASS_DIALOGUE_LINE_RE.search(stripped):
        return _detect_ass_or_ssa_variant(stripped, ext)

    if SRT_TIMING_RE.search(stripped):
        return "srt"

    if ext == "vtt":
        raise SubtitleValidationError("File has .vtt extension but is missing a valid WEBVTT header.")
    if ext in ("ass", "ssa"):
        raise SubtitleValidationError(f"File has .{ext} extension but is missing valid ASS/SSA sections or Dialogue events.")
    raise SubtitleValidationError("File does not contain valid SRT, WebVTT, or ASS/SSA subtitle content.")
