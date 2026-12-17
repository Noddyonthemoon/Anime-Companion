"""Content-based subtitle file validation (not just filename extension)."""

from __future__ import annotations

import re

SRT_TIMING_RE = re.compile(
    r"^\d{1,2}:\d{2}:\d{2}[,\.]\d{3}\s*-->\s*\d{1,2}:\d{2}:\d{2}[,\.]\d{3}",
    re.MULTILINE,
)

BINARY_SIGNATURES = (
    b"\x89PNG\r\n\x1a\n",
    b"PK\x03\x04",
    b"%PDF-",
    b"\xff\xd8\xff",
    b"GIF87a",
    b"GIF89a",
    b"\x7fELF",
)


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
    if ext not in ("srt", "vtt"):
        raise SubtitleValidationError("Only .srt and .vtt subtitle files are supported.")


def detect_subtitle_format(text: str, filename: str) -> str:
    """Detect subtitle format from decoded content and cross-check extension."""
    stripped = text.lstrip("\ufeff \t\r\n")
    lowered_prefix = stripped[:256].lower()
    if lowered_prefix.startswith("<!doctype html") or lowered_prefix.startswith("<html"):
        raise SubtitleValidationError("Uploaded file appears to be HTML rather than a subtitle file.")

    if stripped.startswith("WEBVTT"):
        return "vtt"

    if SRT_TIMING_RE.search(stripped):
        return "srt"

    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext == "vtt":
        raise SubtitleValidationError("File has .vtt extension but is missing a valid WEBVTT header.")
    raise SubtitleValidationError("File does not contain valid SRT or WebVTT cue timing lines.")
