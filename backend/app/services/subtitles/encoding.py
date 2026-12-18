"""Encoding detection and safe decoding pipeline for subtitle files (architecture §4.1)."""

from __future__ import annotations

from dataclasses import dataclass

from charset_normalizer import from_bytes

SUPPORTED_ENCODINGS = (
    "utf-8-sig",
    "utf-8",
    "utf-16",
    "utf-16-le",
    "utf-16-be",
    "cp932",
    "shift_jis",
    "euc_jp",
    "iso2022_jp",
)

CANDIDATE_FALLBACK_ENCODINGS = ("utf-8", "cp932", "euc_jp", "utf-16-le", "utf-16-be", "iso2022_jp")


class SubtitleEncodingError(ValueError):
    """Raised when subtitle bytes cannot be safely decoded."""


@dataclass(frozen=True)
class EncodingCandidate:
    encoding: str
    preview_lines: list[str]
    is_recommended: bool


@dataclass(frozen=True)
class EncodingResult:
    text: str
    detected_encoding: str
    confidence: float
    uncertain: bool
    candidates: list[EncodingCandidate]


def _preview_lines(text: str, limit: int = 6) -> list[str]:
    lines = [line.strip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    non_empty = [line for line in lines if line]
    dialogue_lines = [line for line in non_empty if line.lower().startswith("dialogue:")]
    if dialogue_lines:
        previews: list[str] = []
        for dline in dialogue_lines:
            # Show trailing text field preview after ASS metadata columns
            parts = dline.split(",", 9)
            payload = parts[-1].strip() if parts else dline
            if payload:
                previews.append(payload[:120])
            if len(previews) >= limit:
                break
        if previews:
            return previews
    return non_empty[:limit]


def _has_subtitle_markers(text: str) -> bool:
    stripped = text.lstrip("\ufeff \t\r\n")
    if "-->" in text or stripped.startswith("WEBVTT"):
        return True
    lowered = stripped.lower()
    if any(
        marker in lowered
        for marker in ("[script info]", "[v4+ styles]", "[v4 styles]", "[events]")
    ):
        return True
    return "\ndialogue:" in lowered or lowered.startswith("dialogue:")


def _try_decode(raw_bytes: bytes, encoding: str) -> str | None:
    try:
        return raw_bytes.decode(encoding, errors="strict")
    except (UnicodeDecodeError, LookupError):
        return None


def _build_candidates(raw_bytes: bytes, recommended: str) -> list[EncodingCandidate]:
    candidates: list[EncodingCandidate] = []
    seen: set[str] = set()
    ordered = [recommended, *CANDIDATE_FALLBACK_ENCODINGS]
    for enc in ordered:
        norm = enc.lower().replace("-", "_")
        if norm in seen:
            continue
        decoded = _try_decode(raw_bytes, enc)
        if decoded is None or "\x00" in decoded:
            continue
        seen.add(norm)
        candidates.append(
            EncodingCandidate(
                encoding=enc,
                preview_lines=_preview_lines(decoded),
                is_recommended=(enc == recommended),
            )
        )
        if len(candidates) >= 4:
            break
    return candidates


def decode_subtitle_bytes(raw_bytes: bytes, preferred_encoding: str | None = None) -> EncodingResult:
    """Decode subtitle bytes following BOM -> UTF-8 -> UTF-16 -> charset detector."""
    if not raw_bytes:
        raise SubtitleEncodingError("Uploaded file is empty.")

    if preferred_encoding:
        enc_norm = preferred_encoding.strip().lower()
        allowed = {e.lower() for e in SUPPORTED_ENCODINGS}
        if enc_norm not in allowed:
            raise SubtitleEncodingError(f"Unsupported encoding '{preferred_encoding}'.")
        decoded = _try_decode(raw_bytes, enc_norm)
        if decoded is None:
            raise SubtitleEncodingError(f"Failed to decode file using '{preferred_encoding}'.")
        return EncodingResult(
            text=decoded,
            detected_encoding=enc_norm,
            confidence=1.0,
            uncertain=False,
            candidates=[
                EncodingCandidate(
                    encoding=enc_norm,
                    preview_lines=_preview_lines(decoded),
                    is_recommended=True,
                )
            ],
        )

    # 1. BOM detection
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        decoded = _try_decode(raw_bytes, "utf-8-sig")
        if decoded is not None:
            return EncodingResult(
                text=decoded,
                detected_encoding="utf-8-sig",
                confidence=1.0,
                uncertain=False,
                candidates=_build_candidates(raw_bytes, "utf-8-sig"),
            )

    if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        decoded = _try_decode(raw_bytes, "utf-16")
        if decoded is not None:
            return EncodingResult(
                text=decoded,
                detected_encoding="utf-16",
                confidence=1.0,
                uncertain=False,
                candidates=[
                    EncodingCandidate(
                        encoding="utf-16",
                        preview_lines=_preview_lines(decoded),
                        is_recommended=True,
                    )
                ],
            )

    # 2. Try UTF-8 strict (skip if NUL bytes indicate BOM-less UTF-16)
    if b"\x00" not in raw_bytes:
        utf8_text = _try_decode(raw_bytes, "utf-8")
        if utf8_text is not None:
            return EncodingResult(
                text=utf8_text,
                detected_encoding="utf-8",
                confidence=0.99,
                uncertain=False,
                candidates=_build_candidates(raw_bytes, "utf-8"),
            )

    # 3. Try BOM-less UTF-16
    if b"\x00" in raw_bytes and len(raw_bytes) % 2 == 0:
        for utf16_enc in ("utf-16-le", "utf-16-be"):
            decoded = _try_decode(raw_bytes, utf16_enc)
            if decoded is not None and _has_subtitle_markers(decoded):
                return EncodingResult(
                    text=decoded,
                    detected_encoding=utf16_enc,
                    confidence=0.92,
                    uncertain=False,
                    candidates=[
                        EncodingCandidate(
                            encoding=utf16_enc,
                            preview_lines=_preview_lines(decoded),
                            is_recommended=True,
                        )
                    ],
                )

    # 4. Fallback detector (Shift_JIS / CP932 / EUC-JP / ISO-2022-JP, etc.)
    matches = from_bytes(raw_bytes)
    best = matches.best()
    if best is None:
        raise SubtitleEncodingError("Could not detect a valid text encoding for this file.")

    detected = best.encoding
    if detected == "shift_jis":
        # CP932 is the standard Windows/Japanese Shift_JIS superset used in anime subtitles
        detected = "cp932"

    decoded = _try_decode(raw_bytes, detected)
    if decoded is None:
        decoded = str(best)

    coherence = float(getattr(best, "coherence", 0.0) or 0.0)
    confidence = max(0.1, min(0.95, 1.0 - float(getattr(best, "chaos", 0.5) or 0.5)))
    if coherence > 0.0:
        confidence = max(confidence, min(0.95, coherence))

    uncertain = confidence < 0.85 or not _has_subtitle_markers(decoded)
    candidates = _build_candidates(raw_bytes, detected)
    if not candidates:
        candidates = [
            EncodingCandidate(
                encoding=detected,
                preview_lines=_preview_lines(decoded),
                is_recommended=True,
            )
        ]

    return EncodingResult(
        text=decoded,
        detected_encoding=detected,
        confidence=round(confidence, 3),
        uncertain=uncertain,
        candidates=candidates,
    )
