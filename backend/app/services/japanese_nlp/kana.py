"""Shared Japanese script normalization helpers."""

from __future__ import annotations


def katakana_to_hiragana(text: str) -> str:
    """Convert standard full-width katakana characters (ァ–ヶ) to hiragana (ぁ–ゖ)."""
    if not text:
        return text
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            out.append(chr(code - 0x60))
        else:
            out.append(ch)
    return "".join(out)


def contains_kana(text: str) -> bool:
    """Return True if `text` contains at least one hiragana or katakana character."""
    for ch in text:
        code = ord(ch)
        if (0x3041 <= code <= 0x3096) or (0x30A1 <= code <= 0x30FA):
            return True
    return False


def is_kana_only(text: str) -> bool:
    """Return True if `text` is non-empty and consists exclusively of kana / prolonged sound mark."""
    if not text:
        return False
    for ch in text:
        code = ord(ch)
        if not ((0x3041 <= code <= 0x309F) or (0x30A1 <= code <= 0x30FF) or ch == "ー"):
            return False
    return True
