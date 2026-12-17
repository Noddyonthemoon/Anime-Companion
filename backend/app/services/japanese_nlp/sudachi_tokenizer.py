"""SudachiPy morphological tokenizer adapter (Milestone 2)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Protocol

from sudachipy import Dictionary, SplitMode

from app.core.utf16 import cp_span_to_utf16, cp_to_utf16_offsets, slice_utf16
from app.services.japanese_nlp.base import TokenSpan, TokenizerAdapter
from app.services.japanese_nlp.kana import contains_kana, katakana_to_hiragana

PUNCTUATION_POS2 = frozenset({"句点", "読点", "括弧開", "括弧閉"})
PUNCTUATION_CHARS = frozenset("。！？…、・「」『』（）()!?.,:;〜～\"'[]【】〈〉《》〔〕")


class _SudachiMorphemeLike(Protocol):
    def surface(self) -> str: ...
    def begin(self) -> int: ...
    def end(self) -> int: ...
    def dictionary_form(self) -> str: ...
    def reading_form(self) -> str: ...
    def part_of_speech(self) -> tuple[str, ...]: ...


class _SudachiTokenizerLike(Protocol):
    def tokenize(self, text: str) -> list[_SudachiMorphemeLike]: ...


@lru_cache(maxsize=1)
def _get_default_sudachi_tokenizer() -> Any:
    return Dictionary(dict="core").tokenizer(SplitMode.C)


def _normalize_pos(pos_tuple: tuple[str, ...], surface: str) -> str:
    pos0 = pos_tuple[0] if len(pos_tuple) > 0 else "*"
    pos1 = pos_tuple[1] if len(pos_tuple) > 1 else "*"

    if pos0 == "補助記号":
        if pos1 in PUNCTUATION_POS2 or all(ch in PUNCTUATION_CHARS for ch in surface):
            return "punctuation"
        return "symbol"
    if pos0 == "記号":
        if all(ch in PUNCTUATION_CHARS for ch in surface):
            return "punctuation"
        return "symbol"

    parts = [p for p in (pos0, pos1) if p and p != "*"]
    return "-".join(parts) if parts else "unknown"


def _extract_conjugation(pos_tuple: tuple[str, ...]) -> str | None:
    if len(pos_tuple) < 6:
        return None
    parts = [p for p in (pos_tuple[4], pos_tuple[5]) if p and p != "*"]
    return " / ".join(parts) if parts else None


def _normalize_reading(reading_form: str, pos: str) -> str | None:
    if pos in {"punctuation", "symbol"}:
        return None
    if not reading_form or reading_form == "*":
        return None
    hira = katakana_to_hiragana(reading_form)
    return hira if contains_kana(hira) else None


class SudachiTokenizerAdapter(TokenizerAdapter):
    """TokenizerAdapter backed by SudachiPy (core dictionary, SplitMode.C)."""

    name = "sudachi_core"
    version = "sudachi_core_v1"

    def __init__(self, tokenizer: _SudachiTokenizerLike | None = None) -> None:
        self._tokenizer = tokenizer or _get_default_sudachi_tokenizer()

    def tokenize(self, display_text: str) -> list[TokenSpan]:
        if not display_text:
            return []

        cp_offsets = cp_to_utf16_offsets(display_text)
        total_cp = len(display_text)
        total_u16 = cp_offsets[-1]
        tokens: list[TokenSpan] = []

        for morph in self._tokenizer.tokenize(display_text):
            pos_tuple = tuple(morph.part_of_speech())
            if pos_tuple and pos_tuple[0] == "空白":
                continue

            surface = morph.surface()
            if not surface:
                continue

            start_cp = int(morph.begin())
            end_cp = int(morph.end())

            alignment: str = "ok"
            if 0 <= start_cp < end_cp <= total_cp:
                start_u16, end_u16 = cp_span_to_utf16(display_text, start_cp, end_cp, cp_offsets)
                try:
                    sliced = slice_utf16(display_text, start_u16, end_u16)
                    if sliced != surface:
                        alignment = "unreliable"
                except ValueError:
                    alignment = "unreliable"
            else:
                alignment = "unreliable"
                clamped_start_cp = max(0, min(start_cp, total_cp))
                clamped_end_cp = max(clamped_start_cp, min(end_cp, total_cp))
                start_u16, end_u16 = cp_span_to_utf16(
                    display_text, clamped_start_cp, clamped_end_cp, cp_offsets
                )
                start_u16 = max(0, min(start_u16, total_u16))
                end_u16 = max(start_u16, min(end_u16, total_u16))

            pos = _normalize_pos(pos_tuple, surface)
            conjugation = _extract_conjugation(pos_tuple)
            lemma = morph.dictionary_form() or surface
            norm_fn = getattr(morph, "normalized_form", None)
            normalized_form = norm_fn() if callable(norm_fn) else None
            reading = _normalize_reading(morph.reading_form(), pos)

            tokens.append(
                TokenSpan(
                    surface=surface,
                    lemma=lemma,
                    reading=reading,
                    pos=pos,
                    conjugation=conjugation,
                    display_start_utf16=start_u16,
                    display_end_utf16=end_u16,
                    alignment="ok" if alignment == "ok" else "unreliable",
                    normalized_form=normalized_form or None,
                )
            )

        return tokens


@lru_cache(maxsize=1)
def get_sudachi_tokenizer() -> SudachiTokenizerAdapter:
    return SudachiTokenizerAdapter()
