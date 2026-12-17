"""Deterministic M1 Japanese span tokenizer (no external dictionary required).

Splits `display_text` along Japanese script boundaries and punctuation while keeping
emoji ZWJ sequences intact and guaranteeing exact UTF-16 code-unit spans.
Replaced/extended in Milestone 2 by SudachiPy/fugashi.
"""

from __future__ import annotations

import re

from app.core.utf16 import cp_span_to_utf16, cp_to_utf16_offsets, slice_utf16
from app.services.japanese_nlp.base import TokenSpan, TokenizerAdapter

# Order matters: ZWJ/variation emoji clusters, script runs, punctuation, then single non-ws char.
TOKEN_RE = re.compile(
    r"""
    (?:[\U0001F000-\U0001FAFF\u2600-\u27BF](?:\ufe0f|\u200d[\U0001F000-\U0001FAFF\u2600-\u27BF]\ufe0f?)*)
    | [\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff\U00020000-\U0002ebef々〆ヵヶ]+
    | [\u3040-\u309fー]+
    | [\u30a0-\u30ffー]+
    | [A-Za-z0-9０-９Ａ-Ｚａ-ｚ_]+
    | [。！？…、・「」『』（）()!?.,:;〜～]+
    | \S
    """,
    re.VERBOSE,
)

PUNCTUATION_CHARS = set("。！？…、・「」『』（）()!?.,:;〜～")


def _classify_pos(surface: str) -> str:
    if all(ch in PUNCTUATION_CHARS for ch in surface):
        return "punctuation"
    first = surface[0]
    code = ord(first)
    if 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF or 0x20000 <= code <= 0x2EBEF:
        return "noun_or_stem"
    if 0x30A0 <= code <= 0x30FF:
        return "katakana_word"
    if 0x3040 <= code <= 0x309F:
        return "kana_segment"
    if first.isascii() and first.isalnum():
        return "alphanumeric"
    return "symbol"


class M1BasicTokenizer(TokenizerAdapter):
    name = "m1_basic_tokenizer"
    version = "m1_basic_v1"

    def tokenize(self, display_text: str) -> list[TokenSpan]:
        if not display_text:
            return []

        cp_offsets = cp_to_utf16_offsets(display_text)
        tokens: list[TokenSpan] = []

        for match in TOKEN_RE.finditer(display_text):
            start_cp, end_cp = match.span()
            surface = match.group(0)
            start_u16, end_u16 = cp_span_to_utf16(display_text, start_cp, end_cp, cp_offsets)
            sliced = slice_utf16(display_text, start_u16, end_u16)
            alignment = "ok" if sliced == surface else "unreliable"
            tokens.append(
                TokenSpan(
                    surface=surface,
                    lemma=surface,
                    reading=None,
                    pos=_classify_pos(surface),
                    conjugation=None,
                    display_start_utf16=start_u16,
                    display_end_utf16=end_u16,
                    alignment=alignment,
                )
            )

        return tokens
