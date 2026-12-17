"""Replaceable tokenizer/morphological analysis adapter interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class TokenSpan:
    surface: str
    lemma: str
    reading: str | None
    pos: str
    conjugation: str | None
    display_start_utf16: int
    display_end_utf16: int
    alignment: Literal["ok", "unreliable"]
    normalized_form: str | None = None

    @property
    def reading_hiragana(self) -> str | None:
        return self.reading


class TokenizerAdapter(ABC):
    """Interface for Japanese tokenizers (M1 basic segmenter; M2 SudachiPy/fugashi)."""

    name: str
    version: str

    @abstractmethod
    def tokenize(self, display_text: str) -> list[TokenSpan]:
        """Tokenize `display_text` and return spans in UTF-16 code units."""
