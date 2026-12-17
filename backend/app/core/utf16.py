"""UTF-16 code-unit offset utilities for text-span provenance (architecture §6).

Python strings index by Unicode code points, whereas JavaScript/TypeScript strings
and browser Selection APIs index by UTF-16 code units (surrogate pairs = 2 units).
All public API span offsets use UTF-16 code units.
"""

from __future__ import annotations


def char_utf16_len(ch: str) -> int:
    """Return UTF-16 code-unit length for a single Unicode code point (1 or 2)."""
    return 2 if ord(ch) > 0xFFFF else 1


def utf16_len(text: str) -> int:
    """Return the length of `text` in UTF-16 code units."""
    return len(text.encode("utf-16-le")) // 2


def cp_to_utf16_offsets(text: str) -> list[int]:
    """Return cumulative UTF-16 offsets of length `len(text) + 1` for each code point index."""
    offsets = [0] * (len(text) + 1)
    acc = 0
    for idx, ch in enumerate(text):
        acc += 2 if ord(ch) > 0xFFFF else 1
        offsets[idx + 1] = acc
    return offsets


def utf16_to_cp_index(text: str, utf16_offset: int, cp_offsets: list[int] | None = None) -> int:
    """Convert an exact UTF-16 code-unit boundary offset to a Python code point index.

    Raises ValueError if `utf16_offset` is out of range or splits a surrogate pair.
    """
    if cp_offsets is None:
        cp_offsets = cp_to_utf16_offsets(text)
    total_utf16 = cp_offsets[-1]
    if utf16_offset < 0 or utf16_offset > total_utf16:
        raise ValueError(f"UTF-16 offset {utf16_offset} out of range [0, {total_utf16}]")

    lo, hi = 0, len(cp_offsets) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        val = cp_offsets[mid]
        if val == utf16_offset:
            return mid
        if val < utf16_offset:
            lo = mid + 1
        else:
            hi = mid - 1
    raise ValueError(f"UTF-16 offset {utf16_offset} lands inside a surrogate pair")


def cp_span_to_utf16(
    text: str,
    start_cp: int,
    end_cp: int,
    cp_offsets: list[int] | None = None,
) -> tuple[int, int]:
    """Convert a Python code point span `[start_cp, end_cp)` into UTF-16 code units."""
    if start_cp < 0 or end_cp < start_cp or end_cp > len(text):
        raise ValueError(f"Invalid code point span [{start_cp}, {end_cp}) for length {len(text)}")
    if cp_offsets is None:
        cp_offsets = cp_to_utf16_offsets(text)
    return cp_offsets[start_cp], cp_offsets[end_cp]


def utf16_span_to_cp(
    text: str,
    start_utf16: int,
    end_utf16: int,
    cp_offsets: list[int] | None = None,
) -> tuple[int, int]:
    """Convert a UTF-16 span `[start_utf16, end_utf16)` into Python code point indices."""
    if end_utf16 < start_utf16:
        raise ValueError(f"Invalid UTF-16 span [{start_utf16}, {end_utf16})")
    if cp_offsets is None:
        cp_offsets = cp_to_utf16_offsets(text)
    return (
        utf16_to_cp_index(text, start_utf16, cp_offsets),
        utf16_to_cp_index(text, end_utf16, cp_offsets),
    )


def slice_utf16(text: str, start_utf16: int, end_utf16: int) -> str:
    """Slice `text` using UTF-16 code-unit offsets `[start_utf16, end_utf16)`."""
    start_cp, end_cp = utf16_span_to_cp(text, start_utf16, end_utf16)
    return text[start_cp:end_cp]
