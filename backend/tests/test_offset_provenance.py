from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from app.core.utf16 import slice_utf16
from app.services.japanese_nlp.sudachi_tokenizer import get_sudachi_tokenizer
from app.services.subtitles.parser import parse_srt, parse_vtt
from app.services.subtitles.raw_to_display import (
    map_display_span_to_raw,
    transform_raw_to_display,
    verify_token_roundtrip,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"

JP_AND_SPECIAL_CHUNKS = [
    "今日",
    "天気",
    "仕方ない",
    "ｱｲｳｴｵ",          # half-width katakana
    "ＡＢＣ１２３",      # full-width alphanumeric
    "カタカナ",
    "𠮷野家",           # supplementary plane kanji U+20BB7
    "𠮟る",             # supplementary plane kanji U+20B9F
    "😀",               # surrogate pair emoji
    "👨‍👩‍👧",            # ZWJ emoji sequence
    "👩‍💻",             # ZWJ emoji sequence
    "<i>",
    "</i>",
    "<b>",
    "</b>",
    '<font color="#ff00aa">',
    "</font>",
    "<00:00:01.234>",
    "<v ユイ>",
    "</v>",
    "<c.cyan>",
    "</c>",
    "{\\an8}",
    "{\\i1}",
    "\r\n",
    "\n",
    "\r",
    " ",
    "。",
    "！",
]


@settings(max_examples=200, deadline=None)
@given(chunks=st.lists(st.sampled_from(JP_AND_SPECIAL_CHUNKS), min_size=1, max_size=20))
def test_offset_roundtrip_property(chunks: list[str]) -> None:
    """Property test: raw -> display -> token -> raw is lossless across tags, widths, emoji, ZWJ, and EOLs."""
    raw_text = "".join(chunks)
    transformed = transform_raw_to_display(raw_text)
    map_dict = transformed.to_map_dict()
    tokenizer = get_sudachi_tokenizer()

    tokens = tokenizer.tokenize(transformed.display_text)
    for tok in tokens:
        assert tok.alignment == "ok"
        disp_slice, raw_span, roundtrip_disp = verify_token_roundtrip(
            raw_text,
            transformed.display_text,
            map_dict,
            tok.display_start_utf16,
            tok.display_end_utf16,
        )
        assert disp_slice == tok.surface
        assert roundtrip_disp == tok.surface
        assert raw_span[0] < raw_span[1]


def test_token_spans_align_in_display_text() -> None:
    """Every token's display_start_utf16/display_end_utf16 slices the exact intended substring."""
    tokenizer = get_sudachi_tokenizer()

    for filename, parser_fn in (("synthetic_jp.srt", parse_srt), ("synthetic_jp.vtt", parse_vtt)):
        text = (FIXTURES_DIR / filename).read_text(encoding="utf-8")
        cues = parser_fn(text)
        assert len(cues) > 0
        for cue in cues:
            tokens = tokenizer.tokenize(cue.display_text)
            assert len(tokens) > 0
            for tok in tokens:
                assert tok.alignment == "ok"
                sliced = slice_utf16(
                    cue.display_text, tok.display_start_utf16, tok.display_end_utf16
                )
                assert sliced == tok.surface
                raw_start, raw_end = map_display_span_to_raw(
                    cue.raw_to_display_map,
                    tok.display_start_utf16,
                    tok.display_end_utf16,
                )
                raw_sliced = slice_utf16(cue.raw_text, raw_start, raw_end)
                assert transform_raw_to_display(raw_sliced).display_text == tok.surface
