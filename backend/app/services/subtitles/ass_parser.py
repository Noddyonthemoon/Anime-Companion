"""ASS and SSA subtitle parser, metadata extractor, Japanese track selector, and duplicate filter."""

from __future__ import annotations

from dataclasses import dataclass, field
import re

from app.core.utf16 import char_utf16_len, utf16_len
from app.services.subtitles.raw_to_display import (
    ASS_BLOCK_RE,
    RawToDisplayResult,
    _update_ass_visibility_state,
    transform_raw_to_display_ass,
)

KANA_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF\uFF66-\uFF9F]")
CJK_RE = re.compile(r"[\u4E00-\u9FFF\u3400-\u4DBF]")
ASS_TIME_RE = re.compile(r"^\s*(\d+):(\d{1,2}):(\d{1,2})[.,](\d{1,3})\s*$")
POS_TAG_RE = re.compile(r"\\pos\(\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\)")
MOVE_TAG_RE = re.compile(
    r"\\move\(\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*,"
)
AN_TAG_RE = re.compile(r"\\an([1-9])(?![0-9])")
SSA_A_TAG_RE = re.compile(r"\\a([1-9]|1[01])(?![0-9])")
COLOR_TAG_RE = re.compile(r"\\(?:1?c)(?:&H([0-9A-Fa-f]{1,8})&?)?(?=[\\}]|$)")
KARAOKE_TAG_RE = re.compile(r"\\(?:k|kf|ko|K)\d+")
BLUR_TAG_RE = re.compile(r"\\(?:blur|be)\d")
ANIM_TAG_RE = re.compile(r"\\(?:t|fad|fade)\(")
RESET_TAG_RE = re.compile(r"\\r([^\\}]*)")

NON_JA_STYLE_TOKENS = frozenset({"chi", "chs", "cht", "zho", "zh", "sc", "tc", "cn", "eng", "en"})
JA_STYLE_TOKENS = frozenset({"jpn", "jap", "jp", "ja"})
AUX_NON_DIALOGUE_STYLE_TOKENS = frozenset({"staff", "credit", "credits", "ruby", "note"})
RENDER_DUP_STYLE_SUFFIX_RE = re.compile(
    r"[-_.\s]*(?:blur|shadow|shad|glow|border|bord|outline|bg|back|layer\d*)$",
    re.IGNORECASE,
)
DELIMITER_CHARS = frozenset(" 　\n\t()（）「」『』《》。、！？…・：:〜～")


class ASSParseError(ValueError):
    """Raised when an ASS/SSA file has fatal structural errors or no usable cues."""


@dataclass(frozen=True)
class ASSStyle:
    name: str
    primary_color: str = "#FFFFFF"
    alignment: int = 2
    margin_l: int = 0
    margin_r: int = 0
    margin_v: int = 0


@dataclass(frozen=True)
class ColorSpan:
    start_utf16: int
    end_utf16: int
    color: str

    def to_dict(self) -> dict:
        return {
            "start_utf16": self.start_utf16,
            "end_utf16": self.end_utf16,
            "color": self.color,
        }


@dataclass(frozen=True)
class ASSRawEvent:
    source_order: int
    kind: str  # "Dialogue" | "Comment"
    layer: int
    start_ms: int
    end_ms: int
    style: str
    name: str
    margin_l: int
    margin_r: int
    margin_v: int
    effect: str
    raw_text: str


@dataclass(frozen=True)
class ASSEventProcessed:
    source_order: int
    layer: int
    start_ms: int
    end_ms: int
    style: str
    name: str
    effect: str
    alignment: int
    pos_x: float | None
    pos_y: float | None
    margin_l: int
    margin_r: int
    margin_v: int
    dominant_color: str
    style_default_color: str
    color_spans: tuple[ColorSpan, ...]
    has_karaoke: bool
    has_blur: bool
    has_animation: bool
    visual_lane: str
    transformed: RawToDisplayResult


@dataclass(frozen=True)
class ASSParseStats:
    subtitle_format: str
    play_res_x: int | None
    play_res_y: int | None
    total_events: int
    comment_events_discarded: int
    drawing_or_empty_discarded: int
    non_japanese_track_discarded: int
    duplicate_events_discarded: int
    retained_events: int
    selected_tracks: tuple[str, ...] = ()
    excluded_tracks: tuple[str, ...] = ()


@dataclass(frozen=True)
class ASSParseResult:
    events: list[ASSEventProcessed]
    stats: ASSParseStats


def normalize_ass_color(raw: str | None, default: str = "#FFFFFF") -> str:
    """Convert ASS `&HAABBGGRR` / `&HBBGGRR` or SSA decimal int color to `#RRGGBB`."""
    if raw is None:
        return default
    cleaned = raw.strip()
    if not cleaned:
        return default
    if cleaned.lower().startswith("&h"):
        hex_part = cleaned[2:].rstrip("&").strip()
        if not hex_part:
            return default
        try:
            val = int(hex_part, 16)
        except ValueError:
            return default
    else:
        try:
            val = int(cleaned)
        except ValueError:
            return default
    val &= 0xFFFFFF
    bb = (val >> 16) & 0xFF
    gg = (val >> 8) & 0xFF
    rr = val & 0xFF
    return f"#{rr:02X}{gg:02X}{bb:02X}"


def _ssa_alignment_to_numpad(ssa_align: int) -> int:
    mapping = {
        1: 1,
        2: 2,
        3: 3,
        5: 7,
        6: 8,
        7: 9,
        9: 4,
        10: 5,
        11: 6,
    }
    return mapping.get(ssa_align, 2)


def parse_ass_timestamp_ms(ts: str) -> int:
    match = ASS_TIME_RE.match(ts)
    if not match:
        raise ASSParseError(f"Malformed ASS/SSA timestamp: {ts!r}")
    hours = int(match.group(1))
    mins = int(match.group(2))
    secs = int(match.group(3))
    frac_str = match.group(4)
    if mins >= 60 or secs >= 60:
        raise ASSParseError(f"Timestamp component out of range in {ts!r}")
    if len(frac_str) == 1:
        ms = int(frac_str) * 100
    elif len(frac_str) == 2:
        ms = int(frac_str) * 10
    else:
        ms = int(frac_str[:3])
    return ((hours * 3600) + (mins * 60) + secs) * 1000 + ms


def _safe_int(value: str | None, default: int = 0) -> int:
    if value is None:
        return default
    try:
        return int(float(value.strip()))
    except ValueError:
        return default


def _style_tokens(style_name: str) -> list[str]:
    return [tok.lower() for tok in re.split(r"[^a-zA-Z0-9]+", style_name) if tok]


def _canonical_style_family(style_name: str) -> str:
    stripped = RENDER_DUP_STYLE_SUFFIX_RE.sub("", style_name.strip())
    return stripped or style_name.strip()


def _extract_inline_metadata(
    raw_text: str,
    base_style: ASSStyle,
    styles_by_name: dict[str, ASSStyle],
    cue_alignment: int,
    transformed: RawToDisplayResult,
) -> tuple[
    int,
    float | None,
    float | None,
    str,
    tuple[ColorSpan, ...],
    bool,
    bool,
    bool,
]:
    alignment = cue_alignment
    pos_x: float | None = None
    pos_y: float | None = None
    has_karaoke = False
    has_blur = False
    has_animation = False

    cur_color = base_style.primary_color
    drawing_mode = False
    invisible_alpha = False
    disp_u16 = 0
    cp_cursor = 0

    color_spans: list[ColorSpan] = []
    color_weights: dict[str, int] = {}

    def record_visible_chunk(chunk: str) -> None:
        nonlocal disp_u16
        # Compute exact display chunk length matching transform_raw_to_display_ass
        i = 0
        n = len(chunk)
        chunk_disp_chars: list[str] = []
        chunk_u16 = 0
        while i < n:
            if chunk[i] == "\\" and i + 1 < n and chunk[i + 1] in ("N", "n", "h"):
                esc = chunk[i + 1]
                ch = "\n" if esc == "N" else (" " if esc == "n" else "\u00a0")
                chunk_disp_chars.append(ch)
                chunk_u16 += 1
                i += 2
            elif chunk[i] == "\r":
                if i + 1 < n and chunk[i + 1] == "\n":
                    i += 2
                else:
                    i += 1
                chunk_disp_chars.append("\n")
                chunk_u16 += 1
            else:
                ch = chunk[i]
                chunk_disp_chars.append(ch)
                chunk_u16 += char_utf16_len(ch)
                i += 1

        if chunk_u16 == 0:
            return
        start_u16 = disp_u16
        disp_u16 += chunk_u16
        if color_spans and color_spans[-1].color == cur_color and color_spans[-1].end_utf16 == start_u16:
            prev = color_spans.pop()
            color_spans.append(ColorSpan(prev.start_utf16, disp_u16, cur_color))
        else:
            color_spans.append(ColorSpan(start_u16, disp_u16, cur_color))

        spoken_count = sum(1 for ch in chunk_disp_chars if ch not in DELIMITER_CHARS)
        if spoken_count > 0:
            color_weights[cur_color] = color_weights.get(cur_color, 0) + spoken_count

    for match in ASS_BLOCK_RE.finditer(raw_text):
        s_idx, e_idx = match.span()
        if s_idx > cp_cursor and not drawing_mode and not invisible_alpha:
            record_visible_chunk(raw_text[cp_cursor:s_idx])

        block = raw_text[s_idx:e_idx]
        inner = block[1:-1]
        drawing_mode, invisible_alpha = _update_ass_visibility_state(
            block, drawing_mode, invisible_alpha
        )

        pos_match = POS_TAG_RE.search(inner)
        if pos_match:
            pos_x = float(pos_match.group(1))
            pos_y = float(pos_match.group(2))
        elif pos_x is None:
            move_match = MOVE_TAG_RE.search(inner)
            if move_match:
                pos_x = float(move_match.group(1))
                pos_y = float(move_match.group(2))

        an_match = AN_TAG_RE.search(inner)
        if an_match:
            alignment = int(an_match.group(1))
        else:
            a_match = SSA_A_TAG_RE.search(inner)
            if a_match:
                alignment = _ssa_alignment_to_numpad(int(a_match.group(1)))

        if KARAOKE_TAG_RE.search(inner):
            has_karaoke = True
        if BLUR_TAG_RE.search(inner):
            has_blur = True
        if ANIM_TAG_RE.search(inner):
            has_animation = True

        # Process style resets and color overrides sequentially
        for tag_match in re.finditer(
            r"\\r([^\\}]*)|\\(?:1?c)(?:&H([0-9A-Fa-f]{1,8})&?)?(?=[\\}]|$)",
            inner,
        ):
            if tag_match.group(0).startswith("\\r"):
                target_style_name = (tag_match.group(1) or "").strip()
                target_style = styles_by_name.get(target_style_name, base_style)
                cur_color = target_style.primary_color
            else:
                hex_digits = tag_match.group(2)
                if hex_digits:
                    cur_color = normalize_ass_color(f"&H{hex_digits}&", default=base_style.primary_color)
                else:
                    cur_color = base_style.primary_color

        cp_cursor = e_idx

    if cp_cursor < len(raw_text) and not drawing_mode and not invisible_alpha:
        record_visible_chunk(raw_text[cp_cursor:])

    if color_weights:
        non_default_weights = {
            c: w for c, w in color_weights.items() if c != base_style.primary_color
        }
        if non_default_weights:
            dominant_color = max(non_default_weights.items(), key=lambda item: item[1])[0]
        else:
            dominant_color = max(color_weights.items(), key=lambda item: item[1])[0]
    elif color_spans:
        dominant_color = color_spans[0].color
    else:
        dominant_color = base_style.primary_color

    if transformed.display_utf16_length == 0:
        color_spans = []

    return (
        alignment,
        pos_x,
        pos_y,
        dominant_color,
        tuple(color_spans),
        has_karaoke,
        has_blur,
        has_animation,
    )


def _select_japanese_events(
    events: list[ASSEventProcessed],
) -> tuple[list[ASSEventProcessed], tuple[str, ...], tuple[str, ...]]:
    """Select Japanese tracks at style/track level without dropping kanji-only cues."""
    if not events:
        return [], (), ()

    by_style: dict[str, list[ASSEventProcessed]] = {}
    for ev in events:
        by_style.setdefault(ev.style, []).append(ev)

    if len(by_style) == 1:
        only_style = next(iter(by_style))
        tokens = set(_style_tokens(only_style))
        if tokens & NON_JA_STYLE_TOKENS and not (tokens & JA_STYLE_TOKENS):
            kana_ratio = sum(1 for e in events if KANA_RE.search(e.transformed.display_text)) / len(events)
            if kana_ratio < 0.05:
                return [], (), (only_style,)
        return list(events), (only_style,), ()

    selected_styles: list[str] = []
    excluded_styles: list[str] = []

    track_stats: dict[str, tuple[float, int, set[str]]] = {}
    any_has_kana = False
    for style_name, group in by_style.items():
        kana_count = sum(1 for e in group if KANA_RE.search(e.transformed.display_text))
        kana_ratio = kana_count / len(group)
        if kana_count > 0:
            any_has_kana = True
        track_stats[style_name] = (kana_ratio, kana_count, set(_style_tokens(style_name)))

    for style_name, group in by_style.items():
        kana_ratio, kana_count, tokens = track_stats[style_name]
        has_non_ja_token = bool(tokens & NON_JA_STYLE_TOKENS)
        has_ja_token = bool(tokens & JA_STYLE_TOKENS)

        if has_non_ja_token and not has_ja_token and kana_ratio < 0.25:
            excluded_styles.append(style_name)
            continue

        if has_ja_token and not has_non_ja_token:
            selected_styles.append(style_name)
            continue

        if tokens & AUX_NON_DIALOGUE_STYLE_TOKENS and kana_count == 0:
            excluded_styles.append(style_name)
            continue

        if kana_ratio >= 0.15 or kana_count >= 2:
            selected_styles.append(style_name)
        elif any_has_kana and kana_count == 0:
            # Track in a bilingual/multi-style script containing zero kana -> non-Japanese/Chinese track
            excluded_styles.append(style_name)
        else:
            # Single-line or kanji-only track with no kana anywhere else -> retain conservatively
            cjk_count = sum(1 for e in group if CJK_RE.search(e.transformed.display_text))
            if cjk_count > 0 or kana_count > 0:
                selected_styles.append(style_name)
            else:
                excluded_styles.append(style_name)

    selected_set = set(selected_styles)
    retained = [ev for ev in events if ev.style in selected_set]
    return retained, tuple(selected_styles), tuple(excluded_styles)


def _are_same_visual_slot(a: ASSEventProcessed, b: ASSEventProcessed) -> bool:
    if a.pos_x is not None and a.pos_y is not None and b.pos_x is not None and b.pos_y is not None:
        return abs(a.pos_x - b.pos_x) <= 20.0 and abs(a.pos_y - b.pos_y) <= 20.0
    if (a.pos_x is not None) != (b.pos_x is not None):
        return False
    return a.alignment == b.alignment and a.margin_v == b.margin_v


def _is_presentation_duplicate_pair(a: ASSEventProcessed, b: ASSEventProcessed) -> bool:
    if a.start_ms != b.start_ms or a.end_ms != b.end_ms:
        return False
    if a.transformed.plain_text != b.transformed.plain_text:
        return False
    if not _are_same_visual_slot(a, b):
        return False

    fam_a = _canonical_style_family(a.style).lower()
    fam_b = _canonical_style_family(b.style).lower()
    is_style_dup_variant = (fam_a == fam_b) and (
        a.style != b.style or a.has_blur != b.has_blur or a.layer != b.layer
    )
    if is_style_dup_variant:
        return True

    # Identical slot, timestamps, text, AND identical dominant color
    if a.style == b.style and a.dominant_color == b.dominant_color:
        return True

    return False


def _canonical_preference_key(ev: ASSEventProcessed) -> tuple[int, int, int]:
    is_blur_style = 1 if RENDER_DUP_STYLE_SUFFIX_RE.search(ev.style) or ev.has_blur else 0
    return (is_blur_style, -ev.layer, ev.source_order)


def _collapse_presentation_duplicates(
    events: list[ASSEventProcessed],
) -> tuple[list[ASSEventProcessed], int]:
    """Collapse genuine presentation/blur duplicates while keeping distinct simultaneous dialogue."""
    if len(events) < 2:
        return events, 0

    buckets: dict[tuple[int, int, str], list[ASSEventProcessed]] = {}
    for ev in events:
        key = (ev.start_ms, ev.end_ms, ev.transformed.plain_text)
        buckets.setdefault(key, []).append(ev)

    discard_ids: set[int] = set()
    for group in buckets.values():
        if len(group) < 2:
            continue
        # Partition group into connected presentation-duplicate components
        remaining = list(group)
        while remaining:
            anchor = remaining.pop(0)
            comp = [anchor]
            rest: list[ASSEventProcessed] = []
            for cand in remaining:
                if any(_is_presentation_duplicate_pair(m, cand) for m in comp):
                    comp.append(cand)
                else:
                    rest.append(cand)
            remaining = rest
            if len(comp) > 1:
                comp.sort(key=_canonical_preference_key)
                for dup in comp[1:]:
                    discard_ids.add(dup.source_order)

    if not discard_ids:
        return events, 0
    kept = [ev for ev in events if ev.source_order not in discard_ids]
    return kept, len(discard_ids)


def parse_ass_events(
    text: str,
    subtitle_format: str = "ass",
    max_cues: int = 5000,
) -> ASSParseResult:
    """Parse ASS or SSA v4 text into filtered, metadata-rich events."""
    clean = text.lstrip("\ufeff")
    lines = clean.splitlines()

    current_section: str | None = None
    is_ssa = subtitle_format == "ssa"
    play_res_x: int | None = None
    play_res_y: int | None = None

    style_format: list[str] | None = None
    styles_by_name: dict[str, ASSStyle] = {}
    events_format: list[str] | None = None

    raw_events: list[ASSRawEvent] = []
    comment_count = 0

    for line_idx, raw_line in enumerate(lines):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith((";", "!:")):
            continue

        if stripped.startswith("[") and stripped.endswith("]"):
            sec_lower = stripped[1:-1].strip().lower()
            current_section = sec_lower
            if sec_lower == "v4 styles":
                is_ssa = True
            continue

        if current_section == "script info":
            if ":" in stripped:
                k, v = stripped.split(":", 1)
                k_low = k.strip().lower()
                v_clean = v.strip()
                if k_low == "playresx":
                    play_res_x = _safe_int(v_clean, 0) or None
                elif k_low == "playresy":
                    play_res_y = _safe_int(v_clean, 0) or None
                elif k_low == "scripttype":
                    if v_clean.lower() == "v4.00":
                        is_ssa = True
                    elif v_clean.lower() == "v4.00+":
                        is_ssa = False
            continue

        if current_section in ("v4+ styles", "v4 styles"):
            if stripped.lower().startswith("format:"):
                style_format = [col.strip().lower() for col in stripped[7:].split(",")]
            elif stripped.lower().startswith("style:"):
                payload = stripped[6:].lstrip()
                cols = style_format or (
                    [
                        "name",
                        "fontname",
                        "fontsize",
                        "primarycolour",
                        "secondarycolour",
                        "tertiarycolour",
                        "backcolour",
                        "bold",
                        "italic",
                        "borderstyle",
                        "outline",
                        "shadow",
                        "alignment",
                        "marginl",
                        "marginr",
                        "marginv",
                        "alpha",
                        "encoding",
                    ]
                    if current_section == "v4 styles"
                    else [
                        "name",
                        "fontname",
                        "fontsize",
                        "primarycolour",
                        "secondarycolour",
                        "outlinecolour",
                        "backcolour",
                        "bold",
                        "italic",
                        "underline",
                        "strikeout",
                        "scalex",
                        "scaley",
                        "spacing",
                        "angle",
                        "borderstyle",
                        "outline",
                        "shadow",
                        "alignment",
                        "marginl",
                        "marginr",
                        "marginv",
                        "encoding",
                    ]
                )
                parts = [p.strip() for p in payload.split(",", len(cols) - 1)]
                row = dict(zip(cols, parts))
                s_name = row.get("name", "Default")
                raw_align = _safe_int(row.get("alignment"), 2)
                norm_align = (
                    _ssa_alignment_to_numpad(raw_align)
                    if current_section == "v4 styles" or is_ssa
                    else (raw_align if 1 <= raw_align <= 9 else 2)
                )
                styles_by_name[s_name] = ASSStyle(
                    name=s_name,
                    primary_color=normalize_ass_color(row.get("primarycolour"), "#FFFFFF"),
                    alignment=norm_align,
                    margin_l=_safe_int(row.get("marginl"), 0),
                    margin_r=_safe_int(row.get("marginr"), 0),
                    margin_v=_safe_int(row.get("marginv"), 0),
                )
            continue

        if current_section == "events":
            low = stripped.lower()
            if low.startswith("format:"):
                events_format = [col.strip().lower() for col in stripped[7:].split(",")]
                continue
            if low.startswith("comment:"):
                comment_count += 1
                continue
            if low.startswith("dialogue:"):
                cols = events_format or [
                    "layer",
                    "start",
                    "end",
                    "style",
                    "name",
                    "marginl",
                    "marginr",
                    "marginv",
                    "effect",
                    "text",
                ]
                # Preserve exact whitespace inside Text payload
                colon_pos = raw_line.find(":")
                payload = raw_line[colon_pos + 1 :].lstrip()
                parts = payload.split(",", len(cols) - 1)
                if len(parts) < 3:
                    raise ASSParseError(f"Malformed ASS Dialogue line at line {line_idx + 1}.")
                row = {col: val for col, val in zip(cols, parts)}
                start_str = row.get("start")
                end_str = row.get("end")
                if not start_str or not end_str:
                    raise ASSParseError(f"Missing Start/End timestamps on line {line_idx + 1}.")
                start_ms = parse_ass_timestamp_ms(start_str)
                end_ms = parse_ass_timestamp_ms(end_str)
                if end_ms < start_ms:
                    raise ASSParseError(
                        f"ASS cue at line {line_idx + 1} has end time earlier than start time."
                    )
                layer_val = _safe_int(row.get("layer", row.get("marked")), 0)
                raw_events.append(
                    ASSRawEvent(
                        source_order=len(raw_events),
                        kind="Dialogue",
                        layer=layer_val,
                        start_ms=start_ms,
                        end_ms=end_ms,
                        style=(row.get("style") or "Default").strip() or "Default",
                        name=(row.get("name", row.get("actor")) or "").strip(),
                        margin_l=_safe_int(row.get("marginl"), 0),
                        margin_r=_safe_int(row.get("marginr"), 0),
                        margin_v=_safe_int(row.get("marginv"), 0),
                        effect=(row.get("effect") or "").strip(),
                        raw_text=row.get("text") or "",
                    )
                )

    if not raw_events:
        raise ASSParseError("No Dialogue cues found in ASS/SSA subtitle file.")

    # Transform text & suppress empty/drawing cues
    processed: list[ASSEventProcessed] = []
    drawing_or_empty = 0
    for ev in raw_events:
        if not ev.raw_text:
            drawing_or_empty += 1
            continue
        transformed = transform_raw_to_display_ass(ev.raw_text)
        if transformed.display_text.strip() == "":
            drawing_or_empty += 1
            continue
        base_style = styles_by_name.get(ev.style) or ASSStyle(name=ev.style)
        (
            alignment,
            pos_x,
            pos_y,
            dominant_color,
            color_spans,
            has_karaoke,
            has_blur,
            has_animation,
        ) = _extract_inline_metadata(
            raw_text=ev.raw_text,
            base_style=base_style,
            styles_by_name=styles_by_name,
            cue_alignment=base_style.alignment,
            transformed=transformed,
        )
        m_l = ev.margin_l if ev.margin_l > 0 else base_style.margin_l
        m_r = ev.margin_r if ev.margin_r > 0 else base_style.margin_r
        m_v = ev.margin_v if ev.margin_v > 0 else base_style.margin_v

        canonical_style = _canonical_style_family(ev.style)
        visual_lane = f"{canonical_style}:an{alignment}"

        processed.append(
            ASSEventProcessed(
                source_order=ev.source_order,
                layer=ev.layer,
                start_ms=ev.start_ms,
                end_ms=ev.end_ms,
                style=ev.style,
                name=ev.name,
                effect=ev.effect,
                alignment=alignment,
                pos_x=pos_x,
                pos_y=pos_y,
                margin_l=m_l,
                margin_r=m_r,
                margin_v=m_v,
                dominant_color=dominant_color,
                style_default_color=base_style.primary_color,
                color_spans=color_spans,
                has_karaoke=has_karaoke,
                has_blur=has_blur,
                has_animation=has_animation,
                visual_lane=visual_lane,
                transformed=transformed,
            )
        )

    lang_selected, selected_tracks, excluded_tracks = _select_japanese_events(processed)
    non_ja_discarded = len(processed) - len(lang_selected)

    deduped, dup_discarded = _collapse_presentation_duplicates(lang_selected)
    if not deduped:
        raise ASSParseError("No usable Japanese subtitle cues remained after filtering.")

    deduped.sort(key=lambda item: (item.start_ms, item.end_ms, item.pos_y or 0.0, item.source_order))
    if len(deduped) > max_cues:
        raise ASSParseError(f"Subtitle exceeds maximum allowed cue count ({max_cues}).")

    stats = ASSParseStats(
        subtitle_format=subtitle_format,
        play_res_x=play_res_x,
        play_res_y=play_res_y,
        total_events=len(raw_events) + comment_count,
        comment_events_discarded=comment_count,
        drawing_or_empty_discarded=drawing_or_empty,
        non_japanese_track_discarded=non_ja_discarded,
        duplicate_events_discarded=dup_discarded,
        retained_events=len(deduped),
        selected_tracks=selected_tracks,
        excluded_tracks=excluded_tracks,
    )
    return ASSParseResult(events=deduped, stats=stats)
