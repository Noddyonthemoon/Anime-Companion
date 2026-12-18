"""Deterministic ASS/SSA semantic cue classification, speaker hints, and learner text derivation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re

from app.services.subtitles.ass_parser import ASSEventProcessed

LYRICS_STYLE_RE = re.compile(r"(?:^|[^a-z])(?:op|ed|lyric|lyrics|song|insert|karaoke)(?:$|[^a-z])", re.I)
ONSCREEN_STYLE_RE = re.compile(
    r"(?:^|[^a-z])(?:screen|sign|signs|telop|caption|onscreen|board|title)(?:$|[^a-z])", re.I
)

MUSIC_GLYPHS = ("♬", "♪", "♫", "♩")
PHONE_GLYPHS = ("📱",)
BROADCAST_GLYPHS = ("🔊",)
CONTINUATION_ARROW = "➡"

GENERIC_SPEAKER_NAMES = frozenset(
    {"", "default", "unknown", "narrator", "ntp", "subtitle", "text", "comment"}
)

SFX_KEYWORDS = (
    "の音",
    "音",
    "声",
    "ざわめき",
    "拍手",
    "歓声",
    "笑い",
    "泣き",
    "ため息",
    "足音",
    "息",
    "鐘",
    "チャイム",
    "ベル",
    "ブザー",
    "サイレン",
    "爆発",
    "衝撃",
    "BGM",
    "ミュージック",
    "着信",
    "ノック",
)

NEUTRAL_DEFAULT_COLORS = frozenset({"#FFFFFF", "#F5F5F5", "#000000"})

STANDALONE_PAREN_RE = re.compile(r"^[📱🔊♬♪♫\s]*（([^（）\r\n]{1,30})）\s*$")
LEADING_SPEAKER_RE = re.compile(r"^([♬♪♫📱🔊\s]*)（([^（）\s　\d]{1,12})）\s*(.+)$", re.DOTALL)


@dataclass(frozen=True)
class ASSSemanticCue:
    event: ASSEventProcessed
    cue_type: str  # dialogue | song_lyrics | inner_monologue | broadcast | phone | sfx | label | onscreen_text | unknown
    learner_text: str | None
    speaker_name: str | None  # Explicit only; NEVER from cluster/color/position/style
    speaker_cluster: str | None  # Neutral cluster ID only e.g. "cluster_1"
    speaker_attribution: str  # "explicit" | "unavailable"
    is_offscreen: bool
    has_continuation: bool


def _is_sfx_parenthetical(inner: str) -> bool:
    stripped = inner.strip()
    if not stripped:
        return True
    if any(kw in stripped for kw in SFX_KEYWORDS):
        return True
    if len(stripped) > 10 or "　" in stripped or " " in stripped or "の" in stripped or "と" in stripped:
        return True
    return False


def _is_stacked_continuation_pair(prev: ASSEventProcessed, curr: ASSEventProcessed) -> bool:
    """Return True when `curr` is the simultaneous second vertical line of `prev`."""
    if prev.start_ms != curr.start_ms or prev.end_ms != curr.end_ms:
        return False
    if prev.dominant_color != curr.dominant_color:
        return False
    if prev.visual_lane != curr.visual_lane:
        return False
    if prev.pos_y is not None and curr.pos_y is not None:
        return curr.pos_y > prev.pos_y and abs((prev.pos_x or 0.0) - (curr.pos_x or 0.0)) < 260.0
    return False


def _build_color_cluster_map(events: list[ASSEventProcessed]) -> dict[str, str]:
    """Assign deterministic neutral cluster IDs to repeated non-default override colors."""
    counts: Counter[str] = Counter()
    for ev in events:
        if ev.dominant_color == ev.style_default_color:
            continue
        if ev.dominant_color in NEUTRAL_DEFAULT_COLORS:
            continue
        counts[ev.dominant_color] += 1

    # Require >= 2 cues to form a meaningful cluster; order deterministically by count then hex
    repeated = [c for c, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])) if cnt >= 2]
    return {color: f"cluster_{idx}" for idx, color in enumerate(repeated, start=1)}


def _derive_learner_text(
    display_text: str,
    cue_type: str,
    has_continuation: bool,
    has_inline_speaker_prefix: bool,
    speaker_prefix_len: int,
) -> str | None:
    """Build clean learner-facing text without markers/labels, or None if identical to display_text."""
    text = display_text
    if has_inline_speaker_prefix and speaker_prefix_len > 0:
        text = text[speaker_prefix_len:]
    else:
        # Strip leading non-lexical semantic glyphs only when followed by actual words
        stripped_lead = text.lstrip("".join((*MUSIC_GLYPHS, *PHONE_GLYPHS, *BROADCAST_GLYPHS)))
        if stripped_lead.strip() and stripped_lead != text:
            text = stripped_lead

    if has_continuation:
        text = re.sub(r"\s*➡\s*$", "", text)

    # Strip outer monologue/offscreen wrappers conservatively if present at string boundaries
    clean = text.strip()
    if clean.endswith("))"):
        clean = clean[:-2]
    if clean.startswith("(("):
        clean = clean[2:]
    if cue_type == "inner_monologue":
        if clean.startswith("《"):
            clean = clean[1:]
        if clean.endswith("》"):
            clean = clean[:-1]

    clean = clean.strip()
    if not clean or clean == display_text:
        return None
    return clean


def extract_ass_semantics(events: list[ASSEventProcessed]) -> list[ASSSemanticCue]:
    """Deterministically extract cue types, continuation links, speaker hints, and learner text."""
    if not events:
        return []

    n = len(events)
    cluster_by_color = _build_color_cluster_map(events)

    cue_types: list[str] = ["dialogue"] * n
    speaker_names: list[str | None] = [None] * n
    speaker_attributions: list[str] = ["unavailable"] * n
    is_offscreen: list[bool] = [False] * n
    has_continuation: list[bool] = [False] * n
    inline_prefix_slice: list[int] = [0] * n

    open_monologue_until: dict[str, int] = {}
    open_offscreen_until: dict[str, int] = {}

    broadcast_chain_color: str | None = None
    broadcast_chain_until: int = -1

    for idx, ev in enumerate(events):
        disp = ev.transformed.display_text
        disp_stripped = disp.strip()
        color_key = ev.dominant_color

        # 1. Explicit ASS Actor/Name field
        if ev.name and ev.name.strip().lower() not in GENERIC_SPEAKER_NAMES:
            speaker_names[idx] = ev.name.strip()
            speaker_attributions[idx] = "explicit"

        # 2. Continuation marker
        if CONTINUATION_ARROW in disp_stripped and disp_stripped.endswith(CONTINUATION_ARROW):
            has_continuation[idx] = True

        # 3. Determine base cue type from style + glyphs
        base_type = "dialogue"
        if LYRICS_STYLE_RE.search(ev.style) or ev.has_karaoke or any(g in disp for g in MUSIC_GLYPHS):
            base_type = "song_lyrics"
        elif ONSCREEN_STYLE_RE.search(ev.style):
            base_type = "onscreen_text"
        elif any(g in disp for g in PHONE_GLYPHS):
            base_type = "phone"
        elif any(g in disp for g in BROADCAST_GLYPHS):
            base_type = "broadcast"
            broadcast_chain_color = color_key
            broadcast_chain_until = ev.end_ms + 1500
        elif idx > 0 and cue_types[idx - 1] == "broadcast":
            prev_ev = events[idx - 1]
            if _is_stacked_continuation_pair(prev_ev, ev) or (
                has_continuation[idx - 1]
                and broadcast_chain_color == color_key
                and ev.start_ms <= broadcast_chain_until
            ):
                base_type = "broadcast"
                broadcast_chain_until = ev.end_ms + 1500

        if base_type == "broadcast" and has_continuation[idx]:
            broadcast_chain_color = color_key
            broadcast_chain_until = ev.end_ms + 1500

        # 4. Monologue state (`《...》` multi-cue tracking per color stream)
        has_open_mono = "《" in disp
        has_close_mono = "》" in disp
        is_mono_open_stream = (
            color_key in open_monologue_until and ev.start_ms <= open_monologue_until[color_key]
        )

        if base_type == "dialogue":
            if has_open_mono or has_close_mono or is_mono_open_stream:
                base_type = "inner_monologue"

        if has_open_mono and not has_close_mono:
            open_monologue_until[color_key] = ev.end_ms + 20000
        elif has_close_mono:
            open_monologue_until.pop(color_key, None)
        elif is_mono_open_stream and base_type == "inner_monologue":
            open_monologue_until[color_key] = ev.end_ms + 20000

        # 5. Off-screen spoken dialogue (`((...))` — bounded lookahead avoids unclosed-paren leakage)
        has_open_off = "((" in disp
        has_close_off = "))" in disp
        is_off_open_stream = (
            color_key in open_offscreen_until and ev.start_ms <= open_offscreen_until[color_key]
        )
        if has_open_off or has_close_off or is_off_open_stream:
            is_offscreen[idx] = True

        if has_open_off and not has_close_off:
            # Propagate across multi-cue ((...)) only when a matching )) actually closes within ~12 cues / 15s on this stream
            closes_soon = False
            for look_idx in range(idx + 1, min(n, idx + 13)):
                look_ev = events[look_idx]
                if look_ev.start_ms > ev.end_ms + 15000:
                    break
                if look_ev.dominant_color != color_key:
                    continue
                look_disp = look_ev.transformed.display_text
                if "((" in look_disp:
                    break
                if "))" in look_disp:
                    closes_soon = True
                    break
            if closes_soon:
                open_offscreen_until[color_key] = ev.end_ms + 15000
            else:
                open_offscreen_until.pop(color_key, None)
        elif has_close_off:
            open_offscreen_until.pop(color_key, None)
        elif is_off_open_stream:
            open_offscreen_until[color_key] = ev.end_ms + 15000

        # 6. Parenthesized speaker labels vs sound effects
        if base_type in ("dialogue", "song_lyrics", "phone") and not (has_open_off or has_close_off):
            m_standalone = STANDALONE_PAREN_RE.match(disp_stripped)
            if m_standalone:
                inner = m_standalone.group(1).strip()
                if _is_sfx_parenthetical(inner):
                    if base_type != "phone":
                        base_type = "sfx"
                elif speaker_names[idx] is None:
                    base_type = "label"
                    speaker_names[idx] = inner
                    speaker_attributions[idx] = "explicit"
            else:
                m_lead = LEADING_SPEAKER_RE.match(disp)
                if m_lead:
                    glyphs_prefix, inner, tail = m_lead.groups()
                    inner_clean = inner.strip()
                    if not _is_sfx_parenthetical(inner_clean) and tail.strip():
                        if speaker_names[idx] is None:
                            speaker_names[idx] = inner_clean
                            speaker_attributions[idx] = "explicit"
                        # Slice past glyphs + （inner） so learner_text starts cleanly at spoken line
                        prefix_char_end = disp.find("）") + 1
                        if glyphs_prefix.strip() in MUSIC_GLYPHS:
                            inline_prefix_slice[idx] = prefix_char_end
                        elif not glyphs_prefix.strip():
                            inline_prefix_slice[idx] = prefix_char_end

        cue_types[idx] = base_type

    # 7. Pair standalone speaker `label` cues with their adjacent dialogue cue (e.g. （京子） + 次行台詞)
    for idx in range(n):
        if cue_types[idx] != "label" or not speaker_names[idx]:
            continue
        label_ev = events[idx]
        label_speaker = speaker_names[idx]
        # Prefer simultaneous stacked lower cue, then immediate next cue on compatible lane/color
        for cand_idx in range(idx + 1, min(n, idx + 4)):
            cand_ev = events[cand_idx]
            if cand_ev.start_ms > label_ev.end_ms + 1500:
                break
            if cue_types[cand_idx] in ("label", "sfx", "song_lyrics"):
                continue
            same_color_or_default = (
                cand_ev.dominant_color == label_ev.dominant_color
                or label_ev.dominant_color == label_ev.style_default_color
            )
            if same_color_or_default and speaker_names[cand_idx] is None:
                speaker_names[cand_idx] = label_speaker
                speaker_attributions[cand_idx] = "explicit"
                break

    # 8. Assemble immutable ASSSemanticCue objects
    results: list[ASSSemanticCue] = []
    for idx, ev in enumerate(events):
        ctype = cue_types[idx]
        cluster = (
            cluster_by_color.get(ev.dominant_color)
            if ctype not in ("sfx", "label", "onscreen_text")
            else None
        )
        learner_text = _derive_learner_text(
            display_text=ev.transformed.display_text,
            cue_type=ctype,
            has_continuation=has_continuation[idx],
            has_inline_speaker_prefix=inline_prefix_slice[idx] > 0,
            speaker_prefix_len=inline_prefix_slice[idx],
        )
        results.append(
            ASSSemanticCue(
                event=ev,
                cue_type=ctype,
                learner_text=learner_text,
                speaker_name=speaker_names[idx],
                speaker_cluster=cluster,
                speaker_attribution=speaker_attributions[idx],
                is_offscreen=is_offscreen[idx],
                has_continuation=has_continuation[idx],
            )
        )
    return results
