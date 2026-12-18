"""Comprehensive tests for end-to-end ASS/SSA subtitle support."""

from __future__ import annotations

from pathlib import Path
import re
import sqlite3

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.core.utf16 import slice_utf16, utf16_len
from app.db.session import init_db
from app.models.episode import Episode, SubtitleCue, Utterance
from app.services.analysis.analysis_service import compute_core_cache_key
from app.services.analysis.prompt_builder import build_analysis_prompt_context
from app.services.segmentation.base_grouper import compute_segmentation_hash, extract_utterance_speaker
from app.services.segmentation.context_generator import _build_batch_prompt, build_sequence_input_item
from app.services.segmentation.llm_reviewer import ReviewedSequencePlan
from app.services.subtitles.ass_parser import parse_ass_events
from app.services.subtitles.encoding import decode_subtitle_bytes
from app.services.subtitles.parser import parse_ass_with_stats, parse_srt
from app.services.subtitles.raw_to_display import transform_raw_to_display_ass, verify_token_roundtrip
from app.services.subtitles.validator import detect_subtitle_format, validate_upload_bytes
from app.services.utterances.assembler import CueInput, assemble_utterances_ass

FIXTURES_DIR = Path(__file__).parent / "fixtures"

FORBIDDEN_PUBLIC_KEYS = {
    "start_ms",
    "end_ms",
    "start_time",
    "end_time",
    "pos_x",
    "pos_y",
    "margin_l",
    "margin_r",
    "margin_v",
    "layer",
    "ass_metadata",
    "visual_lane",
    "dominant_color",
    "color_spans",
}
TIMECODE_VALUE_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d{2,3})?\b")


def _assert_no_leaked_metadata(obj: object, path: str = "$") -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            assert key not in FORBIDDEN_PUBLIC_KEYS, f"Leaked key {key!r} at {path}"
            _assert_no_leaked_metadata(value, f"{path}.{key}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_leaked_metadata(item, f"{path}[{idx}]")
    elif isinstance(obj, str):
        assert not TIMECODE_VALUE_RE.search(obj), f"Timecode value at {path}: {obj!r}"


def test_content_based_detection_accepts_txt_and_ass_ssa_variants() -> None:
    tv_bytes = (FIXTURES_DIR / "tv_captions.ass").read_bytes()
    validate_upload_bytes(tv_bytes, "renamed_captions.txt", 10_000_000)
    enc = decode_subtitle_bytes(tv_bytes)
    assert detect_subtitle_format(enc.text, "renamed_captions.txt") == "ass"

    ssa_bytes = (FIXTURES_DIR / "legacy_substation.ssa").read_bytes()
    validate_upload_bytes(ssa_bytes, "old_script.txt", 10_000_000)
    ssa_enc = decode_subtitle_bytes(ssa_bytes)
    assert detect_subtitle_format(ssa_enc.text, "old_script.txt") == "ssa"


def test_encoding_variants_utf8_bom_utf16_and_cp932() -> None:
    ssa_text = (FIXTURES_DIR / "legacy_substation.ssa").read_text(encoding="utf-8")

    # UTF-8 BOM
    res_bom = decode_subtitle_bytes(b"\xef\xbb\xbf" + ssa_text.encode("utf-8"))
    assert res_bom.detected_encoding == "utf-8-sig"
    assert detect_subtitle_format(res_bom.text, "a.ssa") == "ssa"

    # UTF-16 LE with BOM
    res_u16_bom = decode_subtitle_bytes(ssa_text.encode("utf-16"))
    assert res_u16_bom.detected_encoding == "utf-16"
    assert "おはよう" in res_u16_bom.text

    # UTF-16 LE without BOM (marker detection)
    res_u16_le = decode_subtitle_bytes(ssa_text.encode("utf-16-le"))
    assert res_u16_le.detected_encoding == "utf-16-le"
    assert detect_subtitle_format(res_u16_le.text, "a.ssa") == "ssa"

    # CP932 / Shift-JIS
    res_cp932 = decode_subtitle_bytes(ssa_text.encode("cp932"), preferred_encoding="cp932")
    assert res_cp932.detected_encoding == "cp932"
    assert "今日も頑張ろう" in res_cp932.text


def test_ass_raw_to_display_drawings_escapes_emoji_and_utf16_roundtrip() -> None:
    raw = r"{\pos(100,200)\c&H00FFFF00}こんにちは\N{\c&H00FFFFFF}笑顔😊\h世界{\p1}m 0 0 l 50 50{\p0}！"
    res = transform_raw_to_display_ass(raw)
    assert res.display_text == "こんにちは\n笑顔😊\u00a0世界！"
    assert "m 0 0" not in res.display_text
    assert res.display_utf16_length == utf16_len(res.display_text)

    # Round-trip every target substring including supplementary-plane emoji
    for needle in ("こんにちは", "笑顔", "😊", "世界", "！"):
        cp_start = res.display_text.index(needle)
        u16_start = utf16_len(res.display_text[:cp_start])
        u16_end = u16_start + utf16_len(needle)
        disp_slice, _raw_span, rt_disp = verify_token_roundtrip(
            raw, res.display_text, res.to_map_dict(), u16_start, u16_end, subtitle_format="ass"
        )
        assert disp_slice == needle
        assert rt_disp == needle


def test_ass_color_spans_and_reset_tags() -> None:
    text = (FIXTURES_DIR / "tv_captions.ass").read_text(encoding="utf-8")
    parsed = parse_ass_events(text, subtitle_format="ass")
    emoji_ev = next(ev for ev in parsed.events if "😊" in ev.transformed.display_text)
    assert emoji_ev.dominant_color == "#00FFFF"
    assert len(emoji_ev.color_spans) == 2
    first_span, second_span = emoji_ev.color_spans
    assert first_span.color == "#00FFFF"
    assert second_span.color == "#FFFFFF"
    assert slice_utf16(emoji_ev.transformed.display_text, first_span.start_utf16, first_span.end_utf16) == "今日もいい天気😊だね"
    assert slice_utf16(emoji_ev.transformed.display_text, second_span.start_utf16, second_span.end_utf16) == "。"


def test_ass_transparent_alpha_and_malformed_tags_safe() -> None:
    raw = r"{\alpha&HFF&}hidden{\r}visible{\unknown_tag(1,2}ok"
    res = transform_raw_to_display_ass(raw)
    assert res.display_text == "visibleok"

    # Animated fade from transparent to visible should NOT be discarded
    anim_raw = r"{\alpha&HFF&\t(0,300,\alpha&H00&)}fade_in"
    anim_res = transform_raw_to_display_ass(anim_raw)
    assert anim_res.display_text == "fade_in"


def test_bilingual_fansub_language_selection_kanji_only_and_dedup() -> None:
    text = (FIXTURES_DIR / "bilingual_fansub.ass").read_text(encoding="utf-8")
    cues, stats = parse_ass_with_stats(text, subtitle_format="ass")

    assert stats.comment_events_discarded == 1
    assert stats.drawing_or_empty_discarded == 1
    assert stats.duplicate_events_discarded == 1
    assert "Dial-JPN" in stats.selected_tracks
    assert "Dial-JPN-TOP" in stats.selected_tracks
    assert "OP-JPN" in stats.selected_tracks
    assert "ED-JPN" in stats.selected_tracks
    assert "Dial-CHI" in stats.excluded_tracks
    assert "Staff" in stats.excluded_tracks
    assert "Screen" in stats.excluded_tracks

    texts = [c.display_text for c in cues]
    assert "約束" in texts  # Kanji-only Japanese cue MUST survive
    assert texts.count("走る風の向こうへ") == 1  # Blur duplicate collapsed
    assert "準備はいい？" in texts
    assert "お先にどうぞ！" in texts  # Concurrent TOP lane retained
    assert "また明日会おう" in texts
    assert "ああ, 本当に\nよかったね！" in texts  # Commas & \N preserved
    assert not any("你准备好" in t for t in texts)

    # OP/ED classified as song_lyrics even without musical symbols
    op_cue = next(c for c in cues if c.display_text == "走る風の向こうへ")
    ed_cue = next(c for c in cues if c.display_text == "また明日会おう")
    assert op_cue.cue_type == "song_lyrics"
    assert ed_cue.cue_type == "song_lyrics"

    # Fansub styles carry no reliable speaker identity
    assert all(c.speaker_attribution == "unavailable" for c in cues)
    assert all(c.speaker_cluster is None for c in cues)


def test_distinct_color_simultaneous_identical_cues_not_collapsed() -> None:
    ass_text = """[Script Info]
ScriptType: v4.00+

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,36,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,{\\c&H00FFFF00}はい！
Dialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,{\\c&H0000FFFF}はい！
"""
    parsed = parse_ass_events(ass_text, subtitle_format="ass")
    assert len(parsed.events) == 2
    assert parsed.stats.duplicate_events_discarded == 0


def test_tv_captions_semantic_extraction_and_assembly() -> None:
    text = (FIXTURES_DIR / "tv_captions.ass").read_text(encoding="utf-8")
    cues, _stats = parse_ass_with_stats(text, subtitle_format="ass")

    by_text = {c.display_text: c for c in cues}
    assert by_text["♬「青い空の下で」"].cue_type == "song_lyrics"
    assert by_text["♬「青い空の下で」"].learner_text == "「青い空の下で」"

    # One-off explicit speaker label
    mina_cue = by_text["（ミナ）ハル！"]
    assert mina_cue.speaker_name == "ミナ"
    assert mina_cue.speaker_attribution == "explicit"
    assert mina_cue.learner_text == "ハル！"

    # Standalone speaker label pairs to next dialogue cue
    assert by_text["（ケン）"].cue_type == "label"
    assert by_text["わかった、待ってるよ。"].speaker_name == "ケン"
    assert by_text["わかった、待ってるよ。"].speaker_attribution == "explicit"

    # SFX parenthetical is NOT a speaker label
    sfx_cue = by_text["（ドアの開く音）"]
    assert sfx_cue.cue_type == "sfx"
    assert sfx_cue.speaker_name is None
    assert sfx_cue.speaker_cluster is None

    # Continuation arrow preserved in display_text and stripped from learner_text
    cont_cue = by_text["えっと　今日は➡"]
    assert cont_cue.has_continuation is True
    assert cont_cue.learner_text == "えっと　今日は"

    # Multi-cue monologue tracks intermediate line lacking 《 or 》
    assert by_text["《ここは静かだ。"].cue_type == "inner_monologue"
    assert by_text["ページをめくる音だけ。"].cue_type == "inner_monologue"
    assert by_text["少し落ち着く》"].cue_type == "inner_monologue"

    # Phone & broadcast chain
    assert by_text["📱（着信音）"].cue_type == "phone"
    assert by_text["🔊次の駅は➡"].cue_type == "broadcast"
    assert by_text["中央公園です。"].cue_type == "broadcast"

    # Off-screen ((...))
    off_cue = by_text["((もうすぐ着くよ))"]
    assert off_cue.is_offscreen is True
    assert off_cue.learner_text == "もうすぐ着くよ"

    # Anonymous colour clusters assigned without inventing speaker names
    assert by_text["えっと　今日は➡"].speaker_cluster == "cluster_1"
    assert by_text["えっと　今日は➡"].speaker_attribution == "unavailable"
    assert by_text["えっと　今日は➡"].speaker_name is None

    # ASS-aware assembly joins continuation chain while keeping simultaneous different speakers/types separate
    inputs = [
        CueInput(
            id=f"c{i}",
            cue_order=c.cue_order,
            start_ms=c.start_ms,
            end_ms=c.end_ms,
            display_text=c.display_text,
            cue_type=c.cue_type,
            learner_text=c.learner_text,
            speaker_name=c.speaker_name,
            speaker_cluster=c.speaker_cluster,
            speaker_attribution=c.speaker_attribution,
            is_offscreen=c.is_offscreen,
            has_continuation=c.has_continuation,
            visual_lane=(c.ass_metadata or {}).get("visual_lane"),
            pos_x=(c.ass_metadata or {}).get("pos_x"),
            pos_y=(c.ass_metadata or {}).get("pos_y"),
        )
        for i, c in enumerate(cues)
    ]
    utts = assemble_utterances_ass(inputs)
    assert any("えっと　今日は➡\n図書館へ行く予定だよ。" == u.text for u in utts)
    assert any("🔊次の駅は➡\n中央公園です。" == u.text for u in utts)
    # Simultaneous song + speaker line remain separate utterances
    assert not any("青い空の下で" in u.text and "ハル！" in u.text for u in utts)
    # SFX never merges into adjacent dialogue
    assert any(u.cue_type == "sfx" and u.text == "（ドアの開く音）" for u in utts)


def test_ssa_v4_parsing_and_actor_field() -> None:
    text = (FIXTURES_DIR / "legacy_substation.ssa").read_text(encoding="utf-8")
    cues, stats = parse_ass_with_stats(text, subtitle_format="ssa")
    assert stats.subtitle_format == "ssa"
    assert len(cues) == 2
    assert cues[0].display_text == "おはよう, 今日も頑張ろう！"
    assert cues[0].speaker_name == "タロウ"
    assert cues[0].speaker_attribution == "explicit"
    assert (cues[0].ass_metadata or {})["alignment"] == 8  # SSA \a6 -> numpad 8
    assert cues[1].speaker_attribution == "unavailable"


def test_episode_upload_ass_api_no_leaked_metadata(client: TestClient, db_session: Session) -> None:
    raw_bytes = (FIXTURES_DIR / "tv_captions.ass").read_bytes()
    res = client.post(
        "/api/episodes",
        files={"file": ("sample_ep01.txt", raw_bytes, "text/plain")},
    )
    assert res.status_code == 201, res.text
    ep = res.json()
    assert ep["subtitle_format"] == "ass"
    assert ep["sequence_status"] == "pending"

    utts_res = client.get(f"/api/episodes/{ep['id']}/utterances")
    assert utts_res.status_code == 200
    payload = utts_res.json()
    _assert_no_leaked_metadata(payload)

    # Confirm internal ASS metadata IS persisted in DB on SubtitleCue
    cues = db_session.scalars(select(SubtitleCue).where(SubtitleCue.episode_id == ep["id"])).all()
    assert len(cues) > 0
    assert any(c.ass_metadata is not None and c.ass_metadata.get("pos_x") is not None for c in cues)

    # Confirm public tokens still align exactly with utterance display text
    for utt in payload["utterances"]:
        for tok in utt["tokens"]:
            assert (
                slice_utf16(utt["text"], tok["utterance_start_utf16"], tok["utterance_end_utf16"])
                == tok["surface"]
            )


def test_srt_hashes_unchanged_and_anonymous_cluster_never_explicit() -> None:
    srt_text = (FIXTURES_DIR / "synthetic_jp.srt").read_text(encoding="utf-8")
    cues = parse_srt(srt_text)
    fake_utt = Utterance(
        id="u-1",
        episode_id="ep-1",
        utterance_order=0,
        cue_ids=["c-1"],
        text=cues[0].display_text,
        start_cue_id="c-1",
        end_cue_id="c-1",
        cue_offset_map=[],
        assembly_strategy="deterministic_v1",
        assembly_version="v1",
        cue_type="dialogue",
        speaker_name=None,
        speaker_cluster=None,
        speaker_attribution="unavailable",
        is_offscreen=False,
    )
    seg_hash = compute_segmentation_hash(
        utterances=[fake_utt],
        assembly_version="v1",
        segmentation_version="seg_v1",
        sequence_prompt_version="seq_prompt_v1",
        sequence_schema_version="seq_schema_v1",
        sequence_max_gap_ms=4000,
        sequence_max_utterances=12,
    )
    # Must match legacy JSON shape without `ass_semantics` key when all defaults
    import hashlib
    import json

    legacy_payload = {
        "utterances": [[fake_utt.id, fake_utt.text]],
        "assembly_version": "v1",
        "segmentation_version": "seg_v1",
        "sequence_prompt_version": "seq_prompt_v1",
        "sequence_schema_version": "seq_schema_v1",
        "sequence_max_gap_ms": 4000,
        "sequence_max_utterances": 12,
        "boundary_layout": None,
    }
    expected_legacy = hashlib.sha256(
        json.dumps(legacy_payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).hexdigest()
    assert seg_hash == expected_legacy

    # Core cache key without ass_meta_hint matches legacy shape
    key_none = compute_core_cache_key(
        episode_id="e",
        nlp_version="n",
        assembly_version="a",
        segmentation_hash="s",
        sequence_context_hash="c",
        utterance_id="u",
        selection_type="word",
        start_offset_utf16=0,
        end_offset_utf16=1,
        selected_text="x",
        prompt_version="p",
        schema_version="sc",
        provider="mock",
        actual_model="m",
        tier="quick",
    )
    key_with_hint = compute_core_cache_key(
        episode_id="e",
        nlp_version="n",
        assembly_version="a",
        segmentation_hash="s",
        sequence_context_hash="c",
        utterance_id="u",
        selection_type="word",
        start_offset_utf16=0,
        end_offset_utf16=1,
        selected_text="x",
        prompt_version="p",
        schema_version="sc",
        provider="mock",
        actual_model="m",
        tier="quick",
        ass_meta_hint="inner_monologue|cluster_1",
    )
    assert key_none != key_with_hint

    # Anonymous colour cluster must NEVER become an explicit participant or speaker label
    cluster_utt = Utterance(
        id="u-2",
        episode_id="ep-1",
        utterance_order=1,
        cue_ids=["c-2"],
        text="静かだな。",
        start_cue_id="c-2",
        end_cue_id="c-2",
        cue_offset_map=[],
        assembly_strategy="deterministic_ass_v1",
        assembly_version="ass_v1",
        cue_type="inner_monologue",
        speaker_name=None,
        speaker_cluster="cluster_1",
        speaker_attribution="unavailable",
        is_offscreen=False,
    )
    assert extract_utterance_speaker(cluster_utt, {}) is None

    item = build_sequence_input_item(
        "seq-1",
        ReviewedSequencePlan(
            utterances=(cluster_utt,),
            speaker_labels=(None,),
            suggested_label="Test",
        ),
    )
    assert item.participants is None
    assert item.speaker_attribution == "unavailable"
    prompt_text, _ = _build_batch_prompt([item], "seq_prompt_v1", "seq_schema_v1")
    assert "inner_monologue|cluster_1" in prompt_text
    assert "never treat cluster_* as named people/participants" in prompt_text

    # Analysis prompt includes compact metadata hint
    ctx = build_analysis_prompt_context(
        tier="quick",
        selection_type="utterance",
        selected_text="静かだな。",
        lemma="静か",
        reading="しずか",
        utterance_id="u-2",
        utterance_text="静かだな。",
        neighbour_utterances=[],
        sequence_summary=None,
        sequence_topic=None,
        sequence_register=None,
        dictionary_senses=[],
        confusable=None,
        utterance_meta_hint="inner_monologue|cluster_1",
    )
    assert "SELECTED [u0|inner_monologue|cluster_1]:" in ctx.prompt_text


def test_sqlite_migration_adds_ass_columns_safely(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE episodes (
            id VARCHAR(36) PRIMARY KEY,
            anime_title VARCHAR(255) NOT NULL,
            source_filename VARCHAR(255) NOT NULL,
            stored_file_path VARCHAR(1024) NOT NULL,
            file_checksum VARCHAR(64) NOT NULL,
            subtitle_format VARCHAR(16) NOT NULL,
            encoding_used VARCHAR(64) NOT NULL,
            language VARCHAR(16) NOT NULL,
            status VARCHAR(32) NOT NULL,
            parser_version VARCHAR(32) NOT NULL,
            raw_to_display_transform_version VARCHAR(32) NOT NULL,
            assembly_version VARCHAR(32) NOT NULL,
            nlp_version VARCHAR(32) NOT NULL,
            created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE subtitle_cues (
            id VARCHAR(36) PRIMARY KEY,
            episode_id VARCHAR(36) NOT NULL,
            cue_order INTEGER NOT NULL,
            start_ms INTEGER NOT NULL,
            end_ms INTEGER NOT NULL,
            raw_text TEXT NOT NULL,
            display_text TEXT NOT NULL,
            plain_text TEXT NOT NULL,
            utterance_id VARCHAR(36),
            raw_to_display_map JSON NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE utterances (
            id VARCHAR(36) PRIMARY KEY,
            episode_id VARCHAR(36) NOT NULL,
            utterance_order INTEGER NOT NULL,
            cue_ids JSON NOT NULL,
            text TEXT NOT NULL,
            start_cue_id VARCHAR(36) NOT NULL,
            end_cue_id VARCHAR(36) NOT NULL,
            cue_offset_map JSON NOT NULL,
            assembly_strategy VARCHAR(32) NOT NULL,
            assembly_version VARCHAR(32) NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()

    engine = create_engine(f"sqlite:///{db_path}")
    init_db(engine=engine)

    conn = sqlite3.connect(db_path)
    cue_cols = {row[1] for row in conn.execute("PRAGMA table_info(subtitle_cues)").fetchall()}
    utt_cols = {row[1] for row in conn.execute("PRAGMA table_info(utterances)").fetchall()}
    conn.close()
    engine.dispose()

    for expected in ("cue_type", "learner_text", "speaker_name", "speaker_cluster", "speaker_attribution", "is_offscreen", "has_continuation", "ass_metadata"):
        assert expected in cue_cols
    for expected in ("cue_type", "learner_text", "speaker_name", "speaker_cluster", "speaker_attribution", "is_offscreen", "grammar_matches"):
        assert expected in utt_cols
