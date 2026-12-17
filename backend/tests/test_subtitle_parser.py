from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.episode import Episode, SubtitleCue
from app.services.subtitles.parser import parse_srt, parse_vtt

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def test_parser_stores_timestamps(client: TestClient, db_session: Session) -> None:
    """DB round-trip proves start_ms/end_ms are stored internally for ordering and future audio sync."""
    srt_bytes = (FIXTURES_DIR / "synthetic_jp.srt").read_bytes()
    res = client.post(
        "/api/episodes",
        files={"file": ("synthetic_jp.srt", srt_bytes, "application/x-subrip")},
    )
    assert res.status_code == 201, res.text
    episode_id = res.json()["id"]

    episode = db_session.get(Episode, episode_id)
    assert episode is not None

    cues = db_session.scalars(
        select(SubtitleCue)
        .where(SubtitleCue.episode_id == episode_id)
        .order_by(SubtitleCue.cue_order.asc())
    ).all()
    assert len(cues) == 3
    assert (cues[0].start_ms, cues[0].end_ms) == (1000, 2500)
    assert (cues[1].start_ms, cues[1].end_ms) == (2650, 4200)
    assert (cues[2].start_ms, cues[2].end_ms) == (5000, 7000)


def test_srt_parser_quirks_bom_crlf_missing_numbers_empty_and_overlapping() -> None:
    srt_text = (
        "\ufeff"
        "00:00:03,000 --> 00:00:05,000\r\n"
        "<b>遅い</b>方\r\n"
        "\r\n"
        "1\r\n"
        "00:00:01,000 --> 00:00:04,000\r\n"
        "<i>   </i>\r\n"
        "\r\n"
        "2\r\n"
        "00:00:01,500 --> 00:00:03,500\r\n"
        "{\\an8}<font color=\"#fff\">重なる</font>台詞\r\n"
    )
    cues = parse_srt(srt_text)
    assert len(cues) == 2
    # Cue at 1500ms sorts before cue at 3000ms; tag-only empty cue was skipped
    assert cues[0].start_ms == 1500
    assert cues[0].display_text == "重なる台詞"
    assert cues[1].start_ms == 3000
    assert cues[1].display_text == "遅い方"


def test_vtt_parser_handles_synthetic_fixture_and_quirks() -> None:
    vtt_text = (FIXTURES_DIR / "synthetic_jp.vtt").read_text(encoding="utf-8")
    cues = parse_vtt(vtt_text)
    assert len(cues) == 3
    assert cues[0].start_ms == 1000
    assert cues[0].end_ms == 2400
    assert cues[0].display_text == "明日の予定は\nまだ決まっていない"
    assert cues[1].display_text == "けど、絶対に行こうね！"
    assert cues[2].display_text == "本当に大丈夫かな？"
