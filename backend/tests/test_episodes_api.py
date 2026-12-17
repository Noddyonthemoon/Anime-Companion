from pathlib import Path
import re

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.utf16 import slice_utf16
from app.models.episode import ContextualAnalysis, Episode, SubtitleCue, TokenAnnotation, Utterance

FIXTURES_DIR = Path(__file__).parent / "fixtures"

FORBIDDEN_TIMESTAMP_KEYS = {"start_ms", "end_ms", "start_time", "end_time"}
TIMECODE_VALUE_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d{3})?\b")


def _assert_no_timestamps_recursive(obj: object, path: str = "$") -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            assert key not in FORBIDDEN_TIMESTAMP_KEYS, f"Forbidden timestamp key {key!r} at {path}"
            _assert_no_timestamps_recursive(value, f"{path}.{key}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_timestamps_recursive(item, f"{path}[{idx}]")
    elif isinstance(obj, str):
        # Allow ISO 8601 datetime only if it's not in utterance payload; in utterances response none should appear
        assert not TIMECODE_VALUE_RE.search(obj), f"Timecode pattern found at {path}: {obj!r}"


def test_cue_api_no_timestamps(client: TestClient) -> None:
    """Recursive JSON check on GET /api/episodes/{id}/utterances and GET /api/utterances/{id}."""
    srt_bytes = (FIXTURES_DIR / "synthetic_jp.srt").read_bytes()
    upload_res = client.post(
        "/api/episodes",
        files={"file": ("[SubGroup] Frieren - S01E05 [1080p].srt", srt_bytes, "application/x-subrip")},
    )
    assert upload_res.status_code == 201, upload_res.text
    ep = upload_res.json()
    assert ep["anime_title"] == "Frieren"
    assert ep["season_number"] == 1
    assert ep["episode_number"] == 5

    utt_res = client.get(f"/api/episodes/{ep['id']}/utterances")
    assert utt_res.status_code == 200
    payload = utt_res.json()
    _assert_no_timestamps_recursive(payload)

    assert payload["utterance_count"] == 2
    first_utt = payload["utterances"][0]
    assert len(first_utt["tokens"]) > 0
    for tok in first_utt["tokens"]:
        # Lightweight payload: no embedded dictionary senses
        assert "senses" not in tok
        assert "definitions" not in tok
        assert slice_utf16(first_utt["text"], tok["utterance_start_utf16"], tok["utterance_end_utf16"]) == tok["surface"]

    single_res = client.get(f"/api/utterances/{first_utt['id']}")
    assert single_res.status_code == 200
    _assert_no_timestamps_recursive(single_res.json())


def test_delete_episode_removes_timestamps_and_text(
    client: TestClient, db_session: Session, test_settings: Settings
) -> None:
    """DELETE purges uploaded file, DB rows (cues, utterances, tokens), and cached analysis JSON."""
    vtt_bytes = (FIXTURES_DIR / "synthetic_jp.vtt").read_bytes()
    upload_res = client.post(
        "/api/episodes",
        files={"file": ("synthetic_jp.vtt", vtt_bytes, "text/vtt")},
    )
    assert upload_res.status_code == 201, upload_res.text
    ep_id = upload_res.json()["id"]

    episode = db_session.get(Episode, ep_id)
    assert episode is not None
    stored_path = Path(episode.stored_file_path)
    assert stored_path.exists()
    assert str(test_settings.resolved_upload_dir()) in str(stored_path)

    # Create cached analysis containing subtitle text
    utt_res = client.get(f"/api/episodes/{ep_id}/utterances").json()
    first_utt = utt_res["utterances"][0]
    first_tok = first_utt["tokens"][0]
    analysis_res = client.post(
        "/api/analysis",
        json={
            "episode_id": ep_id,
            "utterance_id": first_utt["id"],
            "selection_type": "word",
            "selected_text": first_tok["surface"],
            "start_offset_utf16": first_tok["utterance_start_utf16"],
            "end_offset_utf16": first_tok["utterance_end_utf16"],
        },
    )
    assert analysis_res.status_code == 200

    assert db_session.scalars(select(SubtitleCue).where(SubtitleCue.episode_id == ep_id)).all()
    assert db_session.scalars(select(Utterance).where(Utterance.episode_id == ep_id)).all()
    assert db_session.scalars(select(TokenAnnotation)).all()
    assert db_session.scalars(select(ContextualAnalysis).where(ContextualAnalysis.episode_id == ep_id)).all()

    del_res = client.delete(f"/api/episodes/{ep_id}")
    assert del_res.status_code == 200
    assert del_res.json() == {"deleted": True, "episode_id": ep_id}

    db_session.expire_all()
    assert not stored_path.exists()
    assert db_session.get(Episode, ep_id) is None
    assert db_session.scalars(select(SubtitleCue).where(SubtitleCue.episode_id == ep_id)).all() == []
    assert db_session.scalars(select(Utterance).where(Utterance.episode_id == ep_id)).all() == []
    assert db_session.scalars(select(TokenAnnotation)).all() == []
    assert db_session.scalars(select(ContextualAnalysis).where(ContextualAnalysis.episode_id == ep_id)).all() == []


def test_malformed_upload_creates_no_half_valid_episode(
    client: TestClient, db_session: Session, test_settings: Settings
) -> None:
    res = client.post(
        "/api/episodes",
        files={"file": ("broken.srt", b"not a valid subtitle file at all", "application/x-subrip")},
    )
    assert res.status_code == 422
    assert db_session.scalars(select(Episode)).all() == []
    assert list(test_settings.resolved_upload_dir().iterdir()) == []


def test_encoding_pipeline_shift_jis_and_preview(client: TestClient) -> None:
    srt_cp932 = (
        "1\r\n"
        "00:00:01,000 --> 00:00:03,000\r\n"
        "日本語の字幕テストです。\r\n"
    ).encode("cp932")

    preview_res = client.post(
        "/api/episodes/preview",
        files={"file": ("sjis_test.srt", srt_cp932, "application/x-subrip")},
    )
    assert preview_res.status_code == 200, preview_res.text
    preview = preview_res.json()
    assert len(preview["candidates"]) >= 1

    upload_res = client.post(
        "/api/episodes",
        files={"file": ("sjis_test.srt", srt_cp932, "application/x-subrip")},
        data={"encoding": "cp932", "anime_title": "Custom Title"},
    )
    assert upload_res.status_code == 201, upload_res.text
    ep = upload_res.json()
    assert ep["anime_title"] == "Custom Title"
    assert ep["encoding_used"] == "cp932"

    utts = client.get(f"/api/episodes/{ep['id']}/utterances").json()["utterances"]
    assert utts[0]["text"] == "日本語の字幕テストです。"


def test_episode_metadata_edit_and_analysis_cache_hit(client: TestClient) -> None:
    srt_bytes = (FIXTURES_DIR / "synthetic_jp.srt").read_bytes()
    ep_id = client.post(
        "/api/episodes",
        files={"file": ("synthetic_jp.srt", srt_bytes, "application/x-subrip")},
    ).json()["id"]

    patch_res = client.patch(
        f"/api/episodes/{ep_id}",
        json={"anime_title": "Edited Anime", "season_number": 2, "episode_number": 4, "display_title": "Edited S02E04"},
    )
    assert patch_res.status_code == 200
    assert patch_res.json()["display_title"] == "Edited S02E04"

    utt = client.get(f"/api/episodes/{ep_id}/utterances").json()["utterances"][0]
    tok = utt["tokens"][0]
    req = {
        "episode_id": ep_id,
        "cue_id": tok["cue_id"],
        "selection_type": "word",
        "selected_text": tok["surface"],
        "start_offset_utf16": tok["utterance_start_utf16"],
        "end_offset_utf16": tok["utterance_end_utf16"],
    }
    first = client.post("/api/analysis", json=req).json()
    second = client.post("/api/analysis", json=req).json()
    assert first["cached"] is False
    assert second["cached"] is True
    assert second["id"] == first["id"]
