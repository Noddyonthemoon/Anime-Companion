"""Pre-M6 tests for adaptive context lookback on short/fragmentary utterances."""

from __future__ import annotations

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.utf16 import utf16_len
from app.models.episode import Episode, Utterance
from app.schemas.analysis import AnalysisRequest
from app.services.analysis.analysis_service import run_analysis
from app.services.analysis.prompt_builder import (
    FRAGMENTARY_CONTEXT_RULE,
    build_analysis_prompt_context,
)
from app.services.llm.mock_provider import MockProvider


class _CapturingMockProvider(MockProvider):
    def __init__(self) -> None:
        super().__init__()
        self.last_ctx = None

    def generate_contextual_analysis(self, ctx):
        self.last_ctx = ctx
        return super().generate_contextual_analysis(ctx)


def test_short_fragment_selection_expands_lookback_context(
    db_session: Session, test_settings: Settings
) -> None:
    ep = Episode(
        id="ep-frag-1",
        anime_title="Lookback Test",
        source_filename="lookback.ass",
        stored_file_path="/tmp/lookback.ass",
        file_checksum="0" * 64,
        subtitle_format="ass",
        encoding_used="utf-8",
        language="ja",
        status="ready",
    )
    db_session.add(ep)

    turns = [
        (0, "u-10", "ジャスティンビーバー　歌って。", "cluster_2"),
        (1, "u-11", "はぁ？", "cluster_1"),
        (2, "u-12", "歌えないし！", "cluster_1"),
        (3, "u-13", "歌ってよ！", "cluster_2"),
        (4, "u-14", "あっ…　ベッ…。", "cluster_1"),
    ]
    for order, uid, text, cluster in turns:
        db_session.add(
            Utterance(
                id=uid,
                episode_id=ep.id,
                utterance_order=order,
                cue_ids=[f"c-{order}"],
                text=text,
                start_cue_id=f"c-{order}",
                end_cue_id=f"c-{order}",
                cue_offset_map=[],
                assembly_strategy="deterministic_ass_v1",
                assembly_version="ass_v1",
                speaker_cluster=cluster,
                speaker_attribution="unavailable",
            )
        )
    db_session.commit()

    provider = _CapturingMockProvider()
    selected_text = "あっ…　ベッ…。"
    req = AnalysisRequest(
        episode_id=ep.id,
        utterance_id="u-14",
        selection_type="utterance",
        selected_text=selected_text,
        start_offset_utf16=0,
        end_offset_utf16=utf16_len(selected_text),
        learner_level="N3",
        tier="quick",
    )
    resp = run_analysis(db_session, req, test_settings, provider=provider)
    assert resp.cached is False
    assert provider.last_ctx is not None

    prompt = provider.last_ctx.prompt_text
    # Must include #10-#13 in chronological order with compact cluster tags
    assert "ジャスティンビーバー 歌って。" in prompt
    assert "はぁ？" in prompt
    assert "歌えないし！" in prompt
    assert "歌ってよ！" in prompt
    assert "[u-4|cluster_2]" in prompt
    assert "[u-3|cluster_1]" in prompt
    assert "[u-2|cluster_1]" in prompt
    assert "[u-1|cluster_2]" in prompt
    assert "[u0|cluster_1]" in prompt
    assert "entities=ジャスティンビーバー" in prompt
    assert FRAGMENTARY_CONTEXT_RULE in prompt
    assert provider.last_ctx.estimated_prompt_tokens <= test_settings.analysis_quick_max_prompt_tokens


def test_long_self_contained_utterance_keeps_compact_window() -> None:
    long_text = (
        "昨日は雨がずっと降っていたけれど、今日は朝からきれいに晴れているので、"
        "公園まで散歩に行ってゆっくり本を読むつもりだよ。帰りにはパンも買おう。"
    )
    neighbours = [
        ("u-1", "明日はどうするの？"),
        ("u-2", "天気予報を確認しよう。"),
        ("u-3", "傘は持っていった？"),
        ("u-4", "もう準備できたよ。"),
    ]
    ctx = build_analysis_prompt_context(
        tier="quick",
        selection_type="utterance",
        selected_text=long_text,
        lemma=long_text,
        reading=None,
        utterance_id="u-5",
        utterance_text=long_text,
        neighbour_utterances=neighbours,
        sequence_summary="Talking about weather and plans.",
        sequence_topic="Weather",
        sequence_register="casual",
        dictionary_senses=["rain; rainfall", "park; public garden"],
        confusable=None,
        max_prompt_tokens=800,
    )
    assert len(ctx.neighbour_utterances) == 0
    assert FRAGMENTARY_CONTEXT_RULE not in ctx.prompt_text
    assert ctx.estimated_prompt_tokens <= 800


def test_expanded_window_prioritizes_dialogue_over_dictionary_trimming() -> None:
    selected = "あっ… ベッ…。"
    neighbours = [
        ("u-10", "ジャスティンビーバー 歌って。"),
        ("u-11", "はぁ？"),
        ("u-12", "歌えないし！"),
        ("u-13", "歌ってよ！"),
    ]
    hints = ["cluster_2", "cluster_1", "cluster_1", "cluster_2"]
    long_senses = [
        "interjection expressing sudden realization, surprise, or hesitation in spoken Japanese",
        "secondary unrelated dictionary gloss that should be trimmed before dialogue history",
    ]
    # Measure exact token count with all 4 turns and 0 senses, then force trimming with senses included
    base_no_senses = build_analysis_prompt_context(
        tier="quick",
        selection_type="utterance",
        selected_text=selected,
        lemma=selected,
        reading=None,
        utterance_id="u-14",
        utterance_text=selected,
        neighbour_utterances=neighbours,
        sequence_summary=None,
        sequence_topic=None,
        sequence_register="colloquial",
        dictionary_senses=[],
        confusable=None,
        max_prompt_tokens=800,
        neighbour_hints=hints,
        force_fragmentary=True,
    )
    tight_budget = base_no_senses.estimated_prompt_tokens + 5

    trimmed_ctx = build_analysis_prompt_context(
        tier="quick",
        selection_type="utterance",
        selected_text=selected,
        lemma=selected,
        reading=None,
        utterance_id="u-14",
        utterance_text=selected,
        neighbour_utterances=neighbours,
        sequence_summary=None,
        sequence_topic=None,
        sequence_register="colloquial",
        dictionary_senses=long_senses,
        confusable=None,
        max_prompt_tokens=tight_budget,
        neighbour_hints=hints,
        force_fragmentary=True,
    )
    assert trimmed_ctx.estimated_prompt_tokens <= tight_budget
    assert "dictionary_senses" in trimmed_ctx.trimmed_sections
    assert "neighbours" not in trimmed_ctx.trimmed_sections
    assert len(trimmed_ctx.neighbour_utterances) == 4
    assert len(trimmed_ctx.dictionary_senses) == 0
    assert selected in trimmed_ctx.prompt_text
