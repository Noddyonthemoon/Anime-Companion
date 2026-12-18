"""Milestone 5 tests — retrieval-first examples, multi-EN collapse, diversity, cache, API contract."""

from __future__ import annotations

import inspect
from pathlib import Path
import re

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.services.examples import (
    ExampleCandidate,
    ExampleRetrievalService,
    JMdictExamplesAdapter,
    TatoebaAdapter,
    collapse_duplicate_sentences,
    merge_corpus_and_ai_examples,
    rank_and_select_examples,
)
from app.schemas.analysis import ExampleItem

FIXTURES_DIR = Path(__file__).parent / "fixtures"
REPO_BACKEND_APP = Path(__file__).resolve().parents[1] / "app"

FORBIDDEN_TIMESTAMP_KEYS = {"start_ms", "end_ms", "start_time", "end_time"}
TIMECODE_VALUE_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d{2,3})?\b")


def _assert_no_timestamps_recursive(obj: object, path: str = "$") -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            assert key not in FORBIDDEN_TIMESTAMP_KEYS, f"Forbidden key {key!r} at {path}"
            _assert_no_timestamps_recursive(value, f"{path}.{key}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_timestamps_recursive(item, f"{path}[{idx}]")
    elif isinstance(obj, str):
        assert not TIMECODE_VALUE_RE.search(obj), f"Timecode found at {path}: {obj!r}"


def _make_cand(
    *,
    sentence: str,
    translation: str = "Sample translation sentence.",
    source_name: str = "Tatoeba",
    sense_id: str | None = None,
    sense_gloss: str | None = None,
    register: str = "neutral",
    jp_id: str | None = None,
    en_id: str | None = None,
) -> ExampleCandidate:
    return ExampleCandidate(
        lemma_or_phrase="かける",
        sentence=sentence,
        translation=translation,
        reading=None,
        sense_id=sense_id,
        sense_gloss=sense_gloss,
        register=register,  # type: ignore[arg-type]
        source_name=source_name,
        source_url="https://tatoeba.org/en/sentences/show/1" if source_name == "Tatoeba" else "https://www.edrdg.org",
        licence="CC-BY 2.0 FR" if source_name == "Tatoeba" else "CC BY-SA 4.0",
        attribution=f"{source_name} contributors",
        corpus_version="test-v1",
        is_ai_generated=False,
        jp_id=jp_id,
        en_id=en_id,
    )


def test_retrieval_ranks_sense_matched_examples_first() -> None:
    candidates = [
        _make_cand(
            sentence="時間をかける。",
            translation="Spend time on it.",
            sense_id="1001:s2",
            sense_gloss="to spend time",
            register="colloquial",
        ),
        _make_cand(
            sentence="電話をかけるよ。",
            translation="I'll make a phone call.",
            sense_id="1001:s0",
            sense_gloss="to make a phone call",
            register="written",
        ),
        _make_cand(
            sentence="いつかかけるかもしれない。",
            translation="Maybe I will use it someday.",
            sense_id=None,
            sense_gloss=None,
            register="colloquial",
        ),
    ]
    ranked = rank_and_select_examples(
        candidates,
        limit=4,
        target_sense_id="1001:s0",
        target_sense_gloss="to make a phone call",
        register_preference="colloquial",
    )
    assert ranked.examples[0].sentence == "電話をかけるよ。"
    assert [e.sentence for e in ranked.other_sense_examples] == ["時間をかける。"]


def test_dedupe_removes_near_duplicate_sentences() -> None:
    candidates = [
        _make_cand(sentence="あとで電話をかけるよ。", translation="I will call you later."),
        _make_cand(sentence="  あとで電話をかけるよ！ ", translation="I will phone you later on."),
        _make_cand(sentence="アトで電話ヲかけるよ", translation="Call you later."),
    ]
    collapsed, removed = collapse_duplicate_sentences(candidates)
    assert len(collapsed) == 1
    assert removed == 2


def test_tatoeba_multiple_english_translations_collapsed_to_one() -> None:
    tsv_path = FIXTURES_DIR / "tatoeba_sample.tsv"
    adapter = TatoebaAdapter(tsv_path)
    raw = adapter.search(lemma="眠らなければ", limit=10)
    # 6 rows in fixture share the same JP sentence (jp_id=200)
    assert len(raw) == 6
    assert {c.jp_id for c in raw} == {"200"}
    assert len({c.en_id for c in raw}) == 6

    ranked = rank_and_select_examples(raw, limit=4)
    assert ranked.available_count == 1
    assert len(ranked.examples) == 1
    # Picks shortest clean non-fragment ("I have to sleep." — >=3 words, ends in '.'), tie-broken by lowest en_id (100 < 200)
    assert ranked.examples[0].translation == "I have to sleep."
    assert ranked.examples[0].en_id == "100"
    assert ranked.collapsed_duplicate_count == 5


def test_at_most_one_per_source_per_sense_when_available() -> None:
    candidates = [
        _make_cand(sentence="例文一です。", source_name="SourceA", sense_id="1:s0", register="colloquial"),
        _make_cand(sentence="例文二です。", source_name="SourceA", sense_id="1:s0", register="colloquial"),
        _make_cand(sentence="例文三です。", source_name="SourceB", sense_id="1:s0", register="neutral"),
    ]
    ranked = rank_and_select_examples(candidates, limit=2, target_sense_id="1:s0")
    assert len(ranked.examples) == 2
    assert {e.source_name for e in ranked.examples} == {"SourceA", "SourceB"}


def test_single_source_with_three_good_examples_returns_three() -> None:
    candidates = [
        _make_cand(sentence="一つ目の例文です。", source_name="Tatoeba", sense_id=None),
        _make_cand(sentence="二つ目の例文です。", source_name="Tatoeba", sense_id=None),
        _make_cand(sentence="三つ目の例文です。", source_name="Tatoeba", sense_id=None),
    ]
    ranked = rank_and_select_examples(candidates, limit=4)
    assert len(ranked.examples) == 3
    assert ranked.available_count == 3
    assert ranked.count_note == "3 of 4 available"


def test_register_badge_present_on_every_example(db_session: Session) -> None:
    svc = ExampleRetrievalService(
        adapters=[
            JMdictExamplesAdapter(FIXTURES_DIR / "jmdict_with_examples.json"),
            TatoebaAdapter(FIXTURES_DIR / "tatoeba_sample.tsv"),
        ]
    )
    res = svc.search(db_session, lemma="かける", sense_id="1001:s0", limit=4)
    assert len(res.examples) > 0
    for ex in [*res.examples, *res.other_sense_examples]:
        assert ex.register_label in {"written", "neutral", "colloquial", "slang"}


def test_fewer_than_four_examples_shown_honestly(db_session: Session) -> None:
    svc = ExampleRetrievalService(
        adapters=[JMdictExamplesAdapter(FIXTURES_DIR / "jmdict_with_examples.json")]
    )
    res = svc.search(db_session, lemma="開く", sense_id="1002:s0", limit=4)
    assert len(res.examples) == 1
    assert res.requested_count == 4
    assert res.available_count == 1
    assert res.count_note == "1 of 4 available"


def test_other_senses_separated_below_context_examples(db_session: Session) -> None:
    svc = ExampleRetrievalService(
        adapters=[JMdictExamplesAdapter(FIXTURES_DIR / "jmdict_with_examples.json")]
    )
    res = svc.search(db_session, lemma="かける", sense_id="1001:s0", limit=4, other_sense_cap=4)
    assert len(res.examples) == 2
    assert all(e.sense_id == "1001:s0" for e in res.examples)
    # Fixture has 5 other senses; Adjustment B caps other_sense_examples to 1 per sense, total <= 4
    assert len(res.other_sense_examples) == 4
    assert len({e.sense_id for e in res.other_sense_examples}) == 4
    assert all(e.sense_id != "1001:s0" for e in res.other_sense_examples)


def test_ai_generated_fallback_visibly_labelled_and_not_attributed(db_session: Session) -> None:
    ai_ex = ExampleItem(
        sentence="AIが作った例文です。",
        reading=None,
        translation="An AI-generated sentence.",
        usage_note="Fallback",
        sense="contextual",
        register="neutral",
        source_type="ai_generated",
        source_name="MockProvider (AI-generated example)",
        source_url=None,
        licence=None,
        is_ai_generated=True,
    )
    empty_svc = ExampleRetrievalService(adapters=[])
    empty_corpus = empty_svc.search(db_session, lemma="存在しない語", limit=4)
    merged_empty, _, _, _, _ = merge_corpus_and_ai_examples(
        corpus_response=empty_corpus, ai_examples=[ai_ex], tier="deep", min_corpus_before_no_ai=2
    )
    assert len(merged_empty) == 1
    assert merged_empty[0].source_type == "ai_generated"
    assert merged_empty[0].is_ai_generated is True
    assert merged_empty[0].source_url is None
    assert merged_empty[0].licence is None
    assert "AI-generated" in (merged_empty[0].attribution or "")

    # Quick tier never adds AI fallback
    merged_quick, _, _, _, _ = merge_corpus_and_ai_examples(
        corpus_response=empty_corpus, ai_examples=[ai_ex], tier="quick", min_corpus_before_no_ai=2
    )
    assert merged_quick == []

    # When corpus has >= 2 examples, AI filler is stripped completely
    rich_svc = ExampleRetrievalService(
        adapters=[JMdictExamplesAdapter(FIXTURES_DIR / "jmdict_with_examples.json")]
    )
    rich_corpus = rich_svc.search(db_session, lemma="かける", sense_id="1001:s0", limit=4)
    merged_rich, _, _, _, _ = merge_corpus_and_ai_examples(
        corpus_response=rich_corpus, ai_examples=[ai_ex], tier="deep", min_corpus_before_no_ai=2
    )
    assert len(merged_rich) == 2
    assert all(ex.source_type == "corpus" and not ex.is_ai_generated for ex in merged_rich)


def test_example_cache_hit_and_jlpt_toggle_no_reretrieval(client: TestClient, db_session: Session) -> None:
    # First search caches result
    res1 = client.get("/api/examples/search", params={"lemma": "眠る", "limit": 4})
    assert res1.status_code == 200
    assert res1.json()["cached"] is False

    res2 = client.get("/api/examples/search", params={"lemma": "眠る", "limit": 4})
    assert res2.status_code == 200
    assert res2.json()["cached"] is True

    # Upload SRT and verify JLPT level toggle does NOT re-run example retrieval
    srt_bytes = (FIXTURES_DIR / "synthetic_jp.srt").read_bytes()
    ep_id = client.post(
        "/api/episodes",
        files={"file": ("cache_test.srt", srt_bytes, "application/x-subrip")},
    ).json()["id"]
    utt = client.get(f"/api/episodes/{ep_id}/utterances").json()["utterances"][0]
    tok = utt["tokens"][0]

    a1 = client.post(
        "/api/analysis",
        json={
            "episode_id": ep_id,
            "utterance_id": utt["id"],
            "selection_type": "word",
            "selected_text": tok["surface"],
            "start_offset_utf16": tok["utterance_start_utf16"],
            "end_offset_utf16": tok["utterance_end_utf16"],
            "learner_level": "N3",
            "tier": "quick",
        },
    ).json()
    a2 = client.get(f"/api/analysis/{a1['core_analysis_id']}", params={"learner_level": "N1"}).json()
    assert a1["overlay"]["learner_level"] == "N3"
    assert a2["overlay"]["learner_level"] == "N1"
    assert a2["cached"] is True
    assert a1["examples"] == a2["examples"]


def test_no_scrape_method_in_source_adapters() -> None:
    for cls in (JMdictExamplesAdapter, TatoebaAdapter):
        names = {name.lower() for name, _ in inspect.getmembers(cls)}
        assert "scrape" not in names

    # Scan backend/app/services/examples for scraping calls
    ex_dir = REPO_BACKEND_APP / "services" / "examples"
    for py_file in ex_dir.glob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "def scrape(" not in text.lower()
        assert "requests.get(" not in text
        assert "httpx." not in text


def test_source_attribution_and_licence_present(db_session: Session) -> None:
    svc = ExampleRetrievalService(
        adapters=[
            JMdictExamplesAdapter(FIXTURES_DIR / "jmdict_with_examples.json"),
            TatoebaAdapter(FIXTURES_DIR / "tatoeba_sample.tsv"),
        ]
    )
    res = svc.search(db_session, lemma="かける", sense_id="1001:s0", limit=4)
    assert len(res.examples) >= 2
    for ex in res.examples:
        assert ex.source_name
        assert ex.source_url
        assert ex.licence
        assert ex.attribution
        assert ex.corpus_version


def test_jmdict_examples_sense_linked_when_available() -> None:
    syn_adapter = JMdictExamplesAdapter(FIXTURES_DIR / "jmdict_with_examples.json")
    assert syn_adapter.is_available is True
    hits = syn_adapter.search(lemma="かける", sense_id="1001:s0")
    assert any(h.sense_id == "1001:s0" and "電話" in h.sentence for h in hits)

    # Real local jmdict-eng-3.6.2.json has 0 embedded examples — adapter reports honestly
    real_path = Settings().resolved_jmdict_path()
    if real_path.exists():
        real_adapter = JMdictExamplesAdapter(real_path)
        st = real_adapter.status()
        assert st.entry_count == 0
        assert st.available is False
        assert "0 embedded" in (st.note or "")


def test_tatoeba_loader_handles_actual_file_format(tmp_path: Path) -> None:
    # 4-col with BOM + CRLF
    f4 = FIXTURES_DIR / "tatoeba_sample.tsv"
    a4 = TatoebaAdapter(f4)
    assert a4.detected_layout == "4-col-tsv"
    rows = a4.search(lemma="窓")
    assert len(rows) == 1
    assert rows[0].jp_id == "104"
    assert rows[0].en_id == "2004"

    # 3-col fallback
    f3 = tmp_path / "three.tsv"
    f3.write_text("10\t雨が降っています。\tIt is raining.\n", encoding="utf-8")
    a3 = TatoebaAdapter(f3)
    assert a3.detected_layout == "3-col-tsv"
    assert len(a3.search(lemma="雨")) == 1

    # 2-col fallback
    f2 = tmp_path / "two.tsv"
    f2.write_text("おはようございます。\tGood morning.\n", encoding="utf-8")
    a2 = TatoebaAdapter(f2)
    assert a2.detected_layout == "2-col-tsv"
    assert len(a2.search(lemma="おはよう")) == 1


def test_examples_api_no_timestamps(client: TestClient) -> None:
    res = client.get("/api/examples/search", params={"lemma": "電話", "limit": 4})
    assert res.status_code == 200
    payload = res.json()
    _assert_no_timestamps_recursive(payload)


def test_examples_source_metadata_fields_present(client: TestClient) -> None:
    res = client.get("/api/examples/search", params={"lemma": "約束", "limit": 4})
    assert res.status_code == 200
    payload = res.json()
    assert "sources" in payload
    assert "link_outs" in payload
    assert "count_note" in payload
    assert "corpus_version" in payload
    for s in payload["sources"]:
        for key in ("source_name", "available", "corpus_version", "licence", "attribution", "default_register"):
            assert key in s
