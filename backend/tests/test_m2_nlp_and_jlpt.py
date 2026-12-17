from dataclasses import dataclass
from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.core.utf16 import slice_utf16
from app.services.frequency import get_frequency_service
from app.services.grammar_patterns import GrammarPatternDetector, UtteranceTokenInput
from app.services.japanese_nlp.sudachi_tokenizer import (
    SudachiTokenizerAdapter,
    get_sudachi_tokenizer,
)
from app.services.jlpt import get_jlpt_service
from app.services.subtitles.parser import parse_srt, parse_vtt

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def test_tokenizer_offsets_on_fixture() -> None:
    tokenizer = get_sudachi_tokenizer()

    srt_cues = parse_srt((FIXTURES_DIR / "synthetic_jp.srt").read_text(encoding="utf-8"))
    vtt_cues = parse_vtt((FIXTURES_DIR / "synthetic_jp.vtt").read_text(encoding="utf-8"))

    all_tokens = []
    for cue in [*srt_cues, *vtt_cues]:
        tokens = tokenizer.tokenize(cue.display_text)
        assert len(tokens) > 0
        for tok in tokens:
            assert tok.alignment == "ok"
            assert slice_utf16(cue.display_text, tok.display_start_utf16, tok.display_end_utf16) == tok.surface
        all_tokens.extend(tokens)

    lemmas = {tok.lemma for tok in all_tokens}
    # Conjugated forms resolve to dictionary forms:
    # 食べよう -> 食べる, 決まって -> 決まる, 行こう -> 行く
    assert "食べる" in lemmas
    assert "決まる" in lemmas
    assert "行く" in lemmas

    # Hiragana reading & conjugation are populated for inflected verbs
    eating = next(tok for tok in all_tokens if tok.surface == "食べよう")
    assert eating.reading == "たべよう"
    assert eating.conjugation is not None


def test_tokenizer_misalignment_flag() -> None:
    @dataclass
    class _BrokenMorpheme:
        _surface: str
        _begin: int
        _end: int

        def surface(self) -> str:
            return self._surface

        def begin(self) -> int:
            return self._begin

        def end(self) -> int:
            return self._end

        def dictionary_form(self) -> str:
            return self._surface

        def reading_form(self) -> str:
            return "タベル"

        def part_of_speech(self) -> tuple[str, ...]:
            return ("動詞", "一般", "*", "*", "下一段-バ行", "終止形-一般")

    class _BrokenSudachi:
        def tokenize(self, _text: str):
            return [
                _BrokenMorpheme("食べる", 0, 2),   # slice mismatch ("食べ" != "食べる")
                _BrokenMorpheme("今日", 10, 99),    # out-of-bounds span
            ]

    adapter = SudachiTokenizerAdapter(tokenizer=_BrokenSudachi())
    tokens = adapter.tokenize("食べよう")
    assert len(tokens) == 2
    assert all(tok.alignment == "unreliable" for tok in tokens)


def test_jlpt_lookup_per_level() -> None:
    settings = get_settings()
    jlpt = get_jlpt_service(settings.resolved_jlpt_json_dir())

    # Known OpenJLPT words across levels (sense_id remains None in M2 per decisions.md)
    n5_res = jlpt.lookup_vocab("食べる", reading="たべる")
    assert n5_res.level == "N5"
    assert n5_res.confidence == "medium"
    assert n5_res.sense_id is None

    n3_res = jlpt.lookup_vocab("アイスクリーム")
    assert n3_res.level == "N3"
    assert n3_res.confidence == "medium"

    n1_res = jlpt.lookup_vocab("あざ笑う", reading="あざわらう")
    assert n1_res.level == "N1"
    assert n1_res.confidence == "medium"


def test_jlpt_unknown() -> None:
    settings = get_settings()
    jlpt = get_jlpt_service(settings.resolved_jlpt_json_dir())

    res = jlpt.lookup_vocab("ゾグバル星語テスト単語", reading="ぞぐばる")
    assert res.level == "unclassified"
    assert res.confidence is None
    assert res.sense_id is None


def test_frequency_lookup() -> None:
    settings = get_settings()
    freq = get_frequency_service(settings.resolved_frequency_csv_path())

    kyou = freq.lookup("今日", reading="きょう")
    assert kyou is not None
    assert kyou.rank == 97
    assert 99.0 < kyou.percentile <= 100.0

    shikatanai = freq.lookup("仕方ない", reading="しかたない")
    assert shikatanai is not None
    assert shikatanai.rank <= 2000
    assert 0.0 < shikatanai.percentile <= 100.0

    missing = freq.lookup("存在しない架空語彙XYZ")
    assert missing is None


def test_kana_lemma_resolves_via_normalized_form_and_reading() -> None:
    settings = get_settings()
    tokenizer = get_sudachi_tokenizer()
    jlpt = get_jlpt_service(settings.resolved_jlpt_json_dir())
    freq = get_frequency_service(settings.resolved_frequency_csv_path())

    # Kana conjugated surface ひらかれた -> Sudachi lemma ひらく, normalized_form 開く
    tokens = tokenizer.tokenize("ひらかれたページ")
    hiraka = next(t for t in tokens if t.surface == "ひらか")
    assert hiraka.lemma == "ひらく"
    assert hiraka.normalized_form == "開く"

    jlpt_res = jlpt.lookup_vocab(
        hiraka.lemma,
        reading=hiraka.reading,
        surface=hiraka.surface,
        normalized_form=hiraka.normalized_form,
    )
    assert jlpt_res.level == "N4"
    assert jlpt_res.confidence == "medium"

    freq_res = freq.lookup(
        hiraka.lemma,
        reading=hiraka.reading,
        surface=hiraka.surface,
        normalized_form=hiraka.normalized_form,
    )
    assert freq_res is not None
    assert freq_res.rank == 457

    # Even without normalized_form, kana lemma ひらく resolves via reading index
    assert jlpt.lookup_vocab("ひらく").level == "N4"
    freq_kana = freq.lookup("ひらく")
    assert freq_kana is not None
    assert freq_kana.rank == 457

    # Inflected verb stems must resolve to verb lemma rank, not rarer surface homographs
    dashi_tokens = tokenizer.tokenize("歩き出した")
    aruki = next(t for t in dashi_tokens if t.surface == "歩き")
    dashi = next(t for t in dashi_tokens if t.surface == "出し")
    aruki_freq = freq.lookup(aruki.lemma, reading=aruki.reading, surface=aruki.surface, normalized_form=aruki.normalized_form)
    dashi_freq = freq.lookup(dashi.lemma, reading=dashi.reading, surface=dashi.surface, normalized_form=dashi.normalized_form)
    assert aruki_freq is not None and aruki_freq.rank < 2000
    assert dashi_freq is not None and dashi_freq.rank < 2000

    # 眠り is not in OpenJLPT vocab and stays honestly unclassified
    assert jlpt.lookup_vocab("眠り", reading="ねむり").level == "unclassified"


def test_grammar_confidence_low() -> None:
    settings = get_settings()
    jlpt = get_jlpt_service(settings.resolved_jlpt_json_dir())
    tokenizer = get_sudachi_tokenizer()
    detector = GrammarPatternDetector(jlpt_service=jlpt)

    text = "毎日勉強しているけど、忘れてしまった。"
    spans = tokenizer.tokenize(text)
    inputs = [
        UtteranceTokenInput(
            surface=s.surface,
            lemma=s.lemma,
            reading=s.reading,
            pos=s.pos,
            utterance_start_utf16=s.display_start_utf16,
            utterance_end_utf16=s.display_end_utf16,
        )
        for s in spans
    ]
    matches = detector.detect(text, inputs)
    assert len(matches) >= 2
    patterns = {m.pattern for m in matches}
    assert "〜ている" in patterns
    assert "〜てしまう" in patterns
    for m in matches:
        assert m.confidence == "low"
        assert slice_utf16(text, m.utterance_start_utf16, m.utterance_end_utf16) == m.matched_text


def test_dictionary_lookup_api(client: TestClient) -> None:
    res = client.get("/api/dictionary/lookup", params={"query": "食べる", "reading": "たべる"})
    assert res.status_code == 200, res.text
    payload = res.json()
    assert payload["query"] == "食べる"
    assert "EDRDG" in payload["attribution"]
    assert "CC BY-SA 4.0" in payload["licence"]
    assert payload["dataset_version"].startswith("jmdict-eng-")
    assert len(payload["entries"]) >= 1

    first = payload["entries"][0]
    assert "食べる" in first["kanji"]
    assert "たべる" in first["kana"]
    assert first["is_common"] is True
    assert len(first["senses"]) >= 1
    assert first["jlpt_level_estimate"] == "N5"
    assert first["jlpt_confidence"] == "medium"
    assert isinstance(first["frequency_rank"], int)
    assert isinstance(first["frequency_percentile"], float)


def test_settings_api_get_and_patch(client: TestClient) -> None:
    get_res = client.get("/api/settings")
    assert get_res.status_code == 200
    defaults = get_res.json()
    assert defaults["jlpt_level"] == "N3"
    assert defaults["furigana_enabled"] is True
    assert defaults["show_all_annotations"] is False
    assert defaults["frequency_suppress_threshold"] == 2000

    patch_res = client.patch(
        "/api/settings",
        json={
            "jlpt_level": "N2",
            "furigana_enabled": False,
            "show_all_annotations": True,
            "frequency_suppress_threshold": 1500,
        },
    )
    assert patch_res.status_code == 200
    updated = patch_res.json()
    assert updated["jlpt_level"] == "N2"
    assert updated["furigana_enabled"] is False
    assert updated["show_all_annotations"] is True
    assert updated["frequency_suppress_threshold"] == 1500

    confirm_res = client.get("/api/settings")
    assert confirm_res.status_code == 200
    assert confirm_res.json() == updated


def test_episode_upload_populates_m2_annotations(client: TestClient) -> None:
    vtt_bytes = (FIXTURES_DIR / "synthetic_jp.vtt").read_bytes()
    upload_res = client.post(
        "/api/episodes",
        files={"file": ("synthetic_jp.vtt", vtt_bytes, "text/vtt")},
    )
    assert upload_res.status_code == 201, upload_res.text
    ep = upload_res.json()
    assert ep["nlp_version"] == "sudachi_core_v1"

    utts = client.get(f"/api/episodes/{ep['id']}/utterances").json()["utterances"]
    assert len(utts) >= 2
    first_utt = utts[0]
    assert len(first_utt["grammar_matches"]) >= 1
    assert all(gm["confidence"] == "low" for gm in first_utt["grammar_matches"])

    lexical_tokens = [t for t in first_utt["tokens"] if t["pos"] not in {"punctuation", "symbol"}]
    assert any(t["lemma"] == "決まる" for t in lexical_tokens)
    assert any(t["dictionary_entry_id"] is not None for t in lexical_tokens)
    assert any(t["frequency_rank"] is not None for t in lexical_tokens)
    assert any(t["jlpt_level_estimate"] in {"N5", "N4", "N3", "N2", "N1"} for t in lexical_tokens)
