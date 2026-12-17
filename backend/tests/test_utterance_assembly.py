from pathlib import Path

from app.core.utf16 import slice_utf16
from app.services.subtitles.parser import parse_srt, parse_vtt
from app.services.utterances.assembler import CueInput, assemble_utterances_v1

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def test_utterance_assembly_and_offset_map() -> None:
    """Consecutive cues with gap < 500ms, no sentence-final punctuation, and <= 3 cues assemble cleanly."""
    srt_cues = parse_srt((FIXTURES_DIR / "synthetic_jp.srt").read_text(encoding="utf-8"))
    cue_inputs = [
        CueInput(
            id=f"cue_{c.cue_order}",
            cue_order=c.cue_order,
            start_ms=c.start_ms,
            end_ms=c.end_ms,
            display_text=c.display_text,
        )
        for c in srt_cues
    ]
    utterances = assemble_utterances_v1(cue_inputs, max_gap_ms=500, max_cues=3)
    # Cue 0 (1000-2500, no final punct) + Cue 1 (2650-4200, gap 150ms) -> grouped!
    # Cue 2 (5000-7000, gap 800ms + Cue 1 ends with '。') -> separate utterance
    assert len(utterances) == 2
    assert utterances[0].cue_ids == ["cue_0", "cue_1"]
    assert utterances[0].assembly_strategy == "deterministic_v1"
    assert utterances[1].cue_ids == ["cue_2"]

    cue_by_id = {c.id: c for c in cue_inputs}
    for utt in utterances:
        for entry in utt.cue_offset_map:
            cue = cue_by_id[entry.cue_id]
            utt_slice = slice_utf16(utt.text, entry.utterance_start, entry.utterance_end)
            cue_slice = slice_utf16(cue.display_text, entry.cue_local_start, entry.cue_local_end)
            assert utt_slice == cue_slice

    # Verify VTT fixture also assembles its cross-cue sentence
    vtt_cues = parse_vtt((FIXTURES_DIR / "synthetic_jp.vtt").read_text(encoding="utf-8"))
    vtt_inputs = [
        CueInput(
            id=f"vtt_{c.cue_order}",
            cue_order=c.cue_order,
            start_ms=c.start_ms,
            end_ms=c.end_ms,
            display_text=c.display_text,
        )
        for c in vtt_cues
    ]
    vtt_utterances = assemble_utterances_v1(vtt_inputs, max_gap_ms=500, max_cues=3)
    assert len(vtt_utterances) == 2
    assert vtt_utterances[0].cue_ids == ["vtt_0", "vtt_1"]
    assert "まだ決まっていない\nけど、絶対に行こうね！" in vtt_utterances[0].text


def test_utterance_assembly_respects_max_cues_cap() -> None:
    cues = [
        CueInput(id=f"c{i}", cue_order=i, start_ms=i * 1000, end_ms=i * 1000 + 800, display_text=f"部分{i}")
        for i in range(4)
    ]
    utterances = assemble_utterances_v1(cues, max_gap_ms=500, max_cues=3)
    assert len(utterances) == 2
    assert utterances[0].cue_ids == ["c0", "c1", "c2"]
    assert utterances[1].cue_ids == ["c3"]
