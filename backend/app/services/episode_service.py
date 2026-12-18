"""Episode upload, metadata guessing, persistence, utterance read, and deletion lifecycle."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.core.config import Settings
from app.models.episode import Episode, SubtitleCue, TokenAnnotation, Utterance
from app.schemas.episode import (
    EncodingCandidateOut,
    EncodingPreviewResponse,
    EpisodeMetadataGuess,
    EpisodeOut,
    EpisodeUpdate,
)
from app.schemas.utterance import (
    CueOffsetMapItem,
    EpisodeUtterancesResponse,
    GrammarMatchOut,
    RawSpanRef,
    TokenOut,
    UtteranceOut,
)
from app.services.dictionary import get_dictionary_service
from app.services.frequency import get_frequency_service
from app.services.grammar_patterns import UtteranceTokenInput, get_grammar_detector
from app.services.japanese_nlp.sudachi_tokenizer import get_sudachi_tokenizer
from app.services.jlpt import get_jlpt_service
from app.services.segmentation import (
    SegmentationError,
    adjust_sequence_boundary,
    get_episode_contexts,
    segment_episode,
)
from app.services.subtitles.encoding import (
    EncodingResult,
    SubtitleEncodingError,
    decode_subtitle_bytes,
)
from app.services.subtitles.parser import PARSER_VERSION, SubtitleParseError, parse_subtitles
from app.services.subtitles.raw_to_display import TRANSFORM_VERSION, map_display_span_to_raw
from app.services.subtitles.validator import (
    SubtitleValidationError,
    detect_subtitle_format,
    validate_upload_bytes,
)
from app.services.utterances.assembler import (
    ASS_ASSEMBLY_VERSION,
    ASSEMBLY_VERSION,
    CueInput,
    assemble_utterances_ass,
    assemble_utterances_v1,
)

BRACKET_TAG_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)")
SEASON_EP_RE = re.compile(r"[Ss](\d{1,2})[Ee](\d{1,3})")
EP_ONLY_RE = re.compile(r"(?:^|[\s._\-\[])(?:[Ee][Pp]?|第)(\d{1,4})(?:話)?(?:$|[\s._\-\]])")
LANG_SUFFIX_RE = re.compile(r"[._-](?:ja|jp|jpn|japanese)$", re.IGNORECASE)


class EpisodeNotFoundError(LookupError):
    """Raised when an episode or utterance does not exist."""


class EncodingUncertainError(ValueError):
    """Raised when automatic encoding detection is uncertain and requires user confirmation."""

    def __init__(self, preview: EncodingPreviewResponse) -> None:
        super().__init__("Subtitle encoding is uncertain; please confirm an encoding from preview.")
        self.preview = preview


def guess_metadata_from_filename(filename: str) -> EpisodeMetadataGuess:
    stem = Path(filename).stem
    stem = LANG_SUFFIX_RE.sub("", stem)

    season_number: int | None = None
    episode_number: int | None = None

    cleaned = BRACKET_TAG_RE.sub(" ", stem)
    se_match = SEASON_EP_RE.search(cleaned)
    if se_match:
        season_number = int(se_match.group(1))
        episode_number = int(se_match.group(2))
        cleaned = cleaned[: se_match.start()] + " " + cleaned[se_match.end() :]
    else:
        ep_match = EP_ONLY_RE.search(cleaned)
        if ep_match:
            episode_number = int(ep_match.group(1))
            cleaned = cleaned[: ep_match.start()] + " " + cleaned[ep_match.end() :]

    title = re.sub(r"[._]+", " ", cleaned)
    title = re.sub(r"\s*-\s*$", "", title)
    title = re.sub(r"\s+", " ", title).strip(" -_")
    if not title:
        title = Path(filename).stem or "Untitled Episode"

    display_title = title
    if season_number is not None and episode_number is not None:
        display_title = f"{title} S{season_number:02d}E{episode_number:02d}"
    elif episode_number is not None:
        display_title = f"{title} Episode {episode_number}"

    return EpisodeMetadataGuess(
        anime_title=title,
        season_number=season_number,
        episode_number=episode_number,
        display_title=display_title,
    )


def _build_preview_response(
    filename: str, subtitle_format: str, encoding_result: EncodingResult
) -> EncodingPreviewResponse:
    return EncodingPreviewResponse(
        filename=filename,
        subtitle_format=subtitle_format,
        detected_encoding=encoding_result.detected_encoding,
        confidence=encoding_result.confidence,
        uncertain=encoding_result.uncertain,
        candidates=[
            EncodingCandidateOut(
                encoding=c.encoding,
                preview_lines=c.preview_lines,
                is_recommended=c.is_recommended,
            )
            for c in encoding_result.candidates
        ],
        guess=guess_metadata_from_filename(filename),
    )


def preview_subtitle_upload(
    raw_bytes: bytes,
    filename: str,
    settings: Settings,
    preferred_encoding: str | None = None,
) -> EncodingPreviewResponse:
    validate_upload_bytes(raw_bytes, filename, settings.max_upload_bytes)
    encoding_result = decode_subtitle_bytes(raw_bytes, preferred_encoding=preferred_encoding)
    subtitle_format = detect_subtitle_format(encoding_result.text, filename)
    return _build_preview_response(filename, subtitle_format, encoding_result)


def _episode_to_out(
    episode: Episode,
    cue_count: int,
    utterance_count: int,
    sequence_count: int = 0,
) -> EpisodeOut:
    return EpisodeOut(
        id=episode.id,
        anime_title=episode.anime_title,
        season_number=episode.season_number,
        episode_number=episode.episode_number,
        display_title=episode.display_title,
        source_filename=episode.source_filename,
        subtitle_format=episode.subtitle_format,
        encoding_used=episode.encoding_used,
        language=episode.language,
        status=episode.status,
        cue_count=cue_count,
        utterance_count=utterance_count,
        sequence_count=sequence_count,
        parser_version=episode.parser_version,
        raw_to_display_transform_version=episode.raw_to_display_transform_version,
        assembly_version=episode.assembly_version,
        nlp_version=episode.nlp_version,
        segmentation_version=episode.segmentation_version,
        segmentation_hash=episode.segmentation_hash,
        sequence_status=episode.sequence_status,
        error_message=episode.error_message,
        created_at=episode.created_at,
        updated_at=episode.updated_at,
    )


def create_episode_from_upload(
    db: Session,
    raw_bytes: bytes,
    filename: str,
    settings: Settings,
    encoding: str | None = None,
    anime_title: str | None = None,
    season_number: int | None = None,
    episode_number: int | None = None,
    display_title: str | None = None,
    skip_sequence_context: bool = False,
) -> EpisodeOut:
    validate_upload_bytes(raw_bytes, filename, settings.max_upload_bytes)
    encoding_result = decode_subtitle_bytes(raw_bytes, preferred_encoding=encoding)
    subtitle_format = detect_subtitle_format(encoding_result.text, filename)

    if encoding is None and encoding_result.uncertain:
        preview = _build_preview_response(filename, subtitle_format, encoding_result)
        raise EncodingUncertainError(preview)

    parsed_cues = parse_subtitles(
        encoding_result.text, subtitle_format=subtitle_format, max_cues=settings.max_cues_per_episode
    )

    guess = guess_metadata_from_filename(filename)
    resolved_title = (anime_title or "").strip() or guess.anime_title
    resolved_season = season_number if season_number is not None else guess.season_number
    resolved_ep_num = episode_number if episode_number is not None else guess.episode_number
    resolved_display_title = (display_title or "").strip() or guess.display_title

    episode_id = str(uuid.uuid4())
    upload_dir = settings.resolved_upload_dir()
    upload_dir.mkdir(parents=True, exist_ok=True)
    stored_path = upload_dir / f"{episode_id}.{subtitle_format}"
    checksum = hashlib.sha256(raw_bytes).hexdigest()

    tokenizer = get_sudachi_tokenizer()
    jlpt_svc = get_jlpt_service(settings.resolved_jlpt_json_dir())
    freq_svc = get_frequency_service(settings.resolved_frequency_csv_path())
    dict_svc = get_dictionary_service(settings.resolved_jmdict_path())
    grammar_detector = get_grammar_detector(jlpt_svc)
    dataset_version = f"{jlpt_svc.dataset_version}+{freq_svc.dataset_version}"

    is_ass_format = subtitle_format in ("ass", "ssa")

    try:
        stored_path.write_bytes(raw_bytes)

        episode = Episode(
            id=episode_id,
            anime_title=resolved_title,
            season_number=resolved_season,
            episode_number=resolved_ep_num,
            display_title=resolved_display_title,
            source_filename=Path(filename).name,
            stored_file_path=str(stored_path),
            file_checksum=checksum,
            subtitle_format=subtitle_format,
            encoding_used=encoding_result.detected_encoding,
            language="ja",
            status="ready",
            parser_version=PARSER_VERSION,
            raw_to_display_transform_version=TRANSFORM_VERSION,
            assembly_version=ASS_ASSEMBLY_VERSION if is_ass_format else ASSEMBLY_VERSION,
            nlp_version=tokenizer.version,
            segmentation_version=settings.segmentation_version,
            sequence_status="skipped" if skip_sequence_context else "pending",
        )
        db.add(episode)

        cue_records: list[SubtitleCue] = []
        cue_inputs: list[CueInput] = []
        for parsed in parsed_cues:
            cue_id = str(uuid.uuid4())
            ass_meta = parsed.ass_metadata or {}
            cue_rec = SubtitleCue(
                id=cue_id,
                episode_id=episode_id,
                cue_order=parsed.cue_order,
                start_ms=parsed.start_ms,
                end_ms=parsed.end_ms,
                raw_text=parsed.raw_text,
                display_text=parsed.display_text,
                plain_text=parsed.plain_text,
                raw_to_display_map=parsed.raw_to_display_map,
                cue_type=parsed.cue_type,
                learner_text=parsed.learner_text,
                speaker_name=parsed.speaker_name,
                speaker_cluster=parsed.speaker_cluster,
                speaker_attribution=parsed.speaker_attribution,
                is_offscreen=parsed.is_offscreen,
                has_continuation=parsed.has_continuation,
                ass_metadata=parsed.ass_metadata,
            )
            cue_records.append(cue_rec)
            cue_inputs.append(
                CueInput(
                    id=cue_id,
                    cue_order=parsed.cue_order,
                    start_ms=parsed.start_ms,
                    end_ms=parsed.end_ms,
                    display_text=parsed.display_text,
                    cue_type=parsed.cue_type,
                    learner_text=parsed.learner_text,
                    speaker_name=parsed.speaker_name,
                    speaker_cluster=parsed.speaker_cluster,
                    speaker_attribution=parsed.speaker_attribution,
                    is_offscreen=parsed.is_offscreen,
                    has_continuation=parsed.has_continuation,
                    visual_lane=ass_meta.get("visual_lane"),
                    pos_x=ass_meta.get("pos_x"),
                    pos_y=ass_meta.get("pos_y"),
                )
            )
        db.add_all(cue_records)
        db.flush()

        if is_ass_format:
            assembled = assemble_utterances_ass(
                cue_inputs,
                max_gap_ms=settings.utterance_max_gap_ms,
                max_cues=settings.utterance_max_cues,
            )
        else:
            assembled = assemble_utterances_v1(
                cue_inputs,
                max_gap_ms=settings.utterance_max_gap_ms,
                max_cues=settings.utterance_max_cues,
            )

        cue_by_id = {c.id: c for c in cue_records}
        utterance_records: list[Utterance] = []
        token_records: list[TokenAnnotation] = []
        cue_to_utterance: list[tuple[SubtitleCue, str]] = []

        for utt in assembled:
            utt_id = str(uuid.uuid4())
            utt_rec = Utterance(
                id=utt_id,
                episode_id=episode_id,
                utterance_order=utt.utterance_order,
                cue_ids=utt.cue_ids,
                text=utt.text,
                start_cue_id=utt.start_cue_id,
                end_cue_id=utt.end_cue_id,
                cue_offset_map=[entry.to_dict() for entry in utt.cue_offset_map],
                assembly_strategy=utt.assembly_strategy,
                assembly_version=utt.assembly_version,
                cue_type=utt.cue_type,
                learner_text=utt.learner_text,
                speaker_name=utt.speaker_name,
                speaker_cluster=utt.speaker_cluster,
                speaker_attribution=utt.speaker_attribution,
                is_offscreen=utt.is_offscreen,
            )
            utterance_records.append(utt_rec)

            utt_token_inputs: list[UtteranceTokenInput] = []
            for offset_entry in utt.cue_offset_map:
                cue_rec = cue_by_id[offset_entry.cue_id]
                cue_to_utterance.append((cue_rec, utt_id))
                token_spans = tokenizer.tokenize(cue_rec.display_text)
                for tok_idx, tok in enumerate(token_spans):
                    raw_start, raw_end = map_display_span_to_raw(
                        cue_rec.raw_to_display_map,
                        tok.display_start_utf16,
                        tok.display_end_utf16,
                    )
                    utt_start = offset_entry.utterance_start + tok.display_start_utf16
                    utt_end = offset_entry.utterance_start + tok.display_end_utf16

                    if tok.pos in {"punctuation", "symbol"}:
                        jlpt_level: str | None = None
                        jlpt_conf: str | None = None
                        jlpt_sense_id: str | None = None
                        freq_rank: int | None = None
                        freq_pct: float | None = None
                        dict_entry_id: str | None = None
                    else:
                        jlpt_res = jlpt_svc.lookup_vocab(
                            tok.lemma,
                            reading=tok.reading,
                            surface=tok.surface,
                            normalized_form=tok.normalized_form,
                        )
                        jlpt_level = jlpt_res.level
                        jlpt_conf = jlpt_res.confidence
                        jlpt_sense_id = jlpt_res.sense_id

                        freq_res = freq_svc.lookup(
                            tok.lemma,
                            reading=tok.reading,
                            surface=tok.surface,
                            normalized_form=tok.normalized_form,
                        )
                        freq_rank = freq_res.rank if freq_res is not None else None
                        freq_pct = freq_res.percentile if freq_res is not None else None

                        dict_entry_id = dict_svc.find_primary_entry_id(
                            tok.lemma, reading=tok.reading, surface=tok.surface
                        ) or (
                            dict_svc.find_primary_entry_id(
                                tok.normalized_form, reading=tok.reading, surface=tok.surface
                            )
                            if tok.normalized_form
                            else None
                        )

                    utt_token_inputs.append(
                        UtteranceTokenInput(
                            surface=tok.surface,
                            lemma=tok.lemma,
                            reading=tok.reading,
                            pos=tok.pos,
                            utterance_start_utf16=utt_start,
                            utterance_end_utf16=utt_end,
                        )
                    )
                    token_records.append(
                        TokenAnnotation(
                            id=str(uuid.uuid4()),
                            cue_id=cue_rec.id,
                            utterance_id=utt_id,
                            token_order=tok_idx,
                            display_start_utf16=tok.display_start_utf16,
                            display_end_utf16=tok.display_end_utf16,
                            utterance_start_utf16=utt_start,
                            utterance_end_utf16=utt_end,
                            raw_span={
                                "cue_id": cue_rec.id,
                                "raw_start_utf16": raw_start,
                                "raw_end_utf16": raw_end,
                            },
                            surface_form=tok.surface,
                            lemma=tok.lemma,
                            reading=tok.reading,
                            part_of_speech=tok.pos,
                            conjugation=tok.conjugation,
                            jlpt_level_estimate=jlpt_level,
                            jlpt_sense_id=jlpt_sense_id,
                            jlpt_confidence=jlpt_conf,
                            frequency_rank=freq_rank,
                            frequency_percentile=freq_pct,
                            dictionary_entry_id=dict_entry_id,
                            annotation_source=tokenizer.name,
                            dataset_version=dataset_version,
                            alignment=tok.alignment,
                        )
                    )

            grammar_matches = grammar_detector.detect(utt.text, utt_token_inputs)
            utt_rec.grammar_matches = [
                {
                    "pattern_id": gm.pattern_id,
                    "pattern": gm.pattern,
                    "matched_text": gm.matched_text,
                    "function": gm.function,
                    "level_estimate": gm.level_estimate,
                    "confidence": gm.confidence,
                    "utterance_start_utf16": gm.utterance_start_utf16,
                    "utterance_end_utf16": gm.utterance_end_utf16,
                }
                for gm in grammar_matches
            ]

        db.add_all(utterance_records)
        db.flush()
        for cue_rec, utt_id in cue_to_utterance:
            cue_rec.utterance_id = utt_id
        db.add_all(token_records)
        db.commit()
    except Exception:
        db.rollback()
        if stored_path.exists():
            stored_path.unlink(missing_ok=True)
        raise

    # Upload is 100% deterministic (parsing, utterance assembly, M2 NLP).
    # Sequence context generation (LLM) is explicitly user-triggered via POST /api/episodes/{id}/segment.
    return get_episode(db, episode_id)


def list_episodes(db: Session) -> list[EpisodeOut]:
    episodes = db.scalars(
        select(Episode)
        .options(
            selectinload(Episode.cues),
            selectinload(Episode.utterances),
            selectinload(Episode.sequences),
        )
        .execution_options(populate_existing=True)
        .order_by(Episode.created_at.desc())
    ).all()
    return [
        _episode_to_out(
            ep,
            cue_count=len(ep.cues),
            utterance_count=len(ep.utterances),
            sequence_count=len(ep.sequences),
        )
        for ep in episodes
    ]


def get_episode(db: Session, episode_id: str) -> EpisodeOut:
    episode = db.scalar(
        select(Episode)
        .where(Episode.id == episode_id)
        .options(
            selectinload(Episode.cues),
            selectinload(Episode.utterances),
            selectinload(Episode.sequences),
        )
        .execution_options(populate_existing=True)
    )
    if episode is None:
        raise EpisodeNotFoundError(f"Episode '{episode_id}' not found.")
    return _episode_to_out(
        episode,
        cue_count=len(episode.cues),
        utterance_count=len(episode.utterances),
        sequence_count=len(episode.sequences),
    )


def update_episode(db: Session, episode_id: str, payload: EpisodeUpdate) -> EpisodeOut:
    episode = db.scalar(
        select(Episode)
        .where(Episode.id == episode_id)
        .options(
            selectinload(Episode.cues),
            selectinload(Episode.utterances),
            selectinload(Episode.sequences),
        )
        .execution_options(populate_existing=True)
    )
    if episode is None:
        raise EpisodeNotFoundError(f"Episode '{episode_id}' not found.")

    episode.anime_title = payload.anime_title.strip()
    episode.season_number = payload.season_number
    episode.episode_number = payload.episode_number
    episode.display_title = payload.display_title.strip() if payload.display_title else None
    db.commit()
    db.refresh(episode)
    return _episode_to_out(
        episode,
        cue_count=len(episode.cues),
        utterance_count=len(episode.utterances),
        sequence_count=len(episode.sequences),
    )


def delete_episode(db: Session, episode_id: str) -> None:
    episode = db.get(Episode, episode_id)
    if episode is None:
        raise EpisodeNotFoundError(f"Episode '{episode_id}' not found.")

    stored_file = Path(episode.stored_file_path)
    db.delete(episode)
    db.commit()
    if stored_file.exists():
        stored_file.unlink(missing_ok=True)


def _utterance_to_out(utt: Utterance) -> UtteranceOut:
    sorted_tokens = sorted(utt.tokens, key=lambda t: (t.utterance_start_utf16, t.token_order))
    return UtteranceOut(
        id=utt.id,
        episode_id=utt.episode_id,
        utterance_order=utt.utterance_order,
        cue_ids=list(utt.cue_ids),
        text=utt.text,
        start_cue_id=utt.start_cue_id,
        end_cue_id=utt.end_cue_id,
        cue_offset_map=[CueOffsetMapItem.model_validate(item) for item in utt.cue_offset_map],
        assembly_strategy=utt.assembly_strategy,
        assembly_version=utt.assembly_version,
        sequence_id=utt.sequence_id,
        cue_type=utt.cue_type or "dialogue",
        learner_text=utt.learner_text,
        speaker_name=utt.speaker_name,
        speaker_cluster=utt.speaker_cluster,
        speaker_attribution=(
            "explicit" if utt.speaker_attribution == "explicit" else "unavailable"
        ),
        is_offscreen=bool(utt.is_offscreen),
        tokens=[
            TokenOut(
                id=tok.id,
                cue_id=tok.cue_id,
                utterance_id=tok.utterance_id,
                token_order=tok.token_order,
                surface=tok.surface_form,
                lemma=tok.lemma,
                reading=tok.reading,
                pos=tok.part_of_speech,
                conjugation=tok.conjugation,
                jlpt_level_estimate=tok.jlpt_level_estimate,
                jlpt_confidence=(
                    tok.jlpt_confidence
                    if tok.jlpt_confidence in {"low", "medium", "high"}
                    else None
                ),
                jlpt_sense_id=tok.jlpt_sense_id,
                frequency_rank=tok.frequency_rank,
                frequency_percentile=tok.frequency_percentile,
                dictionary_entry_id=tok.dictionary_entry_id,
                display_start_utf16=tok.display_start_utf16,
                display_end_utf16=tok.display_end_utf16,
                utterance_start_utf16=tok.utterance_start_utf16,
                utterance_end_utf16=tok.utterance_end_utf16,
                raw_span=RawSpanRef.model_validate(tok.raw_span),
                alignment="ok" if tok.alignment == "ok" else "unreliable",
            )
            for tok in sorted_tokens
        ],
        grammar_matches=[
            GrammarMatchOut.model_validate(gm) for gm in (utt.grammar_matches or [])
        ],
    )


def get_episode_utterances(db: Session, episode_id: str) -> EpisodeUtterancesResponse:
    episode = db.get(Episode, episode_id)
    if episode is None:
        raise EpisodeNotFoundError(f"Episode '{episode_id}' not found.")

    utterances = db.scalars(
        select(Utterance)
        .where(Utterance.episode_id == episode_id)
        .options(selectinload(Utterance.tokens))
        .execution_options(populate_existing=True)
        .order_by(Utterance.utterance_order.asc())
    ).all()

    return EpisodeUtterancesResponse(
        episode_id=episode.id,
        status=episode.status,
        utterance_count=len(utterances),
        utterances=[_utterance_to_out(utt) for utt in utterances],
    )


def get_utterance(db: Session, utterance_id: str) -> UtteranceOut:
    utt = db.scalar(
        select(Utterance)
        .where(Utterance.id == utterance_id)
        .options(selectinload(Utterance.tokens))
        .execution_options(populate_existing=True)
    )
    if utt is None:
        raise EpisodeNotFoundError(f"Utterance '{utterance_id}' not found.")
    return _utterance_to_out(utt)
