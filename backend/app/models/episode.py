from datetime import datetime, timezone
import uuid

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_uuid() -> str:
    return str(uuid.uuid4())


class Episode(Base):
    __tablename__ = "episodes"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    anime_title: Mapped[str] = mapped_column(String(255), nullable=False)
    season_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    episode_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    display_title: Mapped[str | None] = mapped_column(String(255), nullable=True)

    source_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    stored_file_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    file_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    subtitle_format: Mapped[str] = mapped_column(String(16), nullable=False)
    encoding_used: Mapped[str] = mapped_column(String(64), nullable=False)
    language: Mapped[str] = mapped_column(String(16), nullable=False, default="ja")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="uploaded")

    parser_version: Mapped[str] = mapped_column(String(32), nullable=False, default="v1")
    raw_to_display_transform_version: Mapped[str] = mapped_column(String(32), nullable=False, default="v1")
    assembly_version: Mapped[str] = mapped_column(String(32), nullable=False, default="v1")
    nlp_version: Mapped[str] = mapped_column(String(32), nullable=False, default="m1_basic_v1")
    segmentation_version: Mapped[str] = mapped_column(String(32), nullable=False, default="seg_v1")
    segmentation_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    sequence_status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )

    cues: Mapped[list["SubtitleCue"]] = relationship(
        back_populates="episode", cascade="all, delete-orphan", order_by="SubtitleCue.cue_order"
    )
    utterances: Mapped[list["Utterance"]] = relationship(
        back_populates="episode", cascade="all, delete-orphan", order_by="Utterance.utterance_order"
    )
    sequences: Mapped[list["SequenceContext"]] = relationship(
        back_populates="episode", cascade="all, delete-orphan", order_by="SequenceContext.sequence_order"
    )
    analyses: Mapped[list["ContextualAnalysis"]] = relationship(
        back_populates="episode", cascade="all, delete-orphan"
    )


class SubtitleCue(Base):
    """Internal subtitle cue persistence.

    `start_ms` and `end_ms` are stored internally for cue ordering and future audio sync,
    and MUST NEVER be serialized into public cue/utterance responses or the subtitle UI.
    """

    __tablename__ = "subtitle_cues"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    episode_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("episodes.id", ondelete="CASCADE"), nullable=False, index=True
    )
    cue_order: Mapped[int] = mapped_column(Integer, nullable=False)
    start_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    end_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    raw_text: Mapped[str] = mapped_column(Text, nullable=False)
    display_text: Mapped[str] = mapped_column(Text, nullable=False)
    plain_text: Mapped[str] = mapped_column(Text, nullable=False)
    utterance_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("utterances.id", ondelete="SET NULL"), nullable=True, index=True
    )
    raw_to_display_map: Mapped[dict] = mapped_column(JSON, nullable=False)
    cue_type: Mapped[str] = mapped_column(String(32), nullable=False, default="dialogue")
    learner_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    speaker_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    speaker_cluster: Mapped[str | None] = mapped_column(String(64), nullable=True)
    speaker_attribution: Mapped[str] = mapped_column(String(32), nullable=False, default="unavailable")
    is_offscreen: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    has_continuation: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    ass_metadata: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    episode: Mapped["Episode"] = relationship(back_populates="cues")
    tokens: Mapped[list["TokenAnnotation"]] = relationship(
        back_populates="cue", cascade="all, delete-orphan", order_by="TokenAnnotation.token_order"
    )


class Utterance(Base):
    """Sentence-level learning unit assembled from one or more consecutive SubtitleCues."""

    __tablename__ = "utterances"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    episode_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("episodes.id", ondelete="CASCADE"), nullable=False, index=True
    )
    utterance_order: Mapped[int] = mapped_column(Integer, nullable=False)
    cue_ids: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    start_cue_id: Mapped[str] = mapped_column(String(36), nullable=False)
    end_cue_id: Mapped[str] = mapped_column(String(36), nullable=False)
    cue_offset_map: Mapped[list[dict]] = mapped_column(JSON, nullable=False)
    assembly_strategy: Mapped[str] = mapped_column(String(32), nullable=False, default="deterministic_v1")
    assembly_version: Mapped[str] = mapped_column(String(32), nullable=False, default="v1")
    sequence_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("sequence_contexts.id", ondelete="SET NULL"), nullable=True, index=True
    )
    cue_type: Mapped[str] = mapped_column(String(32), nullable=False, default="dialogue")
    learner_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    speaker_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    speaker_cluster: Mapped[str | None] = mapped_column(String(64), nullable=True)
    speaker_attribution: Mapped[str] = mapped_column(String(32), nullable=False, default="unavailable")
    is_offscreen: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    grammar_matches: Mapped[list[dict]] = mapped_column(JSON, nullable=False, default=list)

    episode: Mapped["Episode"] = relationship(back_populates="utterances")
    tokens: Mapped[list["TokenAnnotation"]] = relationship(
        back_populates="utterance",
        cascade="all, delete-orphan",
        order_by="TokenAnnotation.utterance_start_utf16",
    )
    analyses: Mapped[list["ContextualAnalysis"]] = relationship(
        back_populates="utterance", cascade="all, delete-orphan"
    )


class TokenAnnotation(Base):
    __tablename__ = "token_annotations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    cue_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("subtitle_cues.id", ondelete="CASCADE"), nullable=False, index=True
    )
    utterance_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("utterances.id", ondelete="CASCADE"), nullable=False, index=True
    )
    token_order: Mapped[int] = mapped_column(Integer, nullable=False)

    display_start_utf16: Mapped[int] = mapped_column(Integer, nullable=False)
    display_end_utf16: Mapped[int] = mapped_column(Integer, nullable=False)
    utterance_start_utf16: Mapped[int] = mapped_column(Integer, nullable=False)
    utterance_end_utf16: Mapped[int] = mapped_column(Integer, nullable=False)
    raw_span: Mapped[dict] = mapped_column(JSON, nullable=False)

    surface_form: Mapped[str] = mapped_column(String(255), nullable=False)
    lemma: Mapped[str] = mapped_column(String(255), nullable=False)
    reading: Mapped[str | None] = mapped_column(String(255), nullable=True)
    part_of_speech: Mapped[str] = mapped_column(String(64), nullable=False)
    conjugation: Mapped[str | None] = mapped_column(String(128), nullable=True)

    jlpt_level_estimate: Mapped[str | None] = mapped_column(String(32), nullable=True)
    jlpt_sense_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    jlpt_confidence: Mapped[str | None] = mapped_column(String(16), nullable=True)
    frequency_rank: Mapped[int | None] = mapped_column(Integer, nullable=True)
    frequency_percentile: Mapped[float | None] = mapped_column(Float, nullable=True)
    dictionary_entry_id: Mapped[str | None] = mapped_column(String(64), nullable=True)

    annotation_source: Mapped[str] = mapped_column(String(64), nullable=False, default="m1_basic_tokenizer")
    dataset_version: Mapped[str] = mapped_column(String(32), nullable=False, default="m1_v1")
    alignment: Mapped[str] = mapped_column(String(16), nullable=False, default="ok")

    cue: Mapped["SubtitleCue"] = relationship(back_populates="tokens")
    utterance: Mapped["Utterance"] = relationship(back_populates="tokens")


class SequenceContext(Base):
    """Structured conversational sequence context linked to Utterances (architecture §5 Stage 4, §10)."""

    __tablename__ = "sequence_contexts"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    episode_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("episodes.id", ondelete="CASCADE"), nullable=False, index=True
    )
    sequence_order: Mapped[int] = mapped_column(Integer, nullable=False)
    utterance_ids: Mapped[list[str]] = mapped_column(JSON, nullable=False)

    summary: Mapped[str] = mapped_column(Text, nullable=False)
    topic: Mapped[str] = mapped_column(String(255), nullable=False)
    tone: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    register: Mapped[str] = mapped_column(String(64), nullable=False, default="neutral")
    emotional_progression: Mapped[list[str]] = mapped_column(JSON, nullable=False)

    participants: Mapped[list[str] | None] = mapped_column(JSON, nullable=True)
    speaker_attribution: Mapped[str] = mapped_column(String(32), nullable=False, default="unavailable")
    turn_order: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    setting_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    inferences_json: Mapped[list[dict]] = mapped_column(JSON, nullable=False)
    unknowns: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    structured_context_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    confidence: Mapped[str] = mapped_column(String(16), nullable=False, default="low")

    prompt_version: Mapped[str] = mapped_column(String(32), nullable=False)
    schema_version: Mapped[str] = mapped_column(String(32), nullable=False)
    segmentation_version: Mapped[str] = mapped_column(String(32), nullable=False)
    segmentation_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    is_manual_override: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )

    episode: Mapped["Episode"] = relationship(back_populates="sequences")


class ContextualAnalysis(Base):
    __tablename__ = "contextual_analyses"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    episode_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("episodes.id", ondelete="CASCADE"), nullable=False, index=True
    )
    utterance_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("utterances.id", ondelete="CASCADE"), nullable=False, index=True
    )
    selection_type: Mapped[str] = mapped_column(String(32), nullable=False)
    selected_text: Mapped[str] = mapped_column(Text, nullable=False)
    start_offset_utf16: Mapped[int] = mapped_column(Integer, nullable=False)
    end_offset_utf16: Mapped[int] = mapped_column(Integer, nullable=False)
    context_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    model: Mapped[str] = mapped_column(String(128), nullable=False)
    prompt_version: Mapped[str] = mapped_column(String(32), nullable=False, default="m1_smoke_v1")
    schema_version: Mapped[str] = mapped_column(String(32), nullable=False, default="v1")
    tier: Mapped[str] = mapped_column(String(16), nullable=False, default="quick")
    result_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="ready")

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )

    episode: Mapped["Episode"] = relationship(back_populates="analyses")
    utterance: Mapped["Utterance"] = relationship(back_populates="analyses")
    overlays: Mapped[list["LearnerOverlay"]] = relationship(
        back_populates="core_analysis", cascade="all, delete-orphan"
    )


class LearnerOverlay(Base):
    """Level-dependent learner overlay cached separately from core analysis (architecture §10)."""

    __tablename__ = "learner_overlays"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    core_analysis_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("contextual_analyses.id", ondelete="CASCADE"), nullable=False, index=True
    )
    learner_id: Mapped[str] = mapped_column(String(64), nullable=False, default="default")
    learner_level: Mapped[str] = mapped_column(String(8), nullable=False)
    known_vocab_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    overlay_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    core_analysis: Mapped["ContextualAnalysis"] = relationship(back_populates="overlays")


class KnownVocabulary(Base):
    """Learner known-vocabulary table used for overlay suppression and known_vocab_hash."""

    __tablename__ = "known_vocabulary"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    learner_id: Mapped[str] = mapped_column(String(64), nullable=False, default="default", index=True)
    lemma: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    sense_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    added_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    source: Mapped[str] = mapped_column(String(32), nullable=False, default="manual")


class ConfusableEntry(Base):
    """Curated confusable construction entry gating why_not_alternatives (architecture §8.3, §10)."""

    __tablename__ = "confusable_entries"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    canonical_form: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    aliases: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    confusable_with: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    notes: Mapped[str] = mapped_column(Text, nullable=False)
    level_estimate: Mapped[str] = mapped_column(String(16), nullable=False, default="N3")
    confidence: Mapped[str] = mapped_column(String(16), nullable=False, default="medium")
    curated_by: Mapped[str] = mapped_column(String(64), nullable=False, default="seed_v1")
    curated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class ExampleSentence(Base):
    """Retrieved corpus example sentence or fallback AI-generated example (architecture §10)."""

    __tablename__ = "example_sentences"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    lemma_or_phrase: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    sense_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    sentence: Mapped[str] = mapped_column(Text, nullable=False)
    reading: Mapped[str | None] = mapped_column(Text, nullable=True)
    translation: Mapped[str | None] = mapped_column(Text, nullable=True)
    register: Mapped[str] = mapped_column(String(32), nullable=False, default="neutral")
    source_name: Mapped[str] = mapped_column(String(128), nullable=False)
    source_url: Mapped[str | None] = mapped_column(String(512), nullable=True)
    licence: Mapped[str | None] = mapped_column(String(128), nullable=True)
    attribution: Mapped[str] = mapped_column(String(255), nullable=False)
    corpus_version: Mapped[str] = mapped_column(String(128), nullable=False)
    is_ai_generated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class ExampleSearchCache(Base):
    """Level-independent retrieval cache keyed on lemma + sense + lang + corpus_version + register."""

    __tablename__ = "example_search_cache"

    cache_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    lemma_or_phrase: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    sense_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    lang_direction: Mapped[str] = mapped_column(String(16), nullable=False, default="ja->en")
    corpus_version: Mapped[str] = mapped_column(String(255), nullable=False)
    register_preference: Mapped[str | None] = mapped_column(String(32), nullable=True)
    limit_requested: Mapped[int] = mapped_column(Integer, nullable=False, default=4)
    result_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class UserSettings(Base):
    __tablename__ = "user_settings"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default="default")
    jlpt_level: Mapped[str] = mapped_column(String(8), nullable=False, default="N3")
    furigana_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    show_all_annotations: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    preferred_translation_language: Mapped[str] = mapped_column(String(16), nullable=False, default="en")
    companion_mode_default: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    frequency_suppress_threshold: Mapped[int] = mapped_column(Integer, nullable=False, default=2000)
    auto_llm_below_level_single_token: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
