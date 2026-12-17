"""Sequence segmentation orchestration, idempotency, cache invalidation, and manual adjustment."""

from __future__ import annotations

import logging
import uuid

from pydantic import ValidationError
from sqlalchemy import delete, select
from sqlalchemy.orm import Session, selectinload

from app.core.config import Settings
from app.models.episode import ContextualAnalysis, Episode, SequenceContext, SubtitleCue, Utterance
from app.schemas.sequence import (
    EpisodeContextsResponse,
    SequenceBoundaryAdjustRequest,
    SequenceContextOut,
    SequenceContextPayload,
    SequenceInferenceOut,
    SequenceSettingOut,
)
from app.services.llm import (
    LLMAnalysisError,
    LLMConfigurationError,
    LLMProvider,
    get_llm_provider,
    sanitize_gemini_error_message,
)
from app.services.segmentation.base_grouper import (
    build_base_groups,
    compute_segmentation_hash,
    extract_utterance_speaker,
)
from app.services.segmentation.context_generator import (
    SequenceGenerationError,
    build_sequence_input_item,
    generate_contexts_in_batches,
)
from app.services.segmentation.llm_reviewer import (
    ReviewedSequencePlan,
    SegmentationReviewError,
    fallback_plans_from_base_groups,
    review_base_groups_with_llm,
)

logger = logging.getLogger(__name__)


class SegmentationError(RuntimeError):
    """Recoverable segmentation/generation error."""


def _sequence_to_out(seq: SequenceContext) -> SequenceContextOut:
    return SequenceContextOut(
        sequence_id=seq.id,
        sequence_order=seq.sequence_order,
        utterance_ids=list(seq.utterance_ids),
        summary=seq.summary,
        topic=seq.topic,
        participants=list(seq.participants) if seq.participants is not None else None,
        speaker_attribution=(
            "explicit" if seq.speaker_attribution == "explicit" else "unavailable"
        ),
        turn_order=list(seq.turn_order),
        setting=SequenceSettingOut.model_validate(seq.setting_json),
        tone=list(seq.tone),
        register=seq.register,
        emotional_progression=list(seq.emotional_progression),
        inferences=[SequenceInferenceOut.model_validate(inf) for inf in seq.inferences_json],
        unknowns=list(seq.unknowns),
        confidence=(
            seq.confidence if seq.confidence in {"low", "medium", "high"} else "low"
        ),
        prompt_version=seq.prompt_version,
        schema_version=seq.schema_version,
        segmentation_version=seq.segmentation_version,
        segmentation_hash=seq.segmentation_hash,
        is_manual_override=seq.is_manual_override,
    )


def _persist_sequence_record(
    episode_id: str,
    sequence_order: int,
    payload: SequenceContextPayload,
    settings: Settings,
    seg_hash: str,
    is_manual_override: bool = False,
) -> SequenceContext:
    structured = payload.model_dump(by_alias=True)
    return SequenceContext(
        id=payload.sequence_id,
        episode_id=episode_id,
        sequence_order=sequence_order,
        utterance_ids=list(payload.utterance_ids),
        summary=payload.summary,
        topic=payload.topic,
        tone=list(payload.tone),
        register=payload.register_label,
        emotional_progression=list(payload.emotional_progression),
        participants=list(payload.participants) if payload.participants is not None else None,
        speaker_attribution=payload.speaker_attribution,
        turn_order=list(payload.turn_order),
        setting_json=payload.setting.model_dump(),
        inferences_json=[inf.model_dump() for inf in payload.inferences],
        unknowns=list(payload.unknowns),
        structured_context_json=structured,
        confidence=payload.confidence,
        prompt_version=settings.sequence_prompt_version,
        schema_version=settings.sequence_schema_version,
        segmentation_version=settings.segmentation_version,
        segmentation_hash=seg_hash,
        is_manual_override=is_manual_override,
    )


def get_episode_contexts(db: Session, episode_id: str) -> EpisodeContextsResponse:
    episode = db.scalar(
        select(Episode)
        .where(Episode.id == episode_id)
        .options(selectinload(Episode.sequences))
        .execution_options(populate_existing=True)
    )
    if episode is None:
        raise LookupError(f"Episode '{episode_id}' not found.")

    ordered = sorted(episode.sequences, key=lambda s: s.sequence_order)
    return EpisodeContextsResponse(
        episode_id=episode.id,
        status=episode.status,
        sequence_status=episode.sequence_status,
        segmentation_version=episode.segmentation_version,
        segmentation_hash=episode.segmentation_hash,
        sequence_count=len(ordered),
        error_message=episode.error_message if episode.sequence_status == "failed" else None,
        sequences=[_sequence_to_out(seq) for seq in ordered],
    )


def segment_episode(
    db: Session,
    episode_id: str,
    settings: Settings,
    skip_sequence_context: bool = False,
    force: bool = False,
    provider: LLMProvider | None = None,
) -> EpisodeContextsResponse:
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
        raise LookupError(f"Episode '{episode_id}' not found.")

    utterances = sorted(episode.utterances, key=lambda u: u.utterance_order)
    cues_by_id = {c.id: c for c in episode.cues}

    if skip_sequence_context:
        for utt in utterances:
            utt.sequence_id = None
        db.execute(delete(SequenceContext).where(SequenceContext.episode_id == episode_id))
        episode.sequence_status = "skipped"
        episode.status = "ready"
        episode.segmentation_version = settings.segmentation_version
        episode.segmentation_hash = None
        episode.error_message = None
        db.commit()
        return get_episode_contexts(db, episode_id)

    target_hash = compute_segmentation_hash(
        utterances=utterances,
        assembly_version=episode.assembly_version,
        segmentation_version=settings.segmentation_version,
        sequence_prompt_version=settings.sequence_prompt_version,
        sequence_schema_version=settings.sequence_schema_version,
        sequence_max_gap_ms=settings.sequence_max_gap_ms,
        sequence_max_utterances=settings.sequence_max_utterances,
    )

    existing_sequences = sorted(episode.sequences, key=lambda s: s.sequence_order)
    has_manual_override = any(seq.is_manual_override for seq in existing_sequences)

    if not force and episode.sequence_status == "ready":
        if episode.segmentation_hash == target_hash and (
            len(utterances) == 0 or len(existing_sequences) > 0
        ):
            return get_episode_contexts(db, episode_id)
        if has_manual_override and episode.segmentation_version == settings.segmentation_version:
            return get_episode_contexts(db, episode_id)

    episode.status = "segmenting"
    episode.error_message = None
    db.flush()

    # Empty episode (0 utterances) -> valid 0 sequences
    if not utterances:
        db.execute(delete(SequenceContext).where(SequenceContext.episode_id == episode_id))
        episode.segmentation_version = settings.segmentation_version
        episode.segmentation_hash = target_hash
        episode.sequence_status = "ready"
        episode.status = "ready"
        db.commit()
        return get_episode_contexts(db, episode_id)

    try:
        llm = provider or get_llm_provider(settings)
        base_groups = build_base_groups(
            utterances=utterances,
            cues_by_id=cues_by_id,
            max_gap_ms=settings.sequence_max_gap_ms,
            max_utterances=settings.sequence_max_utterances,
        )
        try:
            reviewed_plans = review_base_groups_with_llm(base_groups, llm)
        except (
            SegmentationReviewError,
            LLMAnalysisError,
            LLMConfigurationError,
            ValidationError,
            ValueError,
        ) as review_exc:
            logger.warning(
                "sequence_review_non_fatal_fallback episode_id=%s base_groups=%d reason=%s",
                episode_id,
                len(base_groups),
                sanitize_gemini_error_message(
                    str(review_exc), settings.resolved_gemini_api_key()
                ),
            )
            reviewed_plans = fallback_plans_from_base_groups(base_groups)

        seq_ids = [str(uuid.uuid4()) for _ in reviewed_plans]
        input_items = [
            build_sequence_input_item(seq_id, plan)
            for seq_id, plan in zip(seq_ids, reviewed_plans, strict=True)
        ]

        generated = generate_contexts_in_batches(
            items=input_items,
            provider=llm,
            prompt_version=settings.sequence_prompt_version,
            schema_version=settings.sequence_schema_version,
            batch_size=settings.resolved_sequence_batch_size(),
            max_batch_prompt_tokens=settings.sequence_max_batch_prompt_tokens,
        )

        # Clear previous sequences idempotently & invalidate stale analysis caches if hash changed
        if episode.segmentation_hash is not None and episode.segmentation_hash != target_hash:
            db.execute(
                delete(ContextualAnalysis).where(ContextualAnalysis.episode_id == episode_id)
            )
        for utt in utterances:
            utt.sequence_id = None
        db.execute(delete(SequenceContext).where(SequenceContext.episode_id == episode_id))
        db.flush()

        utt_by_id = {u.id: u for u in utterances}
        new_records: list[SequenceContext] = []
        for idx, ctx_payload in enumerate(generated):
            rec = _persist_sequence_record(
                episode_id=episode_id,
                sequence_order=idx,
                payload=ctx_payload,
                settings=settings,
                seg_hash=target_hash,
                is_manual_override=False,
            )
            new_records.append(rec)

        db.add_all(new_records)
        db.flush()

        assigned_utts: set[str] = set()
        for rec in new_records:
            for uid in rec.utterance_ids:
                if uid in assigned_utts:
                    raise SegmentationError(f"Utterance {uid} assigned to multiple sequences.")
                assigned_utts.add(uid)
                utt_by_id[uid].sequence_id = rec.id

        if assigned_utts != set(utt_by_id.keys()):
            raise SegmentationError("Segmentation did not cover every episode utterance exactly once.")

        episode.segmentation_version = settings.segmentation_version
        episode.segmentation_hash = target_hash
        episode.sequence_status = "ready"
        episode.status = "ready"
        episode.error_message = None
        db.commit()
    except (
        SegmentationReviewError,
        SequenceGenerationError,
        SegmentationError,
        LLMAnalysisError,
        LLMConfigurationError,
    ) as exc:
        db.rollback()
        ep_reload = db.get(Episode, episode_id)
        if ep_reload is not None:
            ep_reload.sequence_status = "failed"
            ep_reload.status = "ready"
            ep_reload.error_message = sanitize_gemini_error_message(
                str(exc), settings.resolved_gemini_api_key()
            )
            db.commit()

    return get_episode_contexts(db, episode_id)


def adjust_sequence_boundary(
    db: Session,
    episode_id: str,
    payload: SequenceBoundaryAdjustRequest,
    settings: Settings,
    provider: LLMProvider | None = None,
) -> EpisodeContextsResponse:
    """Manual boundary adjustment (merge_with_next / split_at_utterance)."""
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
        raise LookupError(f"Episode '{episode_id}' not found.")

    sequences = sorted(episode.sequences, key=lambda s: s.sequence_order)
    utt_by_id = {u.id: u for u in episode.utterances}
    cues_by_id = {c.id: c for c in episode.cues}
    utterances = sorted(episode.utterances, key=lambda u: u.utterance_order)

    target_idx = next(
        (idx for idx, seq in enumerate(sequences) if seq.id == payload.sequence_id),
        None,
    )
    if target_idx is None:
        raise LookupError(f"Sequence '{payload.sequence_id}' not found in episode '{episode_id}'.")

    target_seq = sequences[target_idx]
    llm = provider or get_llm_provider(settings)

    def _plan_for_utterance_ids(uid_list: list[str], label: str | None = None) -> ReviewedSequencePlan:
        utts = tuple(utt_by_id[uid] for uid in uid_list)
        speakers = tuple(extract_utterance_speaker(u, cues_by_id) for u in utts)
        return ReviewedSequencePlan(
            utterances=utts,
            speaker_labels=speakers,
            suggested_label=label,
        )

    if payload.action == "merge_with_next":
        if target_idx + 1 >= len(sequences):
            raise ValueError("Cannot merge the last sequence with next.")
        next_seq = sequences[target_idx + 1]
        merged_utt_ids = list(target_seq.utterance_ids) + list(next_seq.utterance_ids)

        new_groups_utts = [
            list(seq.utterance_ids) if idx == target_idx else list(seq.utterance_ids)
            for idx, seq in enumerate(sequences)
            if idx != target_idx + 1
        ]
        new_groups_utts[target_idx] = merged_utt_ids

        new_hash = compute_segmentation_hash(
            utterances=utterances,
            assembly_version=episode.assembly_version,
            segmentation_version=settings.segmentation_version,
            sequence_prompt_version=settings.sequence_prompt_version,
            sequence_schema_version=settings.sequence_schema_version,
            sequence_max_gap_ms=settings.sequence_max_gap_ms,
            sequence_max_utterances=settings.sequence_max_utterances,
            boundary_layout=new_groups_utts,
        )

        input_item = build_sequence_input_item(
            target_seq.id, _plan_for_utterance_ids(merged_utt_ids, label=target_seq.topic)
        )
        generated = generate_contexts_in_batches(
            items=[input_item],
            provider=llm,
            prompt_version=settings.sequence_prompt_version,
            schema_version=settings.sequence_schema_version,
            batch_size=settings.resolved_sequence_batch_size(),
            max_batch_prompt_tokens=settings.sequence_max_batch_prompt_tokens,
        )[0]

        for uid in next_seq.utterance_ids:
            utt_by_id[uid].sequence_id = target_seq.id
        db.flush()
        db.delete(next_seq)
        db.flush()

        target_seq.utterance_ids = list(generated.utterance_ids)
        target_seq.summary = generated.summary
        target_seq.topic = generated.topic
        target_seq.tone = list(generated.tone)
        target_seq.register = generated.register_label
        target_seq.emotional_progression = list(generated.emotional_progression)
        target_seq.participants = (
            list(generated.participants) if generated.participants is not None else None
        )
        target_seq.speaker_attribution = generated.speaker_attribution
        target_seq.turn_order = list(generated.turn_order)
        target_seq.setting_json = generated.setting.model_dump()
        target_seq.inferences_json = [inf.model_dump() for inf in generated.inferences]
        target_seq.unknowns = list(generated.unknowns)
        target_seq.structured_context_json = generated.model_dump(by_alias=True)
        target_seq.confidence = generated.confidence
        target_seq.is_manual_override = True
        target_seq.segmentation_hash = new_hash

        remaining = [s for idx, s in enumerate(sequences) if idx != target_idx + 1]
        for order_idx, seq in enumerate(remaining):
            seq.sequence_order = order_idx
            seq.segmentation_hash = new_hash

    elif payload.action == "split_at_utterance":
        split_uid = payload.split_utterance_id or ""
        if split_uid not in target_seq.utterance_ids:
            raise ValueError(f"Utterance '{split_uid}' is not in sequence '{target_seq.id}'.")
        split_pos = target_seq.utterance_ids.index(split_uid)
        if split_pos == 0:
            raise ValueError("Cannot split at the first utterance of a sequence.")

        left_ids = list(target_seq.utterance_ids[:split_pos])
        right_ids = list(target_seq.utterance_ids[split_pos:])

        new_groups_utts: list[list[str]] = []
        for idx, seq in enumerate(sequences):
            if idx == target_idx:
                new_groups_utts.append(left_ids)
                new_groups_utts.append(right_ids)
            else:
                new_groups_utts.append(list(seq.utterance_ids))

        new_hash = compute_segmentation_hash(
            utterances=utterances,
            assembly_version=episode.assembly_version,
            segmentation_version=settings.segmentation_version,
            sequence_prompt_version=settings.sequence_prompt_version,
            sequence_schema_version=settings.sequence_schema_version,
            sequence_max_gap_ms=settings.sequence_max_gap_ms,
            sequence_max_utterances=settings.sequence_max_utterances,
            boundary_layout=new_groups_utts,
        )

        right_seq_id = str(uuid.uuid4())
        left_item = build_sequence_input_item(target_seq.id, _plan_for_utterance_ids(left_ids))
        right_item = build_sequence_input_item(right_seq_id, _plan_for_utterance_ids(right_ids))
        generated = generate_contexts_in_batches(
            items=[left_item, right_item],
            provider=llm,
            prompt_version=settings.sequence_prompt_version,
            schema_version=settings.sequence_schema_version,
            batch_size=settings.resolved_sequence_batch_size(),
            max_batch_prompt_tokens=settings.sequence_max_batch_prompt_tokens,
        )
        left_ctx, right_ctx = generated[0], generated[1]

        # Shift sequence_order for downstream sequences first
        for seq in sequences[target_idx + 1 :]:
            seq.sequence_order = seq.sequence_order + 1
            seq.segmentation_hash = new_hash

        right_rec = _persist_sequence_record(
            episode_id=episode_id,
            sequence_order=target_seq.sequence_order + 1,
            payload=right_ctx,
            settings=settings,
            seg_hash=new_hash,
            is_manual_override=True,
        )
        db.add(right_rec)
        db.flush()

        for uid in right_ids:
            utt_by_id[uid].sequence_id = right_rec.id

        target_seq.utterance_ids = list(left_ctx.utterance_ids)
        target_seq.summary = left_ctx.summary
        target_seq.topic = left_ctx.topic
        target_seq.tone = list(left_ctx.tone)
        target_seq.register = left_ctx.register_label
        target_seq.emotional_progression = list(left_ctx.emotional_progression)
        target_seq.participants = (
            list(left_ctx.participants) if left_ctx.participants is not None else None
        )
        target_seq.speaker_attribution = left_ctx.speaker_attribution
        target_seq.turn_order = list(left_ctx.turn_order)
        target_seq.setting_json = left_ctx.setting.model_dump()
        target_seq.inferences_json = [inf.model_dump() for inf in left_ctx.inferences]
        target_seq.unknowns = list(left_ctx.unknowns)
        target_seq.structured_context_json = left_ctx.model_dump(by_alias=True)
        target_seq.confidence = left_ctx.confidence
        target_seq.is_manual_override = True
        target_seq.segmentation_hash = new_hash

        for seq in sequences[:target_idx]:
            seq.segmentation_hash = new_hash

    # Invalidate downstream ContextualAnalysis cache on boundary change
    db.execute(delete(ContextualAnalysis).where(ContextualAnalysis.episode_id == episode_id))
    episode.segmentation_hash = new_hash
    episode.sequence_status = "ready"
    db.commit()
    return get_episode_contexts(db, episode_id)
