"""Two-tier contextual analysis service with core/overlay split, coalescing, and concurrency caps."""

from __future__ import annotations

from concurrent.futures import Future
import hashlib
import json
import logging
import re
import threading
import time
import uuid
from typing import Literal

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.core.config import Settings
from app.core.utf16 import slice_utf16, utf16_len
from app.models.episode import (
    ContextualAnalysis,
    Episode,
    SequenceContext,
    SubtitleCue,
    TokenAnnotation,
    Utterance,
)
from app.schemas.analysis import (
    AnalysisCorePayload,
    AnalysisRequest,
    AnalysisResponse,
    LearnerOverlayOut,
    SelectionInfo,
    SpanUtf16,
)
from app.services.analysis.overlay_service import compute_known_vocab_hash, get_or_compute_learner_overlay
from app.services.analysis.prompt_builder import (
    FRAGMENTARY_MAX_PRECEDING_NEIGHBOURS,
    AnalysisBudgetExceededError,
    build_analysis_prompt_context,
    is_fragmentary_selection,
)
from app.services.confusables import ConfusableMatch, ConfusableTokenInfo, get_confusables_service
from app.services.dictionary import get_dictionary_service
from app.services.examples import (
    get_example_retrieval_service,
    merge_corpus_and_ai_examples,
)
from app.services.llm import (
    LLMAnalysisError,
    LLMProvider,
    get_last_healthy_model,
    get_llm_provider,
    record_llm_usage_metric,
)
from app.services.llm.base import AnalysisGenerationResult
from app.services.llm.gemini_provider import is_model_in_cooldown, is_model_unavailable

logger = logging.getLogger(__name__)


class AnalysisValidationError(ValueError):
    """Raised when the requested selection span cannot be validated against stored utterance text."""


class AnalysisNotFoundError(LookupError):
    """Raised when an analysis_id does not exist."""


_COALESCE_LOCK = threading.Lock()
_INFLIGHT_FUTURES: dict[str, Future[AnalysisGenerationResult]] = {}

_PERSIST_LOCK = threading.Lock()

_SEMAPHORE_LOCK = threading.Lock()
_SEMAPHORE_BY_CAP: dict[int, threading.Semaphore] = {}


def _get_concurrency_semaphore(cap: int) -> threading.Semaphore:
    bounded = max(1, cap)
    with _SEMAPHORE_LOCK:
        sem = _SEMAPHORE_BY_CAP.get(bounded)
        if sem is None:
            sem = threading.Semaphore(bounded)
            _SEMAPHORE_BY_CAP[bounded] = sem
        return sem


def compute_sequence_context_hash(seq: SequenceContext | None) -> str:
    if seq is None:
        return "no_sequence_context"
    payload = {
        "id": seq.id,
        "segmentation_hash": seq.segmentation_hash,
        "prompt_version": seq.prompt_version,
        "schema_version": seq.schema_version,
        "summary": seq.summary,
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).hexdigest()


_ENTITY_KATAKANA_RE = re.compile(r"[\u30A0-\u30FFー]{3,}")
_ENTITY_QUOTED_RE = re.compile(r"[「『\"]([^」』\"]{2,24})[」』\"]")


def _extract_sequence_entities(
    seq_ctx: SequenceContext | None,
    context_utts: list[Utterance],
) -> list[str]:
    """Extract compact named/loanword/title entities without inventing speaker identities."""
    entities: list[str] = []
    seen: set[str] = set()

    def _add(val: str) -> None:
        cleaned = val.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            entities.append(cleaned)

    if seq_ctx is not None:
        if seq_ctx.participants:
            for p in seq_ctx.participants:
                _add(str(p))
        for text_src in (seq_ctx.topic or "", seq_ctx.summary or ""):
            for m in _ENTITY_QUOTED_RE.findall(text_src):
                _add(m)
            for m in _ENTITY_KATAKANA_RE.findall(text_src):
                _add(m)

    for u in context_utts:
        for m in _ENTITY_QUOTED_RE.findall(u.text or ""):
            _add(m)
        for m in _ENTITY_KATAKANA_RE.findall(u.text or ""):
            _add(m)
        if len(entities) >= 6:
            break
    return entities[:6]


def _utterance_ass_meta_hint(utterance: Utterance) -> str | None:
    parts: list[str] = []
    ctype = getattr(utterance, "cue_type", "dialogue")
    if ctype and ctype != "dialogue":
        parts.append(ctype)
    if getattr(utterance, "is_offscreen", False):
        parts.append("offscreen")
    if (
        getattr(utterance, "speaker_attribution", "unavailable") == "explicit"
        and getattr(utterance, "speaker_name", None)
    ):
        parts.append(str(utterance.speaker_name).strip())
    elif getattr(utterance, "speaker_cluster", None):
        parts.append(str(utterance.speaker_cluster))
    return "|".join(parts) if parts else None


def compute_core_cache_key(
    *,
    episode_id: str,
    nlp_version: str,
    assembly_version: str,
    segmentation_hash: str | None,
    sequence_context_hash: str,
    utterance_id: str,
    selection_type: str,
    start_offset_utf16: int,
    end_offset_utf16: int,
    selected_text: str,
    prompt_version: str,
    schema_version: str,
    provider: str,
    actual_model: str,
    tier: str,
    ass_meta_hint: str | None = None,
) -> str:
    """Explicit level-independent core cache key (Clarification #2).

    Includes `actual_model` (so fallback models cache accurately) and excludes `learner_level`.
    """
    payload = {
        "episode_id": episode_id,
        "nlp_version": nlp_version,
        "assembly_version": assembly_version,
        "segmentation_hash": segmentation_hash or "",
        "sequence_context_hash": sequence_context_hash,
        "utterance_id": utterance_id,
        "selection_type": selection_type,
        "start_offset_utf16": start_offset_utf16,
        "end_offset_utf16": end_offset_utf16,
        "selected_text": selected_text,
        "prompt_version": prompt_version,
        "schema_version": schema_version,
        "provider": provider,
        "actual_model": actual_model,
        "tier": tier,
    }
    if ass_meta_hint is not None:
        payload["ass_meta_hint"] = ass_meta_hint
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).hexdigest()


def _candidate_models_for_lookup(
    provider: LLMProvider, settings: Settings, tier: str = "quick"
) -> list[str]:
    if provider.provider_name == "gemini":
        primary = (
            provider.primary_model_for_tier(tier)
            if hasattr(provider, "primary_model_for_tier")
            else provider.model_name
        )
        candidates: list[str] = []
        last_healthy = get_last_healthy_model(tier)
        if last_healthy:
            candidates.append(last_healthy)
        if primary not in candidates:
            candidates.append(primary)
        # Check fallbacks only when primary is in cooldown or marked unavailable (matches M4-03).
        if is_model_in_cooldown(primary) is not None or is_model_unavailable(primary) is not None:
            for extra in [provider.model_name, *settings.gemini_fallback_model_list]:
                if extra and extra not in candidates:
                    candidates.append(extra)
        return candidates
    return [provider.model_name]


def _resolve_utterance_and_validate(
    db: Session, request: AnalysisRequest
) -> tuple[Utterance | None, int]:
    resolved_utterance_id = request.utterance_id
    utterance: Utterance | None = None

    if resolved_utterance_id:
        utterance = db.scalar(
            select(Utterance)
            .where(Utterance.id == resolved_utterance_id)
            .options(selectinload(Utterance.tokens))
            .execution_options(populate_existing=True)
        )
        if utterance is None:
            raise AnalysisValidationError(f"Utterance '{resolved_utterance_id}' not found.")
    elif request.cue_id:
        cue = db.get(SubtitleCue, request.cue_id)
        if cue is None or cue.utterance_id is None:
            raise AnalysisValidationError(f"Cue '{request.cue_id}' not found or not assembled.")
        utterance = db.scalar(
            select(Utterance)
            .where(Utterance.id == cue.utterance_id)
            .options(selectinload(Utterance.tokens))
            .execution_options(populate_existing=True)
        )

    end_offset = (
        request.end_offset_utf16
        if request.end_offset_utf16 is not None
        else request.start_offset_utf16 + utf16_len(request.selected_text)
    )

    if utterance is not None:
        if request.episode_id and utterance.episode_id != request.episode_id:
            raise AnalysisValidationError("Utterance does not belong to the specified episode.")
        try:
            sliced = slice_utf16(utterance.text, request.start_offset_utf16, end_offset)
        except ValueError as exc:
            raise AnalysisValidationError(f"Invalid UTF-16 span: {exc}") from exc
        if sliced != request.selected_text:
            raise AnalysisValidationError(
                f"Selected text mismatch: expected {sliced!r} at [{request.start_offset_utf16}, {end_offset}), "
                f"got {request.selected_text!r}."
            )

    return utterance, end_offset


def _overlapping_tokens(
    tokens: list[TokenAnnotation], start_u16: int, end_u16: int
) -> list[TokenAnnotation]:
    return [
        tok
        for tok in tokens
        if tok.utterance_end_utf16 > start_u16 and tok.utterance_start_utf16 < end_u16
    ]


def _build_response_from_core(
    *,
    record: ContextualAnalysis,
    core_payload: AnalysisCorePayload,
    overlay: LearnerOverlayOut,
    matched_confusable_canonical: str | None,
    cached: bool,
    db: Session | None = None,
    settings: Settings | None = None,
) -> AnalysisResponse:
    is_mock = record.provider == "mock"
    tier_name: Literal["quick", "deep"] = "deep" if record.tier == "deep" else "quick"
    disclaimer = (
        "Mock analysis mode (LLM_PROVIDER=mock). "
        "Set LLM_PROVIDER=gemini with GEMINI_API_KEY for live Gemini explanations."
        if is_mock
        else None
    )

    merged_examples = list(core_payload.examples)
    other_sense_examples = []
    req_count: int | None = None
    avail_count: int | None = None
    count_note: str | None = None
    ex_sources: list[dict] = []
    ex_link_outs: list[dict] = []

    if db is not None and settings is not None:
        # Retrieval-first M5 corpus enrichment (separate cache; zero LLM tokens; level-independent).
        ex_limit = (
            settings.examples_quick_limit
            if tier_name == "quick"
            else settings.examples_deep_limit
        )
        ex_svc = get_example_retrieval_service(settings)
        lemma_for_search = (core_payload.lemma or record.selected_text).strip()
        if lemma_for_search and record.selection_type in {"word", "phrase", "grammar"}:
            ex_res = ex_svc.search(
                db=db,
                lemma=lemma_for_search,
                reading=core_payload.reading,
                sense_id=None,
                sense_gloss=core_payload.contextual_meaning,
                register_preference=core_payload.nuance.register_label,
                lang_direction="ja->en",
                limit=ex_limit,
                other_sense_cap=4,
            )
            (
                merged_examples,
                other_sense_examples,
                req_count,
                avail_count,
                count_note,
            ) = merge_corpus_and_ai_examples(
                corpus_response=ex_res,
                ai_examples=list(core_payload.examples),
                tier=tier_name,
                min_corpus_before_no_ai=settings.examples_min_corpus_before_no_ai,
            )
            ex_sources = [s.model_dump() for s in ex_res.sources]
            ex_link_outs = [lo.model_dump() for lo in ex_res.link_outs]

    return AnalysisResponse(
        id=record.id,
        core_analysis_id=record.id,
        episode_id=record.episode_id,
        utterance_id=record.utterance_id,
        provider=record.provider,
        model=record.model,
        tier=tier_name,
        cached=cached,
        is_mock=is_mock,
        selection=SelectionInfo(
            text=record.selected_text,
            lemma=core_payload.lemma,
            reading=core_payload.reading,
            selection_type=(
                record.selection_type
                if record.selection_type in {"word", "phrase", "grammar", "utterance"}
                else "utterance"
            ),
            utterance_id=record.utterance_id,
            span_utf16=SpanUtf16(
                start=record.start_offset_utf16,
                end=record.end_offset_utf16,
            ),
        ),
        contextual_meaning=core_payload.contextual_meaning,
        literal_meaning=core_payload.literal_meaning,
        natural_translation=core_payload.natural_translation,
        why_this_expression=core_payload.why_this_expression,
        why_not_alternatives=list(core_payload.why_not_alternatives),
        alternative_note=core_payload.alternative_note,
        matched_confusable_canonical=matched_confusable_canonical,
        nuance=core_payload.nuance,
        grammar=list(core_payload.grammar),
        examples=merged_examples,
        other_sense_examples=other_sense_examples,
        example_requested_count=req_count,
        example_available_count=avail_count,
        example_count_note=count_note,
        example_sources=ex_sources,
        example_link_outs=ex_link_outs,
        other_important_uses=list(core_payload.other_important_uses),
        related_expressions=list(core_payload.related_expressions),
        learner_notes=list(overlay.learner_notes),
        overlay=overlay,
        disclaimer=disclaimer,
    )


def _extract_core_payload_from_record(record: ContextualAnalysis) -> tuple[AnalysisCorePayload, str | None]:
    raw_json = record.result_json or {}
    # Support both new M4 core schema stored in result_json and legacy M1 smoke schema
    if "core" in raw_json and isinstance(raw_json["core"], dict):
        core_payload = AnalysisCorePayload.model_validate(raw_json["core"])
        return core_payload, raw_json.get("matched_confusable_canonical")

    legacy = AnalysisResponse.model_validate(raw_json)
    core_payload = AnalysisCorePayload(
        lemma=legacy.selection.lemma,
        reading=legacy.selection.reading,
        contextual_meaning=legacy.contextual_meaning,
        literal_meaning=legacy.literal_meaning,
        natural_translation=legacy.natural_translation,
        why_this_expression=legacy.why_this_expression,
        why_not_alternatives=legacy.why_not_alternatives,
        alternative_note=legacy.alternative_note,
        nuance=legacy.nuance,
        grammar=legacy.grammar,
        examples=legacy.examples,
        other_important_uses=legacy.other_important_uses,
        related_expressions=legacy.related_expressions,
    )
    return core_payload, legacy.matched_confusable_canonical


def _coalesced_generate(
    coalesce_key: str,
    provider: LLMProvider,
    prompt_ctx,
    max_concurrency: int,
) -> AnalysisGenerationResult:
    is_leader = False
    with _COALESCE_LOCK:
        fut = _INFLIGHT_FUTURES.get(coalesce_key)
        if fut is None:
            fut = Future()
            _INFLIGHT_FUTURES[coalesce_key] = fut
            is_leader = True

    if not is_leader:
        return fut.result()

    sem = _get_concurrency_semaphore(max_concurrency)
    try:
        with sem:
            result = provider.generate_contextual_analysis(prompt_ctx)
        fut.set_result(result)
        return result
    except BaseException as exc:
        fut.set_exception(exc)
        raise
    finally:
        with _COALESCE_LOCK:
            if _INFLIGHT_FUTURES.get(coalesce_key) is fut:
                _INFLIGHT_FUTURES.pop(coalesce_key, None)


def run_analysis(
    db: Session,
    request: AnalysisRequest,
    settings: Settings,
    provider: LLMProvider | None = None,
) -> AnalysisResponse:
    llm = provider or get_llm_provider(settings)
    utterance, end_offset = _resolve_utterance_and_validate(db, request)

    if utterance is None:
        # Standalone M0 smoke invocation without episode/utterance DB backing
        analysis_id = str(uuid.uuid4())
        if llm.provider_name == "mock":
            return llm.analyze_smoke(analysis_id, request, utterance_text=None)
        ctx = build_analysis_prompt_context(
            tier=request.tier,
            selection_type=request.selection_type,
            selected_text=request.selected_text,
            lemma=request.selected_text,
            reading=None,
            utterance_id=None,
            utterance_text=request.selected_text,
            neighbour_utterances=[],
            sequence_summary=None,
            sequence_topic=None,
            sequence_register=None,
            dictionary_senses=[],
            confusable=None,
            max_prompt_tokens=settings.analysis_max_prompt_tokens,
            learner_level_hint=request.learner_level,
        )
        gen = llm.generate_contextual_analysis(ctx)
        overlay = LearnerOverlayOut(
            learner_level=request.learner_level,
            known_vocab_hash="standalone",
            learner_notes=[gen.payload.alternative_note or "Standalone analysis."],
            overlay_cached=False,
        )
        return AnalysisResponse(
            id=analysis_id,
            core_analysis_id=analysis_id,
            episode_id=None,
            utterance_id=None,
            provider=llm.provider_name,
            model=gen.actual_model,
            tier=request.tier,
            cached=False,
            is_mock=False,
            selection=SelectionInfo(
                text=request.selected_text,
                lemma=gen.payload.lemma,
                reading=gen.payload.reading,
                selection_type=request.selection_type,
                utterance_id=None,
                span_utf16=SpanUtf16(start=request.start_offset_utf16, end=end_offset),
            ),
            contextual_meaning=gen.payload.contextual_meaning,
            literal_meaning=gen.payload.literal_meaning,
            natural_translation=gen.payload.natural_translation,
            why_this_expression=gen.payload.why_this_expression,
            why_not_alternatives=list(gen.payload.why_not_alternatives),
            alternative_note=gen.payload.alternative_note,
            matched_confusable_canonical=None,
            nuance=gen.payload.nuance,
            grammar=list(gen.payload.grammar),
            examples=list(gen.payload.examples),
            other_important_uses=list(gen.payload.other_important_uses),
            related_expressions=list(gen.payload.related_expressions),
            learner_notes=list(overlay.learner_notes),
            overlay=overlay,
            disclaimer=None,
        )

    episode = db.get(Episode, utterance.episode_id)
    if episode is None:
        raise AnalysisValidationError(f"Episode '{utterance.episode_id}' not found.")

    seq_ctx: SequenceContext | None = (
        db.get(SequenceContext, utterance.sequence_id) if utterance.sequence_id else None
    )
    seq_ctx_hash = compute_sequence_context_hash(seq_ctx)
    ass_meta_hint = _utterance_ass_meta_hint(utterance)

    # Check level-independent core cache across primary / last-healthy / fallback models
    t_req = time.perf_counter()
    requested_model = (
        llm.primary_model_for_tier(request.tier)
        if hasattr(llm, "primary_model_for_tier")
        else llm.model_name
    )
    candidate_models = _candidate_models_for_lookup(llm, settings, tier=request.tier)
    for model_name in candidate_models:
        candidate_key = compute_core_cache_key(
            episode_id=episode.id,
            nlp_version=episode.nlp_version,
            assembly_version=episode.assembly_version,
            segmentation_hash=episode.segmentation_hash,
            sequence_context_hash=seq_ctx_hash,
            utterance_id=utterance.id,
            selection_type=request.selection_type,
            start_offset_utf16=request.start_offset_utf16,
            end_offset_utf16=end_offset,
            selected_text=request.selected_text,
            prompt_version=settings.analysis_prompt_version,
            schema_version=settings.analysis_schema_version,
            provider=llm.provider_name,
            actual_model=model_name,
            tier=request.tier,
            ass_meta_hint=ass_meta_hint,
        )
        existing = db.scalar(
            select(ContextualAnalysis).where(
                ContextualAnalysis.episode_id == episode.id,
                ContextualAnalysis.utterance_id == utterance.id,
                ContextualAnalysis.selection_type == request.selection_type,
                ContextualAnalysis.start_offset_utf16 == request.start_offset_utf16,
                ContextualAnalysis.end_offset_utf16 == end_offset,
                ContextualAnalysis.context_hash == candidate_key,
                ContextualAnalysis.provider == llm.provider_name,
                ContextualAnalysis.model == model_name,
                ContextualAnalysis.tier == request.tier,
            )
        )
        if existing is not None:
            core_payload, matched_canonical = _extract_core_payload_from_record(existing)
            overlay = get_or_compute_learner_overlay(
                db=db,
                core_analysis_id=existing.id,
                core_payload=core_payload,
                utterance_tokens=list(utterance.tokens),
                learner_level=request.learner_level,
                settings=settings,
                matched_confusable_canonical=matched_canonical,
            )
            record_llm_usage_metric(
                tier=request.tier,
                model=existing.model,
                cached=True,
            )
            logger.info(
                "analysis_request provider=%s tier=%s requested_model=%s actual_model=%s "
                "attempts=0 cached=True prompt_tokens=0 completion_tokens=0 thoughts_tokens=0 "
                "total_tokens=0 latency_ms=%.2f",
                llm.provider_name,
                request.tier,
                requested_model,
                existing.model,
                (time.perf_counter() - t_req) * 1000.0,
            )
            return _build_response_from_core(
                record=existing,
                core_payload=core_payload,
                overlay=overlay,
                matched_confusable_canonical=matched_canonical,
                cached=True,
                db=db,
                settings=settings,
            )

    # Cache miss -> assemble bounded context and run coalesced LLM call
    utterance_tokens = sorted(utterance.tokens, key=lambda t: (t.utterance_start_utf16, t.token_order))
    span_tokens = _overlapping_tokens(utterance_tokens, request.start_offset_utf16, end_offset)
    primary_tok = span_tokens[0] if span_tokens else None
    resolved_lemma = (
        primary_tok.lemma
        if (request.selection_type == "word" and primary_tok is not None)
        else request.selected_text
    )
    resolved_reading = (
        primary_tok.reading
        if (request.selection_type == "word" and primary_tok is not None)
        else None
    )

    # Top JMdict short glosses (max 2 quick, 3 deep)
    sense_cap = 2 if request.tier == "quick" else 3
    dict_svc = get_dictionary_service(settings.resolved_jmdict_path())
    dict_res = dict_svc.lookup(query=resolved_lemma, reading=resolved_reading, limit=2)
    dictionary_senses: list[str] = []
    for entry in dict_res.entries:
        for sense in entry.senses:
            if len(dictionary_senses) >= sense_cap:
                break
            dictionary_senses.append("; ".join(sense.glosses))
        if len(dictionary_senses) >= sense_cap:
            break

    is_fragmentary = is_fragmentary_selection(
        selection_type=request.selection_type,
        selected_text=request.selected_text,
        utterance_text=utterance.text,
        token_count=len(span_tokens) if span_tokens else None,
        has_dict_match=bool(dictionary_senses),
    )

    # Adaptive neighbour lookback:
    # - Fragmentary/short: up to 6 preceding utterances (same sequence if available, oldest -> newest)
    # - Standard: quick max 1 (prefer prev, else next), deep max 2 (prev + next)
    neighbours: list[tuple[str, str]] = []
    neighbour_hints: list[str | None] = []
    context_utts_for_entities: list[Utterance] = []

    if is_fragmentary:
        query_stmt = select(Utterance).where(
            Utterance.episode_id == episode.id,
            Utterance.utterance_order < utterance.utterance_order,
        )
        if utterance.sequence_id:
            same_seq_prev = list(
                db.scalars(
                    query_stmt.where(Utterance.sequence_id == utterance.sequence_id)
                    .order_by(Utterance.utterance_order.desc())
                    .limit(FRAGMENTARY_MAX_PRECEDING_NEIGHBOURS)
                ).all()
            )
            if same_seq_prev:
                prev_utts = list(reversed(same_seq_prev))
            else:
                prev_utts = list(
                    reversed(
                        db.scalars(
                            query_stmt.order_by(Utterance.utterance_order.desc()).limit(
                                FRAGMENTARY_MAX_PRECEDING_NEIGHBOURS
                            )
                        ).all()
                    )
                )
        else:
            prev_utts = list(
                reversed(
                    db.scalars(
                        query_stmt.order_by(Utterance.utterance_order.desc()).limit(
                            FRAGMENTARY_MAX_PRECEDING_NEIGHBOURS
                        )
                    ).all()
                )
            )
        for p_utt in prev_utts:
            neighbours.append((p_utt.id, p_utt.text))
            neighbour_hints.append(_utterance_ass_meta_hint(p_utt))
            context_utts_for_entities.append(p_utt)
    else:
        prev_utt = db.scalar(
            select(Utterance)
            .where(
                Utterance.episode_id == episode.id,
                Utterance.utterance_order == utterance.utterance_order - 1,
            )
            .limit(1)
        )
        if prev_utt is not None:
            neighbours.append((prev_utt.id, prev_utt.text))
            neighbour_hints.append(_utterance_ass_meta_hint(prev_utt))
            context_utts_for_entities.append(prev_utt)
        if request.tier == "deep" or not neighbours:
            next_utt = db.scalar(
                select(Utterance)
                .where(
                    Utterance.episode_id == episode.id,
                    Utterance.utterance_order == utterance.utterance_order + 1,
                )
                .limit(1)
            )
            if next_utt is not None:
                neighbours.append((next_utt.id, next_utt.text))
                neighbour_hints.append(_utterance_ass_meta_hint(next_utt))
                context_utts_for_entities.append(next_utt)

    sequence_entities = _extract_sequence_entities(seq_ctx, context_utts_for_entities)

    # Curated confusable match (whole-token lemma + POS + span boundaries)
    confusables_svc = get_confusables_service(db)
    matched_confusable: ConfusableMatch | None = confusables_svc.match_selection(
        selected_text=request.selected_text,
        token_lemmas=[t.lemma for t in span_tokens],
        selection_type=request.selection_type,
        span_tokens=[
            ConfusableTokenInfo(surface=t.surface_form, lemma=t.lemma, pos=t.part_of_speech)
            for t in span_tokens
        ],
    )

    _, known_lemmas = compute_known_vocab_hash(db)

    tier_budget = (
        min(settings.analysis_max_prompt_tokens, settings.analysis_quick_max_prompt_tokens)
        if request.tier == "quick"
        else settings.analysis_deep_max_prompt_tokens
    )

    try:
        prompt_ctx = build_analysis_prompt_context(
            tier=request.tier,
            selection_type=request.selection_type,
            selected_text=request.selected_text,
            lemma=resolved_lemma,
            reading=resolved_reading,
            utterance_id=utterance.id,
            utterance_text=utterance.text,
            neighbour_utterances=neighbours,
            sequence_summary=seq_ctx.summary if seq_ctx else None,
            sequence_topic=seq_ctx.topic if seq_ctx else None,
            sequence_register=seq_ctx.register if seq_ctx else None,
            dictionary_senses=dictionary_senses,
            confusable=matched_confusable,
            max_prompt_tokens=tier_budget,
            learner_level_hint=None,  # keep core prompt level-independent
            known_vocab_count=len(known_lemmas),
            utterance_meta_hint=ass_meta_hint,
            token_count=len(span_tokens) if span_tokens else None,
            neighbour_hints=neighbour_hints,
            sequence_entities=sequence_entities,
            force_fragmentary=is_fragmentary,
        )
    except AnalysisBudgetExceededError as exc:
        raise LLMAnalysisError(str(exc)) from exc

    coalesce_key = compute_core_cache_key(
        episode_id=episode.id,
        nlp_version=episode.nlp_version,
        assembly_version=episode.assembly_version,
        segmentation_hash=episode.segmentation_hash,
        sequence_context_hash=seq_ctx_hash,
        utterance_id=utterance.id,
        selection_type=request.selection_type,
        start_offset_utf16=request.start_offset_utf16,
        end_offset_utf16=end_offset,
        selected_text=request.selected_text,
        prompt_version=settings.analysis_prompt_version,
        schema_version=settings.analysis_schema_version,
        provider=llm.provider_name,
        actual_model=requested_model,
        tier=request.tier,
        ass_meta_hint=ass_meta_hint,
    )

    gen = _coalesced_generate(
        coalesce_key=coalesce_key,
        provider=llm,
        prompt_ctx=prompt_ctx,
        max_concurrency=settings.analysis_max_concurrency,
    )

    logger.info(
        "analysis_request provider=%s tier=%s requested_model=%s actual_model=%s "
        "attempts=%d cached=False prompt_tokens=%d completion_tokens=%d thoughts_tokens=%d "
        "total_tokens=%d latency_ms=%.2f",
        llm.provider_name,
        request.tier,
        requested_model,
        gen.actual_model,
        gen.usage.attempts,
        gen.usage.prompt_tokens,
        gen.usage.completion_tokens,
        gen.usage.thoughts_tokens,
        gen.usage.total_tokens,
        gen.usage.latency_ms,
    )

    actual_key = compute_core_cache_key(
        episode_id=episode.id,
        nlp_version=episode.nlp_version,
        assembly_version=episode.assembly_version,
        segmentation_hash=episode.segmentation_hash,
        sequence_context_hash=seq_ctx_hash,
        utterance_id=utterance.id,
        selection_type=request.selection_type,
        start_offset_utf16=request.start_offset_utf16,
        end_offset_utf16=end_offset,
        selected_text=request.selected_text,
        prompt_version=settings.analysis_prompt_version,
        schema_version=settings.analysis_schema_version,
        provider=llm.provider_name,
        actual_model=gen.actual_model,
        tier=request.tier,
        ass_meta_hint=ass_meta_hint,
    )

    # Check if a concurrent worker already stored this exact actual_model key (synchronized per-process)
    matched_canonical = matched_confusable.canonical_form if matched_confusable else None
    with _PERSIST_LOCK:
        existing_after = db.scalar(
            select(ContextualAnalysis).where(
                ContextualAnalysis.episode_id == episode.id,
                ContextualAnalysis.utterance_id == utterance.id,
                ContextualAnalysis.context_hash == actual_key,
                ContextualAnalysis.provider == llm.provider_name,
                ContextualAnalysis.model == gen.actual_model,
                ContextualAnalysis.tier == request.tier,
            )
        )

        if existing_after is not None:
            record = existing_after
            core_payload, matched_canonical = _extract_core_payload_from_record(record)
            was_cached = True
        else:
            analysis_id = str(uuid.uuid4())
            record = ContextualAnalysis(
                id=analysis_id,
                episode_id=episode.id,
                utterance_id=utterance.id,
                selection_type=request.selection_type,
                selected_text=request.selected_text,
                start_offset_utf16=request.start_offset_utf16,
                end_offset_utf16=end_offset,
                context_hash=actual_key,
                provider=llm.provider_name,
                model=gen.actual_model,
                prompt_version=settings.analysis_prompt_version,
                schema_version=settings.analysis_schema_version,
                tier=request.tier,
                result_json={
                    "core": gen.payload.model_dump(by_alias=True),
                    "matched_confusable_canonical": matched_canonical,
                },
                status="ready",
            )
            db.add(record)
            db.commit()
            db.refresh(record)
            core_payload = gen.payload
            was_cached = False

    overlay = get_or_compute_learner_overlay(
        db=db,
        core_analysis_id=record.id,
        core_payload=core_payload,
        utterance_tokens=utterance_tokens,
        learner_level=request.learner_level,
        settings=settings,
        matched_confusable_canonical=matched_canonical,
    )

    return _build_response_from_core(
        record=record,
        core_payload=core_payload,
        overlay=overlay,
        matched_confusable_canonical=matched_canonical,
        cached=was_cached,
        db=db,
        settings=settings,
    )


def get_analysis_by_id(
    db: Session,
    analysis_id: str,
    settings: Settings,
    learner_level: Literal["N5", "N4", "N3", "N2", "N1"] = "N3",
) -> AnalysisResponse:
    record = db.get(ContextualAnalysis, analysis_id)
    if record is None:
        raise AnalysisNotFoundError(f"Analysis '{analysis_id}' not found.")

    utterance = db.scalar(
        select(Utterance)
        .where(Utterance.id == record.utterance_id)
        .options(selectinload(Utterance.tokens))
        .execution_options(populate_existing=True)
    )
    tokens = list(utterance.tokens) if utterance is not None else []
    core_payload, matched_canonical = _extract_core_payload_from_record(record)
    overlay = get_or_compute_learner_overlay(
        db=db,
        core_analysis_id=record.id,
        core_payload=core_payload,
        utterance_tokens=tokens,
        learner_level=learner_level,
        settings=settings,
        matched_confusable_canonical=matched_canonical,
    )
    return _build_response_from_core(
        record=record,
        core_payload=core_payload,
        overlay=overlay,
        matched_confusable_canonical=matched_canonical,
        cached=True,
        db=db,
        settings=settings,
    )


def promote_to_deep(
    db: Session,
    analysis_id: str,
    settings: Settings,
    learner_level: Literal["N5", "N4", "N3", "N2", "N1"] = "N3",
    provider: LLMProvider | None = None,
) -> AnalysisResponse:
    record = db.get(ContextualAnalysis, analysis_id)
    if record is None:
        raise AnalysisNotFoundError(f"Analysis '{analysis_id}' not found.")

    req = AnalysisRequest(
        episode_id=record.episode_id,
        utterance_id=record.utterance_id,
        selection_type=(
            record.selection_type
            if record.selection_type in {"word", "phrase", "grammar", "utterance"}
            else "utterance"
        ),
        selected_text=record.selected_text,
        start_offset_utf16=record.start_offset_utf16,
        end_offset_utf16=record.end_offset_utf16,
        learner_level=learner_level,
        tier="deep",
    )
    return run_analysis(db=db, request=req, settings=settings, provider=provider)
