"""Milestone 0/1 contextual analysis smoke service with DB cache persistence."""

from __future__ import annotations

import hashlib
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.utf16 import slice_utf16, utf16_len
from app.models.episode import ContextualAnalysis, SubtitleCue, Utterance
from app.schemas.analysis import AnalysisRequest, AnalysisResponse
from app.services.llm import get_llm_provider


class AnalysisValidationError(ValueError):
    """Raised when the requested selection span cannot be validated against stored utterance text."""


def _compute_context_hash(utterance_text: str, selection_type: str, start: int, end: int) -> str:
    payload = f"{utterance_text}|{selection_type}|{start}|{end}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def run_smoke_analysis(db: Session, request: AnalysisRequest, settings: Settings) -> AnalysisResponse:
    provider = get_llm_provider(settings)

    # Resolve utterance_id server-side from cue_id if needed (api boundaries rule)
    resolved_utterance_id = request.utterance_id
    utterance: Utterance | None = None

    if resolved_utterance_id:
        utterance = db.get(Utterance, resolved_utterance_id)
        if utterance is None:
            raise AnalysisValidationError(f"Utterance '{resolved_utterance_id}' not found.")
    elif request.cue_id:
        cue = db.get(SubtitleCue, request.cue_id)
        if cue is None or cue.utterance_id is None:
            raise AnalysisValidationError(f"Cue '{request.cue_id}' not found or not assembled.")
        resolved_utterance_id = cue.utterance_id
        utterance = db.get(Utterance, resolved_utterance_id)

    if utterance is not None:
        if request.episode_id and utterance.episode_id != request.episode_id:
            raise AnalysisValidationError("Utterance does not belong to the specified episode.")
        end_offset = (
            request.end_offset_utf16
            if request.end_offset_utf16 is not None
            else request.start_offset_utf16 + utf16_len(request.selected_text)
        )
        try:
            sliced = slice_utf16(utterance.text, request.start_offset_utf16, end_offset)
        except ValueError as exc:
            raise AnalysisValidationError(f"Invalid UTF-16 span: {exc}") from exc
        if sliced != request.selected_text:
            raise AnalysisValidationError(
                f"Selected text mismatch: expected {sliced!r} at [{request.start_offset_utf16}, {end_offset}), "
                f"got {request.selected_text!r}."
            )

        normalized_req = request.model_copy(
            update={
                "episode_id": utterance.episode_id,
                "utterance_id": utterance.id,
                "end_offset_utf16": end_offset,
            }
        )
        context_hash = _compute_context_hash(
            utterance.text,
            normalized_req.selection_type,
            normalized_req.start_offset_utf16,
            end_offset,
        )

        existing = db.scalar(
            select(ContextualAnalysis).where(
                ContextualAnalysis.episode_id == utterance.episode_id,
                ContextualAnalysis.utterance_id == utterance.id,
                ContextualAnalysis.selection_type == normalized_req.selection_type,
                ContextualAnalysis.start_offset_utf16 == normalized_req.start_offset_utf16,
                ContextualAnalysis.end_offset_utf16 == end_offset,
                ContextualAnalysis.context_hash == context_hash,
                ContextualAnalysis.provider == provider.provider_name,
                ContextualAnalysis.model == provider.model_name,
                ContextualAnalysis.tier == normalized_req.tier,
            )
        )
        if existing is not None:
            response = AnalysisResponse.model_validate(existing.result_json)
            return response.model_copy(update={"cached": True})

        analysis_id = str(uuid.uuid4())
        response = provider.analyze_smoke(analysis_id, normalized_req, utterance_text=utterance.text)
        record = ContextualAnalysis(
            id=analysis_id,
            episode_id=utterance.episode_id,
            utterance_id=utterance.id,
            selection_type=normalized_req.selection_type,
            selected_text=normalized_req.selected_text,
            start_offset_utf16=normalized_req.start_offset_utf16,
            end_offset_utf16=end_offset,
            context_hash=context_hash,
            provider=provider.provider_name,
            model=provider.model_name,
            prompt_version="m1_smoke_v1",
            schema_version="v1",
            tier=normalized_req.tier,
            result_json=response.model_dump(by_alias=True),
            status="ready",
        )
        db.add(record)
        db.commit()
        return response

    # Standalone M0 smoke invocation without episode/utterance DB backing
    analysis_id = str(uuid.uuid4())
    return provider.analyze_smoke(analysis_id, request, utterance_text=None)
