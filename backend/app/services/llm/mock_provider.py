"""Deterministic MockProvider so the app runs without external API keys."""

from __future__ import annotations

from app.schemas.analysis import (
    AnalysisRequest,
    AnalysisResponse,
    ExampleItem,
    GrammarItem,
    NuanceInfo,
    SelectionInfo,
    SpanUtf16,
)
from app.services.llm.base import LLMProvider
from app.core.utf16 import utf16_len


class MockProvider(LLMProvider):
    provider_name = "mock"

    def __init__(self, model_name: str = "mock-companion-v1") -> None:
        self.model_name = model_name

    def analyze_smoke(
        self,
        analysis_id: str,
        request: AnalysisRequest,
        utterance_text: str | None = None,
    ) -> AnalysisResponse:
        end_offset = (
            request.end_offset_utf16
            if request.end_offset_utf16 is not None
            else request.start_offset_utf16 + utf16_len(request.selected_text)
        )
        context_preview = utterance_text or request.selected_text
        evidence_ids = [request.utterance_id] if request.utterance_id else []

        examples = [
            ExampleItem(
                sentence=f"「{request.selected_text}」という言い方は会話でもよく使われます。",
                reading=None,
                translation=f'The expression "{request.selected_text}" is commonly used in conversation.',
                usage_note="Deterministic mock example for Milestone 0/1 smoke verification.",
                sense="primary_mock_sense",
                register="colloquial",
                source_type="ai_generated",
                source_name="MockProvider (deterministic)",
                source_url=None,
                licence=None,
            )
        ]

        return AnalysisResponse(
            id=analysis_id,
            episode_id=request.episode_id,
            utterance_id=request.utterance_id,
            provider=self.provider_name,
            model=self.model_name,
            tier=request.tier,
            cached=False,
            is_mock=True,
            selection=SelectionInfo(
                text=request.selected_text,
                lemma=request.selected_text,
                reading=None,
                selection_type=request.selection_type,
                utterance_id=request.utterance_id,
                span_utf16=SpanUtf16(start=request.start_offset_utf16, end=end_offset),
            ),
            contextual_meaning=(
                f"Mock contextual explanation for 「{request.selected_text}」 "
                f"(learner level {request.learner_level}) within: {context_preview}"
            ),
            literal_meaning=f"Literal surface span: {request.selected_text}",
            natural_translation=f"[Mock translation] {request.selected_text}",
            why_this_expression=(
                "MockProvider placeholder: in Milestone 4, this explains why the speaker chose "
                "this expression in the active dialogue sequence."
            ),
            why_not_alternatives=[],
            nuance=NuanceInfo(
                tone=["conversational"],
                register="casual",
                pragmatic_function="Mock pragmatic note (no external LLM call made).",
                confidence="low",
                evidence_utterance_ids=evidence_ids,
            ),
            grammar=[
                GrammarItem(
                    pattern=request.selected_text,
                    function="Mock grammar placeholder (M1)",
                    level_estimate="unclassified",
                    confidence="low",
                )
            ],
            examples=examples,
            other_important_uses=[],
            related_expressions=[],
            disclaimer=(
                "Mock analysis mode (LLM_PROVIDER=mock). "
                "Full contextual explanation and corpus retrieval arrive in Milestones 4–5."
            ),
        )
