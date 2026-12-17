"""Deterministic MockProvider so the app runs without external API keys."""

from __future__ import annotations

import json
import time

from app.core.utf16 import utf16_len
from app.schemas.analysis import (
    AnalysisRequest,
    AnalysisResponse,
    ExampleItem,
    GrammarItem,
    NuanceInfo,
    SelectionInfo,
    SpanUtf16,
)
from app.services.llm.base import (
    BaseGroupSummary,
    LLMProvider,
    LLMUsageStats,
    SequenceInputItem,
)


def _infer_register_and_tone(texts: list[str]) -> tuple[str, list[str], list[str]]:
    joined = " ".join(texts)
    register = "polite" if ("ます" in joined or "です" in joined or "ください" in joined) else "casual"

    tone: list[str] = []
    progression: list[str] = []
    if "？" in joined or "?" in joined or "かな" in joined:
        tone.append("inquisitive")
        progression.append("questioning")
    if "！" in joined or "!" in joined:
        tone.append("emphatic")
        progression.append("emphasis")
    if "仕方ない" in joined or "でも" in joined or "けど" in joined:
        tone.append("reflective")
        progression.append("qualification")
    if not tone:
        tone.append("conversational")
    if not progression:
        progression.append("exchange")
    return register, tone, progression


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

    def review_base_groups(
        self,
        groups: list[BaseGroupSummary],
        prompt_text: str,
        repair_instruction: str | None = None,
    ) -> tuple[str, LLMUsageStats]:
        t0 = time.perf_counter()
        reviewed: list[dict] = []
        idx = 0
        while idx < len(groups):
            curr = groups[idx]
            # Merge a trailing tiny 1-utterance group into its neighbour when temporal gap is small
            if (
                idx + 1 < len(groups)
                and len(curr.utterance_ids) == 1
                and len(groups[idx + 1].utterance_ids) == 1
                and (groups[idx + 1].gap_before_ms is not None and groups[idx + 1].gap_before_ms <= 2500)
            ):
                nxt = groups[idx + 1]
                reviewed.append(
                    {
                        "base_group_ids": [curr.base_group_id, nxt.base_group_id],
                        "label": "Mock-merged short exchange",
                    }
                )
                idx += 2
            else:
                reviewed.append(
                    {
                        "base_group_ids": [curr.base_group_id],
                        "label": None,
                    }
                )
                idx += 1

        payload = json.dumps({"groups": reviewed}, ensure_ascii=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        prompt_tokens = max(1, len(prompt_text) // 4)
        completion_tokens = max(1, len(payload) // 4)
        return payload, LLMUsageStats(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=round(elapsed_ms, 2),
        )

    def generate_sequence_contexts_batch(
        self,
        items: list[SequenceInputItem],
        prompt_text: str,
        repair_instruction: str | None = None,
    ) -> tuple[str, LLMUsageStats]:
        t0 = time.perf_counter()
        contexts: list[dict] = []
        for item in items:
            texts = [text.replace("\n", " ").strip() for _, text in item.utterances]
            snippet = texts[0][:42] + ("…" if len(texts[0]) > 42 else "") if texts else ""
            register, tone, progression = _infer_register_and_tone(texts)

            unknowns = ["physical location", "visual actions"]
            if item.speaker_attribution == "unavailable":
                unknowns.append("speaker identities")

            topic = item.suggested_label or f"Dialogue exchange ({len(item.utterance_ids)} utterances)"
            summary = (
                f"Subtitle sequence covering {len(item.utterance_ids)} utterance(s): 「{snippet}」."
                if snippet
                else f"Subtitle sequence covering {len(item.utterance_ids)} utterance(s)."
            )

            contexts.append(
                {
                    "sequence_id": item.sequence_id,
                    "utterance_ids": list(item.utterance_ids),
                    "summary": summary,
                    "topic": topic,
                    "participants": list(item.participants) if item.participants is not None else None,
                    "speaker_attribution": item.speaker_attribution,
                    "turn_order": list(item.turn_order),
                    "setting": {
                        "value": None,
                        "evidence": "not available from subtitles",
                    },
                    "tone": tone,
                    "register": register,
                    "emotional_progression": progression,
                    "inferences": [
                        {
                            "claim": f"Utterance uses {register} phrasing in the quoted subtitle line.",
                            "confidence": "low",
                            "evidence_utterance_ids": [item.utterance_ids[0]],
                        }
                    ],
                    "unknowns": unknowns,
                    "confidence": "low",
                }
            )

        payload = json.dumps({"sequences": contexts}, ensure_ascii=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        prompt_tokens = max(1, len(prompt_text) // 4)
        completion_tokens = max(1, len(payload) // 4)
        return payload, LLMUsageStats(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=round(elapsed_ms, 2),
        )
