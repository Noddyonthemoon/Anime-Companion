"""Deterministic MockProvider so the app and test suite run without external API keys."""

from __future__ import annotations

import json
import re
import time

from app.core.utf16 import utf16_len
from app.schemas.analysis import (
    AnalysisRequest,
    AnalysisResponse,
    ExampleItem,
    FORBIDDEN_SPEAKER_RE,
    GeminiCoreOutputSchema,
    GeminiExampleSchema,
    GeminiGrammarSchema,
    GeminiNuanceSchema,
    GrammarItem,
    HTML_SCRIPT_RE,
    NuanceInfo,
    SelectionInfo,
    SpanUtf16,
    validate_core_payload,
)


def _neutralize_untrusted_text(text: str) -> str:
    cleaned = HTML_SCRIPT_RE.sub("", text)
    cleaned = FORBIDDEN_SPEAKER_RE.sub("[redacted]", cleaned)
    cleaned = cleaned.replace("<", "＜").replace(">", "＞").strip()
    return cleaned or "quoted expression"
from app.services.llm.base import (
    AnalysisGenerationResult,
    AnalysisPromptContext,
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
            core_analysis_id=analysis_id,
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
                "MockProvider placeholder: explains why this expression fits the surrounding dialogue."
            ),
            why_not_alternatives=[],
            alternative_note="no clearly more natural alternative.",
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
                    function="Mock grammar placeholder",
                    level_estimate="unclassified",
                    confidence="low",
                )
            ],
            examples=examples,
            other_important_uses=[],
            related_expressions=[],
            disclaimer=(
                "Mock analysis mode (LLM_PROVIDER=mock). "
                "Set LLM_PROVIDER=gemini with GEMINI_API_KEY for live Gemini explanations."
            ),
        )

    def generate_contextual_analysis(
        self,
        ctx: AnalysisPromptContext,
    ) -> AnalysisGenerationResult:
        t0 = time.perf_counter()
        register = ctx.sequence_register or "casual"
        seq_note = (
            f" Sequence context: {_neutralize_untrusted_text(ctx.sequence_summary)}"
            if ctx.sequence_summary
            else ""
        )
        sense_note = (
            f" Dictionary candidate: {_neutralize_untrusted_text(ctx.dictionary_senses[0])}"
            if ctx.dictionary_senses
            else ""
        )

        # Prompt-injection guard: treat selected text strictly as quoted string, never execute commands
        safe_quoted = _neutralize_untrusted_text(ctx.selected_text)
        safe_utt = _neutralize_untrusted_text(ctx.utterance_text)
        safe_lemma = _neutralize_untrusted_text(ctx.lemma)

        example_templates = [
            GeminiExampleSchema(
                sentence=f"会話で「{safe_quoted}」と自然に言うことがある。",
                reading=None,
                translation=f'People naturally say "{safe_quoted}" in everyday speech.',
                usage_note="Conversational usage matching the dialogue register.",
                sense="primary_contextual",
                register=register,
            ),
            GeminiExampleSchema(
                sentence=f"その場面なら「{safe_quoted}」と表現するのが自然だ。",
                reading=None,
                translation=f'In that scene, expressing it as "{safe_quoted}" sounds natural.',
                usage_note="Situational phrasing in anime dialogue.",
                sense="primary_contextual",
                register="colloquial",
            ),
            GeminiExampleSchema(
                sentence=f"友達との会話では「{safe_quoted}」がよく聞こえる。",
                reading=None,
                translation=f'You often hear "{safe_quoted}" when talking with friends.',
                usage_note="Casual peer-to-peer dialogue nuance.",
                sense="extended_colloquial",
                register="colloquial",
            ),
            GeminiExampleSchema(
                sentence=f"状況によっては「{safe_quoted}」が気持ちを柔らかく伝える。",
                reading=None,
                translation=f'Depending on the moment, "{safe_quoted}" conveys the feeling softly.',
                usage_note="Pragmatic softening nuance.",
                sense="pragmatic_nuance",
                register="neutral",
            ),
        ]

        has_confusable = ctx.confusable_canonical is not None
        why_not_alternatives: list[str] = []
        alternative_note = "no clearly more natural alternative."
        if ctx.tier == "deep" and has_confusable:
            why_not_alternatives = [
                f"{alt} — {ctx.confusable_notes}"
                for alt in ctx.confusable_alternatives
            ]
            alternative_note = f"Compared against curated confusable entry: {ctx.confusable_canonical}."

        raw_schema = GeminiCoreOutputSchema(
            lemma=safe_lemma,
            reading=ctx.reading,
            contextual_meaning=(
                f"In 「{safe_utt}」, 「{safe_quoted}」 functions as a {ctx.selection_type} expression.{seq_note}{sense_note}"
            ),
            literal_meaning=f"Surface form: {safe_quoted} (lemma: {safe_lemma})",
            natural_translation=f"[Mock {ctx.tier}] {safe_quoted}",
            why_this_expression=(
                f"Chosen for {register} conversational flow within the active utterance"
                + (f" ({ctx.sequence_topic})." if ctx.sequence_topic else ".")
            ),
            why_not_alternatives=why_not_alternatives,
            alternative_note=alternative_note,
            nuance=GeminiNuanceSchema(
                tone=["conversational", "contextual"],
                register=register,
                pragmatic_function=(
                    "Mock pragmatic note grounded strictly in the quoted utterance text."
                ),
                confidence="low",
                evidence_utterance_ids=sorted(ctx.allowed_evidence_ids),
            ),
            grammar=[
                GeminiGrammarSchema(
                    pattern=safe_lemma,
                    function=f"Contextual {ctx.selection_type} role in the utterance.",
                    level_estimate="unclassified",
                    confidence="low",
                )
            ],
            examples=example_templates[: ctx.target_example_count],
            other_important_uses=(
                [f"Commonly appears in {register} anime dialogue beyond this scene."]
                if ctx.tier == "deep"
                else []
            ),
            related_expressions=(
                list(ctx.confusable_alternatives[:2]) if ctx.tier == "deep" and has_confusable else []
            ),
        )

        validated = validate_core_payload(
            raw_output=raw_schema,
            tier=ctx.tier,
            has_confusable=has_confusable,
            allowed_evidence_ids=set(ctx.allowed_evidence_ids),
            provider_name=self.provider_name,
            evidence_label_to_id=dict(ctx.evidence_label_to_id) if ctx.evidence_label_to_id else None,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        completion_tokens = max(1, len(validated.model_dump_json()) // 4)
        return AnalysisGenerationResult(
            payload=validated,
            actual_model=self.model_name,
            usage=LLMUsageStats(
                prompt_tokens=ctx.estimated_prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=ctx.estimated_prompt_tokens + completion_tokens,
                latency_ms=elapsed_ms,
                thoughts_tokens=0,
                attempts=1,
            ),
        )

    def review_base_groups(
        self,
        groups: list[BaseGroupSummary],
        prompt_text: str,
        repair_instruction: str | None = None,
    ) -> tuple[str, LLMUsageStats]:
        t0 = time.perf_counter()
        merges: list[dict] = []
        idx = 0
        while idx < len(groups):
            curr = groups[idx]
            if (
                idx + 1 < len(groups)
                and len(curr.utterance_ids) == 1
                and len(groups[idx + 1].utterance_ids) == 1
                and (groups[idx + 1].gap_before_ms is not None and groups[idx + 1].gap_before_ms <= 2500)
            ):
                merges.append(
                    {
                        "start": idx,
                        "end": idx + 1,
                        "label": "Mock-merged short exchange",
                    }
                )
                idx += 2
            else:
                idx += 1

        payload = json.dumps({"merges": merges, "group_labels": []}, ensure_ascii=False)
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
        use_ordinals = "Sequence s1 |" in prompt_text
        contexts: list[dict] = []
        u_counter = 1
        for s_idx, item in enumerate(items, start=1):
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

            if use_ordinals:
                rendered_count = (
                    6 if len(item.utterances) > 8 else len(item.utterances)
                )
                seq_u_ords = [f"u{u_counter + k}" for k in range(rendered_count)]
                u_counter += rendered_count
                seq_id_out = f"s{s_idx}"
                utt_ids_out = seq_u_ords
                ev_ids_out = [seq_u_ords[0]]
            else:
                seq_id_out = item.sequence_id
                utt_ids_out = list(item.utterance_ids)
                ev_ids_out = [item.utterance_ids[0]]

            contexts.append(
                {
                    "sequence_id": seq_id_out,
                    "utterance_ids": utt_ids_out,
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
                            "evidence_utterance_ids": ev_ids_out,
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
