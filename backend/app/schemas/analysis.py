from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

FORBIDDEN_SPEAKER_RE = re.compile(r"\bspeaker_[ab]\b", re.IGNORECASE)
HTML_SCRIPT_RE = re.compile(r"<\s*/?\s*(?:script|iframe|object|embed|style|svg|img|a|div|span|p|br|b|i)\b[^>]*>|on\w+\s*=", re.IGNORECASE)


def sanitize_and_check_text(value: str, field_name: str) -> str:
    if FORBIDDEN_SPEAKER_RE.search(value):
        raise ValueError(f"Forbidden speaker placeholder in {field_name}.")
    if HTML_SCRIPT_RE.search(value):
        raise ValueError(f"HTML/script markup is forbidden in {field_name}.")
    return value


class SpanUtf16(BaseModel):
    start: int = Field(ge=0)
    end: int = Field(ge=0)


class AnalysisRequest(BaseModel):
    episode_id: str | None = None
    cue_id: str | None = None
    utterance_id: str | None = None
    selection_type: Literal["word", "phrase", "grammar", "utterance"] = "utterance"
    selected_text: str = Field(min_length=1, max_length=2000)
    start_offset_utf16: int = Field(default=0, ge=0)
    end_offset_utf16: int | None = Field(default=None, ge=0)
    learner_level: Literal["N5", "N4", "N3", "N2", "N1"] = "N3"
    tier: Literal["quick", "deep"] = "quick"


class DeepAnalysisRequest(BaseModel):
    learner_level: Literal["N5", "N4", "N3", "N2", "N1"] = "N3"


class SelectionInfo(BaseModel):
    text: str
    lemma: str
    reading: str | None = None
    selection_type: Literal["word", "phrase", "grammar", "utterance"]
    utterance_id: str | None = None
    span_utf16: SpanUtf16


class NuanceInfo(BaseModel):
    tone: list[str]
    register_label: str = Field(alias="register")
    pragmatic_function: str
    confidence: Literal["low", "medium", "high"]
    evidence_utterance_ids: list[str]

    model_config = {"populate_by_name": True}


class GrammarItem(BaseModel):
    pattern: str
    function: str
    level_estimate: str
    confidence: Literal["low", "medium", "high"]


class ExampleItem(BaseModel):
    id: str | None = None
    lemma_or_phrase: str | None = None
    sense_id: str | None = None
    sentence: str
    reading: str | None = None
    translation: str
    usage_note: str
    sense: str
    register_label: str = Field(alias="register")
    source_type: Literal["corpus", "ai_generated"]
    source_name: str
    source_url: str | None = None
    licence: str | None = None
    attribution: str | None = None
    corpus_version: str | None = None
    is_ai_generated: bool = False

    model_config = {"populate_by_name": True}


# ---------------------------------------------------------------------------
# Flat Gemini-compatible structured-output schemas (Clarification #4)
# No arbitrary unions, no recursion, no custom validators embedded in schema.
# ---------------------------------------------------------------------------


class GeminiNuanceSchema(BaseModel):
    tone: list[str]
    register_label: str = Field(alias="register")
    pragmatic_function: str
    confidence: str
    evidence_utterance_ids: list[str]

    model_config = {"populate_by_name": True}


class GeminiGrammarSchema(BaseModel):
    pattern: str
    function: str
    level_estimate: str
    confidence: str


class GeminiExampleSchema(BaseModel):
    sentence: str
    reading: str | None = None
    translation: str
    usage_note: str
    sense: str
    register_label: str = Field(alias="register")

    model_config = {"populate_by_name": True}


class GeminiCoreOutputSchema(BaseModel):
    """Flat, Gemini response_schema-compatible core output model (level-independent)."""

    lemma: str
    reading: str | None = None
    contextual_meaning: str
    literal_meaning: str | None = None
    natural_translation: str
    why_this_expression: str
    why_not_alternatives: list[str]
    alternative_note: str | None = None
    nuance: GeminiNuanceSchema
    grammar: list[GeminiGrammarSchema]
    examples: list[GeminiExampleSchema]
    other_important_uses: list[str]
    related_expressions: list[str]


class AnalysisCorePayload(BaseModel):
    """Post-parse validated level-independent core analysis stored in ContextualAnalysis."""

    lemma: str = Field(min_length=1, max_length=255)
    reading: str | None = Field(default=None, max_length=255)
    contextual_meaning: str = Field(min_length=1, max_length=2000)
    literal_meaning: str | None = Field(default=None, max_length=1000)
    natural_translation: str = Field(min_length=1, max_length=1000)
    why_this_expression: str = Field(min_length=1, max_length=2000)
    why_not_alternatives: list[str] = Field(default_factory=list)
    alternative_note: str | None = Field(default=None, max_length=500)
    nuance: NuanceInfo
    grammar: list[GrammarItem] = Field(default_factory=list)
    examples: list[ExampleItem] = Field(default_factory=list)
    other_important_uses: list[str] = Field(default_factory=list)
    related_expressions: list[str] = Field(default_factory=list)


def validate_core_payload(
    raw_output: GeminiCoreOutputSchema,
    tier: Literal["quick", "deep"],
    has_confusable: bool,
    allowed_evidence_ids: set[str],
    provider_name: str,
    evidence_label_to_id: dict[str, str] | None = None,
) -> AnalysisCorePayload:
    """Run semantic validators post-parse (evidence, confusables, HTML/script, speakers)."""
    sanitize_and_check_text(raw_output.lemma, "lemma")
    if raw_output.reading:
        sanitize_and_check_text(raw_output.reading, "reading")
    sanitize_and_check_text(raw_output.contextual_meaning, "contextual_meaning")
    if raw_output.literal_meaning:
        sanitize_and_check_text(raw_output.literal_meaning, "literal_meaning")
    sanitize_and_check_text(raw_output.natural_translation, "natural_translation")
    sanitize_and_check_text(raw_output.why_this_expression, "why_this_expression")
    if raw_output.alternative_note:
        sanitize_and_check_text(raw_output.alternative_note, "alternative_note")

    for idx, item in enumerate(raw_output.why_not_alternatives):
        sanitize_and_check_text(item, f"why_not_alternatives[{idx}]")
    for idx, item in enumerate(raw_output.other_important_uses):
        sanitize_and_check_text(item, f"other_important_uses[{idx}]")
    for idx, item in enumerate(raw_output.related_expressions):
        sanitize_and_check_text(item, f"related_expressions[{idx}]")

    # Enforce constrained alternatives rule (§8.3)
    alternatives = [a.strip() for a in raw_output.why_not_alternatives if a.strip()]
    if not has_confusable:
        if alternatives:
            raise ValueError(
                "why_not_alternatives must be empty when selection does not match a ConfusableEntry."
            )
        alternative_note = "no clearly more natural alternative."
    else:
        alternative_note = raw_output.alternative_note

    # Validate nuance + evidence_utterance_ids
    nuance_conf_raw = raw_output.nuance.confidence.strip().lower()
    nuance_conf: Literal["low", "medium", "high"] = (
        nuance_conf_raw if nuance_conf_raw in {"low", "medium", "high"} else "low"
    )
    sanitize_and_check_text(raw_output.nuance.pragmatic_function, "nuance.pragmatic_function")
    sanitize_and_check_text(raw_output.nuance.register_label, "nuance.register")
    for t in raw_output.nuance.tone:
        sanitize_and_check_text(t, "nuance.tone")

    ev_ids = [eid.strip() for eid in raw_output.nuance.evidence_utterance_ids if eid and eid.strip()]
    if allowed_evidence_ids:
        ev_ids = [eid for eid in ev_ids if eid in allowed_evidence_ids]
        if not ev_ids:
            raise ValueError(
                "nuance.evidence_utterance_ids must cite at least one valid utterance_id in scope."
            )
    if evidence_label_to_id:
        mapped_ev_ids: list[str] = []
        for eid in ev_ids:
            resolved_id = evidence_label_to_id.get(eid, eid)
            if resolved_id not in mapped_ev_ids:
                mapped_ev_ids.append(resolved_id)
        ev_ids = mapped_ev_ids

    nuance = NuanceInfo(
        tone=raw_output.nuance.tone or ["conversational"],
        register=raw_output.nuance.register_label or "neutral",
        pragmatic_function=raw_output.nuance.pragmatic_function,
        confidence=nuance_conf,
        evidence_utterance_ids=ev_ids,
    )

    grammar_items: list[GrammarItem] = []
    for g in raw_output.grammar:
        sanitize_and_check_text(g.pattern, "grammar.pattern")
        sanitize_and_check_text(g.function, "grammar.function")
        g_conf_raw = g.confidence.strip().lower()
        g_conf: Literal["low", "medium", "high"] = (
            g_conf_raw if g_conf_raw in {"low", "medium", "high"} else "low"
        )
        grammar_items.append(
            GrammarItem(
                pattern=g.pattern,
                function=g.function,
                level_estimate=g.level_estimate or "unclassified",
                confidence=g_conf,
            )
        )

    max_examples = 0 if tier == "quick" else 2
    examples: list[ExampleItem] = []
    for ex in raw_output.examples[:max_examples]:
        sanitize_and_check_text(ex.sentence, "examples.sentence")
        sanitize_and_check_text(ex.translation, "examples.translation")
        sanitize_and_check_text(ex.usage_note, "examples.usage_note")
        if ex.reading:
            sanitize_and_check_text(ex.reading, "examples.reading")
        reg_raw = (ex.register_label or "neutral").strip().lower()
        norm_reg = (
            reg_raw
            if reg_raw in {"written", "neutral", "colloquial", "slang"}
            else (
                "colloquial"
                if any(tok in reg_raw for tok in ("casual", "spoken", "informal", "colloquial"))
                else ("written" if any(tok in reg_raw for tok in ("formal", "written", "literary")) else "neutral")
            )
        )
        examples.append(
            ExampleItem(
                sentence=ex.sentence,
                reading=ex.reading,
                translation=ex.translation,
                usage_note=ex.usage_note,
                sense=ex.sense or "contextual",
                register=norm_reg,
                source_type="ai_generated",
                source_name=(
                    "MockProvider (AI-generated example)"
                    if provider_name == "mock"
                    else "Gemini (AI-generated example)"
                ),
                source_url=None,
                licence=None,
                attribution="AI-generated fallback (not from a corpus)",
                corpus_version=None,
                is_ai_generated=True,
            )
        )

    return AnalysisCorePayload(
        lemma=raw_output.lemma,
        reading=raw_output.reading,
        contextual_meaning=raw_output.contextual_meaning,
        literal_meaning=raw_output.literal_meaning,
        natural_translation=raw_output.natural_translation,
        why_this_expression=raw_output.why_this_expression,
        why_not_alternatives=alternatives if tier == "deep" and has_confusable else [],
        alternative_note=alternative_note,
        nuance=nuance,
        grammar=grammar_items,
        examples=examples,
        other_important_uses=(raw_output.other_important_uses if tier == "deep" else []),
        related_expressions=(raw_output.related_expressions if tier == "deep" else []),
    )


class OverlayTokenItem(BaseModel):
    surface: str
    lemma: str
    reading: str | None = None
    jlpt_level_estimate: str | None = None
    frequency_rank: int | None = None
    common_in_speech: bool = False


class LearnerOverlayOut(BaseModel):
    learner_level: Literal["N5", "N4", "N3", "N2", "N1"]
    known_vocab_hash: str
    above_level_items: list[OverlayTokenItem] = Field(default_factory=list)
    suppressed_items: list[str] = Field(default_factory=list)
    learner_notes: list[str] = Field(default_factory=list)
    overlay_cached: bool = False


class AnalysisResponse(BaseModel):
    id: str
    core_analysis_id: str | None = None
    episode_id: str | None = None
    utterance_id: str | None = None
    provider: str
    model: str
    tier: Literal["quick", "deep"]
    cached: bool = False
    is_mock: bool = False
    selection: SelectionInfo
    contextual_meaning: str
    literal_meaning: str | None = None
    natural_translation: str
    why_this_expression: str
    why_not_alternatives: list[str]
    alternative_note: str | None = None
    matched_confusable_canonical: str | None = None
    nuance: NuanceInfo
    grammar: list[GrammarItem]
    examples: list[ExampleItem]
    other_sense_examples: list[ExampleItem] = Field(default_factory=list)
    example_requested_count: int | None = None
    example_available_count: int | None = None
    example_count_note: str | None = None
    example_sources: list[dict] = Field(default_factory=list)
    example_link_outs: list[dict] = Field(default_factory=list)
    other_important_uses: list[str]
    related_expressions: list[str]
    learner_notes: list[str] = Field(default_factory=list)
    overlay: LearnerOverlayOut | None = None
    disclaimer: str | None = None
