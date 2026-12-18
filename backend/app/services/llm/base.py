"""Replaceable LLM provider adapter interface (architecture §0 rule 5)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

from app.schemas.analysis import AnalysisCorePayload, AnalysisRequest, AnalysisResponse


class LLMConfigurationError(RuntimeError):
    """Raised when a configured LLM provider cannot be initialized or authenticated."""


class LLMAnalysisError(RuntimeError):
    """Recoverable error raised when contextual analysis generation fails."""


class LLMQuotaExhaustedError(LLMAnalysisError):
    """Raised when provider quota/rate-limit is exhausted and cooldown is active."""


@dataclass(frozen=True)
class LLMUsageStats:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    thoughts_tokens: int = 0
    attempts: int = 1


@dataclass(frozen=True)
class BaseGroupSummary:
    base_group_id: str
    utterance_ids: tuple[str, ...]
    preview_text: str
    gap_before_ms: int | None = None


@dataclass(frozen=True)
class SequenceInputItem:
    sequence_id: str
    utterance_ids: tuple[str, ...]
    utterances: tuple[tuple[str, str], ...]
    participants: tuple[str, ...] | None
    speaker_attribution: Literal["unavailable", "explicit"]
    turn_order: tuple[str, ...]
    suggested_label: str | None = None
    utterance_hints: tuple[str | None, ...] = ()


@dataclass(frozen=True)
class AnalysisPromptContext:
    tier: Literal["quick", "deep"]
    selection_type: Literal["word", "phrase", "grammar", "utterance"]
    selected_text: str
    lemma: str
    reading: str | None
    utterance_id: str | None
    utterance_text: str
    neighbour_utterances: tuple[tuple[str, str], ...]
    sequence_summary: str | None
    sequence_topic: str | None
    sequence_register: str | None
    dictionary_senses: tuple[str, ...]
    confusable_canonical: str | None
    confusable_alternatives: tuple[str, ...]
    confusable_notes: str | None
    target_example_count: int
    allowed_evidence_ids: frozenset[str]
    system_instruction: str
    prompt_text: str
    estimated_prompt_tokens: int
    trimmed_sections: tuple[str, ...] = ()
    evidence_label_to_id: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class AnalysisGenerationResult:
    payload: AnalysisCorePayload
    actual_model: str
    usage: LLMUsageStats


class LLMProvider(ABC):
    provider_name: str
    model_name: str

    @abstractmethod
    def analyze_smoke(
        self,
        analysis_id: str,
        request: AnalysisRequest,
        utterance_text: str | None = None,
    ) -> AnalysisResponse:
        """Generate a schema-valid contextual analysis response."""

    @abstractmethod
    def generate_contextual_analysis(
        self,
        ctx: AnalysisPromptContext,
    ) -> AnalysisGenerationResult:
        """Generate a level-independent AnalysisCorePayload with bounded repair retry."""

    @abstractmethod
    def review_base_groups(
        self,
        groups: list[BaseGroupSummary],
        prompt_text: str,
        repair_instruction: str | None = None,
    ) -> tuple[str, LLMUsageStats]:
        """Return JSON string matching SequenceReviewResponse (merge/relabel only)."""

    @abstractmethod
    def generate_sequence_contexts_batch(
        self,
        items: list[SequenceInputItem],
        prompt_text: str,
        repair_instruction: str | None = None,
    ) -> tuple[str, LLMUsageStats]:
        """Return JSON string matching SequenceBatchContextResponse."""
