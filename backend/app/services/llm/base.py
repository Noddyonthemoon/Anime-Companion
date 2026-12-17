"""Replaceable LLM provider adapter interface (architecture §0 rule 5)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

from app.schemas.analysis import AnalysisRequest, AnalysisResponse


@dataclass(frozen=True)
class LLMUsageStats:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0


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
