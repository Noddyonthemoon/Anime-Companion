"""Replaceable LLM provider adapter interface (architecture §0 rule 5)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from app.schemas.analysis import AnalysisRequest, AnalysisResponse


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
