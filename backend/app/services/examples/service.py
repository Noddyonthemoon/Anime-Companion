"""Retrieval-first example sentence service with separate SQLite cache & AI fallback merge."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import threading
from typing import Sequence
import uuid

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.models.episode import ExampleSearchCache, ExampleSentence
from app.schemas.analysis import ExampleItem
from app.schemas.examples import (
    ExampleLinkOut as ExampleLinkOutSchema,
    ExampleSearchResponse,
    ExampleSentenceOut,
    ExampleSourceStatusOut,
)
from app.services.examples.base import (
    ExampleCandidate,
    ExampleSourceAdapter,
    RegisterLabel,
    normalize_register,
)
from app.services.examples.jmdict_adapter import JMdictExamplesAdapter
from app.services.examples.linkouts import build_dictionary_link_outs
from app.services.examples.ranker import rank_and_select_examples
from app.services.examples.tatoeba_adapter import TatoebaAdapter


def compute_example_cache_key(
    *,
    lemma_or_phrase: str,
    reading: str | None,
    sense_id: str | None,
    sense_gloss: str | None,
    lang_direction: str,
    corpus_version: str,
    register_preference: str | None,
    limit: int,
) -> str:
    """Level-independent SHA-256 key for example retrieval cache (excludes learner_level)."""
    payload = {
        "lemma_or_phrase": lemma_or_phrase.strip(),
        "reading": (reading or "").strip(),
        "sense_id": (sense_id or "").strip(),
        "sense_gloss": " ".join((sense_gloss or "").lower().split()),
        "lang_direction": lang_direction.strip(),
        "corpus_version": corpus_version.strip(),
        "register_preference": (register_preference or "").strip().lower(),
        "limit": limit,
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).hexdigest()


def _candidate_to_sentence_out(cand: ExampleCandidate, record_id: str) -> ExampleSentenceOut:
    return ExampleSentenceOut(
        id=record_id,
        lemma_or_phrase=cand.lemma_or_phrase,
        sense_id=cand.sense_id,
        sentence=cand.sentence,
        reading=cand.reading,
        translation=cand.translation or "",
        usage_note=cand.usage_note,
        sense=cand.sense_gloss or ("contextual" if cand.sense_id is None else cand.sense_id),
        register=normalize_register(cand.register),
        source_type="ai_generated" if cand.is_ai_generated else "corpus",
        source_name=cand.source_name,
        source_url=cand.source_url,
        licence=cand.licence,
        attribution=cand.attribution,
        corpus_version=cand.corpus_version,
        is_ai_generated=cand.is_ai_generated,
    )


def _deterministic_example_id(cand: ExampleCandidate) -> str:
    raw = f"{cand.source_name}|{cand.corpus_version}|{cand.sense_id or ''}|{cand.sentence}|{cand.translation or ''}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, raw))


_CACHE_PERSIST_LOCK = threading.Lock()


class ExampleRetrievalService:
    """Coordinates replaceable local source adapters, ranking, dedupe, and caching."""

    def __init__(self, adapters: Sequence[ExampleSourceAdapter]) -> None:
        self.adapters = list(adapters)

    def combined_corpus_version(self) -> str:
        parts = sorted(f"{a.source_name}={a.corpus_version}" for a in self.adapters)
        return ";".join(parts) if parts else "none"

    def search(
        self,
        db: Session,
        *,
        lemma: str,
        reading: str | None = None,
        sense_id: str | None = None,
        sense_gloss: str | None = None,
        register_preference: str | None = None,
        lang_direction: str = "ja->en",
        limit: int = 4,
        other_sense_cap: int = 4,
    ) -> ExampleSearchResponse:
        clean_lemma = lemma.strip()
        bounded_limit = max(0, min(10, limit))
        reg_pref: RegisterLabel | None = (
            normalize_register(register_preference) if register_preference else None
        )
        corpus_ver = self.combined_corpus_version()
        cache_key = compute_example_cache_key(
            lemma_or_phrase=clean_lemma,
            reading=reading,
            sense_id=sense_id,
            sense_gloss=sense_gloss,
            lang_direction=lang_direction,
            corpus_version=corpus_ver,
            register_preference=reg_pref,
            limit=bounded_limit,
        )

        cached_row = db.get(ExampleSearchCache, cache_key)
        if cached_row is not None:
            data = cached_row.result_json
            return ExampleSearchResponse(
                lemma_or_phrase=clean_lemma,
                reading=reading,
                sense_id=sense_id,
                lang_direction=lang_direction,
                register_preference=reg_pref,
                requested_count=int(data["requested_count"]),
                available_count=int(data["available_count"]),
                count_note=str(data["count_note"]),
                corpus_version=corpus_ver,
                cached=True,
                examples=[ExampleSentenceOut.model_validate(item) for item in data["examples"]],
                other_sense_examples=[
                    ExampleSentenceOut.model_validate(item) for item in data["other_sense_examples"]
                ],
                sources=[ExampleSourceStatusOut.model_validate(s) for s in data["sources"]],
                link_outs=[ExampleLinkOutSchema.model_validate(lo) for lo in data["link_outs"]],
            )

        all_candidates: list[ExampleCandidate] = []
        sources_status = [a.status().to_dict() for a in self.adapters]

        for adapter in self.adapters:
            if not adapter.is_available:
                continue
            found = adapter.search(
                lemma=clean_lemma,
                reading=reading,
                sense_id=sense_id,
                sense_gloss=sense_gloss,
                limit=max(bounded_limit, 4),
            )
            all_candidates.extend(found)

        ranked = rank_and_select_examples(
            all_candidates,
            limit=bounded_limit,
            target_sense_id=sense_id,
            target_sense_gloss=sense_gloss,
            register_preference=reg_pref,
            other_sense_cap=other_sense_cap,
        )

        primary_outs: list[ExampleSentenceOut] = []
        other_outs: list[ExampleSentenceOut] = []

        # Build deterministic IDs & serialized outputs outside the DB lock
        for cand, target_list in (
            *[(c, primary_outs) for c in ranked.examples],
            *[(c, other_outs) for c in ranked.other_sense_examples],
        ):
            ex_id = _deterministic_example_id(cand)
            target_list.append(_candidate_to_sentence_out(cand, ex_id))

        link_outs = [lo.to_dict() for lo in build_dictionary_link_outs(clean_lemma)]
        result_payload = {
            "requested_count": ranked.requested_count,
            "available_count": ranked.available_count,
            "count_note": ranked.count_note,
            "examples": [ex.model_dump(by_alias=True) for ex in primary_outs],
            "other_sense_examples": [ex.model_dump(by_alias=True) for ex in other_outs],
            "sources": sources_status,
            "link_outs": link_outs,
        }

        # Persist unique ExampleSentence rows and cache entry (thread-safe per-process).
        with _CACHE_PERSIST_LOCK:
            existing_cache = db.get(ExampleSearchCache, cache_key)
            if existing_cache is None:
                for cand in (*ranked.examples, *ranked.other_sense_examples):
                    ex_id = _deterministic_example_id(cand)
                    if db.get(ExampleSentence, ex_id) is None:
                        db.add(
                            ExampleSentence(
                                id=ex_id,
                                lemma_or_phrase=cand.lemma_or_phrase,
                                sense_id=cand.sense_id,
                                sentence=cand.sentence,
                                reading=cand.reading,
                                translation=cand.translation,
                                register=normalize_register(cand.register),
                                source_name=cand.source_name,
                                source_url=cand.source_url,
                                licence=cand.licence,
                                attribution=cand.attribution,
                                corpus_version=cand.corpus_version,
                                is_ai_generated=cand.is_ai_generated,
                            )
                        )
                db.add(
                    ExampleSearchCache(
                        cache_key=cache_key,
                        lemma_or_phrase=clean_lemma,
                        sense_id=sense_id,
                        lang_direction=lang_direction,
                        corpus_version=corpus_ver,
                        register_preference=reg_pref,
                        limit_requested=bounded_limit,
                        result_json=result_payload,
                    )
                )
                try:
                    db.commit()
                except IntegrityError:
                    db.rollback()
        return ExampleSearchResponse(
            lemma_or_phrase=clean_lemma,
            reading=reading,
            sense_id=sense_id,
            lang_direction=lang_direction,
            register_preference=reg_pref,
            requested_count=ranked.requested_count,
            available_count=ranked.available_count,
            count_note=ranked.count_note,
            corpus_version=corpus_ver,
            cached=False,
            examples=primary_outs,
            other_sense_examples=other_outs,
            sources=[ExampleSourceStatusOut.model_validate(s) for s in sources_status],
            link_outs=[ExampleLinkOutSchema.model_validate(lo) for lo in link_outs],
        )


def _sentence_out_to_analysis_item(ex: ExampleSentenceOut) -> ExampleItem:
    return ExampleItem(
        id=ex.id,
        lemma_or_phrase=ex.lemma_or_phrase,
        sense_id=ex.sense_id,
        sentence=ex.sentence,
        reading=ex.reading,
        translation=ex.translation,
        usage_note=ex.usage_note,
        sense=ex.sense,
        register=ex.register_label,
        source_type=ex.source_type,
        source_name=ex.source_name,
        source_url=ex.source_url,
        licence=ex.licence,
        attribution=ex.attribution,
        corpus_version=ex.corpus_version,
        is_ai_generated=ex.is_ai_generated,
    )


def merge_corpus_and_ai_examples(
    *,
    corpus_response: ExampleSearchResponse,
    ai_examples: list[ExampleItem],
    tier: str,
    min_corpus_before_no_ai: int = 2,
) -> tuple[list[ExampleItem], list[ExampleItem], int, int, str]:
    """Prefer corpus examples; add AI-generated fallback ONLY when corpus < min_corpus_before_no_ai."""
    corpus_items = [_sentence_out_to_analysis_item(ex) for ex in corpus_response.examples]
    other_items = [_sentence_out_to_analysis_item(ex) for ex in corpus_response.other_sense_examples]

    merged: list[ExampleItem] = list(corpus_items)
    if tier != "quick" and len(corpus_items) < min_corpus_before_no_ai:
        for ai_ex in ai_examples:
            ai_clean = ai_ex.model_copy(
                update={
                    "source_type": "ai_generated",
                    "is_ai_generated": True,
                    "source_url": None,
                    "licence": None,
                    "attribution": ai_ex.attribution or "AI-generated fallback (not from a corpus)",
                    "register_label": normalize_register(ai_ex.register_label),
                }
            )
            merged.append(ai_clean)

    return (
        merged,
        other_items,
        corpus_response.requested_count,
        corpus_response.available_count,
        corpus_response.count_note,
    )


@lru_cache(maxsize=4)
def _cached_default_service(jmdict_path_str: str, tatoeba_path_str: str) -> ExampleRetrievalService:
    jmdict_path = Path(jmdict_path_str)
    tatoeba_path = Path(tatoeba_path_str)
    fallback_tatoeba = (
        tatoeba_path.parent / "tatoeba_jpn_eng.tsv",
        tatoeba_path.parent / "jpn-eng_sentences.tsv",
    )
    return ExampleRetrievalService(
        adapters=[
            JMdictExamplesAdapter(jmdict_path),
            TatoebaAdapter(tatoeba_path, fallback_paths=fallback_tatoeba),
        ]
    )


def get_example_retrieval_service(settings: Settings) -> ExampleRetrievalService:
    return _cached_default_service(
        str(settings.resolved_jmdict_path()),
        str(settings.resolved_tatoeba_path()),
    )
