"""Deterministic level-dependent LearnerOverlay computation and DB cache (Milestone 4)."""

from __future__ import annotations

import hashlib
import json
import threading
from typing import Literal

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.models.episode import KnownVocabulary, LearnerOverlay, TokenAnnotation, UserSettings
from app.schemas.analysis import AnalysisCorePayload, LearnerOverlayOut, OverlayTokenItem

_OVERLAY_LOCK = threading.Lock()
JLPT_RANK: dict[str, int] = {"N5": 5, "N4": 4, "N3": 3, "N2": 2, "N1": 1}


def compute_known_vocab_hash(db: Session, learner_id: str = "default") -> tuple[str, set[str]]:
    lemmas = sorted(
        {
            row.lemma
            for row in db.scalars(
                select(KnownVocabulary).where(KnownVocabulary.learner_id == learner_id)
            ).all()
            if row.lemma
        }
    )
    digest = hashlib.sha256(
        json.dumps(lemmas, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return digest, set(lemmas)


def _get_freq_threshold(db: Session, settings: Settings) -> int:
    user_settings = db.get(UserSettings, "default")
    if user_settings is not None:
        return int(user_settings.frequency_suppress_threshold)
    return int(settings.default_frequency_suppress_threshold)


def get_or_compute_learner_overlay(
    *,
    db: Session,
    core_analysis_id: str,
    core_payload: AnalysisCorePayload,
    utterance_tokens: list[TokenAnnotation],
    learner_level: Literal["N5", "N4", "N3", "N2", "N1"],
    settings: Settings,
    matched_confusable_canonical: str | None = None,
    learner_id: str = "default",
) -> LearnerOverlayOut:
    known_hash, known_lemmas = compute_known_vocab_hash(db, learner_id=learner_id)
    freq_threshold = _get_freq_threshold(db, settings)
    # Include frequency threshold in overlay lookup hash suffix so threshold changes reflect cleanly
    effective_vocab_hash = hashlib.sha256(
        f"{known_hash}|freq={freq_threshold}".encode("utf-8")
    ).hexdigest()

    with _OVERLAY_LOCK:
        existing = db.scalar(
            select(LearnerOverlay).where(
                LearnerOverlay.core_analysis_id == core_analysis_id,
                LearnerOverlay.learner_id == learner_id,
                LearnerOverlay.learner_level == learner_level,
                LearnerOverlay.known_vocab_hash == effective_vocab_hash,
            )
        )
        if existing is not None:
            cached_out = LearnerOverlayOut.model_validate(existing.overlay_json)
            return cached_out.model_copy(update={"overlay_cached": True})

        target_rank = JLPT_RANK.get(learner_level, 3)
        above_items: list[OverlayTokenItem] = []
        suppressed_items: list[str] = []
        seen_above: set[str] = set()
        seen_suppressed: set[str] = set()

        for tok in utterance_tokens:
            if tok.part_of_speech in {"punctuation", "symbol"}:
                continue
            if tok.lemma in known_lemmas:
                if tok.surface_form not in seen_suppressed:
                    seen_suppressed.add(tok.surface_form)
                    suppressed_items.append(tok.surface_form)
                continue

            lvl = (tok.jlpt_level_estimate or "").upper()
            tok_rank = JLPT_RANK.get(lvl)
            if tok_rank is None:
                continue

            if tok_rank < target_rank:
                if tok.lemma not in seen_above:
                    seen_above.add(tok.lemma)
                    common_speech = (
                        tok.frequency_rank is not None
                        and freq_threshold > 0
                        and tok.frequency_rank <= freq_threshold
                    )
                    above_items.append(
                        OverlayTokenItem(
                            surface=tok.surface_form,
                            lemma=tok.lemma,
                            reading=tok.reading,
                            jlpt_level_estimate=lvl,
                            frequency_rank=tok.frequency_rank,
                            common_in_speech=common_speech,
                        )
                    )
            else:
                if tok.surface_form not in seen_suppressed:
                    seen_suppressed.add(tok.surface_form)
                    suppressed_items.append(tok.surface_form)

        learner_notes: list[str] = []
        flagged_above = [item for item in above_items if not item.common_in_speech]
        common_above = [item for item in above_items if item.common_in_speech]

        if flagged_above:
            labels = ", ".join(
                f"{it.lemma} ({it.jlpt_level_estimate})" for it in flagged_above[:4]
            )
            learner_notes.append(f"Above {learner_level} focus: {labels}.")
        else:
            learner_notes.append(
                f"No flagged vocabulary strictly above {learner_level} in this utterance."
            )

        if common_above:
            common_labels = ", ".join(
                f"{it.lemma} (rank #{it.frequency_rank})" for it in common_above[:3]
            )
            learner_notes.append(
                f"Common in anime speech (not colour-flagged at top-{freq_threshold}): {common_labels}."
            )

        if matched_confusable_canonical:
            learner_notes.append(
                f"Matched curated confusable group: {matched_confusable_canonical}."
            )
        elif core_payload.alternative_note:
            learner_notes.append(core_payload.alternative_note)

        overlay_out = LearnerOverlayOut(
            learner_level=learner_level,
            known_vocab_hash=effective_vocab_hash,
            above_level_items=above_items,
            suppressed_items=suppressed_items,
            learner_notes=learner_notes,
            overlay_cached=False,
        )

        record = LearnerOverlay(
            core_analysis_id=core_analysis_id,
            learner_id=learner_id,
            learner_level=learner_level,
            known_vocab_hash=effective_vocab_hash,
            overlay_json=overlay_out.model_dump(),
        )
        db.add(record)
        db.commit()

        return overlay_out
