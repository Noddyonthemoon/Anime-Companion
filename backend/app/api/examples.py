"""GET /api/examples/search — ranked corpus example retrieval (Milestone 5)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.session import get_db
from app.schemas.examples import ExampleSearchResponse, RegisterType
from app.services.examples import get_example_retrieval_service
from app.services.japanese_nlp.sudachi_tokenizer import get_sudachi_tokenizer

router = APIRouter(tags=["examples"])


@router.get("/examples/search", response_model=ExampleSearchResponse)
def search_examples(
    lemma: str = Query(..., min_length=1, max_length=128),
    reading: str | None = Query(default=None, max_length=128),
    sense_id: str | None = Query(default=None, max_length=128),
    sense_gloss: str | None = Query(default=None, max_length=256),
    register_preference: RegisterType | None = Query(default=None),
    lang_direction: str = Query(default="ja->en", max_length=16),
    limit: int = Query(default=4, ge=1, le=10),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ExampleSearchResponse:
    clean_query = lemma.strip()
    if not clean_query:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Example search query cannot be empty.",
        )

    resolved_lemma = clean_query
    resolved_reading = reading.strip() if reading and reading.strip() else None

    # Resolve single-word inflected surface forms deterministically to lemma/reading when possible
    if " " not in clean_query and "　" not in clean_query:
        try:
            tokens = get_sudachi_tokenizer().tokenize(clean_query)
            if len(tokens) == 1 and tokens[0].lemma:
                resolved_lemma = tokens[0].lemma
                if resolved_reading is None:
                    resolved_reading = tokens[0].reading
        except Exception:
            pass

    svc = get_example_retrieval_service(settings)
    return svc.search(
        db=db,
        lemma=resolved_lemma,
        reading=resolved_reading,
        sense_id=sense_id.strip() if sense_id and sense_id.strip() else None,
        sense_gloss=sense_gloss.strip() if sense_gloss and sense_gloss.strip() else None,
        register_preference=register_preference,
        lang_direction=lang_direction.strip() or "ja->en",
        limit=limit,
        other_sense_cap=4,
    )
