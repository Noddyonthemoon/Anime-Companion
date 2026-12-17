from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.core.config import Settings, get_settings
from app.schemas.dictionary import (
    DictionaryEntryOut,
    DictionaryLookupResponse,
    DictionarySenseOut,
)
from app.services.dictionary import get_dictionary_service
from app.services.frequency import get_frequency_service
from app.services.jlpt import get_jlpt_service

router = APIRouter(tags=["dictionary"])


@router.get("/dictionary/lookup", response_model=DictionaryLookupResponse)
def lookup_dictionary(
    query: str = Query(..., min_length=1, max_length=128),
    reading: str | None = Query(default=None, max_length=128),
    limit: int = Query(default=10, ge=1, le=25),
    settings: Settings = Depends(get_settings),
) -> DictionaryLookupResponse:
    clean_query = query.strip()
    if not clean_query:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Dictionary lookup query cannot be empty.",
        )

    dict_svc = get_dictionary_service(settings.resolved_jmdict_path())
    jlpt_svc = get_jlpt_service(settings.resolved_jlpt_json_dir())
    freq_svc = get_frequency_service(settings.resolved_frequency_csv_path())

    result = dict_svc.lookup(
        query=clean_query,
        reading=reading.strip() if reading else None,
        limit=limit,
        jlpt_service=jlpt_svc,
        frequency_service=freq_svc,
    )

    return DictionaryLookupResponse(
        query=result.query,
        reading=result.reading,
        entries=[
            DictionaryEntryOut(
                jmdict_id=entry.jmdict_id,
                kanji=list(entry.kanji),
                kana=list(entry.kana),
                is_common=entry.is_common,
                senses=[
                    DictionarySenseOut(
                        part_of_speech=list(sense.part_of_speech),
                        glosses=list(sense.glosses),
                        misc=list(sense.misc),
                        info=list(sense.info),
                    )
                    for sense in entry.senses
                ],
                jlpt_level_estimate=entry.jlpt_level_estimate,
                jlpt_confidence=entry.jlpt_confidence,
                frequency_rank=entry.frequency_rank,
                frequency_percentile=entry.frequency_percentile,
            )
            for entry in result.entries
        ],
        attribution=result.attribution,
        licence=result.licence,
        dataset_version=result.dataset_version,
    )
