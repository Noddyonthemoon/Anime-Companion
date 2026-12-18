"""Static external link-out references only (never fetched or scraped)."""

from __future__ import annotations

from urllib.parse import quote

from app.services.examples.base import ExampleLinkOut


def build_dictionary_link_outs(lemma_or_phrase: str) -> list[ExampleLinkOut]:
    query = lemma_or_phrase.strip()
    if not query:
        return []
    encoded = quote(query, safe="")
    return [
        ExampleLinkOut(
            label="Jisho",
            url=f"https://jisho.org/search/{encoded}%20%23sentences",
            note="External link-out only (not fetched or scraped)",
        ),
        ExampleLinkOut(
            label="Weblio",
            url=f"https://ejje.weblio.jp/sentence/content/{encoded}",
            note="External link-out only (not fetched or scraped)",
        ),
    ]
