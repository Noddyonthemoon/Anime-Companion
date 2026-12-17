"""Curated confusable constructions table & matcher (architecture §8.3)."""

from __future__ import annotations

from dataclasses import dataclass
import threading
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.episode import ConfusableEntry

_SEED_LOCK = threading.Lock()


@dataclass(frozen=True)
class ConfusableMatch:
    canonical_form: str
    aliases: tuple[str, ...]
    confusable_with: tuple[str, ...]
    notes: str
    level_estimate: str
    confidence: str


SEED_CONFUSABLES: tuple[dict, ...] = (
    {
        "canonical_form": "てしまう",
        "aliases": ["てしまう", "でしまう", "ちゃう", "じゃう", "てしまった", "ちゃった", "じゃった"],
        "confusable_with": ["〜ちゃう (colloquial contraction)", "〜てある (resultant state)"],
        "notes": "〜てしまう expresses completion, unintentionality, or regret; 〜ちゃう is its casual spoken contraction; 〜てある describes an intentional resultant state.",
        "level_estimate": "N4",
        "confidence": "high",
    },
    {
        "canonical_form": "は vs が",
        "aliases": ["は", "が"],
        "confusable_with": ["は (topic marker)", "が (subject / focus marker)"],
        "notes": "は marks the known topic or contrast, whereas が marks new information, exhaustive focus, or the subject of a subordinate/descriptive clause.",
        "level_estimate": "N5",
        "confidence": "high",
    },
    {
        "canonical_form": "わけではない",
        "aliases": ["わけではない", "わけがない", "わけにはいかない", "わけだ"],
        "confusable_with": [
            "わけではない (partial negation: not necessarily)",
            "わけがない (impossibility: no way that)",
            "わけにはいかない (circumstantial impossibility: cannot afford to)",
        ],
        "notes": "All share わけ ('reason'), but わけではない denies a blanket conclusion, わけがない denies possibility, and わけにはいかない expresses social/moral inability.",
        "level_estimate": "N3",
        "confidence": "high",
    },
    {
        "canonical_form": "そうだ / ようだ / らしい",
        "aliases": ["そうだ", "ようだ", "みたい", "らしい", "そう", "よう"],
        "confusable_with": [
            "そうだ (direct appearance / hearsay)",
            "ようだ (speaker inference from evidence)",
            "らしい (hearsay / typicality)",
        ],
        "notes": "そうだ indicates immediate visual impression or direct hearsay; ようだ signals speaker's own inference; らしい conveys external hearsay or characteristic quality.",
        "level_estimate": "N4",
        "confidence": "medium",
    },
    {
        "canonical_form": "ても / たって",
        "aliases": ["ても", "でも", "たって", "だって"],
        "confusable_with": ["〜ても (neutral concessive: even if)", "〜たって (colloquial emphatic concessive)"],
        "notes": "〜たって is the casual, emotionally charged spoken equivalent of 〜ても ('even if / no matter how').",
        "level_estimate": "N2",
        "confidence": "high",
    },
    {
        "canonical_form": "から / ので / ため",
        "aliases": ["から", "ので", "ため", "ために"],
        "confusable_with": [
            "から (subjective/explicit reason)",
            "ので (softer objective/polite reason)",
            "ため (formal cause / purpose)",
        ],
        "notes": "から highlights the speaker's personal reasoning or assertion; ので softens requests and presents cause objectively; ため is formal/written.",
        "level_estimate": "N4",
        "confidence": "high",
    },
    {
        "canonical_form": "しか / だけ / ばかり",
        "aliases": ["しか", "だけ", "ばかり", "ばっかり"],
        "confusable_with": [
            "しか〜ない (only — negative emphasis, less than expected)",
            "だけ (only — neutral limit)",
            "ばかり (nothing but / just did)",
        ],
        "notes": "しか requires a negative predicate and carries a 'merely/nothing more than' nuance; だけ is neutral; ばかり implies excess or recency.",
        "level_estimate": "N4",
        "confidence": "high",
    },
    {
        "canonical_form": "はず / べき",
        "aliases": ["はず", "はずだ", "べき", "べきだ"],
        "confusable_with": [
            "はず (logical expectation: supposed to)",
            "べき (moral/social obligation: ought to)",
        ],
        "notes": "はず expresses expectation grounded in reasoning; べき expresses normative obligation ('should / ought to').",
        "level_estimate": "N4",
        "confidence": "high",
    },
    {
        "canonical_form": "ことにしている / ようにしている",
        "aliases": ["ことにしている", "ことにする", "ようにしている", "ようにする"],
        "confusable_with": [
            "ことにしている (decided rule/habit)",
            "ようにしている (making an ongoing effort to)",
        ],
        "notes": "ことにしている states a firm personal decision or rule; ようにしている emphasizes conscious, gradual effort toward a habit.",
        "level_estimate": "N3",
        "confidence": "high",
    },
    {
        "canonical_form": "ところだ / たところだ",
        "aliases": ["ところだ", "たところだ", "ているところだ", "ところ"],
        "confusable_with": [
            "V-dictionary + ところだ (about to)",
            "V-ている + ところだ (right in the middle of)",
            "V-た + ところだ (just finished)",
        ],
        "notes": "The verb aspect before ところだ shifts the temporal focus between imminent, ongoing, and just-completed actions.",
        "level_estimate": "N3",
        "confidence": "high",
    },
    {
        "canonical_form": "仕方ない",
        "aliases": ["仕方ない", "しかたない", "しょうがない", "やむを得ない"],
        "confusable_with": [
            "仕方ない (standard spoken/neutral: it can't be helped)",
            "しょうがない (more casual/colloquial contraction)",
            "やむを得ない (formal/written: unavoidable)",
        ],
        "notes": "仕方ない is standard conversational resignation; しょうがない feels more casual; やむを得ない is formal/written.",
        "level_estimate": "N2",
        "confidence": "high",
    },
)


def seed_confusables(db: Session) -> None:
    with _SEED_LOCK:
        existing = {
            row.canonical_form: row
            for row in db.scalars(select(ConfusableEntry)).all()
        }
        added = False
        for item in SEED_CONFUSABLES:
            if item["canonical_form"] not in existing:
                db.add(
                    ConfusableEntry(
                        canonical_form=item["canonical_form"],
                        aliases=list(item["aliases"]),
                        confusable_with=list(item["confusable_with"]),
                        notes=item["notes"],
                        level_estimate=item["level_estimate"],
                        confidence=item["confidence"],
                        curated_by="seed_v1",
                    )
                )
                added = True
        if added:
            try:
                db.commit()
            except IntegrityError:
                db.rollback()


class ConfusablesService:
    """Matches selected text or lemmas against curated ConfusableEntry rows."""

    def __init__(self, entries: list[ConfusableEntry]) -> None:
        self._entries = [
            ConfusableMatch(
                canonical_form=e.canonical_form,
                aliases=tuple(e.aliases or ()),
                confusable_with=tuple(e.confusable_with or ()),
                notes=e.notes,
                level_estimate=e.level_estimate,
                confidence=e.confidence,
            )
            for e in entries
        ]

    def match_selection(
        self,
        selected_text: str,
        token_lemmas: list[str] | None = None,
        selection_type: str = "word",
    ) -> ConfusableMatch | None:
        clean = selected_text.strip()
        if not clean:
            return None
        lemmas = [l.strip() for l in (token_lemmas or []) if l and l.strip()]

        # Exact alias/canonical match first (prefer longest alias)
        best: tuple[int, ConfusableMatch] | None = None
        for entry in self._entries:
            candidates = (entry.canonical_form, *entry.aliases)
            for alias in candidates:
                if clean == alias or alias in lemmas:
                    score = len(alias) + 100
                    if best is None or score > best[0]:
                        best = (score, entry)
                elif selection_type in {"phrase", "grammar"} and len(alias) >= 2 and alias in clean:
                    score = len(alias)
                    if best is None or score > best[0]:
                        best = (score, entry)
        return best[1] if best is not None else None


def get_confusables_service(db: Session) -> ConfusablesService:
    rows = list(db.scalars(select(ConfusableEntry)).all())
    if not rows:
        seed_confusables(db)
        rows = list(db.scalars(select(ConfusableEntry)).all())
    return ConfusablesService(rows)
