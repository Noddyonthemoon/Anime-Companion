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
        "canonical_form": "たら / ば / と / なら",
        "aliases": ["たら", "ば", "と", "なら"],
        "confusable_with": [
            "〜たら (one-off / completed conditional: if/when)",
            "〜ば (hypothetical general conditional)",
            "〜と (automatic/natural consequence)",
            "〜なら (contextual supposition: if it's the case that)",
        ],
        "notes": "〜たら fits specific events and completed prerequisites; 〜ば highlights general conditions; 〜と states inevitable outcomes; 〜なら responds to context or someone's statement.",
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


_FUNCTION_WORD_CANONICALS: dict[str, tuple[str, ...]] = {
    "から / ので / ため": ("助詞", "接続詞"),
    "は vs が": ("助詞",),
    "ても / たって": ("助詞", "助動詞"),
    "しか / だけ / ばかり": ("助詞",),
    "たら / ば / と / なら": ("助動詞", "助詞"),
}

_EXCLUDED_COMPOUND_TEXTS: frozenset[str] = frozenset(
    {"それから", "これから", "あれから", "どれから", "だから", "ですから", "そのため"}
)


@dataclass(frozen=True)
class ConfusableTokenInfo:
    surface: str
    lemma: str
    pos: str


class ConfusablesService:
    """Matches selected text or whole-token lemmas/POS against curated ConfusableEntry rows."""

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
        span_tokens: list[ConfusableTokenInfo] | None = None,
    ) -> ConfusableMatch | None:
        raw_clean = selected_text.strip()
        if not raw_clean:
            return None
        clean = raw_clean.lstrip("〜~")
        if clean in _EXCLUDED_COMPOUND_TEXTS:
            return None

        tokens = list(span_tokens or ())
        if tokens and "".join(t.surface for t in tokens) in _EXCLUDED_COMPOUND_TEXTS:
            return None
        lemmas = [l.strip() for l in (token_lemmas or [t.lemma for t in tokens]) if l and l.strip()]
        if lemmas == ["それ", "から"] or lemmas == ["これ", "から"] or lemmas == ["あれ", "から"]:
            return None

        # Exact whole-expression or boundary-verified token match only (no arbitrary substring leaks)
        best: tuple[int, ConfusableMatch] | None = None
        for entry in self._entries:
            required_pos = _FUNCTION_WORD_CANONICALS.get(entry.canonical_form)
            candidates = (entry.canonical_form, *entry.aliases)
            for alias in candidates:
                matched_score: int | None = None

                # Whole selected text equals the construction/alias
                if clean == alias:
                    if required_pos and tokens:
                        # Single noun homograph (e.g. noun たら 'washbasin') must NOT match conditional/particle
                        if any(
                            t.pos.startswith(required_pos)
                            or (
                                entry.canonical_form == "から / ので / ため"
                                and alias in {"ため", "ために"}
                                and t.pos.startswith("名詞")
                            )
                            for t in tokens
                        ):
                            matched_score = len(alias) + 100
                    else:
                        matched_score = len(alias) + 100

                # Single-token exact lemma match when selected span IS that single token (or conjugated form like ちゃった -> ちゃう)
                elif selection_type in {"word", "grammar"} and len(tokens) == 1:
                    tok = tokens[0]
                    if tok.surface == alias or tok.lemma == alias or (alias == "たら" and tok.surface in {"たら", "だら"} and tok.pos.startswith("助動詞")):
                        if not required_pos or tok.pos.startswith(required_pos) or (
                            entry.canonical_form == "から / ので / ため"
                            and alias in {"ため", "ために"}
                            and tok.pos.startswith("名詞")
                        ):
                            matched_score = len(alias) + 95
                elif selection_type in {"word", "grammar"} and not tokens and len(lemmas) == 1 and alias == lemmas[0]:
                    matched_score = len(alias) + 90

                # Multi-token grammar/phrase boundary match (only >= 3 char multi-morpheme aliases, or conditional verb+たら)
                elif selection_type in {"phrase", "grammar"}:
                    if entry.canonical_form == "たら / ば / と / なら" and tokens:
                        if any(
                            t.surface in {"たら", "だら"} and t.pos.startswith("助動詞")
                            for t in tokens
                        ) and any(
                            t.pos.startswith(("動詞", "形容詞", "助動詞")) for t in tokens[:-1]
                        ):
                            matched_score = len(alias) + 80
                    elif len(alias) >= 3 and (clean == alias or clean.endswith(alias)):
                        matched_score = len(alias) + 50

                if matched_score is not None and (best is None or matched_score > best[0]):
                    best = (matched_score, entry)
        return best[1] if best is not None else None


def get_confusables_service(db: Session) -> ConfusablesService:
    rows = list(db.scalars(select(ConfusableEntry)).all())
    if not rows:
        seed_confusables(db)
        rows = list(db.scalars(select(ConfusableEntry)).all())
    return ConfusablesService(rows)
