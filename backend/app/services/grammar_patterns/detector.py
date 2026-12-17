"""Deterministic curated + OpenJLPT grammar pattern detector (Milestone 2).

All grammar pattern detections carry `confidence="low"` (heuristic surface/lemma/POS
matching without deep semantic disambiguation) and emit exact UTF-16 utterance spans.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from app.core.utf16 import slice_utf16
from app.services.jlpt.service import JLPTService


@dataclass(frozen=True)
class UtteranceTokenInput:
    surface: str
    lemma: str
    reading: str | None
    pos: str
    utterance_start_utf16: int
    utterance_end_utf16: int


@dataclass(frozen=True)
class GrammarMatch:
    pattern_id: str
    pattern: str
    matched_text: str
    function: str
    level_estimate: str
    confidence: Literal["low", "medium", "high"]
    utterance_start_utf16: int
    utterance_end_utf16: int


@dataclass(frozen=True)
class _StepMatcher:
    surface_in: frozenset[str] | None = None
    lemma_in: frozenset[str] | None = None
    pos_prefixes: tuple[str, ...] | None = None

    def matches(self, tok: UtteranceTokenInput) -> bool:
        if self.surface_in is not None and tok.surface not in self.surface_in:
            return False
        if self.lemma_in is not None and tok.lemma not in self.lemma_in:
            return False
        if self.pos_prefixes is not None and not any(
            tok.pos.startswith(prefix) for prefix in self.pos_prefixes
        ):
            return False
        return True


@dataclass(frozen=True)
class _GrammarRule:
    pattern_id: str
    pattern: str
    function: str
    level_estimate: str
    steps: tuple[_StepMatcher, ...]
    openjlpt_key: str | None = None
    exclude_next: _StepMatcher | None = None


_TE_PARTICLE = _StepMatcher(surface_in=frozenset({"て", "で"}), pos_prefixes=("助詞",))

_CURATED_RULES: tuple[_GrammarRule, ...] = (
    # N5
    _GrammarRule(
        pattern_id="n5_te_iru",
        pattern="〜ている",
        function="progressive action or resultant state",
        level_estimate="N5",
        openjlpt_key="〜ている",
        steps=(_TE_PARTICLE, _StepMatcher(lemma_in=frozenset({"いる", "居る"}))),
    ),
    _GrammarRule(
        pattern_id="n5_te_ru_colloquial",
        pattern="〜てる (〜ている)",
        function="colloquial contraction of progressive/resultant 〜ている",
        level_estimate="N5",
        steps=(_StepMatcher(surface_in=frozenset({"てる", "でる", "てっ", "でっ"})),),
    ),
    _GrammarRule(
        pattern_id="n5_te_kudasai",
        pattern="〜てください",
        function="polite request: please do",
        level_estimate="N5",
        openjlpt_key="〜てください",
        steps=(_TE_PARTICLE, _StepMatcher(lemma_in=frozenset({"くださる", "下さる"}))),
    ),
    _GrammarRule(
        pattern_id="n5_te_wa_ikenai",
        pattern="〜てはいけない",
        function="prohibition: must not do",
        level_estimate="N5",
        openjlpt_key="〜てはいけません",
        steps=(
            _TE_PARTICLE,
            _StepMatcher(surface_in=frozenset({"は"})),
            _StepMatcher(lemma_in=frozenset({"いける", "いく"})),
            _StepMatcher(lemma_in=frozenset({"ない"})),
        ),
    ),
    _GrammarRule(
        pattern_id="n5_te_mo_ii",
        pattern="〜てもいい",
        function="permission: may do / it is okay to do",
        level_estimate="N5",
        openjlpt_key="〜てもいいです",
        steps=(
            _TE_PARTICLE,
            _StepMatcher(surface_in=frozenset({"も"})),
            _StepMatcher(lemma_in=frozenset({"いい", "よい", "良い"})),
        ),
    ),
    _GrammarRule(
        pattern_id="n5_tai",
        pattern="〜たい",
        function="desiderative: want to do",
        level_estimate="N5",
        openjlpt_key="〜たい",
        steps=(_StepMatcher(lemma_in=frozenset({"たい"}), pos_prefixes=("助動詞",)),),
    ),
    _GrammarRule(
        pattern_id="n5_ta_koto_ga_aru",
        pattern="〜たことがある",
        function="past experience: have done before",
        level_estimate="N5",
        openjlpt_key="〜たことがあります",
        steps=(
            _StepMatcher(lemma_in=frozenset({"た"}), pos_prefixes=("助動詞",)),
            _StepMatcher(lemma_in=frozenset({"こと", "事"})),
            _StepMatcher(surface_in=frozenset({"が"})),
            _StepMatcher(lemma_in=frozenset({"ある"})),
        ),
    ),
    _GrammarRule(
        pattern_id="n5_nakereba_naranai",
        pattern="〜なければならない",
        function="obligation: must do / have to do",
        level_estimate="N5",
        openjlpt_key="〜なければなりません / 〜なくてはいけません",
        steps=(
            _StepMatcher(surface_in=frozenset({"なけれ"}), lemma_in=frozenset({"ない"})),
            _StepMatcher(surface_in=frozenset({"ば"})),
            _StepMatcher(lemma_in=frozenset({"なる"})),
            _StepMatcher(lemma_in=frozenset({"ない"})),
        ),
    ),
    _GrammarRule(
        pattern_id="n5_nakute_mo_ii",
        pattern="〜なくてもいい",
        function="no obligation: do not have to",
        level_estimate="N5",
        openjlpt_key="〜なくてもいいです",
        steps=(
            _StepMatcher(surface_in=frozenset({"なく"}), lemma_in=frozenset({"ない"})),
            _TE_PARTICLE,
            _StepMatcher(surface_in=frozenset({"も"})),
            _StepMatcher(lemma_in=frozenset({"いい", "よい", "良い"})),
        ),
    ),
    _GrammarRule(
        pattern_id="n5_dewa_arimasen",
        pattern="〜ではありません",
        function="polite negative copula: is not",
        level_estimate="N5",
        openjlpt_key="〜ではありません",
        steps=(
            _StepMatcher(surface_in=frozenset({"で"})),
            _StepMatcher(surface_in=frozenset({"は"})),
            _StepMatcher(lemma_in=frozenset({"ある"})),
            _StepMatcher(lemma_in=frozenset({"ます"})),
            _StepMatcher(lemma_in=frozenset({"ぬ", "ん"})),
        ),
    ),
    # N4
    _GrammarRule(
        pattern_id="n4_te_shimau",
        pattern="〜てしまう",
        function="completion, unintentional action, or regret",
        level_estimate="N4",
        openjlpt_key="〜てしまう",
        steps=(_TE_PARTICLE, _StepMatcher(lemma_in=frozenset({"しまう"}))),
    ),
    _GrammarRule(
        pattern_id="n4_chau_colloquial",
        pattern="〜ちゃう / 〜じゃう (〜てしまう)",
        function="colloquial contraction of 〜てしまう (completion/regret)",
        level_estimate="N4",
        steps=(_StepMatcher(lemma_in=frozenset({"ちゃう", "じゃう"}), pos_prefixes=("助動詞", "動詞")),),
    ),
    _GrammarRule(
        pattern_id="n4_te_miru",
        pattern="〜てみる",
        function="attempt: try doing something",
        level_estimate="N4",
        openjlpt_key="〜てみる",
        steps=(_TE_PARTICLE, _StepMatcher(lemma_in=frozenset({"みる", "見る"}))),
    ),
    _GrammarRule(
        pattern_id="n4_te_oku",
        pattern="〜ておく",
        function="preparatory action: do in advance / leave as-is",
        level_estimate="N4",
        openjlpt_key="〜ておく",
        steps=(_TE_PARTICLE, _StepMatcher(lemma_in=frozenset({"おく", "置く"}))),
    ),
    _GrammarRule(
        pattern_id="n4_te_ageru",
        pattern="〜てあげる",
        function="do something for someone (outward benefit)",
        level_estimate="N4",
        openjlpt_key="〜てあげる",
        steps=(_TE_PARTICLE, _StepMatcher(lemma_in=frozenset({"あげる", "上げる"}))),
    ),
    _GrammarRule(
        pattern_id="n4_te_kureru",
        pattern="〜てくれる",
        function="someone does something for the speaker/in-group",
        level_estimate="N4",
        openjlpt_key="〜てくれる",
        steps=(_TE_PARTICLE, _StepMatcher(lemma_in=frozenset({"くれる", "呉れる"}))),
    ),
    _GrammarRule(
        pattern_id="n4_te_morau",
        pattern="〜てもらう",
        function="receive the favor of someone doing something",
        level_estimate="N4",
        openjlpt_key="〜てもらう",
        steps=(_TE_PARTICLE, _StepMatcher(lemma_in=frozenset({"もらう", "貰う"}))),
    ),
    _GrammarRule(
        pattern_id="n4_te_iku",
        pattern="〜ていく",
        function="go on doing / change continuing into the future",
        level_estimate="N4",
        openjlpt_key="〜ていく",
        steps=(_TE_PARTICLE, _StepMatcher(lemma_in=frozenset({"いく", "行く"}))),
    ),
    _GrammarRule(
        pattern_id="n4_te_kuru",
        pattern="〜てくる",
        function="come to be / action leading up to now",
        level_estimate="N4",
        openjlpt_key="〜てくる",
        steps=(_TE_PARTICLE, _StepMatcher(lemma_in=frozenset({"くる", "来る"}), pos_prefixes=("動詞",))),
        exclude_next=_StepMatcher(lemma_in=frozenset({"なさる", "くださる", "下さい"})),
    ),
    _GrammarRule(
        pattern_id="n4_tara_conditional",
        pattern="〜たら",
        function="conditional: if / when (after action or state completes)",
        level_estimate="N4",
        openjlpt_key="〜たら",
        steps=(
            _StepMatcher(pos_prefixes=("動詞", "形容詞", "助動詞")),
            _StepMatcher(
                surface_in=frozenset({"たら", "だら"}),
                lemma_in=frozenset({"た", "だ"}),
                pos_prefixes=("助動詞",),
            ),
        ),
    ),
    _GrammarRule(
        pattern_id="n4_koto_ni_suru",
        pattern="〜ことにする",
        function="decide to do",
        level_estimate="N4",
        openjlpt_key="〜ことにする",
        steps=(
            _StepMatcher(lemma_in=frozenset({"こと", "事"})),
            _StepMatcher(surface_in=frozenset({"に"})),
            _StepMatcher(lemma_in=frozenset({"する"})),
        ),
    ),
    _GrammarRule(
        pattern_id="n4_tsumori",
        pattern="〜つもり",
        function="intention / plan to do",
        level_estimate="N4",
        openjlpt_key="〜つもり",
        steps=(_StepMatcher(lemma_in=frozenset({"つもり", "積もり"})),),
    ),
    _GrammarRule(
        pattern_id="n4_ni_chigainai",
        pattern="〜に違いない",
        function="strong certainty: must be / no doubt",
        level_estimate="N4",
        openjlpt_key="〜に違いない",
        steps=(
            _StepMatcher(surface_in=frozenset({"に"})),
            _StepMatcher(lemma_in=frozenset({"違い"})),
            _StepMatcher(lemma_in=frozenset({"ない"})),
        ),
    ),
    _GrammarRule(
        pattern_id="n4_ni_kimatte_iru",
        pattern="〜に決まっている",
        function="certainty: bound to be / surely",
        level_estimate="N4",
        openjlpt_key="〜に決まっている",
        steps=(
            _StepMatcher(surface_in=frozenset({"に"})),
            _StepMatcher(lemma_in=frozenset({"決まる"})),
            _TE_PARTICLE,
            _StepMatcher(lemma_in=frozenset({"いる", "居る"})),
        ),
    ),
    _GrammarRule(
        pattern_id="n4_mitai",
        pattern="〜みたい",
        function="resemblance or conjecture: like / seems like (casual)",
        level_estimate="N4",
        openjlpt_key="〜みたい",
        steps=(_StepMatcher(lemma_in=frozenset({"みたいだ", "みたい"})),),
    ),
    _GrammarRule(
        pattern_id="n4_wake_niwa_ikanai",
        pattern="〜わけにはいかない",
        function="cannot afford to / circumstances do not allow",
        level_estimate="N4",
        openjlpt_key="〜わけにはいかない",
        steps=(
            _StepMatcher(lemma_in=frozenset({"わけ", "訳"})),
            _StepMatcher(surface_in=frozenset({"に"})),
            _StepMatcher(surface_in=frozenset({"は"})),
            _StepMatcher(lemma_in=frozenset({"いく", "行く"})),
            _StepMatcher(lemma_in=frozenset({"ない"})),
        ),
    ),
    # N3
    _GrammarRule(
        pattern_id="n3_rashii",
        pattern="〜らしい",
        function="hearsay or typicality: seems / I heard / typical of",
        level_estimate="N3",
        openjlpt_key="〜らしい",
        steps=(_StepMatcher(lemma_in=frozenset({"らしい"}), pos_prefixes=("助動詞", "接尾辞")),),
    ),
    _GrammarRule(
        pattern_id="n3_wake_ga_nai",
        pattern="〜わけがない",
        function="impossibility: there is no way that",
        level_estimate="N3",
        openjlpt_key="〜わけがない",
        steps=(
            _StepMatcher(lemma_in=frozenset({"わけ", "訳"})),
            _StepMatcher(surface_in=frozenset({"が"})),
            _StepMatcher(lemma_in=frozenset({"ない"})),
        ),
    ),
    _GrammarRule(
        pattern_id="n3_wake_dewa_nai",
        pattern="〜わけではない",
        function="partial negation: it does not mean that",
        level_estimate="N3",
        openjlpt_key="〜わけではない",
        steps=(
            _StepMatcher(lemma_in=frozenset({"わけ", "訳"})),
            _StepMatcher(surface_in=frozenset({"で"})),
            _StepMatcher(surface_in=frozenset({"は"})),
            _StepMatcher(lemma_in=frozenset({"ない"})),
        ),
    ),
    _GrammarRule(
        pattern_id="n3_you_ni_suru",
        pattern="〜ようにする",
        function="make an effort / make sure to",
        level_estimate="N3",
        openjlpt_key="〜ようにする",
        steps=(
            _StepMatcher(lemma_in=frozenset({"ようだ", "よう"})),
            _StepMatcher(surface_in=frozenset({"に"})),
            _StepMatcher(lemma_in=frozenset({"する"})),
        ),
    ),
    _GrammarRule(
        pattern_id="n3_you_ni_naru",
        pattern="〜ようになる",
        function="gradual change: come to / reach the point where",
        level_estimate="N3",
        openjlpt_key="〜ようになる",
        steps=(
            _StepMatcher(lemma_in=frozenset({"ようだ", "よう"})),
            _StepMatcher(surface_in=frozenset({"に"})),
            _StepMatcher(lemma_in=frozenset({"なる"})),
        ),
    ),
    _GrammarRule(
        pattern_id="n3_ni_tsuite",
        pattern="〜について",
        function="concerning / about / regarding",
        level_estimate="N3",
        openjlpt_key="〜について",
        steps=(
            _StepMatcher(surface_in=frozenset({"に"})),
            _StepMatcher(lemma_in=frozenset({"つく", "就く"})),
            _TE_PARTICLE,
        ),
    ),
    _GrammarRule(
        pattern_id="n3_ni_totte_taishite",
        pattern="〜に対して",
        function="toward / in contrast to / regarding",
        level_estimate="N3",
        openjlpt_key="〜に対して",
        steps=(
            _StepMatcher(surface_in=frozenset({"に"})),
            _StepMatcher(lemma_in=frozenset({"対する"})),
            _TE_PARTICLE,
        ),
    ),
    _GrammarRule(
        pattern_id="n3_ni_yoru_to",
        pattern="〜によると",
        function="attribution of source: according to",
        level_estimate="N3",
        openjlpt_key="〜によると",
        steps=(
            _StepMatcher(surface_in=frozenset({"に"})),
            _StepMatcher(lemma_in=frozenset({"よる", "因る", "依る"})),
            _StepMatcher(surface_in=frozenset({"と"})),
        ),
    ),
    _GrammarRule(
        pattern_id="n3_bakari_de_naku",
        pattern="〜ばかりでなく",
        function="not only ... but also",
        level_estimate="N3",
        openjlpt_key="〜ばかりでなく",
        steps=(
            _StepMatcher(lemma_in=frozenset({"ばかり"})),
            _StepMatcher(surface_in=frozenset({"で"})),
            _StepMatcher(lemma_in=frozenset({"ない"})),
        ),
    ),
    _GrammarRule(
        pattern_id="n3_koto_wa_nai",
        pattern="〜ことはない",
        function="there is no need to / never happens",
        level_estimate="N3",
        openjlpt_key="〜ことはない",
        steps=(
            _StepMatcher(lemma_in=frozenset({"こと", "事"})),
            _StepMatcher(surface_in=frozenset({"は"})),
            _StepMatcher(lemma_in=frozenset({"ない"})),
        ),
    ),
    # N2
    _GrammarRule(
        pattern_id="n2_kanenai",
        pattern="〜かねない",
        function="risk: might / could possibly (negative outcome)",
        level_estimate="N2",
        openjlpt_key="〜かねない",
        steps=(
            _StepMatcher(lemma_in=frozenset({"かねる"})),
            _StepMatcher(lemma_in=frozenset({"ない"})),
        ),
    ),
    _GrammarRule(
        pattern_id="n2_zuniwa_irarenai",
        pattern="〜ずにはいられない",
        function="irresistible impulse: cannot help but",
        level_estimate="N2",
        openjlpt_key="〜ずにはいられない",
        steps=(
            _StepMatcher(surface_in=frozenset({"ず"})),
            _StepMatcher(surface_in=frozenset({"に"})),
            _StepMatcher(surface_in=frozenset({"は"})),
            _StepMatcher(lemma_in=frozenset({"いる", "いられる"})),
        ),
    ),
    _GrammarRule(
        pattern_id="n2_ni_watatte",
        pattern="〜にわたって",
        function="spanning / throughout (time or extent)",
        level_estimate="N2",
        openjlpt_key="〜にわたって",
        steps=(
            _StepMatcher(surface_in=frozenset({"に"})),
            _StepMatcher(lemma_in=frozenset({"わたる", "渡る", "亘る"})),
            _TE_PARTICLE,
        ),
    ),
    _GrammarRule(
        pattern_id="n2_ni_sotte",
        pattern="〜に沿って",
        function="along / in line with / following",
        level_estimate="N2",
        openjlpt_key="〜に沿って",
        steps=(
            _StepMatcher(surface_in=frozenset({"に"})),
            _StepMatcher(lemma_in=frozenset({"そう", "沿う"})),
            _TE_PARTICLE,
        ),
    ),
    _GrammarRule(
        pattern_id="n2_ni_oujite",
        pattern="〜に応じて",
        function="according to / depending on",
        level_estimate="N2",
        openjlpt_key="〜に応じて",
        steps=(
            _StepMatcher(surface_in=frozenset({"に"})),
            _StepMatcher(lemma_in=frozenset({"応じる", "応ずる"})),
            _TE_PARTICLE,
        ),
    ),
    _GrammarRule(
        pattern_id="n2_ni_kuwaete",
        pattern="〜に加えて",
        function="in addition to",
        level_estimate="N2",
        openjlpt_key="〜に加えて",
        steps=(
            _StepMatcher(surface_in=frozenset({"に"})),
            _StepMatcher(lemma_in=frozenset({"加える"})),
            _TE_PARTICLE,
        ),
    ),
    _GrammarRule(
        pattern_id="n2_ni_motozuite",
        pattern="〜に基づいて",
        function="based on / in accordance with",
        level_estimate="N2",
        openjlpt_key="〜に基づいて",
        steps=(
            _StepMatcher(surface_in=frozenset({"に"})),
            _StepMatcher(lemma_in=frozenset({"基づく", "もとづく"})),
            _TE_PARTICLE,
        ),
    ),
    _GrammarRule(
        pattern_id="n2_ni_tomonatte",
        pattern="〜に伴って",
        function="accompanied by / along with",
        level_estimate="N2",
        openjlpt_key="〜に伴って",
        steps=(
            _StepMatcher(surface_in=frozenset({"に"})),
            _StepMatcher(lemma_in=frozenset({"伴う", "ともなう"})),
            _TE_PARTICLE,
        ),
    ),
    _GrammarRule(
        pattern_id="n2_ni_hanshite",
        pattern="〜に反して",
        function="contrary to / against",
        level_estimate="N2",
        openjlpt_key="〜に反して",
        steps=(
            _StepMatcher(surface_in=frozenset({"に"})),
            _StepMatcher(lemma_in=frozenset({"反する"})),
            _TE_PARTICLE,
        ),
    ),
    _GrammarRule(
        pattern_id="n2_wo_tsujite",
        pattern="〜を通じて",
        function="through / by means of / throughout",
        level_estimate="N2",
        openjlpt_key="〜を通じて",
        steps=(
            _StepMatcher(surface_in=frozenset({"を"})),
            _StepMatcher(lemma_in=frozenset({"通じる", "通ずる"})),
            _TE_PARTICLE,
        ),
    ),
    # N1
    _GrammarRule(
        pattern_id="n1_te_yamanai",
        pattern="〜てやまない",
        function="cannot stop doing / earnestly hope (formal)",
        level_estimate="N1",
        openjlpt_key="〜てやまない",
        steps=(
            _TE_PARTICLE,
            _StepMatcher(lemma_in=frozenset({"やむ", "止む"})),
            _StepMatcher(lemma_in=frozenset({"ない"})),
        ),
    ),
    _GrammarRule(
        pattern_id="n1_darake",
        pattern="〜だらけ",
        function="covered with / full of (often negative nuance)",
        level_estimate="N1",
        openjlpt_key="〜だらけ",
        steps=(_StepMatcher(lemma_in=frozenset({"だらけ"})),),
    ),
    _GrammarRule(
        pattern_id="n1_gachi",
        pattern="〜がち",
        function="tend to / prone to",
        level_estimate="N1",
        openjlpt_key="〜がち",
        steps=(_StepMatcher(lemma_in=frozenset({"がち"})),),
    ),
    _GrammarRule(
        pattern_id="n1_sura",
        pattern="〜すら",
        function="even / not even (emphatic)",
        level_estimate="N1",
        openjlpt_key="〜すら",
        steps=(_StepMatcher(lemma_in=frozenset({"すら"}), pos_prefixes=("助詞",)),),
    ),
    _GrammarRule(
        pattern_id="n1_naradewa",
        pattern="〜ならでは",
        function="unique to / only possible for",
        level_estimate="N1",
        openjlpt_key="〜ならでは",
        steps=(
            _StepMatcher(surface_in=frozenset({"なら"})),
            _StepMatcher(surface_in=frozenset({"で"})),
            _StepMatcher(surface_in=frozenset({"は"})),
        ),
    ),
)


class GrammarPatternDetector:
    """Matches curated + OpenJLPT grammar rules on tokenized utterances."""

    def __init__(self, jlpt_service: JLPTService | None = None) -> None:
        self._openjlpt_by_pattern: dict[str, tuple[str, str]] = {}
        if jlpt_service is not None:
            for entry in jlpt_service.grammar_entries:
                self._openjlpt_by_pattern[entry.pattern] = (entry.level, entry.meaning)

    def detect(
        self, utterance_text: str, tokens: list[UtteranceTokenInput]
    ) -> list[GrammarMatch]:
        if not utterance_text or not tokens:
            return []

        matches: list[GrammarMatch] = []
        seen_spans: set[tuple[str, int, int]] = set()

        for rule in _CURATED_RULES:
            step_count = len(rule.steps)
            if step_count == 0 or len(tokens) < step_count:
                continue

            level = rule.level_estimate
            function = rule.function
            if rule.openjlpt_key and rule.openjlpt_key in self._openjlpt_by_pattern:
                oj_level, oj_meaning = self._openjlpt_by_pattern[rule.openjlpt_key]
                level = oj_level or level
                function = oj_meaning or function

            for idx in range(len(tokens) - step_count + 1):
                window = tokens[idx : idx + step_count]
                if not all(
                    matcher.matches(tok) for matcher, tok in zip(rule.steps, window, strict=True)
                ):
                    continue
                if rule.exclude_next is not None and (idx + step_count) < len(tokens):
                    if rule.exclude_next.matches(tokens[idx + step_count]):
                        continue

                start_u16 = window[0].utterance_start_utf16
                end_u16 = window[-1].utterance_end_utf16
                if start_u16 >= end_u16:
                    continue

                try:
                    matched_text = slice_utf16(utterance_text, start_u16, end_u16)
                except ValueError:
                    continue

                dedupe_key = (rule.pattern_id, start_u16, end_u16)
                if dedupe_key in seen_spans:
                    continue
                seen_spans.add(dedupe_key)

                matches.append(
                    GrammarMatch(
                        pattern_id=rule.pattern_id,
                        pattern=rule.pattern,
                        matched_text=matched_text,
                        function=function,
                        level_estimate=level,
                        confidence="low",
                        utterance_start_utf16=start_u16,
                        utterance_end_utf16=end_u16,
                    )
                )

        matches.sort(key=lambda m: (m.utterance_start_utf16, m.utterance_end_utf16, m.pattern_id))
        return matches


@lru_cache(maxsize=4)
def _cached_grammar_detector(jlpt_dir_key: str) -> GrammarPatternDetector:
    from app.services.jlpt import get_jlpt_service
    from pathlib import Path

    jlpt_svc = get_jlpt_service(Path(jlpt_dir_key))
    return GrammarPatternDetector(jlpt_service=jlpt_svc)


def get_grammar_detector(jlpt_service: JLPTService | None = None) -> GrammarPatternDetector:
    if jlpt_service is not None:
        return _cached_grammar_detector(str(jlpt_service.jlpt_json_dir.resolve()))
    return GrammarPatternDetector(jlpt_service=None)
