"""Formula-based rerankers for `FormulaGroupedSearcher`.

Each `Reranker` produces the top-level Qdrant query that runs over the
searcher's fused prefetches — either a baseline `FusionQuery` or a
`FormulaQuery` that adds payload-driven boost terms to the fused `$score`.
Concrete `BoostReranker`s compose additively via `CombinedReranker`.
"""

import re
from abc import ABC, abstractmethod

from pydantic import BaseModel, SerializeAsAny
from qdrant_client.models import (
    Expression,
    FieldCondition,
    FormulaQuery,
    Fusion,
    FusionQuery,
    MatchValue,
    MultExpression,
    Range,
    SumExpression,
)

from src.date_analysis import max_cite_year

_REPORTER_RE = re.compile(
    r"\d+\s+(?:U\.S\.|S\.\s?Ct\.|F\.(?:2d|3d)?|F\.\s?Supp\.(?:\s?2d)?"
    r"|Stat\.|L\.\s?Ed\.(?:\s?2d)?|B\.R\.|A\.(?:2d)?|P\.(?:2d|3d)?"
    r"|N\.E\.(?:2d)?|N\.W\.(?:2d)?|S\.E\.(?:2d)?|S\.W\.(?:2d|3d)?|So\.(?:2d)?)\s+\d+"
)
_TRAILING_PAGE_RE = re.compile(r"^(.*?)(\d+)$")
_INTERNAL_WS_RE = re.compile(r"\s+")


def _normalize_citation(raw: str) -> str:
    """Collapse the reporter's internal whitespace to match the payload's compact form.

    Payload stores `"116 S.Ct. 2035"`, `"135 L.Ed.2d 392"` — reporter token
    has no internal whitespace, volume and page hug it with single spaces.
    The extraction regex allows `\\s?` after reporter periods so captures
    may contain extra spaces (`"116 S. Ct. 2035"`); without normalization
    a `MatchValue` against the payload would silently miss.
    """
    parts = raw.split(maxsplit=1)
    if len(parts) < 2:
        return raw
    vol, rest = parts
    m = _TRAILING_PAGE_RE.match(rest)
    if m is None:
        return raw
    reporter, page = m.group(1).strip(), m.group(2)
    return f"{vol} {_INTERNAL_WS_RE.sub('', reporter)} {page}"


def _extract_reporter_citations(text: str) -> list[str]:
    """Reporter-style case citations in `text`, deduped and normalized to payload form."""
    seen: set[str] = set()
    out: list[str] = []
    for m in _REPORTER_RE.finditer(text):
        cite = _normalize_citation(m.group(0))
        if cite not in seen:
            seen.add(cite)
            out.append(cite)
    return out


class Reranker(BaseModel, ABC):
    """Top-level Qdrant query builder for `FormulaGroupedSearcher`.

    `build(query)` returns the top-level scoring stage that runs over the
    searcher's fused prefetches — a `FusionQuery` for baseline rank fusion
    or a `FormulaQuery` that adds payload-driven boosts.
    """

    @abstractmethod
    def build(self, query: str) -> FormulaQuery | FusionQuery: ...


class RRFReranker(Reranker):
    """Baseline reciprocal-rank fusion — parity with `GroupedHybridSearcher`."""

    def build(self, query: str) -> FusionQuery:
        return FusionQuery(fusion=Fusion.RRF)


class BoostReranker(Reranker, ABC):
    """Adds payload-driven boost terms to the fused `$score` inside a `SumExpression`.

    Subclasses implement `boost_terms(query)` — the additive expressions
    applied per candidate. When `boost_terms` is empty (no signal
    extractable from the given query), `build` falls back to
    `FusionQuery(RRF)` so the result matches the baseline for that query
    instead of leaving `$score` under an ambiguous top-level formula.
    `CombinedReranker` composes subclasses by concatenating their terms.
    """

    @abstractmethod
    def boost_terms(self, query: str) -> list[Expression]: ...

    def build(self, query: str) -> FormulaQuery | FusionQuery:
        terms = self.boost_terms(query)
        if not terms:
            return FusionQuery(fusion=Fusion.RRF)
        return FormulaQuery(formula=SumExpression(sum=["$score", *terms]))


class DateDemotionReranker(BoostReranker):
    """Server-side temporal-precedence demotion via the `max_cite_year` payload.

    Mirrors `rerank.DateDemotionStrategy`: candidates whose indexed
    `max_cite_year` exceeds the query's proxy year by more than `margin` get
    `-weight` added to the fused `$score`. RRF scores sit around 0.03, so
    the default weight sinks violators below every non-violator while each
    block keeps its relative order. Candidates without the payload field
    never match the Range condition; a query without an extractable year
    yields no terms and falls back to plain RRF (`BoostReranker` contract).
    """

    weight: float = 1.0
    margin: int = 0
    year_field: str = "max_cite_year"

    def boost_terms(self, query: str) -> list[Expression]:
        query_year = max_cite_year(query)
        if query_year == 0:
            return []
        return [
            MultExpression(
                mult=[
                    -self.weight,
                    FieldCondition(
                        key=self.year_field,
                        range=Range(gt=query_year + self.margin),
                    ),
                ]
            )
        ]


class CitationOverlapReranker(BoostReranker):
    """Boost candidates whose `citations` payload contains any citation from the query.

    For every reporter-style citation extracted from the query (`"116 S.Ct.
    2035"`, `"122 F.3d 1297"`, ...) each candidate receives `weight` added
    to `$score` per matching entry in its `citations` payload — so boost
    scales with overlap count. Sign of `weight` is empirical: positive to
    favor candidates that share cited precedents (co-doctrine signal);
    negative to de-boost flanking-cite echoes (query citations are known
    non-targets per the CLERC domain notes in `src/sid.py`).
    """

    weight: float = 0.5
    citations_field: str = "citations"

    def boost_terms(self, query: str) -> list[Expression]:
        return [
            MultExpression(
                mult=[
                    self.weight,
                    FieldCondition(
                        key=self.citations_field,
                        match=MatchValue(value=cite),
                    ),
                ]
            )
            for cite in _extract_reporter_citations(query)
        ]


class CombinedReranker(BoostReranker):
    """Additive combination of `BoostReranker`s — all terms sum into one formula."""

    rerankers: list[SerializeAsAny[BoostReranker]]

    def boost_terms(self, query: str) -> list[Expression]:
        return [t for r in self.rerankers for t in r.boost_terms(query)]
