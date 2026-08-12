"""Stage-1 diagnostic for the temporal-precedence (date) booster.

A cited case is decided no later than the opinion citing it. True decision
dates are absent from the corpus, so both sides use a proxy lower bound:
the max year appearing in parenthesized citations of the text. A candidate
whose proxy year exceeds the query's cites material the citing opinion could
not have known only if the proxy gap is real — so the diagnostic measures,
per demotion margin, how often gold violates the constraint (false-demotion
risk from proxy noise) versus how often hard negatives do (the headroom a
demotion reranker could exploit).
"""

import logging
import re

import numpy as np
from pydantic import BaseModel
from tqdm.auto import tqdm

from src.dataset import ClercSplit

logger = logging.getLogger(__name__)

# court parentheticals end with the year: "(1973)", "(9th Cir.2003)", "(D. Mass. 1995)"
_YEAR = re.compile(r"(?<!\d)(\d{4})\)")
YEAR_MIN = 1650
YEAR_MAX = 2021


def max_cite_year(text: str) -> int:
    """Max plausible citation year in `text`; 0 when none is found."""
    return max(
        (int(y) for y in _YEAR.findall(text) if YEAR_MIN <= int(y) <= YEAR_MAX),
        default=0,
    )


class DateMarginStats(BaseModel):
    """Violation rates at one demotion margin (candidate_year > query_year + margin)."""

    gold_violation_pct: float
    negative_violation_pct: float
    actionable_pct: float
    """Queries where gold is safe AND at least one negative violates —
    the only slice where demotion can help without any risk of hurting."""


class DateSignalStats(BaseModel):
    """Risk/headroom table for a date-demotion reranker.

    `gold_violation_pct` is the poison rate: every violating gold would be
    demoted out of reach. `negative_violation_pct` is the mean fraction of a
    query's hard negatives a demotion would push below gold.
    """

    num_queries: int
    query_year_pct: float
    candidate_year_pct: float
    margins: dict[int, DateMarginStats]

    def __str__(self) -> str:
        lines = [
            f"Date signal ({self.num_queries:,} queries, "
            f"proxy = max cited year in text):",
            f"  Queries with a year:    {self.query_year_pct:.1%}",
            f"  Candidates with a year: {self.candidate_year_pct:.1%}",
            f"  {'margin':>6} {'gold viol (risk)':>17} "
            f"{'neg viol (headroom)':>20} {'actionable':>11}",
        ]
        for margin, m in sorted(self.margins.items()):
            lines.append(
                f"  {margin:>6} {m.gold_violation_pct:>16.1%} "
                f"{m.negative_violation_pct:>19.1%} {m.actionable_pct:>10.1%}"
            )
        return "\n".join(lines)


def analyze_date_signal(
    data: ClercSplit,
    margins: tuple[int, ...] = (0, 1, 2, 5),
) -> DateSignalStats:
    """Measure gold vs hard-negative violation rates of temporal precedence.

    A candidate with no extractable year (year 0) never violates — a
    demotion reranker must leave undated candidates untouched, and the
    diagnostic mirrors that.
    """
    candidate_years = {
        pid: max_cite_year(doc.text)
        for pid, doc in tqdm(data.corpus.items(), desc="candidate years")
    }

    gold_violations: dict[int, list[bool]] = {m: [] for m in margins}
    negative_rates: dict[int, list[float]] = {m: [] for m in margins}
    actionable: dict[int, list[bool]] = {m: [] for m in margins}
    query_has_year: list[bool] = []

    for qid, gold_pids in tqdm(data.qrels.items(), desc="date-check"):
        negative_pids = data.negatives.get(qid, set())
        if not negative_pids:
            continue
        query_year = max_cite_year(data.queries[qid].query)
        query_has_year.append(query_year > 0)
        if query_year == 0:
            continue

        for margin in margins:
            cutoff = query_year + margin
            gold_bad = all(
                0 < candidate_years[pid] and candidate_years[pid] > cutoff
                for pid in gold_pids
            )
            neg_bad = [
                candidate_years[pid] > cutoff and candidate_years[pid] > 0
                for pid in negative_pids
            ]
            gold_violations[margin].append(gold_bad)
            negative_rates[margin].append(float(np.mean(neg_bad)))
            actionable[margin].append(not gold_bad and any(neg_bad))

    return DateSignalStats(
        num_queries=len(query_has_year),
        query_year_pct=float(np.mean(query_has_year)),
        candidate_year_pct=float(
            np.mean([y > 0 for y in candidate_years.values()])
        ),
        margins={
            m: DateMarginStats(
                gold_violation_pct=float(np.mean(gold_violations[m])),
                negative_violation_pct=float(np.mean(negative_rates[m])),
                actionable_pct=float(np.mean(actionable[m])),
            )
            for m in margins
        },
    )


def demo() -> None:
    """Self-check: extraction and the violation predicate."""
    assert max_cite_year("See Roe v. Wade, 410 U.S. 113 (1973); id. (1995).") == 1995
    assert max_cite_year("no years here (12) (99999)") == 0
    assert max_cite_year("(9th Cir.2003) and (2d Cir. 1988)") == 2003
    print("demo ok")


if __name__ == "__main__":
    demo()
