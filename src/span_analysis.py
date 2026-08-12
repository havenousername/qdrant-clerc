"""Stage-1 diagnostic for the fuzzy span matcher.

Does contiguous span overlap separate gold from hard negatives? For each
query, the gold passage is ranked among the query's own mined hard negatives
by fuzzy span score: shared contiguous word runs (>= `min_block` tokens,
found with difflib on normalized tokens) between the query's focal window —
the tokens around the REDACTED citation slot — and the candidate. Three
position variants are scored from the same blocks: `full` counts every
block, `center` weights blocks by triangular distance from the candidate's
center (sibling-chunk tie-breaker), `middle` counts only blocks whose center
falls in the middle half of the candidate.
"""

import logging
from difflib import SequenceMatcher

import numpy as np
from pydantic import BaseModel
from tqdm.auto import tqdm

from src.dataset import ClercSplit
from src.ngram_analysis import _QUOTE_CHARS, tokenize

logger = logging.getLogger(__name__)

_MARKER = "redacted"
# tokenize() output is [a-z0-9§.-]+ only, so this can never match a token
_SEGMENT_SENTINEL = "⟂"

VARIANTS = ("full", "center", "middle")


def norm_tokens(text: str) -> list[str]:
    """Lowercased word tokens with hyphens collapsed (non-breaching == nonbreaching)."""
    return [t.replace("-", "") for t in tokenize(text)]


def focal_window(query_tokens: list[str], radius: int) -> list[str]:
    """Tokens within `radius` of each REDACTED marker, sentinel-separated.

    Overlapping windows merge; disjoint ones are joined with a sentinel token
    so difflib cannot form a block across segment boundaries. Queries without
    a marker fall back to the full token list.
    """
    hits = [i for i, t in enumerate(query_tokens) if t == _MARKER]
    if not hits:
        return query_tokens
    spans: list[list[int]] = []
    for i in hits:
        lo, hi = max(0, i - radius), min(len(query_tokens), i + radius + 1)
        if spans and lo <= spans[-1][1]:
            spans[-1][1] = hi
        else:
            spans.append([lo, hi])
    window: list[str] = []
    for lo, hi in spans:
        if window:
            window.append(_SEGMENT_SENTINEL)
        window.extend(query_tokens[lo:hi])
    return window


def span_scores(
    matcher: SequenceMatcher,
    candidate_tokens: list[str],
    min_block: int,
) -> dict[str, float]:
    """One score per variant from the qualifying matching blocks.

    `matcher` must already hold the focal window as seq2; the candidate is
    set as seq1 here, so block `a`-offsets index into the candidate.
    """
    matcher.set_seq1(candidate_tokens)
    scores = dict.fromkeys(VARIANTS, 0.0)
    length = len(candidate_tokens)
    for block in matcher.get_matching_blocks():
        if block.size < min_block:
            continue
        rel = (block.a + block.size / 2) / length
        scores["full"] += block.size
        scores["center"] += block.size * (1 - abs(2 * rel - 1))
        if 0.25 <= rel <= 0.75:
            scores["middle"] += block.size
    return scores


class SpanVariantStats(BaseModel):
    """Gold-vs-negatives ranking quality for one position variant."""

    mean_relative_rank: float
    gold_top_k_pct: dict[int, float]
    gold_zero_span_pct: float
    quoted_mean_relative_rank: float
    unquoted_mean_relative_rank: float
    quoted_top1_pct: float
    unquoted_top1_pct: float


class SpanSignalStats(BaseModel):
    """Does fuzzy span overlap separate gold from hard negatives?

    `mean_relative_rank` is 0 when gold always wins, 0.5 for a random
    signal; `gold_top_k_pct` is the headroom a span reranker could exploit.
    The quoted/unquoted split uses the quotation-mark proxy for direct
    citations — the span bet predicts the signal concentrates there.
    """

    num_queries: int
    queries_with_marker: int
    quoted_pct: float
    median_pool_size: int
    random_top1_pct: float
    variants: dict[str, SpanVariantStats]

    def __str__(self) -> str:
        marker_pct = self.queries_with_marker / self.num_queries
        lines = [
            f"Span signal ({self.num_queries:,} queries, "
            f"gold ranked among own hard negatives):",
            f"  Queries with REDACTED marker: "
            f"{self.queries_with_marker:,} ({marker_pct:.1%})",
            f"  Quoted queries (proxy):       {self.quoted_pct:.1%}",
            f"  Median pool size (gold+negs): {self.median_pool_size}",
            f"  Random top-1 baseline:        {self.random_top1_pct:.1%}",
        ]
        for name, v in self.variants.items():
            lines.append(f"  [{name}]")
            lines.append(
                f"    Mean relative rank of gold: {v.mean_relative_rank:.3f} "
                f"(random = 0.500)"
            )
            for k, pct in sorted(v.gold_top_k_pct.items()):
                lines.append(f"    Gold in top-{k} by span:      {pct:.1%}")
            lines.append(f"    Gold w/ zero span score:    {v.gold_zero_span_pct:.1%}")
            lines.append(
                f"    Quoted vs unquoted:         rank "
                f"{v.quoted_mean_relative_rank:.3f} / "
                f"{v.unquoted_mean_relative_rank:.3f}, top-1 "
                f"{v.quoted_top1_pct:.1%} / {v.unquoted_top1_pct:.1%}"
            )
        return "\n".join(lines)


def analyze_span_signal(
    data: ClercSplit,
    window_radius: int = 60,
    min_block: int = 8,
    top_ks: tuple[int, ...] = (1, 3, 5),
) -> SpanSignalStats:
    """Rank each gold passage among its query's hard negatives by span score.

    Ties get mean rank so a constant score cannot fake a good rank (with
    min_block=8 most negatives score 0, so tie handling decides everything).
    """
    corpus_tokens = {
        pid: norm_tokens(doc.text)
        for pid, doc in tqdm(data.corpus.items(), desc="tokenize corpus")
    }

    ranks: dict[str, list[float]] = {v: [] for v in VARIANTS}
    gold_zero: dict[str, int] = dict.fromkeys(VARIANTS, 0)
    quoted_flags: list[bool] = []
    pool_sizes: list[int] = []
    queries_with_marker = 0

    for qid, gold_pids in tqdm(data.qrels.items(), desc="span-rank"):
        negative_pids = data.negatives.get(qid, set())
        if not negative_pids:
            continue
        query_text = data.queries[qid].query
        query_tokens = norm_tokens(query_text)
        if _MARKER in query_tokens:
            queries_with_marker += 1
        window = focal_window(query_tokens, window_radius)

        matcher = SequenceMatcher(None, autojunk=False)
        matcher.set_seq2(window)

        candidates = [*gold_pids, *negative_pids]
        pool_sizes.append(len(candidates))
        quoted_flags.append(any(c in query_text for c in _QUOTE_CHARS))

        scores = {
            pid: span_scores(matcher, corpus_tokens[pid], min_block)
            for pid in candidates
        }
        for variant in VARIANTS:
            gold_best = max(scores[pid][variant] for pid in gold_pids)
            if gold_best == 0:
                gold_zero[variant] += 1
            better = sum(1 for pid in candidates if scores[pid][variant] > gold_best)
            tied = (
                sum(1 for pid in candidates if scores[pid][variant] == gold_best) - 1
            )
            ranks[variant].append(better + 1 + tied / 2)

    pools = np.asarray(pool_sizes)
    quoted = np.asarray(quoted_flags)
    n = len(pools)

    variants: dict[str, SpanVariantStats] = {}
    for variant in VARIANTS:
        rel = np.asarray(ranks[variant]) / pools
        top1 = np.asarray(ranks[variant]) <= 1
        variants[variant] = SpanVariantStats(
            mean_relative_rank=float(rel.mean()),
            gold_top_k_pct={
                k: float((np.asarray(ranks[variant]) <= k).mean()) for k in top_ks
            },
            gold_zero_span_pct=gold_zero[variant] / n,
            quoted_mean_relative_rank=float(rel[quoted].mean()),
            unquoted_mean_relative_rank=float(rel[~quoted].mean()),
            quoted_top1_pct=float(top1[quoted].mean()),
            unquoted_top1_pct=float(top1[~quoted].mean()),
        )

    return SpanSignalStats(
        num_queries=n,
        queries_with_marker=queries_with_marker,
        quoted_pct=float(quoted.mean()),
        median_pool_size=int(np.median(pools)),
        random_top1_pct=float((1 / pools).mean()),
        variants=variants,
    )


def demo() -> None:
    """Self-check: a 10-token shared run must beat vocabulary-only overlap."""
    window = norm_tokens(
        'the non-breaching party is required to "take such steps as are '
        'reasonable to reduce its losses" following the breach'
    )
    gold = norm_tokens(
        "we have long held that the nonbreaching party is required to take "
        "such steps as are reasonable to reduce its losses and may not "
        "recover for losses it could have avoided"
    )
    negative = norm_tokens(
        "the duty to mitigate requires reasonable steps and the breaching "
        "party bears the burden regarding losses reduction after breach"
    )
    matcher = SequenceMatcher(None, autojunk=False)
    matcher.set_seq2(window)
    gold_scores = span_scores(matcher, gold, min_block=8)
    negative_scores = span_scores(matcher, negative, min_block=8)
    assert gold_scores["full"] >= 10, gold_scores
    assert negative_scores["full"] == 0, negative_scores
    assert 0 < gold_scores["center"] <= gold_scores["full"]

    assert focal_window(["a", "b", _MARKER, "c", "d"], radius=1) == ["b", _MARKER, "c"]
    merged = focal_window(["a", _MARKER, "b", _MARKER, "c"], radius=1)
    assert _SEGMENT_SENTINEL not in merged
    print("demo ok")


if __name__ == "__main__":
    demo()
