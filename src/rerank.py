import hashlib
import json
import logging
import os
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Sequence
from difflib import SequenceMatcher
from typing import Any, ClassVar

import httpx
import numpy as np
from fastembed import LateInteractionTextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient, models

from src.boost_rerankers import _extract_reporter_citations
from src.dataset import Document
from src.date_analysis import max_cite_year
from src.doc_mapping import build_did_to_pids
from src.encoder import post_with_retry
from src.ngram_analysis import NgramStats, ngrams, tokenize
from src.search import Searcher, SearchHit, dedupe_by_document
from src.span_analysis import focal_window, norm_tokens, span_scores

logger = logging.getLogger(__name__)


class RerankStrategy(ABC):
    """Pluggable scoring for reordering candidate hits.

    A strategy re-scores hits *given* a query; it does not retrieve them.
    Concrete strategies plug into `Reranker` — cross-encoder now; late-interaction
    (ColBERT), listwise LLM, and learned-fusion variants slot in the same way.
    """

    name: ClassVar[str]

    @abstractmethod
    def rerank(self, query: str, hits: list[SearchHit]) -> list[SearchHit]:
        """Return hits re-scored and reordered. Does not truncate."""

    def fingerprint(self) -> dict[str, Any]:
        """Identity of every configuration choice that shapes scoring.

        Default: class name plus all public scalar attributes. Strategies
        whose identity lives in private or non-scalar state (stats objects,
        wrapped scorers) must override.
        """
        params = {
            k: v
            for k, v in vars(self).items()
            if not k.startswith("_") and isinstance(v, (str, int, float, bool))
        }
        return {"class": type(self).__name__, **params}


class CrossEncoderStrategy(RerankStrategy):
    """Full query-document attention scoring via sentence-transformers CrossEncoder.

    One forward pass per (query, hit) pair. Higher precision than any bi-encoder,
    quadratic in candidate count — appropriate for top-K rescoring on small pools
    (≤ 200 candidates). Default checkpoint balances quality and Mac throughput.
    """

    name: ClassVar[str] = "CrossEncoder"
    DEFAULT_MODEL: ClassVar[str] = "Xenova/ms-marco-MiniLM-L-6-v2"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        device: str | None = None,
        batch_size: int = 64,
    ) -> None:
        self.model_id = model_id
        self.batch_size = batch_size
        self._model = TextCrossEncoder(model_id, device=device)

    def rerank(self, query: str, hits: list[SearchHit]) -> list[SearchHit]:
        if not hits:
            return []
        pairs = [(query, h.text) for h in hits]
        scores = self._model.rerank_pairs(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        rescored = [
            hit.model_copy(update={"score": float(s)})
            for hit, s in zip(hits, scores, strict=True)
        ]
        rescored.sort(key=lambda h: h.score, reverse=True)
        return rescored


def _maxsim(q_matrix: np.ndarray, d_matrix: np.ndarray) -> float:
    """ColBERT MaxSim: sum over query tokens of max cosine to any doc token.

    Assumes both matrices are L2-normalized (fastembed's ColBERT models
    produce normalized token vectors), so dot product equals cosine similarity.
    """
    sim = q_matrix @ d_matrix.T
    return float(sim.max(axis=1).sum())


class LateInteractionStrategy(RerankStrategy):
    """Local MaxSim reranking with a late-interaction (ColBERT-style) model.

    Encodes the query and each hit's text into per-token vector matrices and
    scores by ColBERT MaxSim. Heavier than a bi-encoder per candidate but
    cheaper than a cross-encoder — appropriate for K ≤ 200. Best when the
    win depends on token-level matching (citations, named entities). Prefer
    `QdrantLateInteractionStrategy` when the ColBERT slot is already indexed
    on the collection — same scoring, no local doc re-embedding.
    """

    name: ClassVar[str] = "LateInteraction"
    DEFAULT_MODEL: ClassVar[str] = "answerdotai/answerai-colbert-small-v1"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        providers: list[str] | None = None,
        batch_size: int = 32,
    ) -> None:
        self.model_id = model_id
        self.batch_size = batch_size
        self._model = LateInteractionTextEmbedding(model_id, providers=providers)

    def rerank(self, query: str, hits: list[SearchHit]) -> list[SearchHit]:
        if not hits:
            return []
        q_matrix = np.asarray(
            next(iter(self._model.query_embed(query))), dtype=np.float32
        )
        doc_matrices = self._model.embed(
            [h.text for h in hits], batch_size=self.batch_size
        )
        rescored = [
            hit.model_copy(
                update={"score": _maxsim(q_matrix, np.asarray(dm, dtype=np.float32))}
            )
            for hit, dm in zip(hits, doc_matrices, strict=True)
        ]
        rescored.sort(key=lambda h: h.score, reverse=True)
        return rescored


class QdrantLateInteractionStrategy(RerankStrategy):
    """Server-side MaxSim reranking via Qdrant Query API filtered to candidates.

    Reuses the collection's pre-indexed late-interaction vectors and Qdrant's
    server-side MaxSim — no local doc re-embedding. The query is embedded
    server-side when the client has cloud inference enabled (sent as
    `models.Document(text=..., model=model_id)`); otherwise it's embedded
    locally with fastembed and sent as a matrix. Preferred over the local
    `LateInteractionStrategy` when the ColBERT slot is already indexed.
    """

    name: ClassVar[str] = "QdrantLateInteraction"

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        vector_name: str,
        model_id: str,
        providers: list[str] | None = None,
    ) -> None:
        self.client = client
        self.collection_name = collection_name
        self.vector_name = vector_name
        self.model_id = model_id
        self.cloud_inference = client.cloud_inference
        self._local_model: LateInteractionTextEmbedding | None = None
        if not self.cloud_inference:
            self._local_model = LateInteractionTextEmbedding(
                model_id, providers=providers
            )

    def rerank(self, query: str, hits: list[SearchHit]) -> list[SearchHit]:
        if not hits:
            return []
        result = self.client.query_points(
            collection_name=self.collection_name,
            query=self._query_value(query),
            using=self.vector_name,
            query_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="doc_id",
                        match=models.MatchAny(any=[h.doc_id for h in hits]),
                    )
                ]
            ),
            limit=len(hits),
            with_payload=True,
        )
        by_id: dict[str, SearchHit] = {h.doc_id: h for h in hits}
        rescored: list[SearchHit] = []
        for point in result.points:
            payload = point.payload or {}
            doc_id = str(payload.get("doc_id", point.id))
            original = by_id.get(doc_id)
            if original is None:
                continue
            rescored.append(original.model_copy(update={"score": point.score}))
        seen = {h.doc_id for h in rescored}
        rescored.extend(h for h in hits if h.doc_id not in seen)
        return rescored

    def _query_value(self, query: str) -> Any:
        if self.cloud_inference:
            return models.Document(text=query, model=self.model_id)
        assert self._local_model is not None
        matrix = np.asarray(
            next(iter(self._local_model.query_embed(query))), dtype=np.float32
        )
        return matrix.tolist()


class NgramBM25Strategy(RerankStrategy):
    """Lexical contiguity reranking: BM25 over word n-grams (default bigrams).

    Scores candidates by exact n-gram overlap with the query using
    corpus-level IDF statistics (`NgramStats`). Pure Python, no model, no
    index — targets the signal that identifies CLERC gold passages: verbatim
    spans copied from the cited case. Validated by the gold-vs-hard-negatives
    diagnostic (`analyze_ngram_signal`) before this implementation existed.
    """

    name: ClassVar[str] = "NgramBM25"

    def __init__(self, stats: NgramStats) -> None:
        self._stats = stats

    def fingerprint(self) -> dict[str, Any]:
        return {"class": type(self).__name__, "stats": self._stats.fingerprint()}

    def rerank(self, query: str, hits: list[SearchHit]) -> list[SearchHit]:
        if not hits:
            return []
        query_grams = self._stats.text_grams(query)
        rescored = []
        for hit in hits:
            tokens = tokenize(hit.text)
            counts = Counter(ngrams(tokens, self._stats.max_n))
            score = self._stats.score(query_grams, counts, len(tokens))
            rescored.append(hit.model_copy(update={"score": score}))
        rescored.sort(key=lambda h: h.score, reverse=True)
        return rescored


class FusedNgramStrategy(RerankStrategy):
    """Client-side RRF of the incoming ranking with a bigram-BM25 ranking.

    Replacement reranking (`NgramBM25Strategy`) discards the first stage's
    ordering on every query to exploit a signal decisive only on some; this
    strategy keeps the first stage as one RRF voter and the n-gram order as
    a second. Candidates with no n-gram evidence tie at the bottom of the
    n-gram ranking in incoming order, so they keep their first-stage position
    instead of being demoted by lexical noise — bigrams can promote, not veto.
    """

    name: ClassVar[str] = "FusedNgram"

    def __init__(self, stats: NgramStats, rrf_k: int = 60) -> None:
        self._stats = stats
        self.rrf_k = rrf_k

    def fingerprint(self) -> dict[str, Any]:
        return {
            "class": type(self).__name__,
            "rrf_k": self.rrf_k,
            "stats": self._stats.fingerprint(),
        }

    def rerank(self, query: str, hits: list[SearchHit]) -> list[SearchHit]:
        if not hits:
            return []
        query_grams = self._stats.text_grams(query)
        ngram_scores = []
        for hit in hits:
            tokens = tokenize(hit.text)
            counts = Counter(ngrams(tokens, self._stats.max_n))
            ngram_scores.append(self._stats.score(query_grams, counts, len(tokens)))

        # ties (e.g. zero-evidence candidates) keep incoming order
        ngram_order = sorted(
            range(len(hits)), key=lambda i: (-ngram_scores[i], i)
        )
        ngram_rank = {i: r for r, i in enumerate(ngram_order, start=1)}
        fused = [
            (1 / (self.rrf_k + i + 1) + 1 / (self.rrf_k + ngram_rank[i]), i)
            for i in range(len(hits))
        ]
        fused.sort(key=lambda t: (-t[0], t[1]))
        return [
            hits[i].model_copy(update={"score": score}) for score, i in fused
        ]


class DateDemotionStrategy(RerankStrategy):
    """Demotion-only temporal-precedence reranking.

    A cited case is decided no later than the opinion citing it, so a
    candidate whose max cited year (proxy lower bound, `max_cite_year`)
    exceeds the query's by more than `margin` years cites material the
    citing opinion could not have known. Violators drop below every
    non-violator, keeping their relative order; nothing is promoted past a
    non-violator, undated candidates are never touched, and a query without
    an extractable year leaves the ranking unchanged. The only harm path is
    a falsely demoted gold — the proxy-noise rate measured per margin by
    `analyze_date_signal` (7.6% at margin 2, 5.3% at margin 5).
    """

    name: ClassVar[str] = "DateDemotion"
    DEMOTION: ClassVar[float] = 1_000.0

    def __init__(self, margin: int = 2) -> None:
        self.margin = margin

    def rerank(self, query: str, hits: list[SearchHit]) -> list[SearchHit]:
        if not hits:
            return []
        query_year = max_cite_year(query)
        if query_year == 0:
            return list(hits)
        cutoff = query_year + self.margin
        rescored = []
        for hit in hits:
            year = max_cite_year(hit.text)
            if year > cutoff:
                hit = hit.model_copy(update={"score": hit.score - self.DEMOTION})
            rescored.append(hit)
        rescored.sort(key=lambda h: h.score, reverse=True)
        return rescored


class SpanPromotionStrategy(RerankStrategy):
    """Promotion-only fuzzy span override — the mirror of `DateDemotionStrategy`.

    A candidate sharing a contiguous run of >= `min_block` normalized tokens
    with the focal window around the query's REDACTED slot jumps above every
    non-matching candidate; matching candidates keep their relative incoming
    order, everything else is untouched, and a query yielding no matches
    leaves the ranking unchanged. The high threshold is the point: the span
    diagnostic's conditional precision peaks on long runs, while the
    RRF-voter variant (`SpanMatchStrategy`) gave weak co-citation echo the
    same voting power as real quotes.
    """

    name: ClassVar[str] = "SpanPromotion"
    PROMOTION: ClassVar[float] = 1_000.0

    def __init__(self, window_radius: int = 60, min_block: int = 15) -> None:
        self.window_radius = window_radius
        self.min_block = min_block

    def rerank(self, query: str, hits: list[SearchHit]) -> list[SearchHit]:
        if not hits:
            return []
        matcher = SequenceMatcher(None, autojunk=False)
        matcher.set_seq2(focal_window(norm_tokens(query), self.window_radius))
        rescored = []
        for hit in hits:
            matcher.set_seq1(norm_tokens(hit.text))
            longest = max(
                (b.size for b in matcher.get_matching_blocks()), default=0
            )
            if longest >= self.min_block:
                hit = hit.model_copy(update={"score": hit.score + self.PROMOTION})
            rescored.append(hit)
        rescored.sort(key=lambda h: h.score, reverse=True)
        return rescored


class CitationDemotionStrategy(RerankStrategy):
    """Demotion-only co-citation reranking.

    The query's visible reporter citations are its *flanking* cites — known
    non-targets, since the target citation is the redacted one. A candidate
    whose text shares >= `min_shared` of them reads as co-citing echo: a
    sibling opinion citing the same authorities rather than the authority
    itself. Same mechanism as `DateDemotionStrategy`: matches drop below all
    non-matches keeping relative order, nothing is promoted or removed, and
    a query with no extractable citations leaves the ranking unchanged.
    Known risk, measured by `analyze_entity_signal`: golds sometimes contain
    the query's neighboring citations (directional co-citation containment),
    so false demotions are expected and the paired test decides the sign.
    """

    name: ClassVar[str] = "CitationDemotion"
    DEMOTION: ClassVar[float] = 1_000.0

    def __init__(self, min_shared: int = 1) -> None:
        self.min_shared = min_shared

    def rerank(self, query: str, hits: list[SearchHit]) -> list[SearchHit]:
        if not hits:
            return []
        query_cites = set(_extract_reporter_citations(query))
        if not query_cites:
            return list(hits)
        rescored = []
        for hit in hits:
            shared = sum(
                1
                for cite in _extract_reporter_citations(hit.text)
                if cite in query_cites
            )
            if shared >= self.min_shared:
                hit = hit.model_copy(update={"score": hit.score - self.DEMOTION})
            rescored.append(hit)
        rescored.sort(key=lambda h: h.score, reverse=True)
        return rescored


class ChainStrategy(RerankStrategy):
    """Apply strategies in sequence over the same candidate pool.

    Offset-based strategies (`DateDemotionStrategy`, `SpanPromotionStrategy`)
    compose additively, so the chain order does not change the final ranking:
    a candidate ends up at base score ± the offsets of every predicate that
    fired, and one that is both promoted and demoted nets back to its
    retrieval position.
    """

    name: ClassVar[str] = "Chain"

    def __init__(self, strategies: Sequence[RerankStrategy]) -> None:
        self._strategies = list(strategies)

    def fingerprint(self) -> dict[str, Any]:
        return {
            "class": type(self).__name__,
            "strategies": [s.fingerprint() for s in self._strategies],
        }

    def rerank(self, query: str, hits: list[SearchHit]) -> list[SearchHit]:
        for strategy in self._strategies:
            hits = strategy.rerank(query, hits)
        return hits


class SpanMatchStrategy(RerankStrategy):
    """Client-side RRF of the incoming ranking with a fuzzy span ranking.

    Scores candidates by center-weighted contiguous token runs (difflib
    matching blocks >= `min_block`) shared with the focal window around the
    query's REDACTED slot — the plagiarism-detection signal validated by
    `analyze_span_signal` and its threshold sweep (radius 60, min_block 4-5,
    center weighting). Fused like `FusedNgramStrategy`: zero-evidence
    candidates tie at the bottom of the span ranking in incoming order, so
    spans promote, never veto.
    """

    name: ClassVar[str] = "SpanMatch"

    def __init__(
        self,
        window_radius: int = 60,
        min_block: int = 4,
        rrf_k: int = 60,
    ) -> None:
        self.window_radius = window_radius
        self.min_block = min_block
        self.rrf_k = rrf_k

    def rerank(self, query: str, hits: list[SearchHit]) -> list[SearchHit]:
        if not hits:
            return []
        matcher = SequenceMatcher(None, autojunk=False)
        matcher.set_seq2(focal_window(norm_tokens(query), self.window_radius))
        span = [
            span_scores(matcher, norm_tokens(hit.text), self.min_block)["center"]
            for hit in hits
        ]
        span_order = sorted(range(len(hits)), key=lambda i: (-span[i], i))
        span_rank = {i: r for r, i in enumerate(span_order, start=1)}
        fused = [
            (1 / (self.rrf_k + i + 1) + 1 / (self.rrf_k + span_rank[i]), i)
            for i in range(len(hits))
        ]
        fused.sort(key=lambda t: (-t[0], t[1]))
        return [hits[i].model_copy(update={"score": score}) for score, i in fused]


class OpenRouterRerankStrategy(RerankStrategy):
    """API reranking via OpenRouter's /rerank endpoint (Cohere rerank models).

    One POST per query rescores the whole candidate pool server-side — no
    local model, and Rerank 4's 32K context fits full legal query + passage
    pairs, avoiding the truncation that sinks 512-token cross-encoders on
    CLERC. Costs one 'search' per call (~$0.0025 for rerank-4-pro).
    """

    name: ClassVar[str] = "OpenRouterRerank"
    DEFAULT_MODEL: ClassVar[str] = "cohere/rerank-4-pro"
    API_URL: ClassVar[str] = "https://openrouter.ai/api/v1/rerank"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        api_key: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.model_id = model_id
        key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise ValueError(
                "OpenRouter API key missing: pass `api_key` or set the "
                "OPENROUTER_API_KEY environment variable."
            )
        self._headers = {"Authorization": f"Bearer {key}"}
        self._client = httpx.Client(timeout=timeout)

    def rerank(self, query: str, hits: list[SearchHit]) -> list[SearchHit]:
        if not hits:
            return []
        body = {
            "model": self.model_id,
            "query": query,
            "documents": [h.text for h in hits],
        }
        response = post_with_retry(self._client, self.API_URL, body, self._headers)
        results = response.json()["results"]
        if len(results) != len(hits):
            raise RuntimeError(
                f"OpenRouter reranked {len(results)} documents "
                f"for a pool of {len(hits)} hits."
            )
        rescored = [
            hits[r["index"]].model_copy(
                update={"score": float(r["relevance_score"])}
            )
            for r in results
        ]
        rescored.sort(key=lambda h: h.score, reverse=True)
        return rescored


class SiblingExpansionStrategy(RerankStrategy):
    """Document-aware reranking for a pre-chunked corpus.

    Expands each candidate hit to every pool passage of its source document
    (its siblings), delegates scoring of the expanded pool to `scorer`, then
    keeps only the best-scoring passage per document. Recovers 'right
    document, wrong slice' retrievals: when the first stage surfaces a sibling
    of the labeled positive, the scorer gets the chance to swap in the exact
    passage. Output is deduplicated by document, so it also diversifies.
    """

    name: ClassVar[str] = "SiblingExpansion"

    def __init__(
        self,
        scorer: RerankStrategy,
        corpus: dict[str, Document],
        pid2did: dict[str, str],
    ) -> None:
        self._scorer = scorer
        self._corpus = corpus
        self._pid2did = pid2did
        self._did_to_pids = build_did_to_pids(corpus, pid2did)

    def fingerprint(self) -> dict[str, Any]:
        mapping_digest = hashlib.sha256(
            json.dumps(sorted(self._pid2did.items())).encode()
        ).hexdigest()[:16]
        return {
            "class": type(self).__name__,
            "scorer": self._scorer.fingerprint(),
            "corpus_size": len(self._corpus),
            "pid2did": mapping_digest,
        }

    def rerank(self, query: str, hits: list[SearchHit]) -> list[SearchHit]:
        if not hits:
            return []
        expanded: dict[str, SearchHit] = {}
        for hit in hits:
            expanded.setdefault(hit.doc_id, hit)
            for sibling in self._did_to_pids[self._pid2did[hit.doc_id]]:
                if sibling not in expanded:
                    expanded[sibling] = SearchHit(
                        doc_id=sibling,
                        text=self._corpus[sibling].text,
                        score=hit.score,
                        payload={"expanded_from": hit.doc_id},
                    )
        scored = self._scorer.rerank(query, list(expanded.values()))
        return dedupe_by_document(scored, self._pid2did)


class Reranker(Searcher):
    """Composite searcher: rerank a multiplied candidate pool from an inner Searcher.

    Inherits `Searcher` so it drops into `evaluate_retrieval` / `compare_pair`.
    `search(limit=N)` fetches `N * multiplier` candidates from the inner
    searcher, reranks all of them, and returns the top-N. `multiplier` controls
    the oversampling that gives reranking room to improve top-K precision —
    same semantics as `HybridSearcher.prefetch_multiplier`.
    """

    def __init__(
        self,
        retriever: Searcher,
        strategy: RerankStrategy,
        multiplier: int = 10,
    ) -> None:
        super().__init__()
        self._retriever = retriever
        self._strategy = strategy
        self.multiplier = multiplier

    def get_retriever(self) -> Searcher:
        return self._retriever

    def get_strategy(self) -> RerankStrategy:
        return self._strategy

    def fingerprint(self) -> dict[str, Any]:
        return {
            "class": type(self).__name__,
            "multiplier": self.multiplier,
            "strategy": self._strategy.fingerprint(),
            "retriever": self._retriever.fingerprint(),
        }

    def collection_points_count(self) -> int:
        return self._retriever.collection_points_count()

    def search(self, query: str, limit: int = 10) -> list[SearchHit]:
        hits = self._retriever.search(query, limit=limit * self.multiplier)
        reranked = self._strategy.rerank(query, hits)
        return reranked[:limit]

    def warm_up(
        self,
        queries: Sequence[str],
        batch_size: int = 64,
        parallel: int = 8,
    ) -> None:
        # the inner retriever embeds the queries, so its cache must be filled
        self._retriever.warm_up(queries, batch_size=batch_size, parallel=parallel)
