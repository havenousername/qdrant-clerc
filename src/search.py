import hashlib
import json
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

import numpy as np
from fastembed import LateInteractionTextEmbedding, SparseTextEmbedding, TextEmbedding
from pydantic import BaseModel
from qdrant_client import QdrantClient, models
from qdrant_client.models import (
    Distance,
    Fusion,
    FusionQuery,
    Prefetch,
    ScoredPoint,
    SparseVector,
)
from sentence_transformers import SentenceTransformer

from src.boost_rerankers import Reranker
from src.encoder import OpenRouterEncoder
from src.indexing import EmbeddingConfig
from src.ngram_analysis import NgramSparseEncoder

logger = logging.getLogger(__name__)

T = TypeVar("T")

_TRANSIENT_STATUSES = {429, 500, 502, 503, 504}
_RETRY_ATTEMPTS = 4


def _retry_transient(call: Callable[[], T]) -> T:
    """Run `call`, retrying with backoff on transient cloud errors.

    Retries network-level failures (`ResponseHandlingException`: timeouts,
    dropped connections) and rate-limit/server statuses; any other
    `UnexpectedResponse` re-raises immediately.
    """
    from qdrant_client.http.exceptions import (
        ResponseHandlingException,
        UnexpectedResponse,
    )

    for attempt in range(1, _RETRY_ATTEMPTS + 1):
        try:
            return call()
        except (ResponseHandlingException, UnexpectedResponse) as exc:
            status = getattr(exc, "status_code", None)
            transient = (
                isinstance(exc, ResponseHandlingException)
                or status in _TRANSIENT_STATUSES
            )
            if attempt == _RETRY_ATTEMPTS or not transient:
                raise
            delay = 2**attempt
            logger.warning(
                f"transient Qdrant error (attempt {attempt}/{_RETRY_ATTEMPTS}), "
                f"retrying in {delay}s: {exc}"
            )
            time.sleep(delay)
    raise RuntimeError("unreachable")


class SearchHit(BaseModel):
    """A single retrieval result.

    `doc_id` and `text` are lifted from the payload for ergonomics; the full
    payload is preserved in `payload` for downstream consumers.
    """

    doc_id: str
    text: str
    score: float
    payload: dict[str, Any]


def dedupe_by_document(
    hits: list[SearchHit],
    pid2did: dict[str, str],
    limit: int | None = None,
) -> list[SearchHit]:
    """Keep the first (best-scored) hit per source document, preserving order."""
    seen_dids: set[str] = set()
    unique: list[SearchHit] = []
    for hit in hits:
        did = pid2did[hit.doc_id]
        if did in seen_dids:
            continue
        seen_dids.add(did)
        unique.append(hit)
        if limit is not None and len(unique) == limit:
            break
    return unique


class Searcher(ABC):
    """Ranked-retrieval interface over a Qdrant collection.

    Subclasses choose the query strategy (single dense slot, fused multi-slot,
    reranked, ...); consumers depend only on `search()` returning SearchHits.
    Owns per-backend model caches so subclasses just call the query helpers.
    """

    def __init__(self) -> None:
        self.cloud_inference = False
        self._dense_models: dict[str, TextEmbedding] = {}
        self._sparse_models: dict[str, SparseTextEmbedding] = {}
        self._late_interaction_models: dict[str, LateInteractionTextEmbedding] = {}
        self._st_models: dict[str, SentenceTransformer] = {}
        self._openrouter_models: dict[str, OpenRouterEncoder] = {}
        self._ngram_encoders: dict[str, NgramSparseEncoder] = {}
        self._query_vector_cache: dict[tuple[str, str], list[float]] = {}

    @abstractmethod
    def search(self, query: str, limit: int = 10) -> list[SearchHit]:
        """Return the top-`limit` hits ranked by relevance to `query`."""

    def _query_points(self, **kwargs: Any) -> Any:
        """`client.query_points` with transient-error retry."""
        return _retry_transient(lambda: self.client.query_points(**kwargs))

    def _query_points_groups(self, **kwargs: Any) -> Any:
        """`client.query_points_groups` with transient-error retry."""
        return _retry_transient(
            lambda: self.client.query_points_groups(**kwargs)
        )

    @abstractmethod
    def fingerprint(self) -> dict[str, Any]:
        """Identity of every configuration choice that shapes search results.

        Two searchers with equal fingerprints are assumed to return identical
        hits for the same query.
        """

    def collection_points_count(self) -> int:
        """Number of points in the backing collection; 0 when unknown."""
        return 0

    def warm_up(
        self,
        queries: Sequence[str],
        batch_size: int = 64,
        parallel: int = 8,
    ) -> None:
        """Batch-embed `queries` for every openrouter dense slot ahead of time.

        Fills the query-vector cache so subsequent `search()` calls skip the
        per-query API round trip — turns N sequential requests during an eval
        loop into N/batch_size concurrent ones up front. Queries not warmed up
        still embed live on first use.
        """
        for cfg in self._warm_up_configs():
            if cfg.backend != "openrouter" or cfg.kind != "dense":
                continue
            texts = [(cfg.query_prompt or "") + q for q in queries]
            missing = [
                t
                for t in dict.fromkeys(texts)
                if (cfg.model_id, t) not in self._query_vector_cache
            ]
            if not missing:
                continue
            vectors = self._openrouter(cfg).encode(
                missing, batch_size=batch_size, parallel=parallel
            )
            for text, vec in zip(missing, vectors, strict=True):
                self._query_vector_cache[(cfg.model_id, text)] = vec.tolist()

    def _warm_up_configs(self) -> list[EmbeddingConfig]:
        """Configs whose query embeddings `warm_up` should precompute."""
        return []

    def _query_value(self, cfg: EmbeddingConfig, query: str) -> Any:
        """Query representation for one slot: a `models.Document` embedded
        server-side under cloud inference, a locally embedded vector otherwise.
        `backend='openrouter'` and `backend='ngram'` slots always embed
        client-side, mirroring the indexing path."""
        if (
            self.cloud_inference
            and cfg.backend not in ("openrouter", "ngram")
            and not cfg.local_inference
        ):
            return models.Document(
                text=query, model=cfg.model_id, options=cfg.doc_options
            )
        if cfg.kind == "dense":
            return self._embed_dense_query(cfg, query)
        if cfg.kind == "sparse":
            return self._embed_sparse_query(cfg, query)
        if cfg.kind == "late_interaction":
            return self._embed_late_interaction_query(cfg, query)
        raise ValueError(f"Unknown embedding kind: {cfg.kind!r}")

    @staticmethod
    def _hits_from_points(points: list[ScoredPoint]) -> list[SearchHit]:
        hits: list[SearchHit] = []
        for point in points:
            payload = point.payload or {}
            hits.append(
                SearchHit(
                    doc_id=str(payload.get("doc_id", point.id)),
                    text=payload.get("text", ""),
                    score=point.score,
                    payload=payload,
                )
            )
        return hits

    def _embed_dense_query(self, cfg: EmbeddingConfig, query: str) -> list[float]:
        if cfg.backend == "openrouter":
            text = (cfg.query_prompt or "") + query
            key = (cfg.model_id, text)
            if key not in self._query_vector_cache:
                encoder = self._openrouter(cfg)
                vec = encoder.encode([text], show_progress_bar=False)[0]
                self._query_vector_cache[key] = vec.tolist()
            return self._query_vector_cache[key]
        if cfg.backend == "sentence-transformers":
            model = self._st(cfg)
            text = (cfg.query_prompt or "") + query
            vec = model.encode(
                text,
                convert_to_numpy=True,
                normalize_embeddings=cfg.distance == Distance.COSINE,
            )
            return vec.tolist()
        model = self._dense(cfg)
        vec = next(iter(model.query_embed(query)))
        return vec.tolist()

    def _embed_sparse_query(
        self, cfg: EmbeddingConfig, query: str
    ) -> SparseVector:
        if cfg.backend == "ngram":
            return self._ngram_encoder(cfg).encode_query(query)
        model = self._sparse(cfg)
        emb = next(iter(model.query_embed(query)))
        return SparseVector(
            indices=emb.indices.tolist(),
            values=emb.values.tolist(),
        )

    def _embed_late_interaction_query(
        self, cfg: EmbeddingConfig, query: str
    ) -> list[list[float]]:
        model = self._late_interaction(cfg)
        vec = next(iter(model.query_embed(query)))
        return np.asarray(vec, dtype=np.float32).tolist()

    def _dense(self, cfg: EmbeddingConfig) -> TextEmbedding:
        if cfg.model_id not in self._dense_models:
            self._dense_models[cfg.model_id] = TextEmbedding(
                cfg.model_id, providers=cfg.providers
            )
        return self._dense_models[cfg.model_id]

    def _sparse(self, cfg: EmbeddingConfig) -> SparseTextEmbedding:
        if cfg.model_id not in self._sparse_models:
            self._sparse_models[cfg.model_id] = SparseTextEmbedding(
                cfg.model_id, providers=cfg.providers
            )
        return self._sparse_models[cfg.model_id]

    def _late_interaction(self, cfg: EmbeddingConfig) -> LateInteractionTextEmbedding:
        if cfg.model_id not in self._late_interaction_models:
            self._late_interaction_models[cfg.model_id] = LateInteractionTextEmbedding(
                cfg.model_id, providers=cfg.providers
            )
        return self._late_interaction_models[cfg.model_id]

    def _st(self, cfg: EmbeddingConfig) -> SentenceTransformer:
        if cfg.model_id not in self._st_models:
            self._st_models[cfg.model_id] = SentenceTransformer(
                cfg.model_id, device=cfg.device
            )
        return self._st_models[cfg.model_id]

    def _openrouter(self, cfg: EmbeddingConfig) -> OpenRouterEncoder:
        if cfg.model_id not in self._openrouter_models:
            self._openrouter_models[cfg.model_id] = OpenRouterEncoder(
                **cfg.openrouter_encoder_kwargs()
            )
        return self._openrouter_models[cfg.model_id]

    def _ngram_encoder(self, cfg: EmbeddingConfig) -> NgramSparseEncoder:
        if cfg.model_id not in self._ngram_encoders:
            self._ngram_encoders[cfg.model_id] = NgramSparseEncoder(
                **cfg.ngram_encoder_kwargs()
            )
        return self._ngram_encoders[cfg.model_id]


class UniqueDocSearcher(Searcher):
    """Document-level diversification over a passage-level retriever.

    Oversamples the inner searcher and keeps only the best-ranked passage per
    source document, so top-`limit` holds `limit` distinct documents instead of
    near-duplicate slices of the same one — the classic mitigation for a
    pre-chunked corpus. Document identity comes from `pid2did`, so no
    reindexing or payload changes are required.
    """

    def __init__(
        self,
        retriever: Searcher,
        pid2did: dict[str, str],
        oversample: int = 5,
    ) -> None:
        super().__init__()
        self._retriever = retriever
        self._pid2did = pid2did
        self.oversample = oversample

    def search(self, query: str, limit: int = 10) -> list[SearchHit]:
        hits = self._retriever.search(query, limit=limit * self.oversample)
        return dedupe_by_document(hits, self._pid2did, limit=limit)

    def fingerprint(self) -> dict[str, Any]:
        mapping_digest = hashlib.sha256(
            json.dumps(sorted(self._pid2did.items())).encode()
        ).hexdigest()[:16]
        return {
            "class": type(self).__name__,
            "oversample": self.oversample,
            "pid2did": mapping_digest,
            "retriever": self._retriever.fingerprint(),
        }

    def collection_points_count(self) -> int:
        return self._retriever.collection_points_count()

    def warm_up(
        self,
        queries: Sequence[str],
        batch_size: int = 64,
        parallel: int = 8,
    ) -> None:
        # the inner retriever embeds the queries, so its cache must be filled
        self._retriever.warm_up(queries, batch_size=batch_size, parallel=parallel)


class DenseSearcher(Searcher):
    """Dense vector search against a named slot of a Qdrant collection.

    Embeds the query with the same EmbeddingConfig used at index time and
    queries the matching vector slot via `client.query_points(..., using=...)`.
    """

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        embedding: EmbeddingConfig,
    ) -> None:
        if embedding.kind != "dense":
            raise ValueError(
                f"DenseSearcher requires a dense EmbeddingConfig; "
                f"got kind={embedding.kind!r}."
            )
        super().__init__()
        self.client = client
        self.collection_name = collection_name
        self.embedding = embedding
        self.cloud_inference = client.cloud_inference

    def search(self, query: str, limit: int = 10) -> list[SearchHit]:
        result = self._query_points(
            collection_name=self.collection_name,
            query=self._query_value(self.embedding, query),
            using=self.embedding.name,
            limit=limit,
            with_payload=True,
        )
        return self._hits_from_points(result.points)

    def fingerprint(self) -> dict[str, Any]:
        return {
            "class": type(self).__name__,
            "collection": self.collection_name,
            "embedding": self.embedding.fingerprint(),
        }

    def collection_points_count(self) -> int:
        return self.client.get_collection(self.collection_name).points_count or 0

    def _warm_up_configs(self) -> list[EmbeddingConfig]:
        return [self.embedding]

class SparseSearcher(Searcher):
    """Sparse vector search against a named slot of a Qdrant collection.

    Embeds the query with the same EmbeddingConfig used at index time and
    queries the matching vector slot via `client.query_points(..., using=...)`.
    """
    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        embedding: EmbeddingConfig,
    ) -> None:
        if embedding.kind != "sparse":
            raise ValueError(
                f"SparseSearch requires a sparse vector in EmbeddingConfig; "
                f"got kind={embedding.kind!r}."
            )
        super().__init__()
        self.client = client
        self.collection_name = collection_name
        self.embedding = embedding
        self.cloud_inference = client.cloud_inference

    def search(self, query: str, limit: int = 10) -> list[SearchHit]:
        result = self._query_points(
            collection_name=self.collection_name,
            query=self._query_value(self.embedding, query),
            using=self.embedding.name,
            limit=limit,
            with_payload=True,
        )
        return self._hits_from_points(result.points)

    def fingerprint(self) -> dict[str, Any]:
        return {
            "class": type(self).__name__,
            "collection": self.collection_name,
            "embedding": self.embedding.fingerprint(),
        }

    def collection_points_count(self) -> int:
        return self.client.get_collection(self.collection_name).points_count or 0

class HybridSearcher(Searcher):
    """Fused search across multiple named-vector slots via Qdrant's Query API.

    Issues one `prefetch` per `EmbeddingConfig` (dense and/or sparse) in a single
    request and fuses the ranked lists server-side. RRF is the default fusion —
    rank-based, robust when prefetch score scales are not comparable (BM25 vs
    cosine). Prefetch depth is `limit * prefetch_multiplier`; oversampling the
    candidate pool is what gives fusion room to improve top-K precision.
    """

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        embeddings: list[EmbeddingConfig],
        fusion: Fusion = Fusion.RRF,
        prefetch_multiplier: int = 5,
    ) -> None:
        if len(embeddings) < 2:
            raise ValueError(
                "HybridSearcher expects at least two EmbeddingConfigs; "
                "use DenseSearcher for a single-slot query."
            )
        super().__init__()
        self.client = client
        self.collection_name = collection_name
        self.embeddings = embeddings
        self.fusion = fusion
        self.prefetch_multiplier = prefetch_multiplier
        self.cloud_inference = client.cloud_inference

    def search(self, query: str, limit: int = 10) -> list[SearchHit]:
        prefetch_limit = limit * self.prefetch_multiplier
        prefetches = [
            self._build_prefetch(cfg, query, prefetch_limit)
            for cfg in self.embeddings
        ]
        result = self._query_points(
            collection_name=self.collection_name,
            prefetch=prefetches,
            query=FusionQuery(fusion=self.fusion),
            limit=limit,
            with_payload=True,
        )
        return self._hits_from_points(result.points)

    def fingerprint(self) -> dict[str, Any]:
        return {
            "class": type(self).__name__,
            "collection": self.collection_name,
            "embeddings": [cfg.fingerprint() for cfg in self.embeddings],
            "fusion": str(self.fusion.value),
            "prefetch_multiplier": self.prefetch_multiplier,
        }

    def collection_points_count(self) -> int:
        return self.client.get_collection(self.collection_name).points_count or 0

    def _build_prefetch(
        self, cfg: EmbeddingConfig, query: str, limit: int
    ) -> Prefetch:
        return Prefetch(
            query=self._query_value(cfg, query),
            using=cfg.name,
            limit=limit,
        )

    def _warm_up_configs(self) -> list[EmbeddingConfig]:
        return self.embeddings


class GroupedHybridSearcher(HybridSearcher):
    """Hybrid fusion with server-side document grouping (Qdrant groups API).

    Same fused prefetches as HybridSearcher, but the server collapses the
    fused list to the best `group_size` passage(s) per `group_by` payload
    value before applying `limit` — top-`limit` holds distinct documents
    natively, no client-side oversampling (cf. UniqueDocSearcher). The
    `group_by` field must exist on the points with a keyword index
    (see `indexing.backfill_payload_field`).
    """

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        embeddings: list[EmbeddingConfig],
        group_by: str = "did",
        group_size: int = 1,
        fusion: Fusion = Fusion.RRF,
        prefetch_multiplier: int = 5,
    ) -> None:
        super().__init__(
            client, collection_name, embeddings, fusion, prefetch_multiplier
        )
        self.group_by = group_by
        self.group_size = group_size

    def search(self, query: str, limit: int = 10) -> list[SearchHit]:
        prefetch_limit = limit * self.prefetch_multiplier
        prefetches = [
            self._build_prefetch(cfg, query, prefetch_limit)
            for cfg in self.embeddings
        ]
        result = self._query_points_groups(
            collection_name=self.collection_name,
            prefetch=prefetches,
            query=FusionQuery(fusion=self.fusion),
            group_by=self.group_by,
            group_size=self.group_size,
            limit=limit,
            with_payload=True,
        )
        points = [hit for group in result.groups for hit in group.hits]
        return self._hits_from_points(points)

    def fingerprint(self) -> dict[str, Any]:
        return {
            **super().fingerprint(),
            "group_by": self.group_by,
            "group_size": self.group_size,
        }


class FormulaGroupedSearcher(GroupedHybridSearcher):
    """`GroupedHybridSearcher` whose top-level query is built by a `Reranker`.

    Prefetches, grouping and payload handling are inherited unchanged; only
    the merge step differs — the injected `Reranker.build(query)` produces
    the top-level `FormulaQuery` or `FusionQuery` per-query, giving
    query-dependent boosts (citation overlap, phrase match, ...) access to
    the raw query text at search time.

    When the reranker returns a `FusionQuery` (baseline or empty-boost
    fallback), the parent's flat multi-prefetch layout is used. When it
    returns a `FormulaQuery`, the sub-prefetches are wrapped in one nested
    `Prefetch` that fuses them via `self.fusion`, so the formula's
    `$score` refers to a single well-defined merged score rather than an
    ambiguous multi-prefetch context.

    Named prefetch scores (e.g. `$score[dense]` vs `$score[bm25]`) are not
    yet supported by the Qdrant Python client's `Prefetch` model, so
    formulas that need per-vector-slot scores would require a subclass
    that emits one prefetch per slot and references them differently.
    """

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        embeddings: list[EmbeddingConfig],
        reranker: Reranker,
        group_by: str = "did",
        group_size: int = 1,
        fusion: Fusion = Fusion.RRF,
        prefetch_multiplier: int = 5,
    ) -> None:
        super().__init__(
            client=client,
            collection_name=collection_name,
            embeddings=embeddings,
            group_by=group_by,
            group_size=group_size,
            fusion=fusion,
            prefetch_multiplier=prefetch_multiplier,
        )
        self.reranker = reranker

    def search(self, query: str, limit: int = 10) -> list[SearchHit]:
        prefetch_limit = limit * self.prefetch_multiplier
        sub_prefetches = [
            self._build_prefetch(cfg, query, prefetch_limit)
            for cfg in self.embeddings
        ]
        top_query = self.reranker.build(query)
        if isinstance(top_query, FusionQuery):
            prefetch_arg: list[Prefetch] = sub_prefetches
        else:
            prefetch_arg = [
                Prefetch(
                    prefetch=sub_prefetches,
                    query=FusionQuery(fusion=self.fusion),
                    limit=prefetch_limit,
                )
            ]
        result = self._query_points_groups(
            collection_name=self.collection_name,
            prefetch=prefetch_arg,
            query=top_query,
            group_by=self.group_by,
            group_size=self.group_size,
            limit=limit,
            with_payload=True,
        )
        points = [hit for group in result.groups for hit in group.hits]
        return self._hits_from_points(points)

    def fingerprint(self) -> dict[str, Any]:
        return {**super().fingerprint(), "reranker": self.reranker.model_dump()}


class HybridRerankSearcher(Searcher):
    """Server-side rerank: fuse candidates from multiple slots, rescore with one.

    One Qdrant Query API call: an inner nested `Prefetch(FusionQuery(RRF))` merges
    the retrieval slots (typically dense + sparse), and the outer `query` uses the
    rerank slot (typically late-interaction / multi-vector) to reorder the fused
    pool. Embedding + fusion + rerank all happen server-side.

    When `client.cloud_inference` is True, queries are sent as
    `models.Document(text=..., model=cfg.model_id)` and embedded server-side —
    required for late-interaction, since no local ColBERT path is wired.
    """

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        prefetch: list[EmbeddingConfig],
        rerank: EmbeddingConfig,
        fusion: Fusion = Fusion.RRF,
        prefetch_multiplier: int = 10,
    ) -> None:
        if not prefetch:
            raise ValueError(
                "HybridRerankSearcher requires at least one prefetch EmbeddingConfig."
            )
        super().__init__()
        self.client = client
        self.collection_name = collection_name
        self.prefetch = prefetch
        self.rerank = rerank
        self.fusion = fusion
        self.prefetch_multiplier = prefetch_multiplier
        self.cloud_inference = client.cloud_inference

    def search(self, query: str, limit: int = 10) -> list[SearchHit]:
        pool = limit * self.prefetch_multiplier
        fused = Prefetch(
            prefetch=[self._as_prefetch(c, query, pool) for c in self.prefetch],
            query=FusionQuery(fusion=self.fusion),
            limit=pool,
        )
        result = self._query_points(
            collection_name=self.collection_name,
            prefetch=[fused],
            query=self._query_value(self.rerank, query),
            using=self.rerank.name,
            limit=limit,
            with_payload=True,
        )
        return self._hits_from_points(result.points)

    def fingerprint(self) -> dict[str, Any]:
        return {
            "class": type(self).__name__,
            "collection": self.collection_name,
            "prefetch": [cfg.fingerprint() for cfg in self.prefetch],
            "rerank": self.rerank.fingerprint(),
            "fusion": str(self.fusion.value),
            "prefetch_multiplier": self.prefetch_multiplier,
        }

    def collection_points_count(self) -> int:
        return self.client.get_collection(self.collection_name).points_count or 0

    def _as_prefetch(
        self, cfg: EmbeddingConfig, query: str, limit: int
    ) -> Prefetch:
        return Prefetch(
            query=self._query_value(cfg, query),
            using=cfg.name,
            limit=limit,
        )

    def _warm_up_configs(self) -> list[EmbeddingConfig]:
        return [*self.prefetch, self.rerank]
