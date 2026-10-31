import logging
import math
from abc import ABC, abstractmethod
from typing import Literal

from rank_bm25 import BM25Okapi

from shared.config import Config
from shared.embedders import BaseEmbedder, get_embedder
from shared.types import Chunk, RetrievalResult
from shared.vector_store import VectorStore

logger = logging.getLogger(__name__)

RetrievalStrategy = Literal["vector", "bm25", "hybrid", "hybrid_rerank", "hyde"]


class BaseRetriever(ABC):
    @abstractmethod
    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        ...


# ── Vector Search ─────────────────────────────────────────────────────────────

class VectorRetriever(BaseRetriever):
    def __init__(self, embedder: BaseEmbedder, store: VectorStore, collection_name: str):
        self._embedder = embedder
        self._store = store
        self._collection = collection_name

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        query_embedding = self._embedder.embed_query(query)
        return self._store.search(query_embedding, self._collection, top_k=top_k)


# ── BM25 ──────────────────────────────────────────────────────────────────────

class BM25Retriever(BaseRetriever):
    def __init__(self, chunks: list[Chunk]):
        self._chunks = chunks
        tokenized = [chunk.text.lower().split() for chunk in chunks]
        self._bm25 = BM25Okapi(tokenized)

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        tokenized_query = query.lower().split()
        scores = self._bm25.get_scores(tokenized_query)

        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
        return [
            RetrievalResult(chunk=self._chunks[idx], score=float(score), rank=rank + 1)
            for rank, (idx, score) in enumerate(ranked)
        ]


# ── Hybrid (RRF) ──────────────────────────────────────────────────────────────

class HybridRetriever(BaseRetriever):
    """
    Łączy wyniki vector search i BM25 przez Reciprocal Rank Fusion (RRF).
    alpha=1.0 → tylko vector, alpha=0.0 → tylko BM25.
    """

    def __init__(
        self,
        vector_retriever: VectorRetriever,
        bm25_retriever: BM25Retriever,
        alpha: float = 0.5,
        rrf_k: int = 60,
    ):
        self._vector = vector_retriever
        self._bm25 = bm25_retriever
        self.alpha = alpha
        self.rrf_k = rrf_k

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        # Pobieramy więcej kandydatów przed fusją
        candidate_k = top_k * 4

        vector_results = self._vector.retrieve(query, top_k=candidate_k)
        bm25_results = self._bm25.retrieve(query, top_k=candidate_k)

        return _reciprocal_rank_fusion(vector_results, bm25_results, top_k=top_k, alpha=self.alpha, k=self.rrf_k)


# ── Hybrid + Reranking ────────────────────────────────────────────────────────

class RerankingRetriever(BaseRetriever):
    def __init__(
        self,
        base_retriever: BaseRetriever,
        reranker_model: str,
        config: Config,
        candidate_k: int = 20,
    ):
        self._base = base_retriever
        self._reranker_model = reranker_model
        self._config = config
        self._candidate_k = candidate_k
        self._setup_reranker()

    def _setup_reranker(self) -> None:
        if self._reranker_model.startswith("cohere"):
            self._config.require_cohere()
            import cohere
            self._cohere_client = cohere.Client(api_key=self._config.cohere_api_key)
        else:
            from sentence_transformers import CrossEncoder
            self._cross_encoder = CrossEncoder(self._reranker_model)

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        candidates = self._base.retrieve(query, top_k=self._candidate_k)
        if not candidates:
            return []

        if self._reranker_model.startswith("cohere"):
            return self._rerank_cohere(query, candidates, top_k)
        return self._rerank_cross_encoder(query, candidates, top_k)

    def _rerank_cohere(self, query: str, candidates: list[RetrievalResult], top_k: int) -> list[RetrievalResult]:
        from shared.cost_calculator import reranker_cost
        docs = [r.chunk.text for r in candidates]
        response = self._cohere_client.rerank(
            model=self._reranker_model,
            query=query,
            documents=docs,
            top_n=top_k,
        )
        results = []
        for rank, hit in enumerate(response.results):
            original = candidates[hit.index]
            results.append(RetrievalResult(chunk=original.chunk, score=hit.relevance_score, rank=rank + 1))
        return results

    def _rerank_cross_encoder(self, query: str, candidates: list[RetrievalResult], top_k: int) -> list[RetrievalResult]:
        pairs = [[query, r.chunk.text] for r in candidates]
        scores = self._cross_encoder.predict(pairs)
        ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)[:top_k]
        return [RetrievalResult(chunk=r.chunk, score=float(s), rank=i + 1) for i, (s, r) in enumerate(ranked)]


# ── HyDE ─────────────────────────────────────────────────────────────────────

class HyDERetriever(BaseRetriever):
    """
    Hypothetical Document Embeddings:
    1. LLM generuje hipotetyczną odpowiedź na pytanie
    2. Odpowiedź jest embeddowana i używana do vector search
    """

    _SYSTEM_PROMPT = "You are a product expert. Write a brief, factual product description that would answer the given question. 2-3 sentences only."

    def __init__(self, vector_retriever: VectorRetriever, llm_model: str, config: Config):
        self._vector = vector_retriever
        self._config = config
        from shared.llm_client import LLMClient
        self._llm = LLMClient(llm_model, config)

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        hypothetical_doc = self._llm.generate(
            system_prompt=self._SYSTEM_PROMPT,
            user_prompt=f"Question: {query}",
        ).text
        logger.debug(f"HyDE hypothetical doc: {hypothetical_doc[:100]}...")

        hyde_embedding = self._vector._embedder.embed([hypothetical_doc])[0]
        return self._vector._store.search(hyde_embedding, self._vector._collection, top_k=top_k)


# ── Factory ───────────────────────────────────────────────────────────────────

def get_retriever(
    strategy: RetrievalStrategy,
    chunks: list[Chunk],
    embedder: BaseEmbedder,
    store: VectorStore,
    collection_name: str,
    config: Config,
    **kwargs,
) -> BaseRetriever:
    vector = VectorRetriever(embedder, store, collection_name)
    bm25 = BM25Retriever(chunks)

    if strategy == "vector":
        return vector
    if strategy == "bm25":
        return bm25
    if strategy == "hybrid":
        return HybridRetriever(vector, bm25, alpha=kwargs.get("alpha", 0.5))
    if strategy == "hybrid_rerank":
        hybrid = HybridRetriever(vector, bm25, alpha=kwargs.get("alpha", 0.5))
        return RerankingRetriever(
            hybrid,
            reranker_model=kwargs.get("reranker_model", "cross-encoder/ms-marco-MiniLM-L-12-v2"),
            config=config,
            candidate_k=kwargs.get("candidate_k", 20),
        )
    if strategy == "hyde":
        return HyDERetriever(vector, llm_model=kwargs.get("llm_model", config.default_llm_model), config=config)

    raise ValueError(f"Nieznana strategia: {strategy}")


# ── RRF Helper ────────────────────────────────────────────────────────────────

def _reciprocal_rank_fusion(
    list_a: list[RetrievalResult],
    list_b: list[RetrievalResult],
    top_k: int,
    alpha: float,
    k: int = 60,
) -> list[RetrievalResult]:
    scores: dict[str, float] = {}
    chunk_map: dict[str, Chunk] = {}

    for rank, result in enumerate(list_a):
        cid = result.chunk.id
        scores[cid] = scores.get(cid, 0) + alpha * (1.0 / (k + rank + 1))
        chunk_map[cid] = result.chunk

    for rank, result in enumerate(list_b):
        cid = result.chunk.id
        scores[cid] = scores.get(cid, 0) + (1 - alpha) * (1.0 / (k + rank + 1))
        chunk_map[cid] = result.chunk

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [
        RetrievalResult(chunk=chunk_map[cid], score=score, rank=i + 1)
        for i, (cid, score) in enumerate(ranked)
    ]
