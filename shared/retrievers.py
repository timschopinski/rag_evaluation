import logging
import re
import time
from abc import ABC, abstractmethod
from typing import Literal

from rank_bm25 import BM25Okapi

from shared.config import Config
from shared.embedders import BaseEmbedder
from shared.rerankers import BaseReranker, get_reranker
from shared.types import Chunk, RetrievalResult
from shared.vector_store import VectorStore

logger = logging.getLogger(__name__)

RetrievalStrategy = Literal["vector", "bm25", "hybrid", "hybrid_rerank", "hyde"]
FusionMethod = Literal["linear", "rrf"]


class BaseRetriever(ABC):
    """
    Retrievers that call paid APIs (HyDE's LLM, Cohere/Jina rerankers) accumulate their
    own cost and tokens here; composite retrievers add their children's. Query
    embedding cost is not counted here — the embedder tracks it.

    last_timings holds the per-stage latency (ms) of the most recent retrieve() call,
    so the pipeline can attribute a slow strategy to the stage that made it slow.
    """

    def __init__(self) -> None:
        self._own_cost_usd = 0.0
        self._own_input_tokens = 0
        self._own_output_tokens = 0
        self.last_timings: dict[str, float] = {}

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        ...

    def _children(self) -> list["BaseRetriever"]:
        return []

    @property
    def cost_usd(self) -> float:
        return self._own_cost_usd + sum(c.cost_usd for c in self._children())

    @property
    def input_tokens(self) -> int:
        return self._own_input_tokens + sum(c.input_tokens for c in self._children())

    @property
    def output_tokens(self) -> int:
        return self._own_output_tokens + sum(c.output_tokens for c in self._children())


# ── Vector Search ─────────────────────────────────────────────────────────────

class VectorRetriever(BaseRetriever):
    def __init__(self, embedder: BaseEmbedder, store: VectorStore, collection_name: str):
        super().__init__()
        self.embedder = embedder
        self.store = store
        self.collection = collection_name

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        t0 = time.perf_counter()
        query_embedding = self.embedder.embed_query(query)
        t1 = time.perf_counter()
        results = self.store.search(query_embedding, self.collection, top_k=top_k)
        t2 = time.perf_counter()
        self.last_timings = {"query_embedding_ms": (t1 - t0) * 1000, "dense_search_ms": (t2 - t1) * 1000}
        return results


# ── BM25 ──────────────────────────────────────────────────────────────────────

_TOKEN_RE = re.compile(r"\w+")


def bm25_tokenize(text: str) -> list[str]:
    """
    Whitespace splitting kept punctuation attached ("headphones," ≠ "headphones"),
    which silently penalises BM25 against dense retrieval. No stemming or stopword
    list: BM25's IDF already discounts frequent terms, and model numbers must survive
    intact. "WH-1000XM5" becomes ["wh", "1000xm5"] in both queries and documents.
    """
    return _TOKEN_RE.findall(text.lower())


class BM25Retriever(BaseRetriever):
    def __init__(self, chunks: list[Chunk]):
        super().__init__()
        self._chunks = chunks
        self._bm25 = BM25Okapi([bm25_tokenize(chunk.text) for chunk in chunks])

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        t0 = time.perf_counter()
        scores = self._bm25.get_scores(bm25_tokenize(query))
        # Stable sort: equal scores keep corpus order, so reruns return the same list
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
        self.last_timings = {"bm25_ms": (time.perf_counter() - t0) * 1000}
        return [
            RetrievalResult(chunk=self._chunks[idx], score=float(score), rank=rank + 1)
            for rank, (idx, score) in enumerate(ranked)
        ]


# ── Hybrid ────────────────────────────────────────────────────────────────────

class HybridRetriever(BaseRetriever):
    """
    fusion="linear": alpha · dense + (1 − alpha) · BM25 on min-max normalised scores
    (the definition in docs/RQ3_search_strategies.md). fusion="rrf": Reciprocal Rank
    Fusion, which ignores score magnitudes; alpha weights the two lists' RRF terms.
    alpha=1.0 → dense only, alpha=0.0 → BM25 only.

    Both lists are cut at the same candidate_k before fusion, so changing alpha or
    the fusion method never changes which candidates are available.
    """

    def __init__(
        self,
        vector_retriever: VectorRetriever,
        bm25_retriever: BM25Retriever,
        alpha: float = 0.5,
        fusion: FusionMethod = "linear",
        candidate_k: int = 50,
        rrf_k: int = 60,
    ):
        super().__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha musi być w [0, 1], jest {alpha}")
        self._vector = vector_retriever
        self._bm25 = bm25_retriever
        self.alpha = alpha
        self.fusion = fusion
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k

    def _children(self) -> list[BaseRetriever]:
        return [self._vector, self._bm25]

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        candidate_k = max(self.candidate_k, top_k)
        vector_results = self._vector.retrieve(query, top_k=candidate_k)
        bm25_results = self._bm25.retrieve(query, top_k=candidate_k)

        t0 = time.perf_counter()
        if self.fusion == "rrf":
            fused = reciprocal_rank_fusion(vector_results, bm25_results, top_k=top_k, alpha=self.alpha, k=self.rrf_k)
        elif self.fusion == "linear":
            fused = linear_fusion(vector_results, bm25_results, top_k=top_k, alpha=self.alpha)
        else:
            raise ValueError(f"Nieznana metoda fuzji: {self.fusion}")
        self.last_timings = {
            **self._vector.last_timings,
            **self._bm25.last_timings,
            "fusion_ms": (time.perf_counter() - t0) * 1000,
        }
        return fused


# ── Reranking ─────────────────────────────────────────────────────────────────

class RerankingRetriever(BaseRetriever):
    def __init__(self, base_retriever: BaseRetriever, reranker: BaseReranker, candidate_k: int = 20):
        super().__init__()
        self._base = base_retriever
        self.reranker = reranker
        self.candidate_k = candidate_k

    def _children(self) -> list[BaseRetriever]:
        return [self._base]

    @property
    def cost_usd(self) -> float:
        return super().cost_usd + self.reranker.total_cost_usd

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        # top_k above candidate_k would make the reranker unable to fill the list
        candidates = self._base.retrieve(query, top_k=max(self.candidate_k, top_k))
        timings = dict(self._base.last_timings)
        if not candidates:
            self.last_timings = timings
            return []

        t0 = time.perf_counter()
        scores = self.reranker.score(query, [r.chunk.text for r in candidates])
        timings["rerank_ms"] = (time.perf_counter() - t0) * 1000 - self.reranker.last_backoff_ms
        timings["rerank_backoff_ms"] = self.reranker.last_backoff_ms
        self.last_timings = timings

        # Ties keep the base order, so a reranker that scores everything equally is a no-op
        order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [
            RetrievalResult(chunk=candidates[i].chunk, score=scores[i], rank=rank + 1)
            for rank, i in enumerate(order)
        ]


# ── HyDE ─────────────────────────────────────────────────────────────────────

class HyDERetriever(BaseRetriever):
    """
    Hypothetical Document Embeddings (Gao et al. 2022): the LLM writes a passage that
    would answer the question, and that passage — not the question — is embedded in
    document mode and searched for. One passage at temperature 0 instead of the
    paper's several sampled ones: reproducible, and one LLM call per query.
    """

    _SYSTEM_PROMPT = (
        "You are a product expert. Write a brief, factual product description that would "
        "answer the given question. 2-3 sentences only."
    )

    def __init__(self, vector_retriever: VectorRetriever, llm_model: str, config: Config):
        super().__init__()
        self._vector = vector_retriever
        from shared.llm_client import LLMClient
        self._llm = LLMClient(llm_model, config)

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        t0 = time.perf_counter()
        response = self._llm.generate(system_prompt=self._SYSTEM_PROMPT, user_prompt=f"Question: {query}")
        t1 = time.perf_counter()
        self._own_cost_usd += response.cost_usd
        self._own_input_tokens += response.input_tokens
        self._own_output_tokens += response.output_tokens
        logger.debug(f"HyDE hypothetical doc: {response.text[:100]}...")

        hyde_embedding = self._vector.embedder.embed([response.text])[0]
        t2 = time.perf_counter()
        results = self._vector.store.search(hyde_embedding, self._vector.collection, top_k=top_k)
        t3 = time.perf_counter()
        self.last_timings = {
            "hyde_generation_ms": (t1 - t0) * 1000,
            "query_embedding_ms": (t2 - t1) * 1000,
            "dense_search_ms": (t3 - t2) * 1000,
        }
        return results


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
    """
    kwargs: alpha, fusion, candidate_k (hybrid pool), reranker_model, rerank_candidate_k,
    llm_model (HyDE). Defaults come from config so every RQ uses the same ones.
    """
    vector = VectorRetriever(embedder, store, collection_name)

    def hybrid() -> HybridRetriever:
        return HybridRetriever(
            vector,
            BM25Retriever(chunks),
            alpha=kwargs.get("alpha", 0.5),
            fusion=kwargs.get("fusion", "linear"),
            candidate_k=kwargs.get("candidate_k", config.hybrid_candidate_k),
            rrf_k=kwargs.get("rrf_k", config.rrf_k),
        )

    if strategy == "vector":
        return vector
    if strategy == "bm25":
        return BM25Retriever(chunks)
    if strategy == "hybrid":
        return hybrid()
    if strategy == "hybrid_rerank":
        return RerankingRetriever(
            hybrid(),
            reranker=get_reranker(kwargs.get("reranker_model", "cross-encoder/ms-marco-MiniLM-L-12-v2"), config),
            candidate_k=kwargs.get("rerank_candidate_k", config.rerank_candidate_k),
        )
    if strategy == "hyde":
        return HyDERetriever(vector, llm_model=kwargs.get("llm_model", config.hyde_llm_model), config=config)

    raise ValueError(f"Nieznana strategia: {strategy}")


# ── Fusion ────────────────────────────────────────────────────────────────────

def _min_max(results: list[RetrievalResult]) -> dict[str, float]:
    if not results:
        return {}
    scores = [r.score for r in results]
    lo, hi = min(scores), max(scores)
    if hi == lo:
        # All-equal list carries no ranking signal; all-zero BM25 means no term matched
        return {r.chunk.id: (1.0 if hi > 0 else 0.0) for r in results}
    return {r.chunk.id: (r.score - lo) / (hi - lo) for r in results}


def linear_fusion(
    dense: list[RetrievalResult],
    sparse: list[RetrievalResult],
    top_k: int,
    alpha: float,
) -> list[RetrievalResult]:
    """
    Cosine and BM25 live on unrelated scales, so each list is min-max normalised over
    its own candidates first. A chunk missing from one list gets 0 there — it scored
    below that list's worst candidate (same convention as Weaviate's relativeScoreFusion).
    """
    dense_norm = _min_max(dense)
    sparse_norm = _min_max(sparse)
    chunk_map = {r.chunk.id: r.chunk for r in [*sparse, *dense]}

    fused = {
        cid: alpha * dense_norm.get(cid, 0.0) + (1 - alpha) * sparse_norm.get(cid, 0.0)
        for cid in chunk_map
    }
    # Ties broken by dense rank, then BM25 rank, so the order is deterministic
    dense_rank = {r.chunk.id: i for i, r in enumerate(dense)}
    sparse_rank = {r.chunk.id: i for i, r in enumerate(sparse)}
    worst = len(dense) + len(sparse)
    ranked = sorted(
        fused.items(),
        key=lambda x: (-x[1], dense_rank.get(x[0], worst), sparse_rank.get(x[0], worst)),
    )[:top_k]
    return [RetrievalResult(chunk=chunk_map[cid], score=score, rank=i + 1) for i, (cid, score) in enumerate(ranked)]


def reciprocal_rank_fusion(
    list_a: list[RetrievalResult],
    list_b: list[RetrievalResult],
    top_k: int,
    alpha: float = 0.5,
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
