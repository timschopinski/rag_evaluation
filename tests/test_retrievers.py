import pytest

from shared.cost_calculator import reranker_cost
from shared.rag_pipeline import IndexInfo, ensure_index, evaluate_queries, index_fingerprint
from shared.rerankers import BaseReranker
from shared.retrievers import (
    BaseRetriever,
    BM25Retriever,
    HybridRetriever,
    RerankingRetriever,
    bm25_tokenize,
    linear_fusion,
    reciprocal_rank_fusion,
)
from shared.types import Chunk, RetrievalResult


def _chunk(cid: str, text: str = "", doc_id: str | None = None) -> Chunk:
    return Chunk(id=cid, doc_id=doc_id or cid, text=text or cid)


def _results(*pairs: tuple[str, float]) -> list[RetrievalResult]:
    return [RetrievalResult(chunk=_chunk(cid), score=s, rank=i + 1) for i, (cid, s) in enumerate(pairs)]


class _Static(BaseRetriever):
    def __init__(self, results: list[RetrievalResult], cost: float = 0.0):
        super().__init__()
        self._results = results
        self._own_cost_usd = cost

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        self.last_timings = {"static_ms": 1.0}
        return self._results[:top_k]


# ── BM25 ─────────────────────────────────────────────────────────────────────

def test_tokenizer_strips_punctuation_and_case():
    assert bm25_tokenize("Sony WH-1000XM5, headphones!") == ["sony", "wh", "1000xm5", "headphones"]


def test_bm25_matches_through_punctuation():
    chunks = [_chunk("a", "Great headphones, wireless."), _chunk("b", "USB cable"), _chunk("c", "HDMI adapter")]
    top = BM25Retriever(chunks).retrieve("headphones", top_k=1)
    assert top[0].chunk.id == "a"


# ── Fusion ───────────────────────────────────────────────────────────────────

def test_linear_fusion_alpha_extremes_reproduce_each_list():
    dense = _results(("a", 0.9), ("b", 0.8), ("c", 0.1))
    sparse = _results(("c", 12.0), ("b", 5.0), ("a", 1.0))
    assert [r.chunk.id for r in linear_fusion(dense, sparse, top_k=3, alpha=1.0)] == ["a", "b", "c"]
    assert [r.chunk.id for r in linear_fusion(dense, sparse, top_k=3, alpha=0.0)] == ["c", "b", "a"]


def test_linear_fusion_uses_normalised_scores():
    # Raw BM25 scores are ~10x cosine; without normalisation BM25 would always win
    dense = _results(("a", 0.90), ("b", 0.10))
    sparse = _results(("b", 20.0), ("a", 19.0))
    fused = linear_fusion(dense, sparse, top_k=2, alpha=0.5)
    # a: 0.5*1 + 0.5*0 = 0.5, b: 0.5*0 + 0.5*1 = 0.5 → tie, broken by dense rank
    assert [r.chunk.id for r in fused] == ["a", "b"]
    assert fused[0].score == pytest.approx(0.5)


def test_linear_fusion_missing_candidate_scores_zero_there():
    dense = _results(("a", 0.9), ("b", 0.5))
    sparse = _results(("c", 10.0), ("a", 2.0))
    fused = {r.chunk.id: r.score for r in linear_fusion(dense, sparse, top_k=3, alpha=0.5)}
    assert fused["b"] == pytest.approx(0.0)   # last in dense, absent from BM25
    assert fused["c"] == pytest.approx(0.5)   # absent from dense
    assert fused["a"] == pytest.approx(0.5)


def test_all_zero_bm25_contributes_nothing():
    dense = _results(("a", 0.9), ("b", 0.5))
    sparse = _results(("b", 0.0), ("a", 0.0))
    assert [r.chunk.id for r in linear_fusion(dense, sparse, top_k=2, alpha=0.3)] == ["a", "b"]


def test_rrf_prefers_items_in_both_lists():
    fused = reciprocal_rank_fusion(_results(("a", 1), ("b", 1)), _results(("c", 1), ("b", 1)), top_k=3)
    assert fused[0].chunk.id == "b"


def test_hybrid_candidates_come_from_the_shared_pool_only():
    # d55 has the best BM25 score but lies outside the dense pool; s55 the reverse
    dense = _Static(_results(*[(f"d{i}", 1 - i / 100) for i in range(60)]))
    sparse = _Static(_results(*[(f"s{i}", 60 - i) for i in range(60)]))
    allowed = {f"d{i}" for i in range(50)} | {f"s{i}" for i in range(50)}
    for alpha in (0.0, 0.3, 0.7, 1.0):
        h = HybridRetriever(dense, sparse, alpha=alpha, candidate_k=50)  # type: ignore[arg-type]
        assert {r.chunk.id for r in h.retrieve("q", top_k=10)} <= allowed


# ── Reranking ────────────────────────────────────────────────────────────────

class _ReverseReranker(BaseReranker):
    def __init__(self):
        super().__init__("fake")

    def score(self, query: str, documents: list[str]) -> list[float]:
        self.total_cost_usd += 0.002
        return [float(i) for i in range(len(documents))]


def test_reranker_reorders_and_cost_is_aggregated():
    base = _Static(_results(("a", 3), ("b", 2), ("c", 1)), cost=0.01)
    rr = RerankingRetriever(base, _ReverseReranker(), candidate_k=3)
    out = rr.retrieve("q", top_k=2)
    assert [r.chunk.id for r in out] == ["c", "b"]
    assert [r.rank for r in out] == [1, 2]
    assert rr.cost_usd == pytest.approx(0.012)
    assert set(rr.last_timings) == {"static_ms", "rerank_ms", "rerank_backoff_ms"}



class _ThrottledReranker(BaseReranker):
    """Sleeps like a rate-limit backoff and reports it, as CohereReranker does."""

    def __init__(self):
        super().__init__("fake")

    def score(self, query: str, documents: list[str]) -> list[float]:
        import time
        time.sleep(0.2)
        self.last_backoff_ms = 200.0
        return [0.0] * len(documents)


def test_rate_limit_backoff_is_not_counted_as_rerank_latency():
    base = _Static(_results(("a", 3), ("b", 2)))
    rr = RerankingRetriever(base, _ThrottledReranker(), candidate_k=2)
    rr.retrieve("q", top_k=2)
    assert rr.last_timings["rerank_backoff_ms"] == 200.0
    assert rr.last_timings["rerank_ms"] < 100

def test_reranker_cost_units():
    assert reranker_cost("cohere-rerank-3.5", search_units=1000) == pytest.approx(2.0)
    assert reranker_cost("jina-reranker-v2-base-multilingual", tokens=1_000_000) == pytest.approx(0.02)
    assert reranker_cost("cross-encoder/ms-marco-MiniLM-L-12-v2", search_units=5, tokens=5) == 0.0


# ── Pipeline ─────────────────────────────────────────────────────────────────

class _FakeStore:
    def __init__(self):
        self.points: dict[str, int] = {}

    def collection_exists(self, coll: str) -> bool:
        return coll in self.points

    def count(self, coll: str) -> int:
        return self.points[coll]

    def create_collection(self, coll, vector_size, recreate=False):
        self.points[coll] = 0

    def index(self, chunks, embeddings, coll):
        self.points[coll] = len(chunks)


class _FakeEmbedder:
    total_cost_usd = 0.0

    def __init__(self):
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        return [[1.0, 0.0] for _ in texts]


def test_index_reused_only_when_unchanged(tmp_path):
    chunks = [_chunk("a", "x"), _chunk("b", "y")]
    store, emb = _FakeStore(), _FakeEmbedder()
    coll = f"c_{index_fingerprint(chunks, 'm')}"
    meta = tmp_path / "index_meta.json"

    first = ensure_index(chunks, emb, store, coll, meta)  # type: ignore[arg-type]
    second = ensure_index(chunks, emb, store, coll, meta)  # type: ignore[arg-type]
    assert emb.calls == 1 and not first.reused and second.reused
    assert second.indexing_ms == first.indexing_ms and second.dims == 2

    changed = [_chunk("a", "x"), _chunk("b", "z")]
    assert index_fingerprint(changed, "m") != index_fingerprint(chunks, "m")
    assert index_fingerprint(chunks, "other") != index_fingerprint(chunks, "m")


def test_evaluate_queries_reports_retrieval_cost_and_stage_latency():
    from shared.config import Config

    base = _Static([RetrievalResult(_chunk("c1", doc_id="p1"), 1.0, 1),
                    RetrievalResult(_chunk("c2", doc_id="p2"), 0.5, 2)], cost=0.0)
    rr = RerankingRetriever(base, _ReverseReranker(), candidate_k=2)
    qa = [{"question_id": "q1", "question": "?", "source_product_id": "p1"},
          {"question_id": "q2", "question": "?", "source_product_id": "p2"}]
    index = IndexInfo(num_chunks=2, dims=2, indexing_ms=5.0, indexing_cost_usd=0.0, avg_chunk_tokens=1.0)

    metrics, rows = evaluate_queries(rr, None, qa, Config(), index, generate=False, extra_ks=(1, 3, 5, 10))
    assert metrics["cost_retrieval_usd"] == pytest.approx(0.004)
    assert metrics["cost_per_query_usd"] == pytest.approx(0.002)
    assert "avg_rerank_latency_ms" in metrics and "rerank_ms" in rows[0]
    # Reranker reverses the list: p2 first, so q2 hits at rank 1 and q1 at rank 2
    assert [r["mrr@10"] for r in rows] == [0.5, 1.0]
    assert metrics["indexing_latency_ms"] == 5.0
