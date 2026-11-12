"""
Index → retrieve → generate → RAGAS for one configuration.

Every RQ runs this same loop and changes only its inputs (chunks, embedder, ...),
so the measured difference comes from the variable under test and not from
diverging copies of the evaluation code.
"""

import logging
import time
from collections.abc import Sequence

from shared.chunkers import count_tokens
from shared.config import Config
from shared.embedders import BaseEmbedder
from shared.llm_client import RAG_SYSTEM_PROMPT, LLMClient, build_rag_prompt
from shared.metrics import RagasSample, evaluate_ragas_batch, evaluate_retrieval_only, retrieval_metrics_at_ks
from shared.retrievers import VectorRetriever
from shared.types import Chunk
from shared.vector_store import VectorStore

logger = logging.getLogger(__name__)

_FLOAT32_BYTES = 4


def index_chunks(chunks: list[Chunk], embedder: BaseEmbedder, store: VectorStore, coll: str, recreate: bool) -> int:
    """Returns the vector dimensionality actually stored."""
    precomputed = [c.embedding for c in chunks if c.embedding is not None]
    if precomputed and len(precomputed) != len(chunks):
        raise ValueError("Część chunków ma gotowe embeddingi, a część nie — indeks byłby niespójny")
    if precomputed:
        # Late chunking embeddings must not be recomputed — that would erase the strategy
        embeddings = precomputed
    else:
        embeddings = embedder.embed([c.text for c in chunks])
    # Dims come from the vectors, not the embedder metadata: Matryoshka truncation
    # and unknown local models would otherwise create a mismatched collection
    dims = len(embeddings[0])
    store.create_collection(coll, vector_size=dims, recreate=recreate)
    store.index(chunks, embeddings, coll)
    return dims


def avg_chunk_tokens(chunks: list[Chunk]) -> float:
    if not chunks:
        return 0.0
    return sum(count_tokens(c.text) for c in chunks) / len(chunks)


def evaluate_rag(
    chunks: list[Chunk],
    embedder: BaseEmbedder,
    qa_pairs: list[dict],
    config: Config,
    coll: str,
    generate: bool = True,
    chunking_cost: float = 0.0,
    extra_ks: Sequence[int] = (),
) -> tuple[dict, list[dict]]:
    """
    The LLM always sees exactly config.default_top_k contexts. extra_ks only widens
    the retrieved list for rank metrics (e.g. recall@10), so generation stays controlled.
    """
    top_k = config.default_top_k
    retrieve_k = max([top_k, *extra_ks])

    store = VectorStore(config.qdrant_host, config.qdrant_port)
    t_index = time.perf_counter()
    dims = index_chunks(chunks, embedder, store, coll, recreate=True)
    indexing_ms = (time.perf_counter() - t_index) * 1000
    # One-off cost, reported separately from per-query cost for the RQ6 Pareto analysis
    indexing_cost = embedder.total_cost_usd

    retriever = VectorRetriever(embedder, store, coll)
    llm = LLMClient(config.default_llm_model, config) if generate else None

    per_query: list[dict] = []
    ragas_samples: list[RagasSample] = []
    tokens_in = 0
    tokens_out = 0
    generation_cost = 0.0

    for qa in qa_pairs:
        question = qa["question"]
        ground_truth = qa.get("ground_truth_answer", "")
        source_id = qa.get("source_product_id", "")

        t0 = time.perf_counter()
        results = retriever.retrieve(question, top_k=retrieve_k)
        retrieval_ms = (time.perf_counter() - t0) * 1000

        retrieved_doc_ids = [r.chunk.doc_id for r in results]
        relevant_ids = [source_id] if source_id else []
        contexts = [r.chunk.text for r in results[:top_k]]

        row = {"question_id": qa["question_id"]}
        row |= evaluate_retrieval_only(
            question=question,
            retrieved_chunks=contexts,
            relevant_chunk_ids=relevant_ids,
            retrieved_chunk_ids=retrieved_doc_ids[:top_k],
            k=top_k,
        )
        if extra_ks:
            row |= retrieval_metrics_at_ks(retrieved_doc_ids, relevant_ids, extra_ks)
        row["retrieval_latency_ms"] = retrieval_ms
        row["generation_latency_ms"] = 0.0

        if llm is not None:
            t1 = time.perf_counter()
            response = llm.generate(
                system_prompt=RAG_SYSTEM_PROMPT,
                user_prompt=build_rag_prompt(question, contexts),
            )
            row["generation_latency_ms"] = (time.perf_counter() - t1) * 1000
            tokens_in += response.input_tokens
            tokens_out += response.output_tokens
            generation_cost += response.cost_usd
            ragas_samples.append(RagasSample(question, response.text, contexts, ground_truth))

        per_query.append(row)

    query_embedding_cost = embedder.total_cost_usd - indexing_cost

    ragas = evaluate_ragas_batch(ragas_samples, config) if ragas_samples else None
    if ragas:
        # ragas_samples is appended in lockstep with per_query, so order matches
        for row, sample_scores in zip(per_query, ragas.per_sample, strict=True):
            row.update(sample_scores)

    n = len(per_query)

    def avg(key: str) -> float:
        return sum(m.get(key, 0.0) for m in per_query) / n if n else 0.0

    eval_cost = ragas.cost_usd if ragas else 0.0
    serving_cost = query_embedding_cost + generation_cost

    metrics = {
        f"precision_at_{top_k}": avg(f"precision@{top_k}"),
        f"recall_at_{top_k}": avg(f"recall@{top_k}"),
        "mrr": avg("mrr"),
        f"ndcg_at_{top_k}": avg(f"ndcg@{top_k}"),
    }
    for k in sorted(set(extra_ks)):
        for name in ("precision", "recall", "ndcg", "mrr"):
            metrics[f"{name}_at_{k}"] = avg(f"{name}@{k}")
    metrics |= {
        # Includes embedding the query, so API models pay a network round trip here
        "avg_retrieval_latency_ms": avg("retrieval_latency_ms"),
        "avg_generation_latency_ms": avg("generation_latency_ms"),
        "latency_ms": avg("retrieval_latency_ms") + avg("generation_latency_ms"),
        "indexing_latency_ms": indexing_ms,
        "embedding_dims": dims,
        # Raw float32 vectors only; Qdrant's HNSW graph and payload are not included
        "index_size_mb": len(chunks) * dims * _FLOAT32_BYTES / 1_000_000,
        # System tokens only (answer generation); judge tokens are tracked as eval_*
        "token_count_input": tokens_in,
        "token_count_output": tokens_out,
        "cost_usd": chunking_cost + indexing_cost + serving_cost + eval_cost,
        "cost_chunking_usd": chunking_cost,
        "cost_indexing_usd": indexing_cost,
        "cost_query_embedding_usd": query_embedding_cost,
        "cost_generation_usd": generation_cost,
        "cost_eval_usd": eval_cost,
        "cost_per_query_usd": serving_cost / n if n else 0.0,
        "num_chunks": len(chunks),
        "avg_chunk_tokens": avg_chunk_tokens(chunks),
        "eval_pairs": n,
    }
    if ragas:
        metrics.update(ragas.means)
        metrics["eval_token_count_input"] = ragas.input_tokens
        metrics["eval_token_count_output"] = ragas.output_tokens
        metrics["ragas_failed_samples"] = max(ragas.failed_counts.values())
    return metrics, per_query
