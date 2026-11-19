"""
Index → retrieve → generate → RAGAS for one configuration.

Every RQ runs this same loop and changes only its inputs (chunks, embedder, retriever),
so the measured difference comes from the variable under test and not from
diverging copies of the evaluation code.
"""

import hashlib
import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from shared.chunkers import count_tokens
from shared.config import Config
from shared.embedders import BaseEmbedder
from shared.llm_client import RAG_REFUSAL_ANSWER, RAG_SYSTEM_PROMPT, LLMClient, build_rag_prompt
from shared.metrics import (
    BEHAVIOR_FIELDS,
    BehaviorSample,
    RagasSample,
    evaluate_ragas_batch,
    evaluate_retrieval_only,
    is_refusal,
    judge_answer_correctness,
    judge_behavior,
    retrieval_metrics_at_ks,
)
from shared.retrievers import BaseRetriever, VectorRetriever
from shared.types import Chunk, RetrievalResult
from shared.vector_store import VectorStore

logger = logging.getLogger(__name__)

_FLOAT32_BYTES = 4

# (qa pair, retrieved list) -> contexts in the order the LLM sees them, or None to skip
# the question. Default: the top_k retrieved chunks in rank order
ContextBuilder = Callable[[dict, list[RetrievalResult]], list[str] | None]
# retrieved list -> True to pass the question to the LLM, False to refuse without calling it
# (RQ5 confidence gate on the retrieval score)
RetrievalGate = Callable[[list[RetrievalResult]], bool]


@dataclass
class IndexInfo:
    """One-off indexing figures, reported with every run that queries the index (RQ6)."""
    num_chunks: int
    dims: int
    indexing_ms: float
    indexing_cost_usd: float
    avg_chunk_tokens: float
    reused: bool = False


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


def build_index(chunks: list[Chunk], embedder: BaseEmbedder, store: VectorStore, coll: str) -> IndexInfo:
    cost_before = embedder.total_cost_usd
    t0 = time.perf_counter()
    dims = index_chunks(chunks, embedder, store, coll, recreate=True)
    return IndexInfo(
        num_chunks=len(chunks),
        dims=dims,
        indexing_ms=(time.perf_counter() - t0) * 1000,
        indexing_cost_usd=embedder.total_cost_usd - cost_before,
        avg_chunk_tokens=avg_chunk_tokens(chunks),
    )


def index_fingerprint(chunks: list[Chunk], embedding_model: str) -> str:
    """Changes whenever the chunks or the model change, so a stale index is never reused."""
    h = hashlib.sha256(embedding_model.encode())
    for c in chunks:
        h.update(c.id.encode())
        h.update(b"\0")
        h.update(c.text.encode())
        h.update(b"\0")
    return h.hexdigest()[:10]


def ensure_index(
    chunks: list[Chunk],
    embedder: BaseEmbedder,
    store: VectorStore,
    coll: str,
    meta_path: Path,
) -> IndexInfo:
    """
    Reuses an existing collection when its name (which must embed index_fingerprint)
    and point count match. Indexing bge-m3 on CPU takes ~10 min, and RQ3 queries one
    index with every strategy. The original build's time and cost are kept in
    meta_path, so reused runs report the same one-off figures as the first one.
    """
    meta: dict = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if coll in meta and store.collection_exists(coll) and store.count(coll) == len(chunks):
        info = IndexInfo(**{**meta[coll], "reused": True})
        logger.info(f"Używam istniejącego indeksu '{coll}' ({info.num_chunks} chunków, dims={info.dims})")
        return info

    info = build_index(chunks, embedder, store, coll)
    meta[coll] = {k: v for k, v in asdict(info).items() if k != "reused"}
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2))
    return info


@dataclass
class FixedIndex:
    """The RQ1–RQ3 fixed stack: chunks, embedder and the Qdrant index built from them."""
    chunks: list[Chunk]
    embedder: BaseEmbedder
    index: IndexInfo
    collection: str
    chunking_cost: float


def load_fixed_index(config: Config, store: VectorStore, index_meta: Path, prefix: str = "rq3") -> FixedIndex:
    """
    Chunks with config.default_chunk_size / overlap and indexes them with
    config.default_embedding_model, reusing the existing collection when the fingerprint
    matches (RQ4 and RQ5 query the RQ3 index; nothing is re-embedded).
    """
    from shared.chunkers import chunk_with_cost
    from shared.document_loader import load_documents
    from shared.embedders import get_embedder

    docs = load_documents()
    chunks, chunking_cost = chunk_with_cost(
        docs, strategy="fixed", config=config,
        chunk_size=config.default_chunk_size, overlap=config.default_chunk_overlap,
    )
    model = config.default_embedding_model
    embedder = get_embedder(model, config)
    slug = model.split("/")[-1].lower().replace("-", "_").replace(".", "_")
    coll = f"{prefix}_{slug}_{index_fingerprint(chunks, model)}"
    index = ensure_index(chunks, embedder, store, coll, index_meta)
    logger.info(f"Loaded {len(docs)} documents, {len(chunks)} chunks (avg {index.avg_chunk_tokens:.0f} tokens), "
                f"index '{coll}'")
    return FixedIndex(chunks, embedder, index, coll, chunking_cost)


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
    """Builds a fresh vector index and evaluates plain vector search on it (RQ1, RQ2)."""
    store = VectorStore(config.qdrant_host, config.qdrant_port)
    index = build_index(chunks, embedder, store, coll)
    retriever = VectorRetriever(embedder, store, coll)
    return evaluate_queries(
        retriever, embedder, qa_pairs, config, index,
        generate=generate, chunking_cost=chunking_cost, extra_ks=extra_ks,
    )


def evaluate_queries(
    retriever: BaseRetriever,
    embedder: BaseEmbedder | None,
    qa_pairs: list[dict],
    config: Config,
    index: IndexInfo,
    generate: bool = True,
    chunking_cost: float = 0.0,
    extra_ks: Sequence[int] = (),
    top_k: int | None = None,
    llm_model: str | None = None,
    retrieve_k: int | None = None,
    context_builder: ContextBuilder | None = None,
    ragas_metrics: Sequence[str] | None = None,
    judge_correctness: bool = False,
    system_prompt: str | None = None,
    gate: RetrievalGate | None = None,
    judge_behaviour: bool = False,
) -> tuple[dict, list[dict]]:
    """
    The LLM sees exactly top_k contexts (default config.default_top_k; RQ4 varies it).
    extra_ks only widens the retrieved list for rank metrics (e.g. recall@10), so
    generation stays controlled.

    embedder is the one the retriever embeds queries with (None for BM25); only its
    cost delta over this call is attributed to the run.

    context_builder replaces the default "top_k in rank order" (RQ4 Lost in the Middle
    places the relevant chunk at a fixed position); questions it returns None for are
    left out of every metric. judge_correctness adds answer_correctness against the
    reference answer (shared/metrics.py: judge_answer_correctness).

    RQ5: system_prompt replaces RAG_SYSTEM_PROMPT; a gate that rejects the retrieved list
    answers with RAG_REFUSAL_ANSWER and skips the LLM call (no generation cost or latency);
    judge_behaviour adds the behaviour judge (refusal, expected behaviour, unsupported
    claims, wrong entity) from the qa pair's expected_behavior (default "answer").
    ragas_metrics=() skips RAGAS, for questions without a reference answer.
    """
    top_k = top_k if top_k is not None else config.default_top_k
    retrieve_k = retrieve_k if retrieve_k is not None else max([top_k, *extra_ks])
    llm_model = llm_model or config.default_llm_model
    system_prompt = system_prompt or RAG_SYSTEM_PROMPT
    run_ragas = ragas_metrics is None or len(ragas_metrics) > 0

    llm = LLMClient(llm_model, config) if generate else None
    embed_cost_before = embedder.total_cost_usd if embedder is not None else 0.0
    retrieval_cost_before = retriever.cost_usd
    retrieval_in_before = retriever.input_tokens
    retrieval_out_before = retriever.output_tokens

    per_query: list[dict] = []
    ragas_samples: list[RagasSample] = []
    behaviour_samples: list[BehaviorSample] = []
    skipped = 0
    tokens_in = 0
    tokens_out = 0
    generation_cost = 0.0
    timing_keys: list[str] = []

    for qa in qa_pairs:
        question = qa["question"]
        ground_truth = qa.get("ground_truth_answer", "")
        source_id = qa.get("source_product_id", "")

        t0 = time.perf_counter()
        results = retriever.retrieve(question, top_k=retrieve_k)
        # Rate-limit backoff is a property of the API key, not of the strategy
        retrieval_ms = (time.perf_counter() - t0) * 1000 - retriever.last_timings.get("rerank_backoff_ms", 0.0)

        retrieved_doc_ids = [r.chunk.doc_id for r in results]
        relevant_ids = [source_id] if source_id else []
        if context_builder is None:
            contexts = [r.chunk.text for r in results[:top_k]]
        else:
            built = context_builder(qa, results)
            if built is None:
                skipped += 1
                continue
            contexts = built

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
        # The strategy's own score scale (cosine, BM25, fused, reranker); RQ5 thresholds it
        row["top1_score"] = results[0].score if results else float("nan")
        for stage, ms in retriever.last_timings.items():
            row[stage] = ms
            if stage not in timing_keys:
                timing_keys.append(stage)
        row["generation_latency_ms"] = 0.0

        if llm is not None:
            passed = gate is None or gate(results)
            if passed:
                t1 = time.perf_counter()
                response = llm.generate(system_prompt=system_prompt, user_prompt=build_rag_prompt(question, contexts))
                row["generation_latency_ms"] = (time.perf_counter() - t1) * 1000
                tokens_in += response.input_tokens
                tokens_out += response.output_tokens
                generation_cost += response.cost_usd
                answer, provider_refused = response.text, response.refused
                row["input_tokens"] = response.input_tokens
                row["output_tokens"] = response.output_tokens
            else:
                answer, provider_refused = RAG_REFUSAL_ANSWER, False
                row["input_tokens"] = row["output_tokens"] = 0
            if gate is not None:
                row["gated"] = float(not passed)
            row["refusal"] = float(is_refusal(answer))
            row["provider_refusal"] = float(provider_refused)
            # Kept so failed judge calls can be re-scored later without regenerating
            row["answer"] = answer
            ragas_samples.append(RagasSample(question, answer, contexts, ground_truth))
            if judge_behaviour:
                behaviour_samples.append(BehaviorSample(
                    question=question, answer=answer, contexts=contexts,
                    expected=qa.get("expected_behavior", "answer"),
                    reference=qa.get("reference_answer") or ground_truth or None,
                    answerable_part=qa.get("answerable_part"), missing_part=qa.get("missing_part"),
                    false_premise=qa.get("false_premise"),
                ))

        row["total_latency_ms"] = row["retrieval_latency_ms"] + row["generation_latency_ms"]
        per_query.append(row)

    query_embedding_cost = (embedder.total_cost_usd if embedder is not None else 0.0) - embed_cost_before
    # HyDE's LLM call and API rerankers; part of serving, unlike the RAGAS judge
    retrieval_cost = retriever.cost_usd - retrieval_cost_before
    retrieval_in = retriever.input_tokens - retrieval_in_before
    retrieval_out = retriever.output_tokens - retrieval_out_before

    ragas = evaluate_ragas_batch(ragas_samples, config, ragas_metrics) if ragas_samples and run_ragas else None
    if ragas:
        # ragas_samples is appended in lockstep with per_query, so order matches
        for row, sample_scores in zip(per_query, ragas.per_sample, strict=True):
            row.update(sample_scores)
    correctness = None
    if judge_correctness and ragas_samples:
        correctness = judge_answer_correctness(
            [x.question for x in ragas_samples], [x.answer for x in ragas_samples],
            [x.ground_truth for x in ragas_samples], config,
        )
        for row, score in zip(per_query, correctness.per_sample, strict=True):
            row["answer_correctness"] = score
    behaviour = judge_behavior(behaviour_samples, config) if behaviour_samples else None
    if behaviour:
        for row, verdict in zip(per_query, behaviour.per_sample, strict=True):
            row.update({f"judge_{k}": v for k, v in verdict.items()})

    n = len(per_query)

    def avg(key: str) -> float:
        return sum(m.get(key, 0.0) for m in per_query) / n if n else 0.0

    eval_cost = ((ragas.cost_usd if ragas else 0.0) + (correctness.cost_usd if correctness else 0.0)
                 + (behaviour.cost_usd if behaviour else 0.0))
    serving_cost = query_embedding_cost + retrieval_cost + generation_cost
    retrieval_latencies = np.array([m["retrieval_latency_ms"] for m in per_query]) if n else np.zeros(1)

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
        # HyDE and API rerankers have heavy tails that a mean hides
        "p50_retrieval_latency_ms": float(np.percentile(retrieval_latencies, 50)),
        "p95_retrieval_latency_ms": float(np.percentile(retrieval_latencies, 95)),
        "avg_generation_latency_ms": avg("generation_latency_ms"),
        "latency_ms": avg("retrieval_latency_ms") + avg("generation_latency_ms"),
        "total_latency_ms": avg("total_latency_ms"),
        "indexing_latency_ms": index.indexing_ms,
        "embedding_dims": index.dims,
        # Raw float32 vectors only; Qdrant's HNSW graph and payload are not included
        "index_size_mb": index.num_chunks * index.dims * _FLOAT32_BYTES / 1_000_000,
        # System tokens (answer generation + HyDE); judge tokens are tracked as eval_*
        "token_count_input": tokens_in + retrieval_in,
        "token_count_output": tokens_out + retrieval_out,
        "token_count_retrieval_input": retrieval_in,
        "token_count_retrieval_output": retrieval_out,
        "cost_usd": chunking_cost + index.indexing_cost_usd + serving_cost + eval_cost,
        "cost_chunking_usd": chunking_cost,
        "cost_indexing_usd": index.indexing_cost_usd,
        "cost_query_embedding_usd": query_embedding_cost,
        "cost_retrieval_usd": retrieval_cost,
        "cost_generation_usd": generation_cost,
        "cost_eval_usd": eval_cost,
        "cost_per_query_usd": serving_cost / n if n else 0.0,
        "num_chunks": index.num_chunks,
        "avg_chunk_tokens": index.avg_chunk_tokens,
        "eval_pairs": n,
        "skipped_questions": skipped,
    }
    for stage in timing_keys:
        metrics[f"avg_{stage.removesuffix('_ms')}_latency_ms"] = avg(stage)
    if llm is not None and n:
        metrics["refusal_rate"] = avg("refusal")
        metrics["provider_refusal_rate"] = avg("provider_refusal")
        metrics["avg_input_tokens"] = tokens_in / n
        metrics["avg_output_tokens"] = tokens_out / n
    if ragas:
        metrics.update(ragas.means)
        metrics["eval_token_count_input"] = ragas.input_tokens
        metrics["eval_token_count_output"] = ragas.output_tokens
        metrics["ragas_failed_samples"] = max(ragas.failed_counts.values(), default=0)
    if correctness:
        valid = [x for x in correctness.per_sample if x == x]
        metrics["answer_correctness"] = sum(valid) / len(valid) if valid else float("nan")
        metrics["correctness_failed_samples"] = len(correctness.per_sample) - len(valid)
        metrics["eval_token_count_input"] = metrics.get("eval_token_count_input", 0) + correctness.input_tokens
        metrics["eval_token_count_output"] = metrics.get("eval_token_count_output", 0) + correctness.output_tokens
    if gate is not None and n:
        metrics["gated_rate"] = avg("gated")
    if behaviour:
        for field in BEHAVIOR_FIELDS:
            valid = [r[f"judge_{field}"] for r in per_query if r[f"judge_{field}"] == r[f"judge_{field}"]]
            metrics[f"judge_{field}_rate"] = sum(valid) / len(valid) if valid else float("nan")
        metrics["behaviour_failed_samples"] = sum(
            1 for r in per_query if any(r[f"judge_{f}"] != r[f"judge_{f}"] for f in BEHAVIOR_FIELDS))
        metrics["eval_token_count_input"] = metrics.get("eval_token_count_input", 0) + behaviour.input_tokens
        metrics["eval_token_count_output"] = metrics.get("eval_token_count_output", 0) + behaviour.output_tokens
    return metrics, per_query
