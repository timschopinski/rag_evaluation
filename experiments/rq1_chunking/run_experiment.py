"""
RQ1: Impact of chunking strategy on RAG quality.

Experiments:
  E1.1 — Fixed-size chunk sizes: 256 / 512 / 1024 tokens, overlap=0
  E1.2 — Overlap: 0% / 10% / 20% at optimal size from E1.1
  E1.3 — Strategies: semantic / propositional / late vs best fixed-size

Fixed (controlled):
  embedding_model = text-embedding-3-small
  llm_model       = gpt-4o-mini
  retrieval       = vector search
  top_k           = 5
  RAGAS judge     = config.eval_llm_model / config.eval_embedding_model

Run all:   python experiments/rq1_chunking/run_experiment.py
Run some:  python experiments/rq1_chunking/run_experiment.py --config rq1-fixed-512-overlap0pct rq1-fixed-1024-overlap0pct
Skip gen:  python experiments/rq1_chunking/run_experiment.py --no-generate
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import mlflow

from shared.chunkers import chunk_with_cost
from shared.config import Config
from shared.document_loader import load_documents
from shared.embedders import get_embedder
from shared.experiment_runner import ExperimentRunner
from shared.llm_client import LLMClient, RAG_SYSTEM_PROMPT, build_rag_prompt
from shared.metrics import RAGAS_METRIC_NAMES, RagasSample, evaluate_ragas_batch, evaluate_retrieval_only
from shared.retrievers import VectorRetriever
from shared.types import Chunk
from shared.vector_store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

EXPERIMENT_NAME = "RQ1_chunking"
RESULTS_DIR = Path("results/rq1_chunking")
QA_PATH = Path("data/qa_dataset/in_scope_qa.jsonl")

EVAL_SAMPLE = 50  # QA pairs per config — increase for final run

CONFIGS = [
    # E1.1 — fixed-size chunk sizes
    {"strategy": "fixed", "chunk_size": 256, "overlap": 0.0},
    {"strategy": "fixed", "chunk_size": 512, "overlap": 0.0},
    {"strategy": "fixed", "chunk_size": 1024, "overlap": 0.0},
    # E1.2 — overlap at 512 tokens
    {"strategy": "fixed", "chunk_size": 512, "overlap": 0.1},
    {"strategy": "fixed", "chunk_size": 512, "overlap": 0.2},
    # E1.3 — alternative strategies
    {"strategy": "semantic"},
    {"strategy": "propositional"},
    # E1.4 — late chunking (needs a long-context embedder, so it runs on
    # config.late_chunking_embedding_model). It is compared only against the naive
    # "sentence" control on the SAME model and SAME boundaries, not against E1.1–E1.3.
    {"strategy": "sentence", "chunk_size": 512, "embedding": "late_chunking"},
    {"strategy": "late", "chunk_size": 512, "embedding": "late_chunking"},
]


def embedding_model_for(params: dict, config: Config) -> str:
    if params.get("embedding") == "late_chunking":
        return config.late_chunking_embedding_model
    return config.default_embedding_model


def collection_name(params: dict) -> str:
    return run_name(params).replace("-", "_")


def run_name(params: dict) -> str:
    strategy = params["strategy"]
    if strategy == "fixed":
        size = params.get("chunk_size", 512)
        overlap = int(params.get("overlap", 0.0) * 100)
        return f"rq1-fixed-{size}-overlap{overlap}pct"
    if params.get("embedding") == "late_chunking":
        return f"rq1-latepair-{strategy}-{params.get('chunk_size', 512)}"
    return f"rq1-{strategy}"


def load_qa(path: Path, n: int) -> list[dict]:
    pairs = []
    with path.open() as f:
        for line in f:
            pairs.append(json.loads(line))
    return pairs[:n]


def build_chunks(docs, params: dict, config: Config) -> tuple[list[Chunk], float]:
    strategy = params["strategy"]
    kwargs = {k: v for k, v in params.items() if k not in ("strategy", "embedding")}
    return chunk_with_cost(docs, strategy=strategy, config=config, **kwargs)


def index_chunks(
    chunks: list[Chunk],
    embedder,
    store: VectorStore,
    coll: str,
    recreate: bool,
) -> None:
    precomputed = [c.embedding for c in chunks if c.embedding is not None]
    if precomputed and len(precomputed) != len(chunks):
        raise ValueError("Część chunków ma gotowe embeddingi, a część nie — indeks byłby niespójny")
    dims = len(precomputed[0]) if precomputed else embedder.dims
    store.create_collection(coll, vector_size=dims, recreate=recreate)
    if store.count(coll) == len(chunks) and not recreate:
        logger.info(f"Collection '{coll}' already indexed — skipping")
        return
    # Late chunking embeddings must not be recomputed — that would erase the strategy
    embeddings = precomputed or embedder.embed([c.text for c in chunks])
    store.index(chunks, embeddings, coll)


def evaluate_config(
    params: dict,
    chunks: list[Chunk],
    qa_pairs: list[dict],
    config: Config,
    coll: str,
    generate: bool = True,
    chunking_cost: float = 0.0,
) -> tuple[dict, list[dict]]:
    embedder = get_embedder(embedding_model_for(params, config), config)
    store = VectorStore(config.qdrant_host, config.qdrant_port)
    index_chunks(chunks, embedder, store, coll, recreate=True)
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
        results = retriever.retrieve(question, top_k=config.default_top_k)
        retrieval_ms = (time.perf_counter() - t0) * 1000

        contexts = [r.chunk.text for r in results]
        retrieved_doc_ids = [r.chunk.doc_id for r in results]
        relevant_ids = [source_id] if source_id else []

        row = {"question_id": qa["question_id"]}
        row |= evaluate_retrieval_only(
            question=question,
            retrieved_chunks=contexts,
            relevant_chunk_ids=relevant_ids,
            retrieved_chunk_ids=retrieved_doc_ids,
            k=config.default_top_k,
        )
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
    k = config.default_top_k

    def avg(key: str) -> float:
        return sum(m.get(key, 0.0) for m in per_query) / n if n else 0.0

    eval_cost = ragas.cost_usd if ragas else 0.0
    serving_cost = query_embedding_cost + generation_cost

    metrics = {
        f"precision_at_{k}": avg(f"precision@{k}"),
        f"recall_at_{k}": avg(f"recall@{k}"),
        "mrr": avg("mrr"),
        f"ndcg_at_{k}": avg(f"ndcg@{k}"),
        "avg_retrieval_latency_ms": avg("retrieval_latency_ms"),
        "avg_generation_latency_ms": avg("generation_latency_ms"),
        "latency_ms": avg("retrieval_latency_ms") + avg("generation_latency_ms"),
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


def avg_chunk_tokens(chunks: list[Chunk]) -> float:
    from shared.chunkers import count_tokens
    if not chunks:
        return 0.0
    return sum(count_tokens(c.text) for c in chunks) / len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", nargs="+", default=None, help="Run only these configs (run names)")
    parser.add_argument("--no-generate", action="store_true", help="Skip LLM generation, retrieval metrics only")
    parser.add_argument("--eval-sample", type=int, default=EVAL_SAMPLE)
    args = parser.parse_args()

    config = Config.load()
    config.require_openai()

    runner = ExperimentRunner(
        EXPERIMENT_NAME, RESULTS_DIR, config.mlflow_tracking_uri, config.mlflow_artifact_root
    )

    docs = load_documents()
    qa_pairs = load_qa(QA_PATH, args.eval_sample)
    logger.info(f"Loaded {len(docs)} documents, {len(qa_pairs)} QA pairs")

    configs_to_run = CONFIGS
    if args.config:
        unknown = set(args.config) - {run_name(p) for p in CONFIGS}
        if unknown:
            logger.error(f"Nieznane configi: {sorted(unknown)}. Dostępne: {[run_name(p) for p in CONFIGS]}")
            sys.exit(1)
        configs_to_run = [p for p in CONFIGS if run_name(p) in args.config]

    for params in configs_to_run:
        rname = run_name(params)
        coll = collection_name(params)
        logger.info(f"\n{'='*60}\nRunning: {rname}\n{'='*60}")

        if params.get("embedding") == "late_chunking" and not config.jina_api_key:
            logger.warning(f"Pomijam {rname} — brak JINA_API_KEY")
            continue

        try:
            chunks, chunking_cost = build_chunks(docs, params, config)
            logger.info(f"  Chunks: {len(chunks)}, avg tokens: {avg_chunk_tokens(chunks):.0f}")

            metrics, per_query = evaluate_config(
                params, chunks, qa_pairs, config, coll,
                generate=not args.no_generate, chunking_cost=chunking_cost,
            )

            logged_params = {
                "strategy": params["strategy"],
                "chunk_size": params.get("chunk_size", "n/a"),
                "overlap_pct": int(params.get("overlap", 0.0) * 100),
                "embedding_model": embedding_model_for(params, config),
                "llm_model": config.default_llm_model,
                "top_k": config.default_top_k,
                "eval_sample": args.eval_sample,
                "chunking_llm_model": config.chunking_llm_model if params["strategy"] == "propositional" else "n/a",
                "generate": not args.no_generate,
                "eval_llm_model": config.eval_llm_model if not args.no_generate else "n/a",
                "eval_embedding_model": config.eval_embedding_model if not args.no_generate else "n/a",
            }

            with mlflow.start_run(run_name=rname):
                mlflow.log_params(logged_params)
                mlflow.log_metrics(metrics)
                per_query_path = runner.save_per_query(rname, per_query)
                mlflow.log_artifact(str(per_query_path), artifact_path="per_query")

            runner.save_to_csv(rname, logged_params, metrics)
            k = config.default_top_k
            summary = (
                f"  precision@{k}={metrics[f'precision_at_{k}']:.3f} "
                f"recall@{k}={metrics[f'recall_at_{k}']:.3f} "
                f"mrr={metrics['mrr']:.3f} "
            )
            if not args.no_generate:
                summary += " ".join(f"{m}={metrics[m]:.3f}" for m in RAGAS_METRIC_NAMES) + " "
            summary += f"latency={metrics['latency_ms']:.0f}ms cost=${metrics['cost_usd']:.4f}"
            logger.info(summary)

        except Exception as e:
            logger.error(f"Config '{rname}' failed: {e}", exc_info=True)
            continue

    logger.info(f"\nAll runs complete. Results: {RESULTS_DIR}/results.csv")
    logger.info(f"MLflow UI: mlflow ui --backend-store-uri {config.mlflow_tracking_uri}")


if __name__ == "__main__":
    main()
