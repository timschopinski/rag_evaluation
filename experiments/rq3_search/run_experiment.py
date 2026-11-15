"""
RQ3: Impact of the retrieval strategy on retrieval and end-to-end RAG quality.

Experiments:
  E3.1 — Vector search vs BM25
  E3.2 — Hybrid search: linear fusion alpha in {0.3, 0.5, 0.7}, plus RRF as a parameter-free reference
  E3.3 — Hybrid (alpha = config.rerank_base_alpha) + reranker: Cohere, Jina, two local cross-encoders
  E3.4 — HyDE vs vector search

Fixed (controlled, from RQ1–RQ2):
  chunking  = fixed-size, config.default_chunk_size tokens, config.default_chunk_overlap
  embedding = config.default_embedding_model (bge-m3), one index shared by every strategy
  LLM sees top_k = config.default_top_k contexts, llm_model = config.default_llm_model
  RAGAS judge = config.eval_llm_model / config.eval_embedding_model

Retrieval only (all configs):  python experiments/rq3_search/run_experiment.py --no-generate
One experiment:                 python experiments/rq3_search/run_experiment.py --no-generate --experiment e3.3
End-to-end (chosen configs):    python experiments/rq3_search/run_experiment.py --config rq3-strategy-vector ...
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import mlflow

from shared.chunkers import chunk_with_cost
from shared.config import Config
from shared.document_loader import load_documents
from shared.embedders import get_embedder
from shared.experiment_runner import ExperimentRunner
from shared.metrics import RAGAS_METRIC_NAMES
from shared.rag_pipeline import ensure_index, evaluate_queries, index_fingerprint
from shared.retrievers import get_retriever
from shared.vector_store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

EXPERIMENT_NAME = "RQ3_search"
RESULTS_DIR = Path("results/rq3_search")
QA_PATH = Path("data/qa_dataset/in_scope_qa.jsonl")

EVAL_SAMPLE = 300
RANK_KS = (1, 3, 5, 10)

HYBRID_ALPHAS = (0.3, 0.5, 0.7)
RERANKERS = (
    "cohere-rerank-3.5",
    "jina-reranker-v2-base-multilingual",
    "cross-encoder/ms-marco-MiniLM-L-12-v2",
    # Not in the doc's E3.3 table but in the README's; free, and the same family as the
    # bge-m3 embedder, so it shows whether a matched reranker adds anything
    "BAAI/bge-reranker-v2-m3",
)

CONFIGS = [
    {"experiment": "e3.1", "strategy": "vector"},
    {"experiment": "e3.1", "strategy": "bm25"},
    *({"experiment": "e3.2", "strategy": "hybrid", "fusion": "linear", "alpha": a} for a in HYBRID_ALPHAS),
    {"experiment": "e3.2", "strategy": "hybrid", "fusion": "rrf", "alpha": 0.5},
    *({"experiment": "e3.3", "strategy": "hybrid_rerank", "reranker_model": m} for m in RERANKERS),
    {"experiment": "e3.4", "strategy": "hyde"},
]

# Fail before loading anything: a missing key would otherwise surface after indexing
_REQUIRED_KEYS = {
    "cohere-": ("cohere_api_key", "COHERE_API_KEY"),
    "jina-": ("jina_api_key", "JINA_API_KEY"),
}


def run_name(params: dict) -> str:
    strategy = params["strategy"]
    if strategy == "hybrid":
        if params["fusion"] == "rrf":
            return "rq3-hybrid-rrf"
        return f"rq3-hybrid-alpha-{params['alpha']}"
    if strategy == "hybrid_rerank":
        return f"rq3-rerank-{params['reranker_model'].split('/')[-1].lower()}"
    return f"rq3-strategy-{strategy}"


def resolve(params: dict, config: Config) -> dict:
    """Fills in the values taken from config, so they are logged with the run."""
    out = dict(params)
    if out["strategy"] in ("hybrid", "hybrid_rerank"):
        out.setdefault("fusion", "linear")
        out.setdefault("alpha", config.rerank_base_alpha)
        out["candidate_k"] = config.hybrid_candidate_k
        if out["fusion"] == "rrf":
            out["rrf_k"] = config.rrf_k
    if out["strategy"] == "hybrid_rerank":
        out["rerank_candidate_k"] = config.rerank_candidate_k
    if out["strategy"] == "hyde":
        out["llm_model"] = config.hyde_llm_model
    return out


def missing_key(params: dict, config: Config) -> str | None:
    model = params.get("reranker_model", "")
    for prefix, (attr, env) in _REQUIRED_KEYS.items():
        if model.startswith(prefix) and not getattr(config, attr):
            return env
    return None


def load_qa(path: Path, n: int) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f][:n]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", nargs="+", default=None, help="Run only these configs (run names)")
    parser.add_argument("--experiment", nargs="+", default=None, choices=sorted({p["experiment"] for p in CONFIGS}),
                        help="Run only these experiments")
    parser.add_argument("--no-generate", action="store_true", help="Retrieval metrics only, no LLM cost")
    parser.add_argument("--eval-sample", type=int, default=EVAL_SAMPLE)
    args = parser.parse_args()

    config = Config.load()
    config.require_openai()

    configs_to_run = CONFIGS
    if args.config:
        unknown = set(args.config) - {run_name(p) for p in CONFIGS}
        if unknown:
            logger.error(f"Nieznane configi: {sorted(unknown)}. Dostępne: {[run_name(p) for p in CONFIGS]}")
            sys.exit(1)
        configs_to_run = [p for p in configs_to_run if run_name(p) in args.config]
    if args.experiment:
        configs_to_run = [p for p in configs_to_run if p["experiment"] in args.experiment]

    runnable = []
    for p in configs_to_run:
        env = missing_key(p, config)
        if env:
            logger.warning(f"Pomijam {run_name(p)}: brak {env} w .env")
        else:
            runnable.append(p)
    if not runnable:
        logger.error("Brak configów do uruchomienia")
        sys.exit(1)

    store = VectorStore(config.qdrant_host, config.qdrant_port)
    # Fail before spending anything: an unreachable Qdrant would otherwise surface
    # only after the embedder has been loaded
    try:
        store.collection_exists("__ping__")
    except Exception as e:
        logger.error(f"Qdrant niedostępny na {config.qdrant_host}:{config.qdrant_port} ({e}). "
                     "Uruchom: docker start <kontener-qdrant>")
        sys.exit(1)

    # Retrieval-only and end-to-end runs share run names, so they go to separate
    # result sets; otherwise a later retrieval-only rerun would hide the RAGAS scores
    stage = "retrieval" if args.no_generate else "end_to_end"
    runner = ExperimentRunner(
        EXPERIMENT_NAME, RESULTS_DIR / stage, config.mlflow_tracking_uri, config.mlflow_artifact_root
    )

    docs = load_documents()
    qa_pairs = load_qa(QA_PATH, args.eval_sample)
    chunks, chunking_cost = chunk_with_cost(
        docs, strategy="fixed", config=config,
        chunk_size=config.default_chunk_size, overlap=config.default_chunk_overlap,
    )

    # One index for every strategy: the embedding is a controlled variable here
    embedding_model = config.default_embedding_model
    embedder = get_embedder(embedding_model, config)
    slug = embedding_model.split("/")[-1].lower().replace("-", "_").replace(".", "_")
    coll = f"rq3_{slug}_{index_fingerprint(chunks, embedding_model)}"
    index = ensure_index(chunks, embedder, store, coll, RESULTS_DIR / "index_meta.json")
    logger.info(f"Loaded {len(docs)} documents, {len(qa_pairs)} QA pairs, {len(chunks)} chunks "
                f"(avg {index.avg_chunk_tokens:.0f} tokens), index '{coll}', stage={stage}")

    for raw_params in runnable:
        params = resolve(raw_params, config)
        rname = run_name(params)
        logger.info(f"\n{'='*60}\nRunning: {rname}\n{'='*60}")
        try:
            retriever = get_retriever(
                params["strategy"], chunks, embedder, store, coll, config,
                **{k: v for k, v in params.items() if k not in ("experiment", "strategy")},
            )
            metrics, per_query = evaluate_queries(
                retriever,
                None if params["strategy"] == "bm25" else embedder,
                qa_pairs, config, index,
                generate=not args.no_generate, chunking_cost=chunking_cost, extra_ks=RANK_KS,
            )

            logged_params = {
                "experiment": params["experiment"],
                "retrieval_strategy": params["strategy"],
                "fusion": params.get("fusion", "n/a"),
                "alpha": params.get("alpha", "n/a"),
                "candidate_k": params.get("candidate_k", "n/a"),
                "rrf_k": params.get("rrf_k", "n/a"),
                "reranker_model": params.get("reranker_model", "none"),
                "rerank_candidate_k": params.get("rerank_candidate_k", "n/a"),
                "hyde_llm_model": params.get("llm_model", "n/a"),
                "embedding_model": embedding_model,
                "index_collection": coll,
                "stage": stage,
                "chunk_strategy": "fixed",
                "chunk_size": config.default_chunk_size,
                "overlap_pct": int(config.default_chunk_overlap * 100),
                "llm_model": config.default_llm_model,
                "top_k": config.default_top_k,
                "eval_sample": args.eval_sample,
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

            summary = " ".join(f"recall@{k}={metrics[f'recall_at_{k}']:.3f}" for k in RANK_KS)
            summary += f" mrr@10={metrics['mrr_at_10']:.3f} ndcg@10={metrics['ndcg_at_10']:.3f} "
            if not args.no_generate:
                summary += " ".join(f"{m}={metrics[m]:.3f}" for m in RAGAS_METRIC_NAMES) + " "
            summary += (f"retrieval={metrics['avg_retrieval_latency_ms']:.0f}ms "
                        f"(p95 {metrics['p95_retrieval_latency_ms']:.0f}ms) "
                        f"retrieval_cost=${metrics['cost_retrieval_usd']:.4f} cost=${metrics['cost_usd']:.4f}")
            logger.info(summary)

        except Exception as e:
            logger.error(f"Config '{rname}' failed: {e}", exc_info=True)
            continue

    logger.info(f"\nAll runs complete. Results: {RESULTS_DIR / stage}/results.csv")


if __name__ == "__main__":
    main()
