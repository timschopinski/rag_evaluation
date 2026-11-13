"""
RQ2: Impact of the embedding model on retrieval and end-to-end RAG quality.

Experiments:
  E2.1 — Model comparison, retrieval only (precision/recall/nDCG/MRR @ 1,3,5,10)
  E2.2 — Same models end-to-end with generation + RAGAS
  E2.3 — Matryoshka truncation of Qwen3-Embedding-0.6B: 1024 / 512 / 256 / 128 dims

Fixed (controlled, from RQ1):
  chunking  = fixed-size, config.default_chunk_size tokens, config.default_chunk_overlap
  retrieval = vector search, LLM sees top_k = config.default_top_k contexts
  llm_model = config.default_llm_model
  RAGAS judge = config.eval_llm_model / config.eval_embedding_model (never the model under test)

E2.1 + E2.3:  python experiments/rq2_embeddings/run_experiment.py --no-generate
E2.2:         python experiments/rq2_embeddings/run_experiment.py --config rq2-embedding-text-embedding-3-small ...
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
from shared.rag_pipeline import avg_chunk_tokens, evaluate_rag
from shared.vector_store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

EXPERIMENT_NAME = "RQ2_embeddings"
RESULTS_DIR = Path("results/rq2_embeddings")
QA_PATH = Path("data/qa_dataset/in_scope_qa.jsonl")

EVAL_SAMPLE = 300
RANK_KS = (1, 3, 5, 10)

CONFIGS = [
    # E2.1 / E2.2 — API models
    {"model": "text-embedding-3-small"},
    {"model": "text-embedding-3-large"},
    {"model": "voyage-3"},
    {"model": "jina-embeddings-v3"},
    # E2.1 / E2.2 — local models
    {"model": "BAAI/bge-m3"},
    {"model": "Qwen/Qwen3-Embedding-0.6B"},
    # E2.3 — Matryoshka (full 1024-dim Qwen3 is the config above). Qwen3 is trained
    # with MRL; nomic-embed-text-v1.5 was the original pick but its remote modelling
    # code is incompatible with transformers 5.x (docs/RQ2_embeddings.md)
    {"model": "Qwen/Qwen3-Embedding-0.6B", "truncate_dim": 512},
    {"model": "Qwen/Qwen3-Embedding-0.6B", "truncate_dim": 256},
    {"model": "Qwen/Qwen3-Embedding-0.6B", "truncate_dim": 128},
]


def run_name(params: dict) -> str:
    slug = params["model"].split("/")[-1].lower()
    if params.get("truncate_dim"):
        return f"rq2-matryoshka-{slug}-{params['truncate_dim']}"
    return f"rq2-embedding-{slug}"


def collection_name(params: dict) -> str:
    return run_name(params).replace("-", "_").replace(".", "_")


def load_qa(path: Path, n: int) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f][:n]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", nargs="+", default=None, help="Run only these configs (run names)")
    parser.add_argument("--no-generate", action="store_true", help="E2.1/E2.3: retrieval metrics only, no LLM cost")
    parser.add_argument("--eval-sample", type=int, default=EVAL_SAMPLE)
    args = parser.parse_args()

    config = Config.load()
    config.require_openai()

    # Fail before spending anything: an unreachable Qdrant would otherwise surface
    # only after a config has already paid for its embeddings
    try:
        VectorStore(config.qdrant_host, config.qdrant_port).collection_exists("__ping__")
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

    configs_to_run = CONFIGS
    if args.config:
        unknown = set(args.config) - {run_name(p) for p in CONFIGS}
        if unknown:
            logger.error(f"Nieznane configi: {sorted(unknown)}. Dostępne: {[run_name(p) for p in CONFIGS]}")
            sys.exit(1)
        configs_to_run = [p for p in CONFIGS if run_name(p) in args.config]

    docs = load_documents()
    qa_pairs = load_qa(QA_PATH, args.eval_sample)
    # Chunking is the controlled variable here: built once, shared by every model
    chunks, chunking_cost = chunk_with_cost(
        docs, strategy="fixed", config=config,
        chunk_size=config.default_chunk_size, overlap=config.default_chunk_overlap,
    )
    logger.info(f"Loaded {len(docs)} documents, {len(qa_pairs)} QA pairs, {len(chunks)} chunks "
                f"(avg {avg_chunk_tokens(chunks):.0f} tokens), stage={stage}")

    for params in configs_to_run:
        rname = run_name(params)
        logger.info(f"\n{'='*60}\nRunning: {rname}\n{'='*60}")
        try:
            embedder = get_embedder(params["model"], config, truncate_dim=params.get("truncate_dim"))
            # Chunks are reused across models; a model must not see another model's vectors
            for c in chunks:
                c.embedding = None
            metrics, per_query = evaluate_rag(
                chunks, embedder, qa_pairs, config, collection_name(params),
                generate=not args.no_generate, chunking_cost=chunking_cost, extra_ks=RANK_KS,
            )

            logged_params = {
                "embedding_model": params["model"],
                "truncate_dim": params.get("truncate_dim", "none"),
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
            summary += (f"dims={metrics['embedding_dims']} index={metrics['index_size_mb']:.1f}MB "
                        f"retrieval={metrics['avg_retrieval_latency_ms']:.0f}ms cost=${metrics['cost_usd']:.4f}")
            logger.info(summary)

        except Exception as e:
            logger.error(f"Config '{rname}' failed: {e}", exc_info=True)
            continue

    logger.info(f"\nAll runs complete. Results: {RESULTS_DIR / stage}/results.csv")


if __name__ == "__main__":
    main()
