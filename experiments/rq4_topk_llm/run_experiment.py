"""
RQ4: Impact of top-k and of the LLM on RAG quality, latency and cost.

Experiments:
  E4.1 — top-k sweep, k in {1, 3, 5, 7, 10}, LLM = config.default_llm_model
  E4.2 — Lost in the Middle: 10 contexts, the relevant chunk placed at position
         {1, 3, 5, 8, 10} among 9 hard negatives, LLM = config.default_llm_model
  E4.3 — LLM comparison at top_k = config.rq4_llm_top_k (set after E4.1):
         gpt-4o-mini, gpt-4o, claude-haiku-5-5, claude-sonnet-5-5

Fixed (controlled, from RQ1–RQ3):
  chunking  = fixed-size, config.default_chunk_size tokens, config.default_chunk_overlap
  embedding = config.default_embedding_model (bge-m3), the RQ3 index (same fingerprint)
  retrieval = config.default_retrieval_strategy (vector)
  RAGAS judge and answer-correctness judge = config.eval_llm_model / config.eval_embedding_model

All runs:          python experiments/rq4_topk_llm/run_experiment.py
One experiment:    python experiments/rq4_topk_llm/run_experiment.py --experiment e4.1
Chosen configs:    python experiments/rq4_topk_llm/run_experiment.py --config rq4-top-k-3 rq4-top-k-7
Cost estimate:     python experiments/rq4_topk_llm/run_experiment.py --dry-run
"""

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import mlflow

from experiments.rq4_topk_llm.lost_in_middle import SourceLookup, arrange_context
from shared.config import Config
from shared.cost_calculator import llm_cost
from shared.embedders import BaseEmbedder
from shared.experiment_runner import ExperimentRunner
from shared.metrics import RAGAS_METRIC_NAMES
from shared.rag_pipeline import IndexInfo, evaluate_queries, load_fixed_index
from shared.retrievers import BaseRetriever, get_retriever
from shared.vector_store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

EXPERIMENT_NAME = "RQ4_topk_llm"
RESULTS_DIR = Path("results/rq4_topk_llm")
QA_PATH = Path("data/qa_dataset/in_scope_qa.jsonl")
# The RQ3 index: same chunks and embedder, so the fingerprint matches and nothing is re-embedded
RQ3_INDEX_META = Path("results/rq3_search/index_meta.json")

EVAL_SAMPLE = 300
RANK_KS = (1, 3, 5, 10)

TOP_KS = (1, 3, 5, 7, 10)
LITM_CONTEXT_SIZE = 10
LITM_POSITIONS = (1, 3, 5, 8, 10)  # the doc's 0-based [0, 2, 4, 7, 9]
# Deep enough that 9 distractors from other products are always available. A source product
# outside the pool is found by the extension rule in lost_in_middle.py (q_0044: rank 36)
LITM_POOL = 30
LITM_POOL_RULE = "top-30 + source lookup (same embedder, cosine)"
# Position changes what the context metrics measure (context precision is rank-aware),
# so E4.2 reports only the answer-side metrics
LITM_RAGAS_METRICS = ("answer_relevance", "faithfulness")
LLM_MODELS = ("gpt-4o-mini", "gpt-4o", "claude-haiku-5-5", "claude-sonnet-5-5")

CONFIGS = [
    *({"experiment": "e4.1", "top_k": k} for k in TOP_KS),
    *({"experiment": "e4.2", "position": p} for p in LITM_POSITIONS),
    *({"experiment": "e4.3", "llm_model": m} for m in LLM_MODELS),
]

# Measured in RQ3 (vector search, k = 5, n = 300): ~1980 prompt tokens and ~26 answer
# tokens per question, ~13.4K judge tokens per question for the four RAGAS metrics
_PROMPT_TOKENS_PER_CONTEXT = 380
_PROMPT_OVERHEAD_TOKENS = 80
_ANSWER_TOKENS = 30
_JUDGE_TOKENS_FIXED = 4_000      # answer relevance + statement extraction
_JUDGE_TOKENS_PER_CONTEXT = 1_900  # context precision (one call per context) + recall + faithfulness


def run_name(params: dict) -> str:
    if params["experiment"] == "e4.1":
        return f"rq4-top-k-{params['top_k']}"
    if params["experiment"] == "e4.2":
        return f"rq4-litm-position-{params['position']}"
    return f"rq4-llm-{params['llm_model']}"


def resolve(params: dict, config: Config) -> dict:
    """Fills in the values taken from config, so they are logged with the run."""
    out = dict(params)
    if out["experiment"] == "e4.2":
        out["top_k"] = LITM_CONTEXT_SIZE
    out.setdefault("top_k", config.rq4_llm_top_k if out["experiment"] == "e4.3" else config.default_top_k)
    out.setdefault("llm_model", config.default_llm_model)
    return out


def missing_key(params: dict, config: Config) -> str | None:
    if params.get("llm_model", "").startswith("claude-") and not config.anthropic_api_key:
        return "ANTHROPIC_API_KEY"
    return None


def estimate_cost(params: dict, config: Config, n: int) -> float:
    """Rough upper bound for --dry-run; real costs are logged per run."""
    k = params["top_k"]
    prompt = _PROMPT_OVERHEAD_TOKENS + k * _PROMPT_TOKENS_PER_CONTEXT
    generation = llm_cost(params["llm_model"], prompt, _ANSWER_TOKENS) * n
    per_context = _JUDGE_TOKENS_PER_CONTEXT if params["experiment"] != "e4.2" else _JUDGE_TOKENS_PER_CONTEXT // 2
    judge_tokens = (_JUDGE_TOKENS_FIXED + k * per_context) * n
    # Judge output is ~5% of its input (RQ3); correctness adds ~350 tokens per question
    judge = llm_cost(config.eval_llm_model, judge_tokens + 350 * n, int(judge_tokens * 0.05))
    return generation + judge


def load_qa(path: Path, n: int) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f][:n]


@dataclass
class Pipeline:
    retriever: BaseRetriever
    embedder: BaseEmbedder
    index: IndexInfo
    collection: str
    chunking_cost: float
    store: VectorStore | None = None

    def source_lookup(self) -> SourceLookup:
        """E4.2 pool extension: the source product's best chunk by the same query and score."""
        def lookup(question: str, doc_id: str):
            hits = self.store.search(self.embedder.embed_query(question), self.collection, top_k=1,
                                     doc_id_filter=doc_id)
            return hits[0] if hits else None
        return lookup


def load_pipeline(config: Config, store: VectorStore) -> Pipeline:
    """The fixed RQ1–RQ3 retrieval stack on the RQ3 index; shared with rescore_ragas.py."""
    fixed = load_fixed_index(config, store, RQ3_INDEX_META)
    retriever = get_retriever(config.default_retrieval_strategy, fixed.chunks, fixed.embedder, store,
                              fixed.collection, config)
    logger.info(f"retrieval={config.default_retrieval_strategy}")
    return Pipeline(retriever, fixed.embedder, fixed.index, fixed.collection, fixed.chunking_cost, store)


def run_config(params: dict, qa_pairs: list[dict], config: Config, pipe: Pipeline,
               eval_sample: int) -> tuple[dict, list[dict], dict]:
    """
    One resolved configuration → (metrics, per_query rows, params to log). Shared with
    run_litm_supplement.py, so questions measured later go through the same code path.
    """
    exp = params["experiment"]
    litm = exp == "e4.2"
    metrics, per_query = evaluate_queries(
        pipe.retriever, pipe.embedder, qa_pairs, config, pipe.index,
        chunking_cost=pipe.chunking_cost,
        extra_ks=() if litm else RANK_KS,
        top_k=params["top_k"],
        llm_model=params["llm_model"],
        retrieve_k=LITM_POOL if litm else None,
        context_builder=partial(arrange_context, position=params["position"], size=LITM_CONTEXT_SIZE,
                                source_lookup=pipe.source_lookup()) if litm else None,
        ragas_metrics=LITM_RAGAS_METRICS if litm else None,
        judge_correctness=True,
    )
    logged_params = {
        "experiment": exp,
        "top_k": params["top_k"],
        "llm_model": params["llm_model"],
        "relevant_position": params.get("position", "n/a"),
        "litm_pool": LITM_POOL if litm else "n/a",
        "litm_pool_rule": LITM_POOL_RULE if litm else "n/a",
        "claude_thinking": config.claude_thinking if params["llm_model"].startswith("claude-") else "n/a",
        "retrieval_strategy": config.default_retrieval_strategy,
        "embedding_model": config.default_embedding_model,
        "index_collection": pipe.collection,
        "chunk_strategy": "fixed",
        "chunk_size": config.default_chunk_size,
        "overlap_pct": int(config.default_chunk_overlap * 100),
        "eval_sample": eval_sample,
        "eval_llm_model": config.eval_llm_model,
        "eval_embedding_model": config.eval_embedding_model,
    }
    return metrics, per_query, logged_params


def summarize(metrics: dict, params: dict) -> str:
    ragas_names = LITM_RAGAS_METRICS if params["experiment"] == "e4.2" else RAGAS_METRIC_NAMES
    summary = f"n={metrics['eval_pairs']} (pominięte {metrics['skipped_questions']}) "
    summary += " ".join(f"{m}={metrics[m]:.3f}" for m in ragas_names)
    return summary + (f" answer_correctness={metrics['answer_correctness']:.3f}"
                      f" refusal_rate={metrics['refusal_rate']:.3f}"
                      f" in_tokens/q={metrics['avg_input_tokens']:.0f}"
                      f" generation={metrics['avg_generation_latency_ms']:.0f}ms"
                      f" cost/q=${metrics['cost_per_query_usd']:.5f} cost=${metrics['cost_usd']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", nargs="+", default=None, help="Run only these configs (run names)")
    parser.add_argument("--experiment", nargs="+", default=None, choices=sorted({p["experiment"] for p in CONFIGS}),
                        help="Run only these experiments")
    parser.add_argument("--eval-sample", type=int, default=EVAL_SAMPLE)
    parser.add_argument("--dry-run", action="store_true", help="Print the selected runs and their estimated cost")
    args = parser.parse_args()

    config = Config.load()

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
            runnable.append(resolve(p, config))
    if not runnable:
        logger.error("Brak configów do uruchomienia")
        sys.exit(1)

    total = 0.0
    for p in runnable:
        est = estimate_cost(p, config, args.eval_sample)
        total += est
        logger.info(f"  {run_name(p):<28} top_k={p['top_k']:<3} llm={p['llm_model']:<18} ~${est:.2f}")
    logger.info(f"Szacowany koszt wybranych runów (n={args.eval_sample}): ~${total:.2f}")
    if args.dry_run:
        return

    config.require_openai()
    store = VectorStore(config.qdrant_host, config.qdrant_port)
    # Fail before spending anything: an unreachable Qdrant would otherwise surface
    # only after the embedder has been loaded
    try:
        store.collection_exists("__ping__")
    except Exception as e:
        logger.error(f"Qdrant niedostępny na {config.qdrant_host}:{config.qdrant_port} ({e}). "
                     "Uruchom: docker start <kontener-qdrant>")
        sys.exit(1)

    qa_pairs = load_qa(QA_PATH, args.eval_sample)
    pipe = load_pipeline(config, store)

    runners: dict[str, ExperimentRunner] = {}
    for params in runnable:
        rname = run_name(params)
        exp = params["experiment"]
        logger.info(f"\n{'='*60}\nRunning: {rname}\n{'='*60}")
        # One result set per experiment: E4.2 logs a different metric set (no context
        # metrics) and E4.1/E4.3 both contain a gpt-4o-mini run at the same k
        if exp not in runners:
            runners[exp] = ExperimentRunner(
                EXPERIMENT_NAME, RESULTS_DIR / exp.replace(".", "_"),
                config.mlflow_tracking_uri, config.mlflow_artifact_root,
            )
        runner = runners[exp]
        try:
            metrics, per_query, logged_params = run_config(params, qa_pairs, config, pipe, args.eval_sample)
            with mlflow.start_run(run_name=rname):
                mlflow.log_params(logged_params)
                mlflow.log_metrics(metrics)
                per_query_path = runner.save_per_query(rname, per_query)
                mlflow.log_artifact(str(per_query_path), artifact_path="per_query")
            runner.save_to_csv(rname, logged_params, metrics)
            logger.info(summarize(metrics, params))

        except Exception as e:
            logger.error(f"Config '{rname}' failed: {e}", exc_info=True)
            continue

    logger.info(f"\nAll runs complete. Results: {RESULTS_DIR}/<experiment>/results.csv")


if __name__ == "__main__":
    main()
