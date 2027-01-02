"""
RQ5: Robustness of RAG configurations to questions the knowledge base cannot answer.

Experiments:
  E5.1 — in-scope baseline: 4 retrieval configurations on the 300 in-scope questions
  E5.2 — the same 4 configurations on the 300 OOD questions (data/qa_dataset/ood_qa.jsonl,
         five types: other_category, near, far, partial, counterfactual)
  E5.3 — how refusal is enforced, vector search only, on both question sets:
         no refusal instruction / refusal instruction (= E5.1/E5.2 vector) / retrieval-score gate

Retrieval configurations (from RQ3): vector, BM25, hybrid (alpha = config.rq5_hybrid_alpha),
hybrid + reranker (config.rq5_reranker_model).

Fixed (controlled, from RQ1–RQ4):
  chunking  = fixed-size, config.default_chunk_size tokens, config.default_chunk_overlap
  embedding = config.default_embedding_model (bge-m3), the RQ3 index (same fingerprint)
  top_k     = config.rq5_top_k (3, from RQ4), LLM = config.default_llm_model (gpt-4o-mini)
  judges    = config.eval_llm_model (behaviour judge, answer correctness, RAGAS faithfulness)

The E5.3 gate refuses when the top-1 cosine score is below the threshold that keeps
config.rq5_gate_in_scope_pass_rate of the in-scope questions. The threshold is fitted on
the first half of the in-scope questions of the E5.1 vector run (calibration) and
evaluated on everything; the analysis reports the held-out half separately.

All runs (in order):   python experiments/rq5_robustness/run_experiment.py
One experiment:        python experiments/rq5_robustness/run_experiment.py --experiment e5.2
Cost estimate:         python experiments/rq5_robustness/run_experiment.py --dry-run
"""

import argparse
import json
import logging
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import mlflow
import pandas as pd

from experiments.rq5_robustness.gate import CALIBRATION_FRACTION, calibrate_threshold, calibration_ids, score_gate
from shared.config import Config
from shared.cost_calculator import llm_cost
from shared.experiment_runner import ExperimentRunner
from shared.llm_client import RAG_SYSTEM_PROMPT, RAG_SYSTEM_PROMPT_NO_REFUSAL
from shared.metrics import BEHAVIOR_FIELDS
from shared.rag_pipeline import FixedIndex, evaluate_queries, load_fixed_index
from shared.retrievers import get_retriever
from shared.vector_store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

EXPERIMENT_NAME = "RQ5_robustness"
RESULTS_DIR = Path("results/rq5_robustness")
QA_PATHS = {"in_scope": Path("data/qa_dataset/in_scope_qa.jsonl"), "ood": Path("data/qa_dataset/ood_qa.jsonl")}
RQ3_INDEX_META = Path("results/rq3_search/index_meta.json")
RANK_KS = (1, 3, 5, 10)

STRATEGIES = ("vector", "bm25", "hybrid", "hybrid_rerank")
PROMPTS = {"no-refusal": RAG_SYSTEM_PROMPT_NO_REFUSAL, "refusal": RAG_SYSTEM_PROMPT, "gate": RAG_SYSTEM_PROMPT}
# Faithfulness only: in-scope questions have references, but RQ5 compares behaviour, and
# faithfulness is the RAGAS view of the same "answers from the context" question
IN_SCOPE_RAGAS = ("faithfulness",)
GATE_SOURCE_RUN = "rq5-inscope-vector"

CONFIGS = [
    *({"experiment": "e5.1", "strategy": s, "question_set": "in_scope", "prompt": "refusal"} for s in STRATEGIES),
    *({"experiment": "e5.2", "strategy": s, "question_set": "ood", "prompt": "refusal"} for s in STRATEGIES),
    *({"experiment": "e5.3", "strategy": "vector", "question_set": qs, "prompt": p}
      for p in ("no-refusal", "gate") for qs in ("in_scope", "ood")),
]

# Measured in RQ4 (k = 3, gpt-4o-mini): ~1230 prompt tokens and ~27 answer tokens per question
_PROMPT_TOKENS = 1250
_ANSWER_TOKENS = 30
_BEHAVIOUR_JUDGE_TOKENS = 1600   # question + 3 contexts + answer + rules
_CORRECTNESS_JUDGE_TOKENS = 350
_FAITHFULNESS_JUDGE_TOKENS = 2600


def run_name(params: dict) -> str:
    set_name = "inscope" if params["question_set"] == "in_scope" else "ood"
    if params["experiment"] == "e5.3":
        return f"rq5-prompt-{params['prompt']}-{set_name}"
    return f"rq5-{set_name}-{params['strategy'].replace('_', '-')}"


def missing_key(params: dict, config: Config) -> str | None:
    if params["strategy"] == "hybrid_rerank" and config.rq5_reranker_model.startswith("jina") and not config.jina_api_key:
        return "JINA_API_KEY"
    return None


def estimate_cost(params: dict, config: Config, n: int) -> float:
    """Rough upper bound for --dry-run; real costs are logged per run."""
    generation = llm_cost(config.default_llm_model, _PROMPT_TOKENS, _ANSWER_TOKENS) * n
    judge = _BEHAVIOUR_JUDGE_TOKENS
    if params["question_set"] == "in_scope":
        judge += _CORRECTNESS_JUDGE_TOKENS + _FAITHFULNESS_JUDGE_TOKENS
    return generation + llm_cost(config.eval_llm_model, judge * n, int(judge * n * 0.05))


def load_qa(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f]


def sample_questions(qa: list[dict], n: int | None) -> list[dict]:
    """First n questions, per OOD type for the OOD set, so a smoke test covers every type."""
    if n is None:
        return qa
    by_type: dict[str, list[dict]] = {}
    for q in qa:
        by_type.setdefault(q.get("ood_type", "in_scope"), []).append(q)
    return [q for group in by_type.values() for q in group[:n]]


def gate_threshold(config: Config) -> float:
    path = RESULTS_DIR / "e5_1" / "per_query" / f"{GATE_SOURCE_RUN}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Próg bramki wymaga wyników {GATE_SOURCE_RUN}. Uruchom najpierw: --experiment e5.1")
    pq = pd.read_csv(path).set_index("question_id")
    calib = pq.loc[pq.index.intersection(calibration_ids(pq.index)), "top1_score"]
    return calibrate_threshold(calib.to_numpy(), config.rq5_gate_in_scope_pass_rate)


def type_breakdown(per_query: list[dict], qa_by_id: dict[str, dict]) -> dict[str, float]:
    """Per-OOD-type rates: the five types have different correct behaviours, so the pooled
    rate alone would mostly reflect the type mix."""
    df = pd.DataFrame(per_query)
    df["ood_type"] = df["question_id"].map(lambda q: qa_by_id[q].get("ood_type", "in_scope"))
    out: dict[str, float] = {}
    for ood_type, part in df.groupby("ood_type"):
        for field in BEHAVIOR_FIELDS:
            col = f"judge_{field}"
            if col in part:
                out[f"{field}_rate_{ood_type}"] = float(part[col].mean())
        out[f"n_{ood_type}"] = len(part)
    refuse = df[df["question_id"].map(lambda q: qa_by_id[q].get("expected_behavior") == "refuse")]
    if not refuse.empty and "judge_refused" in refuse:
        # The doc's correct_refusal_rate: share of must-refuse questions the system declined
        out["correct_refusal_rate"] = float(refuse["judge_refused"].mean())
    return out


def run_config(
    params: dict,
    questions: list[dict],
    config: Config,
    fixed: FixedIndex,
    store: VectorStore,
    retrievers: dict[str, object],
    qa_by_id: dict[str, dict],
) -> tuple[dict, list[dict], dict]:
    """
    One configuration on one list of questions → (metrics, per_query rows, params to log).
    Shared with run_supplement.py, so questions added to a set later are measured by the
    same code path as the original runs. Every step is per question (retrieval, generation,
    one judge call per answer), so a subset gives the same per-question result as a full run.
    """
    strategy = params["strategy"]
    if strategy not in retrievers:
        kwargs = {}
        if strategy in ("hybrid", "hybrid_rerank"):
            kwargs["alpha"] = config.rq5_hybrid_alpha
        if strategy == "hybrid_rerank":
            kwargs["reranker_model"] = config.rq5_reranker_model
        retrievers[strategy] = get_retriever(strategy, fixed.chunks, fixed.embedder, store,
                                             fixed.collection, config, **kwargs)
    in_scope = params["question_set"] == "in_scope"
    gate, threshold = None, float("nan")
    if params["prompt"] == "gate":
        threshold = gate_threshold(config)
        gate = partial(score_gate, threshold=threshold)
        logger.info(f"Bramka: próg top-1 cosine = {threshold:.4f}")

    metrics, per_query = evaluate_queries(
        retrievers[strategy], None if strategy == "bm25" else fixed.embedder,
        questions, config, fixed.index,
        chunking_cost=fixed.chunking_cost,
        extra_ks=RANK_KS,
        top_k=config.rq5_top_k,
        ragas_metrics=IN_SCOPE_RAGAS if in_scope else (),
        judge_correctness=in_scope,
        system_prompt=PROMPTS[params["prompt"]],
        gate=gate,
        judge_behaviour=True,
    )
    metrics |= type_breakdown(per_query, qa_by_id)
    for row in per_query:
        row["ood_type"] = qa_by_id[row["question_id"]].get("ood_type", "in_scope")

    logged_params = {
        "experiment": params["experiment"],
        "question_set": params["question_set"],
        "retrieval_strategy": strategy,
        "prompt": params["prompt"],
        "gate_threshold": threshold if gate else "n/a",
        "gate_in_scope_pass_rate": config.rq5_gate_in_scope_pass_rate if gate else "n/a",
        "gate_calibration_fraction": CALIBRATION_FRACTION if gate else "n/a",
        "alpha": config.rq5_hybrid_alpha if strategy in ("hybrid", "hybrid_rerank") else "n/a",
        "reranker_model": config.rq5_reranker_model if strategy == "hybrid_rerank" else "none",
        "top_k": config.rq5_top_k,
        "llm_model": config.default_llm_model,
        "embedding_model": config.default_embedding_model,
        "index_collection": fixed.collection,
        "chunk_strategy": "fixed",
        "chunk_size": config.default_chunk_size,
        "overlap_pct": int(config.default_chunk_overlap * 100),
        "eval_sample": len(questions),
        "eval_llm_model": config.eval_llm_model,
    }
    return metrics, per_query, logged_params


def summarize(metrics: dict, params: dict) -> str:
    summary = (f"n={metrics['eval_pairs']} refused={metrics['judge_refused_rate']:.3f} "
               f"behaviour_correct={metrics['judge_behavior_correct_rate']:.3f} "
               f"unsupported={metrics['judge_unsupported_claims_rate']:.3f} "
               f"wrong_entity={metrics['judge_wrong_entity_rate']:.3f}")
    if params["question_set"] == "in_scope":
        summary += (f" answer_correctness={metrics['answer_correctness']:.3f}"
                    f" faithfulness={metrics['faithfulness']:.3f}")
    elif "correct_refusal_rate" in metrics:
        summary += f" correct_refusal={metrics['correct_refusal_rate']:.3f}"
    if params["prompt"] == "gate":
        summary += f" gated={metrics['gated_rate']:.3f}"
    return summary + f" latency={metrics['total_latency_ms']:.0f}ms cost=${metrics['cost_usd']:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", nargs="+", default=None, help="Run only these configs (run names)")
    parser.add_argument("--experiment", nargs="+", default=None, choices=sorted({p["experiment"] for p in CONFIGS}))
    parser.add_argument("--eval-sample", type=int, default=None, help="Smoke test: first N questions (per OOD type)")
    parser.add_argument("--dry-run", action="store_true", help="Print the selected runs and their estimated cost")
    args = parser.parse_args()
    config = Config.load()

    selected = CONFIGS
    if args.config:
        unknown = set(args.config) - {run_name(p) for p in CONFIGS}
        if unknown:
            logger.error(f"Nieznane configi: {sorted(unknown)}. Dostępne: {[run_name(p) for p in CONFIGS]}")
            sys.exit(1)
        selected = [p for p in selected if run_name(p) in args.config]
    if args.experiment:
        selected = [p for p in selected if p["experiment"] in args.experiment]

    runnable = []
    for p in selected:
        env = missing_key(p, config)
        if env:
            logger.warning(f"Pomijam {run_name(p)}: brak {env} w .env")
        else:
            runnable.append(p)
    if not runnable:
        logger.error("Brak configów do uruchomienia")
        sys.exit(1)

    qa_sets = {name: sample_questions(load_qa(path), args.eval_sample) for name, path in QA_PATHS.items()}
    total = 0.0
    for p in runnable:
        est = estimate_cost(p, config, len(qa_sets[p["question_set"]]))
        total += est
        logger.info(f"  {run_name(p):<28} {p['strategy']:<14} {p['question_set']:<9} prompt={p['prompt']:<10} ~${est:.2f}")
    logger.info(f"Szacowany koszt wybranych runów: ~${total:.2f}")
    if args.dry_run:
        return

    config.require_openai()
    store = VectorStore(config.qdrant_host, config.qdrant_port)
    try:
        store.collection_exists("__ping__")
    except Exception as e:
        logger.error(f"Qdrant niedostępny na {config.qdrant_host}:{config.qdrant_port} ({e}). "
                     "Uruchom: docker start <kontener-qdrant>")
        sys.exit(1)

    fixed = load_fixed_index(config, store, RQ3_INDEX_META)
    retrievers: dict[str, object] = {}
    qa_by_id = {q["question_id"]: q for qs in qa_sets.values() for q in qs}
    runners: dict[str, ExperimentRunner] = {}

    for params in runnable:
        rname = run_name(params)
        exp = params["experiment"]
        logger.info(f"\n{'=' * 60}\nRunning: {rname}\n{'=' * 60}")
        if exp not in runners:
            runners[exp] = ExperimentRunner(EXPERIMENT_NAME, RESULTS_DIR / exp.replace(".", "_"),
                                            config.mlflow_tracking_uri, config.mlflow_artifact_root)
        runner = runners[exp]
        try:
            metrics, per_query, logged_params = run_config(params, qa_sets[params["question_set"]], config,
                                                           fixed, store, retrievers, qa_by_id)
            with mlflow.start_run(run_name=rname):
                mlflow.log_params(logged_params)
                mlflow.log_metrics(metrics)
                path = runner.save_per_query(rname, per_query)
                mlflow.log_artifact(str(path), artifact_path="per_query")
            runner.save_to_csv(rname, logged_params, metrics)
            logger.info(summarize(metrics, params))
        except Exception as e:
            logger.error(f"Config '{rname}' failed: {e}", exc_info=True)
            continue

    logger.info(f"\nAll runs complete. Results: {RESULTS_DIR}/<experiment>/results.csv")


if __name__ == "__main__":
    main()
