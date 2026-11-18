"""
Re-score RAGAS metrics that failed (NaN) in finished RQ4 runs.

RAGAS drops a sample's score to NaN when a judge call fails (rate limit, timeout). The
failures are not random: context precision makes one judge call per context, so long
contexts (k = 7, 10) fail more often, and a mean over the surviving samples is biased.

Runs from before answers were persisted in per_query have no stored answer, so a failed
row's answer is regenerated from the same deterministic retrieval with the same LLM at
temperature 0. answer_correctness was judged on the original answer, so the script
counts how many regenerated answers differ from the original in output token count or
refusal flag (ragas_rescore_answer_mismatch); a non-zero count is reported, not hidden.

Only the missing metrics of a row are re-scored; existing scores are never overwritten.
Updates per_query/<run>.csv, results.csv and the MLflow run (the first rescore keeps a
*.before_rescore.csv copy of both files). Re-score cost is judge-side, so it is added to
cost_eval_usd and cost_usd, never to the serving cost.

Usage:
  python experiments/rq4_topk_llm/rescore_ragas.py --dry-run
  python experiments/rq4_topk_llm/rescore_ragas.py
  python experiments/rq4_topk_llm/rescore_ragas.py --runs rq4-top-k-10
"""

import argparse
import logging
import math
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import mlflow
import pandas as pd

from experiments.rq4_topk_llm.lost_in_middle import arrange_context
from experiments.rq4_topk_llm.run_experiment import (
    EXPERIMENT_NAME, LITM_CONTEXT_SIZE, LITM_POOL, QA_PATH, RESULTS_DIR, estimate_cost, load_pipeline, load_qa,
)
from shared.config import Config
from shared.experiment_runner import ExperimentRunner
from shared.llm_client import RAG_SYSTEM_PROMPT, LLMClient, build_rag_prompt
from shared.metrics import RAGAS_METRIC_NAMES, RagasSample, evaluate_ragas_batch, is_refusal
from shared.vector_store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3


def _backup(path: Path) -> None:
    backup = path.with_suffix(".before_rescore.csv")
    if not backup.exists():
        shutil.copy2(path, backup)


def find_failed(per_query: pd.DataFrame) -> dict[int, list[str]]:
    """Row index -> RAGAS metrics that are NaN for that row (only metrics the run logged)."""
    metrics = [m for m in RAGAS_METRIC_NAMES if m in per_query.columns]
    failed: dict[int, list[str]] = {}
    for i, row in per_query[metrics].iterrows():
        missing = [m for m in metrics if pd.isna(row[m])]
        if missing:
            failed[i] = missing
    return failed


def discover_runs(selected: list[str] | None) -> list[tuple[Path, pd.Series, dict[int, list[str]]]]:
    found = []
    for results_csv in sorted(RESULTS_DIR.glob("e4_*/results.csv")):
        summary = pd.read_csv(results_csv)
        # The latest row per run name is the one per_query/<run>.csv belongs to
        for _, run in summary.drop_duplicates("run_name", keep="last").iterrows():
            if selected and run["run_name"] not in selected:
                continue
            pq_path = results_csv.parent / "per_query" / f"{run['run_name']}.csv"
            if not pq_path.exists():
                continue
            failed = find_failed(pd.read_csv(pq_path))
            if failed:
                found.append((pq_path, run, failed))
    return found


def contexts_for(run: pd.Series, qa: dict, retriever) -> list[str] | None:
    top_k = int(run["top_k"])
    if run["experiment"] == "e4.2":
        results = retriever.retrieve(qa["question"], top_k=LITM_POOL)
        return arrange_context(qa, results, position=int(run["relevant_position"]), size=LITM_CONTEXT_SIZE)
    return [r.chunk.text for r in retriever.retrieve(qa["question"], top_k=top_k)]


def rescore_run(pq_path: Path, run: pd.Series, failed: dict[int, list[str]], qa_by_id: dict, retriever,
                config: Config) -> None:
    rname = run["run_name"]
    per_query = pd.read_csv(pq_path)
    llm = LLMClient(run["llm_model"], config)

    samples: dict[int, RagasSample] = {}
    regen_cost = 0.0
    regen_in = regen_out = 0
    mismatch = 0
    for i in failed:
        row = per_query.loc[i]
        qa = qa_by_id[row["question_id"]]
        contexts = contexts_for(run, qa, retriever)
        if contexts is None:
            raise RuntimeError(f"{rname}/{row['question_id']}: nie da się odtworzyć kontekstu")
        answer = row.get("answer")
        if not isinstance(answer, str):
            r = llm.generate(system_prompt=RAG_SYSTEM_PROMPT, user_prompt=build_rag_prompt(qa["question"], contexts))
            answer = r.text
            regen_cost += r.cost_usd
            regen_in += r.input_tokens
            regen_out += r.output_tokens
            if r.output_tokens != int(row["output_tokens"]) or float(is_refusal(answer)) != float(row["refusal"]):
                mismatch += 1
        samples[i] = RagasSample(qa["question"], answer, contexts, qa.get("ground_truth_answer", ""))
    if mismatch:
        logger.warning(f"{rname}: {mismatch}/{len(failed)} odtworzonych odpowiedzi różni się od oryginału "
                       "(liczba tokenów lub odmowa)")

    judge_cost = 0.0
    judge_in = judge_out = 0
    pending = dict(failed)
    for attempt in range(1, MAX_ATTEMPTS + 1):
        if not pending:
            break
        # One RAGAS call per distinct set of missing metrics
        groups: dict[tuple[str, ...], list[int]] = {}
        for i, metrics in pending.items():
            groups.setdefault(tuple(metrics), []).append(i)
        for metrics, idxs in groups.items():
            logger.info(f"{rname}: próba {attempt}, {len(idxs)} próbek, metryki {list(metrics)}")
            res = evaluate_ragas_batch([samples[i] for i in idxs], config, list(metrics))
            judge_cost += res.cost_usd
            judge_in += res.input_tokens
            judge_out += res.output_tokens
            for i, scores in zip(idxs, res.per_sample, strict=True):
                for m in metrics:
                    if not math.isnan(scores[m]):
                        per_query.at[i, m] = scores[m]
        pending = {i: [m for m in ms if pd.isna(per_query.at[i, m])] for i, ms in pending.items()}
        pending = {i: ms for i, ms in pending.items() if ms}

    _backup(pq_path)
    per_query.to_csv(pq_path, index=False)

    metric_names = [m for m in RAGAS_METRIC_NAMES if m in per_query.columns]
    extra_cost = regen_cost + judge_cost
    update = {m: float(per_query[m].mean()) for m in metric_names}  # pandas mean skips NaN
    update["ragas_failed_samples"] = int(max(per_query[m].isna().sum() for m in metric_names))
    update["ragas_rescored_samples"] = len(failed)
    update["ragas_rescore_answer_mismatch"] = mismatch
    update["cost_eval_usd"] = float(run["cost_eval_usd"]) + extra_cost
    update["cost_usd"] = float(run["cost_usd"]) + extra_cost
    update["eval_token_count_input"] = int(run["eval_token_count_input"]) + regen_in + judge_in
    update["eval_token_count_output"] = int(run["eval_token_count_output"]) + regen_out + judge_out

    results_csv = pq_path.parent.parent / "results.csv"
    summary = pd.read_csv(results_csv)
    row_idx = summary.index[summary["run_name"] == rname][-1]
    for k, v in update.items():
        summary.loc[row_idx, k] = v
    _backup(results_csv)
    summary.to_csv(results_csv, index=False)

    runs = mlflow.search_runs(experiment_names=[EXPERIMENT_NAME], order_by=["start_time DESC"],
                              filter_string=f"tags.mlflow.runName = '{rname}'", max_results=1)
    if runs.empty:
        logger.warning(f"{rname}: brak runu w MLflow, zaktualizowano tylko CSV")
    else:
        run_id = runs.iloc[0]["run_id"]
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics(update)
            mlflow.log_artifact(str(pq_path), artifact_path="per_query")

    before = {m: float(run[m]) for m in metric_names}
    logger.info(f"{rname}: uzupełniono {len(failed)} próbek, pozostało nieudanych {update['ragas_failed_samples']}, "
                f"koszt ${extra_cost:.4f}")
    for m in metric_names:
        logger.info(f"  {m:<18} {before[m]:.4f} -> {update[m]:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", default=None, help="Only these run names")
    parser.add_argument("--dry-run", action="store_true", help="List failed samples and the estimated cost")
    args = parser.parse_args()
    config = Config.load()

    todo = discover_runs(args.runs)
    if not todo:
        logger.info("Brak nieudanych próbek RAGAS do przeliczenia")
        return
    total = 0.0
    for pq_path, run, failed in todo:
        counts = pd.Series([m for ms in failed.values() for m in ms]).value_counts().to_dict()
        # Upper bound: the estimate covers generation and all metrics for every failed row
        est = estimate_cost({**run.to_dict(), "top_k": int(run["top_k"])}, config, len(failed))
        total += est
        logger.info(f"  {run['run_name']:<24} {len(failed)} próbek {counts} ~${est:.2f}")
    logger.info(f"Szacowany koszt (górna granica): ~${total:.2f}")
    if args.dry_run:
        return

    config.require_openai()
    ExperimentRunner(EXPERIMENT_NAME, RESULTS_DIR, config.mlflow_tracking_uri, config.mlflow_artifact_root)
    retriever = load_pipeline(config, VectorStore(config.qdrant_host, config.qdrant_port)).retriever
    qa_by_id = {qa["question_id"]: qa for qa in load_qa(QA_PATH, 10**9)}
    for pq_path, run, failed in todo:
        rescore_run(pq_path, run, failed, qa_by_id, retriever, config)


if __name__ == "__main__":
    main()
