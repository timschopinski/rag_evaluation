"""
RQ5 supplement: measures OOD questions added to ood_qa.jsonl after the original runs
(ood_partial_050, Dec 2026) and merges them into the original per-query results.

Why measuring only the new question is valid: every step of an RQ5 run is per question.
Retrieval scores one query against a fixed index (hybrid normalises within one query's
candidates), the LLM answers one question, and the behaviour judge makes one call per
answer. The E5.3 gate threshold comes from the unchanged E5.1 in-scope run, never from
OOD questions. So the 299 original rows are what a 300-question run would have produced
for them, up to API non-determinism, and the new row is produced by the same code
(run_experiment.run_config) with the same models, prompts, index and parameters.

Two phases, so new measurements are stored apart before anything is merged:
  python experiments/rq5_robustness/run_supplement.py measure
      → results/rq5_robustness/supplement/<TAG>/<run>.csv + manifest.json (+ MLflow runs <run>-supplement)
  python experiments/rq5_robustness/run_supplement.py merge
      → copies originals to results/rq5_robustness/<exp>/archive/<TAG>/, writes merged per_query,
        appends the recomputed row to results.csv, logs the merged run to MLflow

Runs supplemented: every OOD configuration (question_set == "ood"): E5.2 × 4 strategies and
E5.3 no-refusal / gate on OOD. In-scope runs are untouched (the in-scope set did not change).
"""

import argparse
import importlib.metadata as md
import json
import logging
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import mlflow
import pandas as pd

from experiments.rq5_robustness.run_experiment import (
    CONFIGS,
    EXPERIMENT_NAME,
    QA_PATHS,
    RESULTS_DIR,
    RQ3_INDEX_META,
    load_qa,
    run_config,
    run_name,
    summarize,
    type_breakdown,
)
from shared import llm_client
from shared.config import Config
from shared.experiment_runner import ExperimentRunner
from shared.rag_pipeline import load_fixed_index
from shared.results_merge import append_row, backup, merge_per_query, recompute_metrics, reproduction_errors
from shared.vector_store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

TAG = "2026-12-30_ood_partial_050"
SUPPLEMENT_DIR = RESULTS_DIR / "supplement" / TAG
OOD_CONFIGS = [p for p in CONFIGS if p["question_set"] == "ood"]
PACKAGES = ("openai", "ragas", "langchain-openai", "sentence-transformers", "transformers", "torch",
            "qdrant-client", "rank-bm25", "tiktoken", "numpy", "pandas", "scipy")


def exp_dir(params: dict) -> Path:
    return RESULTS_DIR / params["experiment"].replace(".", "_")


def missing_questions(ood: list[dict]) -> list[dict]:
    """OOD questions absent from the original per-query files; must be the same for every run."""
    ids = None
    for p in OOD_CONFIGS:
        done = set(pd.read_csv(exp_dir(p) / "per_query" / f"{run_name(p)}.csv")["question_id"])
        miss = {q["question_id"] for q in ood} - done
        if ids is not None and miss != ids:
            raise RuntimeError(f"Runy różnią się brakującymi pytaniami: {run_name(p)}: {sorted(miss)} vs {sorted(ids)}")
        ids = miss
    return [q for q in ood if q["question_id"] in (ids or set())]


def measure(config: Config) -> None:
    ood = load_qa(QA_PATHS["ood"])
    questions = missing_questions(ood)
    if not questions:
        logger.info("Brak nowych pytań OOD do zmierzenia")
        return
    if SUPPLEMENT_DIR.exists():
        raise RuntimeError(f"{SUPPLEMENT_DIR} już istnieje: pomiar uzupełniający był wykonany")
    logger.info(f"Nowe pytania: {[q['question_id'] for q in questions]}")

    config.require_openai()
    store = VectorStore(config.qdrant_host, config.qdrant_port)
    fixed = load_fixed_index(config, store, RQ3_INDEX_META)
    qa_by_id = {q["question_id"]: q for path in QA_PATHS.values() for q in load_qa(path)}
    retrievers: dict[str, object] = {}
    SUPPLEMENT_DIR.mkdir(parents=True)
    ExperimentRunner(EXPERIMENT_NAME, SUPPLEMENT_DIR, config.supplement_mlflow_tracking_uri, config.supplement_mlflow_artifact_root)

    runs = {}
    for params in OOD_CONFIGS:
        rname = run_name(params)
        logger.info(f"\n{'=' * 60}\nSupplement: {rname}\n{'=' * 60}")
        metrics, per_query, logged = run_config(params, questions, config, fixed, store, retrievers, qa_by_id)
        path = SUPPLEMENT_DIR / f"{rname}.csv"
        pd.DataFrame(per_query).to_csv(path, index=False)
        with mlflow.start_run(run_name=f"{rname}-supplement"):
            mlflow.log_params({**logged, "supplement_tag": TAG,
                               "question_ids": ",".join(q["question_id"] for q in questions)})
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(path), artifact_path="supplement")
        runs[rname] = {"params": logged, "metrics": metrics}
        logger.info(summarize(metrics, params))

    manifest = {
        "tag": TAG,
        "measured_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "question_ids": [q["question_id"] for q in questions],
        "served_models": sorted(list(m) for m in llm_client.SERVED_MODELS),
        "python": platform.python_version(),
        "packages": {p: md.version(p) for p in PACKAGES},
        "index_collection": fixed.collection,
        "runs": runs,
        "cost_usd_total": sum(r["metrics"]["cost_usd"] - r["metrics"]["cost_chunking_usd"]
                              - r["metrics"]["cost_indexing_usd"] for r in runs.values()),
    }
    (SUPPLEMENT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    logger.info(f"Zapisano pomiary uzupełniające do {SUPPLEMENT_DIR}, koszt ${manifest['cost_usd_total']:.5f}")


def merge(config: Config) -> None:
    manifest = json.loads((SUPPLEMENT_DIR / "manifest.json").read_text())
    ood_order = [q["question_id"] for q in load_qa(QA_PATHS["ood"])]
    qa_by_id = {q["question_id"]: q for path in QA_PATHS.values() for q in load_qa(path)}

    def extra(pq: pd.DataFrame) -> dict:
        return type_breakdown(pq.to_dict("records"), qa_by_id)

    for params in OOD_CONFIGS:
        rname, d = run_name(params), exp_dir(params)
        original = pd.read_csv(d / "per_query" / f"{rname}.csv")
        if set(manifest["question_ids"]) <= set(original["question_id"]):
            logger.info(f"{rname}: już scalony")
            continue
        backup(d, [p for p in map(run_name, OOD_CONFIGS) if (d / "per_query" / f"{p}.csv").exists()], TAG)
        rows = pd.read_csv(d / "results.csv")
        base = rows[(rows["run_name"] == rname) & (rows["eval_sample"] == len(original))].iloc[-1].to_dict()

        # The recompute must reproduce the original row from the original rows before it is trusted
        errors = reproduction_errors(recompute_metrics(original, base, None, extra), base)
        if errors:
            raise RuntimeError(f"{rname}: przeliczenie nie odtwarza oryginału: {errors}")

        supplement = pd.read_csv(SUPPLEMENT_DIR / f"{rname}.csv")
        merged = merge_per_query(original, supplement, ood_order)
        row = recompute_metrics(merged, base, manifest["runs"][rname]["metrics"], extra)
        row |= {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "eval_sample": len(merged)}
        merged.to_csv(d / "per_query" / f"{rname}.csv", index=False)
        append_row(d, row)

        logger.info(f"{rname}: scalono {len(original)} + {len(supplement)} = {len(merged)}")


def log_merged(config: Config) -> None:
    """One MLflow run per merged configuration (supplement store), skipped if already logged."""
    manifest = json.loads((SUPPLEMENT_DIR / "manifest.json").read_text())
    ExperimentRunner(EXPERIMENT_NAME, SUPPLEMENT_DIR, config.supplement_mlflow_tracking_uri,
                     config.supplement_mlflow_artifact_root)
    for params in OOD_CONFIGS:
        rname, d = run_name(params), exp_dir(params)
        done = mlflow.search_runs(filter_string=f"tags.mlflow.runName = '{rname}'")
        if len(done):
            continue
        rows = pd.read_csv(d / "results.csv")
        row = rows[rows["run_name"] == rname].iloc[-1].to_dict()
        n = int(row["eval_sample"])
        logged = manifest["runs"][rname]["params"]
        numeric = {k: float(v) for k, v in row.items()
                   if k not in logged and k not in ("run_name", "timestamp") and isinstance(v, (int, float))}
        with mlflow.start_run(run_name=rname):
            mlflow.log_params({**logged, "eval_sample": n, "merged_from": f"original {n - len(manifest['question_ids'])} "
                                                                           f"+ supplement {TAG}"})
            mlflow.log_metrics(numeric)
            mlflow.log_artifact(str(d / "per_query" / f"{rname}.csv"), artifact_path="per_query")
        logger.info(f"MLflow: zalogowano scalony run {rname} (n={n})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["measure", "merge"])
    args = parser.parse_args()
    config = Config.load()
    if args.phase == "measure":
        measure(config)
    else:
        merge(config)
        log_merged(config)


if __name__ == "__main__":
    main()
