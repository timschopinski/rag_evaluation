"""
E4.2 supplement: q_0044 at positions 1, 3, 5, 8, 10 (299 → 300 questions).

The original E4.2 skipped q_0044 ("Which models are compatible with the case?") because its
source product B07RJXBFBW was not in the top-30 vector results (its only chunk ranks 36th,
behind 35 other tablet/laptop cases). lost_in_middle.py now states one candidate rule for
every question (relevant = the source's best chunk by the same embedder and cosine, extended
past the top-30 when needed; distractors = the 9 best chunks of other products).

Phases (each writes its own output first; nothing is merged before measure has finished):
  verify   Rebuilds the context of all 300 questions at every position with the old and the new
           rule and checks that the 299 original questions get byte-identical contexts, the
           relevant chunk is the same as the source's best chunk by the filtered query, the
           distractors are the same at every position, and natural retrieval metrics match the
           stored per-query rows. → supplement/<TAG>/rule_verification.json, relevant_ranks.csv
  measure  Runs run_experiment.run_config on the missing questions only, for the 5 positions.
           → supplement/<TAG>/<run>.csv + manifest.json (+ MLflow <run>-supplement, supplement store)
  merge    Backs up the originals (e4_2/archive/<TAG>/), merges per-query rows, appends the
           recomputed row to results.csv, logs the merged run to MLflow.

Measuring one question is valid: retrieval, generation, RAGAS (answer relevance, faithfulness)
and the correctness judge all score each question on its own.

Run: python experiments/rq4_topk_llm/run_litm_supplement.py {verify|measure|merge}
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

from experiments.rq4_topk_llm.lost_in_middle import arrange_context, relevant_chunk
from experiments.rq4_topk_llm.run_experiment import (
    CONFIGS,
    EVAL_SAMPLE,
    EXPERIMENT_NAME,
    LITM_CONTEXT_SIZE,
    LITM_POOL,
    QA_PATH,
    RESULTS_DIR,
    load_pipeline,
    load_qa,
    resolve,
    run_config,
    run_name,
    summarize,
)
from shared import llm_client
from shared.config import Config
from shared.experiment_runner import ExperimentRunner
from shared.metrics import evaluate_retrieval_only
from shared.results_merge import append_row, backup, merge_per_query, recompute_metrics, reproduction_errors
from shared.vector_store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

TAG = "2026-12-30_q_0044"
E42_DIR = RESULTS_DIR / "e4_2"
SUPPLEMENT_DIR = E42_DIR / "supplement" / TAG
LITM_CONFIGS = [p for p in CONFIGS if p["experiment"] == "e4.2"]
PACKAGES = ("openai", "ragas", "langchain-openai", "sentence-transformers", "transformers", "torch",
            "qdrant-client", "tiktoken", "numpy", "pandas", "scipy")


def original_ids() -> set[str]:
    ids = None
    for p in LITM_CONFIGS:
        got = set(pd.read_csv(E42_DIR / "per_query" / f"{run_name(p)}.csv")["question_id"])
        if ids is not None and got != ids:
            raise RuntimeError("Pozycje E4.2 mają różne zbiory pytań")
        ids = got
    return ids or set()


def verify(config: Config) -> dict:
    store = VectorStore(config.qdrant_host, config.qdrant_port)
    pipe = load_pipeline(config, store)
    lookup = pipe.source_lookup()
    qa_pairs = load_qa(QA_PATH, EVAL_SAMPLE)
    done = original_ids()
    stored = pd.read_csv(E42_DIR / "per_query" / f"{run_name(LITM_CONFIGS[0])}.csv").set_index("question_id")

    report = {"questions": len(qa_pairs), "original": len(done), "identical_contexts": 0,
              "best_chunk_matches_lookup": 0, "retrieval_metrics_match": 0, "distractors_identical": 0,
              "built_only_by_extension": [], "unbuildable": [], "mismatches": []}
    ranks = []
    for qa in qa_pairs:
        qid = qa["question_id"]
        results = pipe.retriever.retrieve(qa["question"], top_k=LITM_POOL)
        relevant, extended = relevant_chunk(qa, results, lookup)
        by_lookup = lookup(qa["question"], qa["source_product_id"])
        old = {p: arrange_context(qa, results, p, LITM_CONTEXT_SIZE) for p in (1, 3, 5, 8, 10)}
        new = {p: arrange_context(qa, results, p, LITM_CONTEXT_SIZE, lookup) for p in (1, 3, 5, 8, 10)}
        if relevant is None or new[1] is None:
            report["unbuildable"].append(qid)
            continue
        if extended:
            # Rank in the full ranking of the index, for the record only
            full = store.search(pipe.embedder.embed_query(qa["question"]), pipe.collection,
                                top_k=pipe.index.num_chunks)
            full_rank = next(r.rank for r in full if r.chunk.id == relevant.chunk.id)
        else:
            full_rank = results.index(relevant) + 1
        ranks.append({"question_id": qid, "relevant_chunk_id": relevant.chunk.id, "relevant_rank": full_rank,
                      "relevant_score": relevant.score, "pool_extended": extended})
        if by_lookup is not None and by_lookup.chunk.id == relevant.chunk.id:
            report["best_chunk_matches_lookup"] += 1
        distractor_sets = []
        for p, ctx in new.items():
            rest = list(ctx)
            rest.pop(p - 1)
            distractor_sets.append(rest)
        if all(d == distractor_sets[0] for d in distractor_sets):
            report["distractors_identical"] += 1
        if qid in done:
            if all(old[p] == new[p] for p in old):
                report["identical_contexts"] += 1
            else:
                report["mismatches"].append(qid)
            nat = evaluate_retrieval_only(qa["question"], new[1], [qa["source_product_id"]],
                                          [r.chunk.doc_id for r in results][:LITM_CONTEXT_SIZE], LITM_CONTEXT_SIZE)
            row = stored.loc[qid]
            if all(abs(nat[k] - row[k]) < 1e-12 for k in ("precision@10", "recall@10", "mrr", "ndcg@10")):
                report["retrieval_metrics_match"] += 1
            else:
                report["mismatches"].append(f"{qid}: retrieval")
        elif old[1] is None:
            report["built_only_by_extension"].append(qid)

    SUPPLEMENT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ranks).to_csv(SUPPLEMENT_DIR / "relevant_ranks.csv", index=False)
    report["ok"] = (report["identical_contexts"] == len(done) and report["retrieval_metrics_match"] == len(done)
                    and not report["mismatches"] and not report["unbuildable"])
    (SUPPLEMENT_DIR / "rule_verification.json").write_text(json.dumps(report, indent=2))
    logger.info(f"Weryfikacja reguły: {json.dumps({k: v for k, v in report.items() if k != 'mismatches'})}")
    if not report["ok"]:
        raise RuntimeError(f"Reguła zmienia konteksty pierwotnych pytań: {report['mismatches'][:10]}")
    return report


def measure(config: Config) -> None:
    report = json.loads((SUPPLEMENT_DIR / "rule_verification.json").read_text())
    if not report.get("ok"):
        raise RuntimeError("Najpierw: verify (musi zakończyć się ok)")
    if (SUPPLEMENT_DIR / "manifest.json").exists():
        raise RuntimeError("Pomiar uzupełniający już wykonany")
    done = original_ids()
    questions = [q for q in load_qa(QA_PATH, EVAL_SAMPLE) if q["question_id"] not in done]
    logger.info(f"Nowe pytania: {[q['question_id'] for q in questions]}")
    config.require_openai()
    pipe = load_pipeline(config, VectorStore(config.qdrant_host, config.qdrant_port))
    ExperimentRunner(EXPERIMENT_NAME, SUPPLEMENT_DIR, config.supplement_mlflow_tracking_uri,
                     config.supplement_mlflow_artifact_root)
    runs = {}
    for raw in LITM_CONFIGS:
        params = resolve(raw, config)
        rname = run_name(params)
        metrics, per_query, logged = run_config(params, questions, config, pipe, eval_sample=len(questions))
        if metrics["skipped_questions"]:
            raise RuntimeError(f"{rname}: pytanie nadal pominięte")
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
        "ragas_judge_note": "RAGAS calls go through langchain-openai and are not in served_models",
        "python": platform.python_version(),
        "packages": {p: md.version(p) for p in PACKAGES},
        "index_collection": pipe.collection,
        "runs": runs,
        "cost_usd_total": sum(r["metrics"]["cost_usd"] - r["metrics"]["cost_chunking_usd"]
                              - r["metrics"]["cost_indexing_usd"] for r in runs.values()),
    }
    (SUPPLEMENT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    logger.info(f"Zapisano do {SUPPLEMENT_DIR}, koszt ${manifest['cost_usd_total']:.5f}")


def merge(config: Config) -> None:
    manifest = json.loads((SUPPLEMENT_DIR / "manifest.json").read_text())
    order = [q["question_id"] for q in load_qa(QA_PATH, EVAL_SAMPLE)]
    names = [run_name(p) for p in LITM_CONFIGS]
    backup(E42_DIR, names, TAG)
    for rname in names:
        original = pd.read_csv(E42_DIR / "per_query" / f"{rname}.csv")
        if set(manifest["question_ids"]) <= set(original["question_id"]):
            logger.info(f"{rname}: już scalony")
            continue
        rows = pd.read_csv(E42_DIR / "results.csv")
        base = rows[rows["run_name"] == rname].iloc[-1].to_dict()
        errors = reproduction_errors(recompute_metrics(original, base), base)
        if errors:
            raise RuntimeError(f"{rname}: przeliczenie nie odtwarza oryginału: {errors}")
        supplement = pd.read_csv(SUPPLEMENT_DIR / f"{rname}.csv")
        merged = merge_per_query(original, supplement, order)
        row = recompute_metrics(merged, base, manifest["runs"][rname]["metrics"])
        # Skipped questions were measured now: none is skipped in the merged run
        row |= {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "skipped_questions": 0,
                "litm_pool_rule": manifest["runs"][rname]["params"]["litm_pool_rule"]}
        merged.to_csv(E42_DIR / "per_query" / f"{rname}.csv", index=False)
        append_row(E42_DIR, row)
        logger.info(f"{rname}: scalono {len(original)} + {len(supplement)} = {len(merged)}")

    ExperimentRunner(EXPERIMENT_NAME, SUPPLEMENT_DIR, config.supplement_mlflow_tracking_uri,
                     config.supplement_mlflow_artifact_root)
    for rname in names:
        if len(mlflow.search_runs(filter_string=f"tags.mlflow.runName = '{rname}'")):
            continue
        rows = pd.read_csv(E42_DIR / "results.csv")
        row = rows[rows["run_name"] == rname].iloc[-1].to_dict()
        logged = manifest["runs"][rname]["params"]
        numeric = {k: float(v) for k, v in row.items()
                   if k not in logged and k not in ("run_name", "timestamp") and isinstance(v, (int, float))}
        with mlflow.start_run(run_name=rname):
            mlflow.log_params({**logged, "eval_sample": EVAL_SAMPLE,
                               "merged_from": f"original 299 + supplement {TAG}"})
            mlflow.log_metrics(numeric)
            mlflow.log_artifact(str(E42_DIR / "per_query" / f"{rname}.csv"), artifact_path="per_query")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["verify", "measure", "merge"])
    args = parser.parse_args()
    config = Config.load()
    {"verify": verify, "measure": measure, "merge": merge}[args.phase](config)


if __name__ == "__main__":
    main()
