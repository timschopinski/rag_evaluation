"""
Merging a supplementary measurement (questions added to a set after the original run) into
the original per-query results, and recomputing the run's aggregate row from the merged rows.

Why recompute instead of re-weighting means: every aggregate must follow from measured
per-question values, so the merged row is rebuilt with the same rules evaluate_queries
uses. recompute_metrics is validated by reproducing the ORIGINAL row from the ORIGINAL
per-query file (reproduction_errors) before it is trusted with the merged one.

What cannot be recomputed from per-query rows (judge tokens and judge cost, one-off chunking
and indexing figures) is carried over from the original row; the supplement's own judge and
serving cost is added to it.

Originals are never overwritten without a copy: backup() copies results.csv and the affected
per_query files to <results_dir>/archive/<tag>/ first. results.csv stays append-only: the merged
row is appended, and load_final_results picks it (larger eval_sample or later timestamp).
"""

import csv
import math
import re
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

_RANK_COL = re.compile(r"^(precision|recall|ndcg|mrr)@(\d+)$")
# Per-query latency columns that are not per-stage timings of the retriever
_NON_STAGE_MS = {"retrieval_latency_ms", "generation_latency_ms", "total_latency_ms"}
RAGAS_COLS = ("context_precision", "context_recall", "answer_relevance", "faithfulness")
BEHAVIOR_FIELDS = ("refused", "behavior_correct", "unsupported_claims", "wrong_entity")
# Summed over the original and the supplementary measurement
ADDITIVE = ("cost_query_embedding_usd", "cost_retrieval_usd", "cost_generation_usd", "cost_eval_usd",
            "eval_token_count_input", "eval_token_count_output",
            "token_count_retrieval_input", "token_count_retrieval_output", "skipped_questions")


def backup(results_dir: Path, run_names: Sequence[str], tag: str) -> Path:
    """Copies results.csv and the runs' per_query files once; an existing backup is kept as is."""
    dest = results_dir / "archive" / tag
    if dest.exists():
        return dest
    (dest / "per_query").mkdir(parents=True)
    shutil.copy2(results_dir / "results.csv", dest / "results.csv")
    for name in run_names:
        shutil.copy2(results_dir / "per_query" / f"{name}.csv", dest / "per_query" / f"{name}.csv")
    return dest


def merge_per_query(original: pd.DataFrame, supplement: pd.DataFrame, order: Sequence[str]) -> pd.DataFrame:
    """Rows of both, in the question set's order; a question present in both is an error."""
    overlap = set(original["question_id"]) & set(supplement["question_id"])
    if overlap:
        raise ValueError(f"Pytania już zmierzone w oryginalnym runie: {sorted(overlap)}")
    merged = pd.concat([original, supplement], ignore_index=True, sort=False)
    rank = {q: i for i, q in enumerate(order)}
    missing = set(merged["question_id"]) - set(rank)
    if missing:
        raise ValueError(f"Pytania spoza zbioru QA: {sorted(missing)}")
    merged["_order"] = merged["question_id"].map(rank)
    return merged.sort_values("_order").drop(columns="_order").reset_index(drop=True)


def _nanmean(s: pd.Series) -> float:
    v = pd.to_numeric(s, errors="coerce").dropna()
    return float(v.mean()) if len(v) else float("nan")


def recompute_metrics(
    per_query: pd.DataFrame,
    base: dict,
    supplement: dict | None = None,
    extra: Callable[[pd.DataFrame], dict] | None = None,
) -> dict:
    """
    The aggregate row evaluate_queries would have written for these per-query rows.

    base: the original results.csv row (constants and non-recomputable sums);
    supplement: the supplementary run's own metrics (its judge/serving cost is added);
    extra: experiment-specific aggregates computed from per_query (RQ5 type breakdown).
    Only metrics already present in base are written, so the column set does not change.
    """
    supplement = supplement or {}
    pq = per_query
    n = len(pq)
    out = dict(base)

    def put(key: str, value: float) -> None:
        if key in base:
            out[key] = value

    # Plain means over all rows (evaluate_queries.avg: a missing value counts as 0)
    def avg(col: str) -> float:
        return float(pd.to_numeric(pq[col], errors="coerce").fillna(0.0).sum() / n) if col in pq else 0.0

    for col in pq.columns:
        m = _RANK_COL.match(col)
        if m:
            put(f"{m.group(1)}_at_{m.group(2)}", avg(col))
    put("mrr", avg("mrr"))
    lat = pd.to_numeric(pq["retrieval_latency_ms"], errors="coerce").to_numpy()
    put("avg_retrieval_latency_ms", avg("retrieval_latency_ms"))
    put("p50_retrieval_latency_ms", float(np.percentile(lat, 50)))
    put("p95_retrieval_latency_ms", float(np.percentile(lat, 95)))
    put("avg_generation_latency_ms", avg("generation_latency_ms"))
    put("latency_ms", avg("retrieval_latency_ms") + avg("generation_latency_ms"))
    put("total_latency_ms", avg("total_latency_ms"))
    for col in pq.columns:
        if col.endswith("_ms") and col not in _NON_STAGE_MS:
            put(f"avg_{col.removesuffix('_ms')}_latency_ms", avg(col))
    put("refusal_rate", avg("refusal"))
    put("provider_refusal_rate", avg("provider_refusal"))
    if "gated" in pq:
        put("gated_rate", avg("gated"))

    def total(col: str) -> float:
        return float(pd.to_numeric(pq[col], errors="coerce").fillna(0).sum()) if col in pq else 0.0

    tokens_in, tokens_out = total("input_tokens"), total("output_tokens")
    put("avg_input_tokens", tokens_in / n)
    put("avg_output_tokens", tokens_out / n)

    for key in ADDITIVE:
        if key in base:
            out[key] = float(base[key]) + float(supplement.get(key, 0.0) or 0.0)
    put("token_count_input", tokens_in + out.get("token_count_retrieval_input", 0.0))
    put("token_count_output", tokens_out + out.get("token_count_retrieval_output", 0.0))

    ragas_present = [c for c in RAGAS_COLS if c in pq]
    for col in ragas_present:
        put(col, _nanmean(pq[col]))
    if ragas_present:
        put("ragas_failed_samples", max(int(pq[c].isna().sum()) for c in ragas_present))
    if "answer_correctness" in pq:
        put("answer_correctness", _nanmean(pq["answer_correctness"]))
        put("correctness_failed_samples", int(pq["answer_correctness"].isna().sum()))
    judge_cols = [f"judge_{f}" for f in BEHAVIOR_FIELDS if f"judge_{f}" in pq]
    for col in judge_cols:
        put(f"{col}_rate", _nanmean(pq[col]))
    if judge_cols:
        put("behaviour_failed_samples", int(pq[judge_cols].isna().any(axis=1).sum()))

    serving = out["cost_query_embedding_usd"] + out["cost_retrieval_usd"] + out["cost_generation_usd"]
    put("cost_per_query_usd", serving / n)
    put("cost_usd", out["cost_chunking_usd"] + out["cost_indexing_usd"] + serving + out["cost_eval_usd"])
    put("eval_pairs", n)
    if extra is not None:
        for k, v in extra(pq).items():
            put(k, v)
    return out


def reproduction_errors(recomputed: dict, base: dict, tol: float = 1e-9) -> dict[str, tuple]:
    """Numeric metrics where recompute_metrics(original rows) disagrees with the original row."""
    errors = {}
    for k, v in base.items():
        try:
            a, b = float(recomputed[k]), float(v)
        except (TypeError, ValueError):
            continue
        if math.isnan(a) and math.isnan(b):
            continue
        if not math.isclose(a, b, rel_tol=tol, abs_tol=tol):
            errors[k] = (b, a)
    return errors


def append_row(results_dir: Path, row: dict) -> None:
    """
    Appends to results.csv with the union of columns, like ExperimentRunner.save_to_csv: the
    existing rows are rewritten as the strings they were read as, so no old value is reformatted.
    """
    path = results_dir / "results.csv"
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    fieldnames += [k for k in row if k not in fieldnames]
    clean = {k: ("" if isinstance(v, float) and math.isnan(v) else v) for k, v in row.items()}
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows([*rows, clean])
