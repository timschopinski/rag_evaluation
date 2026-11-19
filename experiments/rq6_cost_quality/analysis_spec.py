"""
RQ6 cross-RQ cost vs quality analysis, defined once for analysis.ipynb and the dashboard page.

RQ6 runs no experiments: every end-to-end run of RQ1–RQ5 is one configuration. They are
comparable because all of them answer the same 300 in-scope questions and are scored by
the same fixed judges (config.eval_*). Cost here is what the *system* pays: the judge
(cost_eval_usd) is the measurement, not part of the system, and is left out.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from shared.results_io import load_final_results, load_per_query
from shared.stats import compare_paired

COMPOSITE_METRICS = ["context_precision", "context_recall", "faithfulness", "answer_relevance"]

# End-to-end stages with all four RAGAS metrics. E4.2 is left out: it reorders the context
# artificially (Lost in the Middle), so it is not a configuration anyone would deploy
COMPOSITE_STAGES = {
    "RQ1": "rq1_chunking",
    "RQ2": "rq2_embeddings/end_to_end",
    "RQ3": "rq3_search/end_to_end",
    "RQ4 (top-k)": "rq4_topk_llm/e4_1",
    "RQ4 (LLM)": "rq4_topk_llm/e4_3",
}
# answer_correctness exists from RQ4 on; RQ5 in-scope runs score it but not the full RAGAS set
CORRECTNESS_STAGES = {
    "RQ4 (top-k)": "rq4_topk_llm/e4_1",
    "RQ4 (LLM)": "rq4_topk_llm/e4_3",
    "RQ5 (strategie)": "rq5_robustness/e5_1",
    "RQ5 (prompt)": "rq5_robustness/e5_3",
}
CONFIG_COLUMNS = ["chunking", "embedding", "retrieval", "top_k", "llm", "prompt"]
QUALITY_THRESHOLD = 0.90  # the "90% of the best quality" rule from the hypothesis

# Per-query cost components, in the order they are stacked in the breakdown chart
COST_COMPONENTS = {
    "cost_query_embedding_usd": "embedding zapytania",
    "cost_retrieval_usd": "retrieval (reranker, HyDE)",
    "cost_generation_usd": "generacja LLM",
}


def _num(row: pd.Series, col: str) -> float:
    v = row.get(col, np.nan)
    return 0.0 if pd.isna(v) else float(v)


def _chunking(row: pd.Series, rq: str) -> str:
    strategy = row.get("strategy") if rq == "RQ1" else "fixed"
    if strategy in ("semantic", "propositional"):
        return strategy
    size, overlap = int(row["chunk_size"]), int(row["overlap_pct"])
    if strategy in ("sentence", "late"):
        return f"{strategy}-{size}"
    return f"fixed-{size}-o{overlap}"


def _retrieval(row: pd.Series) -> str:
    strategy = row.get("retrieval_strategy")
    if pd.isna(strategy) or strategy == "vector":
        return "vector"
    if strategy == "bm25":
        return "bm25"
    if strategy == "hyde":
        return "hyde"
    alpha = row.get("alpha")
    hybrid = f"hybrid-a{float(alpha):g}" if pd.notna(alpha) and alpha != "n/a" else "hybrid"
    reranker = row.get("reranker_model")
    if strategy == "hybrid_rerank" and pd.notna(reranker) and reranker != "none":
        return f"{hybrid}+{str(reranker).split('/')[-1]}"
    return hybrid


def describe(row: pd.Series, rq: str) -> dict:
    """Normalised configuration: RQs log their parameters under different names and defaults."""
    if rq == "RQ1":
        row = row.copy()
        row["strategy"] = row.get("strategy", "fixed")
    return {
        "chunking": _chunking(row, rq),
        "embedding": str(row["embedding_model"]).split("/")[-1],
        "retrieval": _retrieval(row),
        "top_k": int(row["top_k"]),
        "llm": row["llm_model"],
        "prompt": row.get("prompt") if pd.notna(row.get("prompt")) else "refusal",
    }


def load_runs(results_root: Path, stages: dict[str, str], amortized_queries: int) -> pd.DataFrame:
    """
    One row per run: normalised configuration, quality, per-query cost and latency.

    Indexing (chunking LLM + document embeddings) is paid once, so it is reported apart
    and added to the per-query cost spread over amortized_queries queries.
    """
    rows = []
    for rq, sub in stages.items():
        df = load_final_results(results_root / sub)
        if "question_set" in df:
            df = df[df["question_set"] == "in_scope"]
        for _, r in df.iterrows():
            n = float(r["eval_pairs"])
            per_query = {c: _num(r, c) / n for c in COST_COMPONENTS}
            one_off = _num(r, "cost_chunking_usd") + _num(r, "cost_indexing_usd")
            latency = r.get("total_latency_ms") if pd.notna(r.get("total_latency_ms")) else r.get("latency_ms")
            rows.append({
                "run_name": r["run_name"], "rq": rq, "stage": sub, "timestamp": r["timestamp"],
                **describe(r, rq),
                **{m: r.get(m, np.nan) for m in [*COMPOSITE_METRICS, "answer_correctness"]},
                **per_query,
                "cost_query_usd": sum(per_query.values()),
                "cost_one_off_usd": one_off,
                "cost_total_query_usd": sum(per_query.values()) + one_off / amortized_queries,
                "latency_ms": float(latency),
                "n": int(n),
            })
    out = pd.DataFrame(rows)
    out["composite"] = out[COMPOSITE_METRICS].mean(axis=1, skipna=False)
    out["config_key"] = out[CONFIG_COLUMNS].astype(str).agg(" | ".join, axis=1)
    # The same configuration re-run in a later RQ (as its baseline) is a replicate, not a new
    # point: the first run stays on the chart, the others measure run-to-run noise
    out["replicate_of"] = out.groupby("config_key")["run_name"].transform("first")
    out["is_replicate"] = out["replicate_of"] != out["run_name"]
    return out


def label(row: pd.Series) -> str:
    """Short name: what differs from the final baseline (fixed-512-o0, bge-m3, vector, k=3, gpt-4o-mini)."""
    parts = []
    if row["chunking"] != "fixed-512-o0":
        parts.append(row["chunking"])
    if row["embedding"] != "bge-m3":
        parts.append(row["embedding"])
    if row["retrieval"] != "vector":
        parts.append(row["retrieval"])
    if row["top_k"] != 3:
        parts.append(f"k={row['top_k']}")
    if row["llm"] != "gpt-4o-mini":
        parts.append(row["llm"])
    if row["prompt"] != "refusal":
        parts.append(f"prompt: {row['prompt']}")
    return ", ".join(parts) or "baseline (k=3)"


def pareto_mask(cost: np.ndarray, quality: np.ndarray) -> np.ndarray:
    """True where no other point is at most as expensive and at least as good, and strictly better in one."""
    cost, quality = np.asarray(cost, float), np.asarray(quality, float)
    le_cost = cost[None, :] <= cost[:, None]
    ge_quality = quality[None, :] >= quality[:, None]
    strict = (cost[None, :] < cost[:, None]) | (quality[None, :] > quality[:, None])
    return ~(le_cost & ge_quality & strict).any(axis=1)


def per_query_scores(results_root: Path, runs: pd.DataFrame, metrics: list[str]) -> dict[str, pd.DataFrame]:
    """Per-question metric columns of every run that saved them (the first RQ1 batch did not)."""
    out = {}
    for _, r in runs.iterrows():
        pq = load_per_query(results_root / r["stage"], r["run_name"])
        if pq is not None and set(metrics) <= set(pq.columns):
            out[r["run_name"]] = pq[metrics]
    return out


def frontier_probability(runs: pd.DataFrame, scores: dict[str, pd.DataFrame], quality: str, cost: str,
                         metrics: list[str], n_resamples: int = 1000, seed: int = 42) -> pd.Series:
    """
    Share of bootstrap resamples (of questions, shared by all runs) in which a run is on
    the Pareto front. Means that differ by judge noise swap places on the front between
    resamples; a run that is always there is Pareto-optimal beyond noise. Runs without
    per-question scores keep their mean, which overstates their stability.
    """
    ids = sorted(set.intersection(*(set(s.index) for s in scores.values())))
    rng = np.random.default_rng(seed)
    names = runs["run_name"].tolist()
    fixed = runs.set_index("run_name")[quality]
    arrays = {r: scores[r].loc[ids, metrics].to_numpy(float) for r in names if r in scores}
    hits = np.zeros(len(names))
    for _ in range(n_resamples):
        idx = rng.integers(0, len(ids), len(ids))
        q = np.array([np.nanmean(arrays[r][idx], axis=0).mean() if r in arrays else fixed[r] for r in names])
        hits += pareto_mask(runs[cost].to_numpy(), q)
    return pd.Series(hits / n_resamples, index=names)


def cheapest_matching_best(runs: pd.DataFrame, scores: dict[str, pd.DataFrame], quality: str, cost: str,
                           metrics: list[str]) -> pd.DataFrame:
    """
    Every run against the best one, paired per question: difference in quality, 95%
    bootstrap CI, and whether the best is significantly better. The cheapest run that
    is not is "as good as the best" for this sample size.
    """
    best = runs.loc[runs[quality].idxmax(), "run_name"]
    rows = []
    for _, r in runs.iterrows():
        row = {"run_name": r["run_name"], quality: r[quality], cost: r[cost]}
        if r["run_name"] in scores and best in scores:
            a = scores[best][metrics].mean(axis=1, skipna=True)
            b = scores[r["run_name"]][metrics].mean(axis=1, skipna=True)
            common = a.index.intersection(b.index)
            c = compare_paired(a.loc[common].to_numpy(), b.loc[common].to_numpy())
            row |= {"diff_vs_best": c.diff, "ci_low": c.ci_low, "ci_high": c.ci_high,
                    "worse_than_best": c.ci_high < 0}
        rows.append(row)
    return pd.DataFrame(rows).sort_values(cost).reset_index(drop=True)
