"""
What RQ4's analysis compares, defined once for analysis.ipynb and the dashboard page.

The Holm correction is only as honest as the family it is applied to: if the notebook
and the dashboard picked their comparisons separately they could report different
adjusted p-values for the same claim.
"""

import pandas as pd

TOP_KS = [1, 3, 5, 7, 10]
LITM_POSITIONS = [1, 3, 5, 8, 10]
LITM_EDGES = [1, 10]
LITM_MIDDLE = [3, 5, 8]
# Order = colour slot (dashboard/theme.py), fixed by model, never by rank
LLM_MODELS = ["gpt-4o-mini", "gpt-4o", "claude-haiku-5-5", "claude-sonnet-5-5"]

TOP_K_RUN = "rq4-top-k-{}".format
LITM_RUN = "rq4-litm-position-{}".format
LLM_RUN = "rq4-llm-{}".format

# Same configuration as rq4-top-k-5 (vector, bge-m3, k = 5, gpt-4o-mini): sanity check
RQ3_VECTOR = "rq3-strategy-vector"

# E4.1 hypothesis: context recall rises with k until noise lowers answer quality. Adjacent
# k pairs locate the knee; context precision falls with k by construction and is reported,
# not tested
E41_TEST_METRICS = ["answer_correctness", "faithfulness", "context_recall"]
# E4.2: only correctness says whether the model used the one chunk that holds the answer
E42_TEST_METRICS = ["answer_correctness"]
E43_TEST_METRICS = ["answer_correctness", "faithfulness", "answer_relevance"]


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["label"] = df["run_name"].map(label)
    return df


def label(run_name: str) -> str:
    if run_name.startswith("rq4-top-k-"):
        return f"k = {run_name.removeprefix('rq4-top-k-')}"
    if run_name.startswith("rq4-litm-position-"):
        return f"pozycja {run_name.removeprefix('rq4-litm-position-')}"
    return run_name.removeprefix("rq4-llm-")


def planned_families(runs: set[str]) -> dict[str, tuple[list[tuple[str, str]], list[str]]]:
    """
    One Holm family per experiment: {name: (pairs (A, B), metrics)}. B − A is reported,
    A is the reference the hypothesis is stated against.
    """
    fams: dict[str, tuple[list[tuple[str, str]], list[str]]] = {}

    ks = [k for k in TOP_KS if TOP_K_RUN(k) in runs]
    pairs = [(TOP_K_RUN(a), TOP_K_RUN(b)) for a, b in zip(ks, ks[1:])]
    if pairs:
        fams["E4.1"] = (pairs, E41_TEST_METRICS)

    # Primacy (position 1) and recency (position 10) are separate claims: Liu et al.'s
    # U-shape needs both edges to beat the middle
    pos = {p for p in LITM_POSITIONS if LITM_RUN(p) in runs}
    pairs = [(LITM_RUN(e), LITM_RUN(m)) for e in LITM_EDGES for m in LITM_MIDDLE if {e, m} <= pos]
    if {1, 10} <= pos:
        pairs.append((LITM_RUN(1), LITM_RUN(10)))
    if pairs:
        fams["E4.2"] = (pairs, E42_TEST_METRICS)

    models = [m for m in LLM_MODELS if LLM_RUN(m) in runs]
    pairs = [(LLM_RUN(a), LLM_RUN(b)) for i, a in enumerate(models) for b in models[i + 1:]]
    if pairs:
        fams["E4.3"] = (pairs, E43_TEST_METRICS)
    return fams


def litm_scores(results: pd.DataFrame, metric: str = "answer_correctness") -> dict[str, float]:
    """
    Primacy = position 1 − mean of the middle positions, recency = position 10 − the same.
    A U-shape (Lost in the Middle) needs both > 0; one number (best edge − worst middle)
    would report primacy alone as a U-shape.
    """
    by_pos = {int(r.relevant_position): r[metric] for _, r in results.iterrows()}
    if not set(LITM_POSITIONS) <= set(by_pos):
        return {}
    middle = sum(by_pos[p] for p in LITM_MIDDLE) / len(LITM_MIDDLE)
    return {
        "primacy": by_pos[1] - middle,
        "recency": by_pos[10] - middle,
        "lost_in_middle_score": max(by_pos[p] for p in LITM_EDGES) - min(by_pos[p] for p in LITM_MIDDLE),
    }


def refusal_breakdown(per_query: pd.DataFrame, top_k: int) -> dict[str, float]:
    """
    Separates "abstains" from "answers wrong": a cautious model loses answer_correctness
    on every refusal, including those where the source product was in its context.
    """
    refused = per_query["refusal"] == 1
    in_ctx = per_query[f"recall@{top_k}"] == 1
    answered = per_query.loc[~refused, "answer_correctness"]
    return {
        "refusals": int(refused.sum()),
        "refusals_source_in_context": int((refused & in_ctx).sum()),
        "correctness_answered": float(answered.mean()) if len(answered) else float("nan"),
        "correctness_all": float(per_query["answer_correctness"].mean()),
    }
