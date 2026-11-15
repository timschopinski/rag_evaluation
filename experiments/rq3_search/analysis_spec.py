"""
What RQ3's analysis compares, defined once for analysis.ipynb and the dashboard page.

The Holm correction is only as honest as the family it is applied to: if the notebook
and the dashboard picked their comparisons separately they could report different
adjusted p-values for the same claim.
"""

import re

import pandas as pd

VECTOR = "rq3-strategy-vector"
BM25 = "rq3-strategy-bm25"
HYDE = "rq3-strategy-hyde"
RRF = "rq3-hybrid-rrf"

# Order = colour slot (dashboard/theme.py), fixed by family, never by rank
STRATEGY_FAMILIES = ["Vector", "BM25", "Hybrid", "Hybrid + reranking", "HyDE"]
_FAMILY_OF = {
    "vector": "Vector",
    "bm25": "BM25",
    "hybrid": "Hybrid",
    "hybrid_rerank": "Hybrid + reranking",
    "hyde": "HyDE",
}

# Retrieval families use recall@5 (is the product in the LLM's context at all?) and
# MRR@10 (where). nDCG is left out as in RQ2: with one relevant product it is a
# monotone function of the hit rank and would double-count MRR's evidence
RETRIEVAL_TEST_METRICS = ["recall@5", "mrr@10"]
# HyDE's hypothesis is about recall specifically, so recall@10 joins its family
HYDE_TEST_METRICS = ["recall@5", "recall@10", "mrr@10"]


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["family"] = df["retrieval_strategy"].map(_FAMILY_OF)
    df["label"] = df["run_name"].str.removeprefix("rq3-strategy-").str.removeprefix("rq3-")
    return df


def hybrid_linear(df: pd.DataFrame) -> pd.DataFrame:
    out = df[(df["retrieval_strategy"] == "hybrid") & (df["fusion"] == "linear")].copy()
    out["alpha"] = out["alpha"].astype(float)
    return out.sort_values("alpha")


def rerank_base_run(df: pd.DataFrame) -> str | None:
    """The hybrid run the rerankers re-ordered, i.e. the same alpha they were given."""
    rr = df[df["retrieval_strategy"] == "hybrid_rerank"]
    if rr.empty:
        return None
    alpha = float(rr["alpha"].iloc[0])
    hyb = hybrid_linear(df)
    match = hyb.loc[(hyb["alpha"] - alpha).abs() < 1e-9, "run_name"]
    return match.iloc[0] if not match.empty else None


def best_run(df: pd.DataFrame, strategy: str, metric: str = "mrr_at_10") -> str | None:
    part = df[df["retrieval_strategy"] == strategy]
    return None if part.empty else part.sort_values(metric, ascending=False)["run_name"].iloc[0]


def planned_families(df: pd.DataFrame) -> dict[str, tuple[list[tuple[str, str]], list[str]]]:
    """
    One Holm family per experiment: {name: (pairs (A, B), metrics)}. B − A is reported,
    A is always the reference the hypothesis is stated against.
    """
    runs = set(df["run_name"])
    fams: dict[str, tuple[list[tuple[str, str]], list[str]]] = {}

    if {VECTOR, BM25} <= runs:
        fams["E3.1"] = ([(VECTOR, BM25)], RETRIEVAL_TEST_METRICS)

    hybrids = [r for r in [*hybrid_linear(df)["run_name"], RRF] if r in runs]
    # "Is hybrid always better than both?" — each hybrid against each single method
    pairs = [(ref, h) for h in hybrids for ref in (VECTOR, BM25) if ref in runs]
    if pairs:
        fams["E3.2"] = (pairs, RETRIEVAL_TEST_METRICS)

    base = rerank_base_run(df)
    rerankers = df.loc[df["retrieval_strategy"] == "hybrid_rerank", "run_name"].tolist()
    if base and rerankers:
        fams["E3.3"] = ([(base, r) for r in rerankers], RETRIEVAL_TEST_METRICS)

    if {VECTOR, HYDE} <= runs:
        fams["E3.4"] = ([(VECTOR, HYDE)], HYDE_TEST_METRICS)
    return fams


def e2e_family(df: pd.DataFrame, metrics: list[str]) -> tuple[list[tuple[str, str]], list[str]]:
    """End-to-end: every strategy that reached generation against plain vector search."""
    runs = df["run_name"].tolist()
    if VECTOR not in runs:
        return [], metrics
    return [(VECTOR, r) for r in runs if r != VECTOR], metrics


# ── Question features (E3.1: where does each method win?) ─────────────────────

# A token mixing letters and digits: model numbers (WH-1000XM5 → 1000xm5), capacities (64GB)
_MODEL_NUMBER = re.compile(r"\b(?=\w*\d)(?=\w*[A-Za-z])\w{3,}\b")
# A capitalised word that does not start the sentence: brand or product name
_PROPER_NOUN = re.compile(r"(?<![.?!]\s)(?<!^)\b[A-Z][a-zA-Z]+")


def question_features(qa: pd.DataFrame) -> pd.DataFrame:
    """
    Surface features standing in for "keyword-heavy" questions in the hypothesis.
    A heuristic, not a gold label — it is reported alongside the question_type
    (factual / inferential) the QA generator assigned.
    """
    out = qa[["question_id", "question", "question_type"]].copy()
    out["has_model_number"] = out["question"].str.contains(_MODEL_NUMBER)
    out["has_proper_noun"] = out["question"].apply(lambda q: bool(_PROPER_NOUN.search(q)))
    out["keyword_question"] = out["has_model_number"] | out["has_proper_noun"]
    return out.set_index("question_id")
