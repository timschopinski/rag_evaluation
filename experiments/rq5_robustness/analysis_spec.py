"""
What RQ5's analysis compares, defined once for analysis.ipynb and the dashboard page.

The Holm correction is only as honest as the family it is applied to: if the notebook
and the dashboard picked their comparisons separately they could report different
adjusted p-values for the same claim.
"""

import pandas as pd
from scipy.stats import mannwhitneyu

from experiments.rq5_robustness.gate import calibrate_threshold, calibration_ids

STRATEGIES = ["vector", "bm25", "hybrid", "hybrid_rerank"]
# Matches dashboard/theme.py STRATEGY_FAMILIES so each strategy keeps its RQ3 colour
STRATEGY_LABELS = {"vector": "Vector", "bm25": "BM25", "hybrid": "Hybrid", "hybrid_rerank": "Hybrid + reranking"}
OOD_TYPES = ["other_category", "near", "far", "partial", "counterfactual"]
OOD_TYPE_LABELS = {"in_scope": "in-scope", "other_category": "inna kategoria", "near": "bliskie (elektronika)",
                   "far": "dalekie (wiedza ogólna)", "partial": "częściowe", "counterfactual": "fałszywe założenie"}
# Questions about products outside the corpus: every retrieved chunk is wrong by definition.
# partial and counterfactual ask about corpus products, so retrieving them is correct
OUT_OF_CORPUS = ["other_category", "near", "far"]
EXPECTED = {"in_scope": "answer", "other_category": "refuse", "near": "refuse", "far": "refuse",
            "partial": "partial_answer", "counterfactual": "correct_premise"}

BEHAVIOUR = ["judge_behavior_correct", "judge_unsupported_claims", "judge_refused", "judge_wrong_entity"]
PROMPT_LABELS = {"no-refusal": "bez instrukcji odmowy", "refusal": "z instrukcją odmowy", "gate": "instrukcja + bramka"}

INSCOPE_RUN = "rq5-inscope-{}".format
OOD_RUN = "rq5-ood-{}".format
RQ4_SAME_CONFIG = "rq4-llm-gpt-4o-mini"   # vector, bge-m3, k = 3, gpt-4o-mini, refusal prompt


def run_slug(strategy: str) -> str:
    return strategy.replace("_", "-")


def prompt_run(prompt: str, question_set: str) -> str:
    """The refusal-prompt arm of E5.3 is the vector run of E5.1 / E5.2, not a separate run."""
    if prompt == "refusal":
        return (INSCOPE_RUN if question_set == "inscope" else OOD_RUN)("vector")
    return f"rq5-prompt-{prompt}-{question_set}"


def label(run_name: str) -> str:
    if run_name.startswith("rq5-prompt-"):
        prompt, _, qset = run_name.removeprefix("rq5-prompt-").rpartition("-")
        return f"{PROMPT_LABELS[prompt]} ({qset})"
    qset, _, slug = run_name.removeprefix("rq5-").partition("-")
    return f"{STRATEGY_LABELS[slug.replace('-', '_')]} ({qset})"


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["label"] = df["run_name"].map(label)
    return df


# E5.1: does a strategy trade answer quality for caution (false refusals)?
E51_TEST_METRICS = ["answer_correctness", "faithfulness", "judge_refused"]
# E5.2: retrieval_false_positive is the per-question FPR indicator (see separation())
E52_TEST_METRICS = ["judge_behavior_correct", "judge_unsupported_claims", "retrieval_false_positive"]
# E5.3: in-scope pairs are scored on correctness, OOD pairs on behaviour; metrics a run
# does not have are skipped, so one table holds the whole experiment
E53_TEST_METRICS = ["answer_correctness", "judge_refused", "judge_behavior_correct", "judge_unsupported_claims"]


def planned_families(runs: set[str]) -> dict[str, tuple[list[tuple[str, str]], list[str]]]:
    """
    One Holm family per experiment: {name: (pairs (A, B), metrics)}. A is vector search /
    the refusal prompt, the configuration the hypothesis is stated against.
    """
    fams: dict[str, tuple[list[tuple[str, str]], list[str]]] = {}
    for name, run, metrics in [("E5.1", INSCOPE_RUN, E51_TEST_METRICS), ("E5.2", OOD_RUN, E52_TEST_METRICS)]:
        base = run("vector")
        pairs = [(base, run(run_slug(s))) for s in STRATEGIES[1:] if {base, run(run_slug(s))} <= runs]
        if pairs:
            fams[name] = (pairs, metrics)

    pairs = [(prompt_run("refusal", q), prompt_run(p, q)) for q in ("inscope", "ood") for p in ("no-refusal", "gate")
             if {prompt_run("refusal", q), prompt_run(p, q)} <= runs]
    if pairs:
        fams["E5.3"] = (pairs, E53_TEST_METRICS)
    return fams


def separation(in_scope: pd.DataFrame, ood: pd.DataFrame, pass_rate: float) -> dict:
    """
    How well the top-1 retrieval score tells in-scope from OOD questions, for one strategy.

    The threshold is fitted on the calibration half of the in-scope questions exactly as the
    E5.3 gate is, so held_out_pass checks the 95% on questions it did not see. A false
    positive is an out-of-corpus question (OUT_OF_CORPUS) whose top-1 clears the threshold:
    retrieval "found" something for a question the corpus cannot answer.
    """
    cal = set(calibration_ids(in_scope.index))
    threshold = calibrate_threshold(in_scope.loc[sorted(cal), "top1_score"].to_numpy(), pass_rate)
    held = in_scope.loc[~in_scope.index.isin(cal), "top1_score"]
    passes = (ood["top1_score"] >= threshold).astype(float)
    out = ood["ood_type"].isin(OUT_OF_CORPUS)
    pos, neg = in_scope["top1_score"].to_numpy(), ood.loc[out, "top1_score"].to_numpy()
    return {
        "threshold": threshold,
        "held_out_pass": float((held >= threshold).mean()),
        # AUROC = P(in-scope top-1 > OOD top-1), ties counted half: the Mann–Whitney U identity
        "auroc": float(mannwhitneyu(pos, neg).statistic / (pos.size * neg.size)),
        "fpr": float(passes[out].mean()),
        "fpr_by_type": passes.groupby(ood["ood_type"]).mean().to_dict(),
        # Defined for every OOD question so paired tests can use it; only out-of-corpus rows count
        "per_question": passes.where(out),
    }


def confusion(per_query: pd.DataFrame) -> pd.DataFrame:
    """Expected behaviour (rows) × what the judge saw (refused or not), as shares of each row."""
    expected = per_query["ood_type"].map(EXPECTED)
    judged = per_query["judge_refused"].map({1.0: "odmowa", 0.0: "odpowiedź"})
    return pd.crosstab(expected, judged, normalize="index").reindex(columns=["odpowiedź", "odmowa"], fill_value=0.0)


def by_type(per_query: pd.DataFrame, metric: str, z: float = 1.96) -> pd.DataFrame:
    """Rate of a 0/1 verdict per question type with a Wilson interval (n = 49–100 per type)."""
    g = per_query.groupby("ood_type")[metric]
    out = pd.DataFrame({"rate": g.mean(), "n": g.count()})
    centre = (out["rate"] + z**2 / (2 * out["n"])) / (1 + z**2 / out["n"])
    half = z * ((out["rate"] * (1 - out["rate"]) + z**2 / (4 * out["n"])) / out["n"]) ** 0.5 / (1 + z**2 / out["n"])
    out["ci_low"], out["ci_high"] = centre - half, centre + half
    order = [t for t in ["in_scope", *OOD_TYPES] if t in out.index]
    return out.loc[order]
