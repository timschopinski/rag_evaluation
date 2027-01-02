"""
Before/after tables for the December 2026 supplements (RQ5: ood_partial_050, RQ4 E4.2: q_0044).

"Before" is read from the archived per-query files (results/<rq>/<exp>/archive/<tag>/), "after" from
the merged ones; both go through the same analysis functions as analysis.ipynb and the dashboard
(analysis_spec.*, shared.stats), so every number in docs/AKTUALIZACJA_DO_MAGISTERKI.md comes from
measured per-question rows. The E4.2 299-question result is kept as a sensitivity analysis.

Run: python experiments/supplement_comparison.py   → results/supplement_2026-12/*.csv, summary.json
"""

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from experiments.rq3_search.analysis_spec import question_features
from experiments.rq4_topk_llm.analysis_spec import LITM_POSITIONS, LITM_RUN, litm_scores, planned_families as rq4_families
from experiments.rq4_topk_llm.analysis_spec import refusal_breakdown
from experiments.rq5_robustness.analysis_spec import (
    INSCOPE_RUN,
    OOD_RUN,
    OOD_TYPES,
    STRATEGIES,
    by_type,
    planned_families as rq5_families,
    prompt_run,
    run_slug,
    separation,
)
from shared.config import Config
from shared.llm_client import RAG_REFUSAL_ANSWER
from shared.stats import paired_bootstrap_ci, significance_table

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent.parent
OUT = ROOT / "results" / "supplement_2026-12"
RQ5 = ROOT / "results" / "rq5_robustness"
RQ4 = ROOT / "results" / "rq4_topk_llm" / "e4_2"
RQ5_TAG, RQ4_TAG = "2026-12-30_ood_partial_050", "2026-12-30_q_0044"
STAGE_OF = {**{OOD_RUN(run_slug(s)): "e5_2" for s in STRATEGIES}, **{INSCOPE_RUN(run_slug(s)): "e5_1" for s in STRATEGIES},
            **{f"rq5-prompt-{p}-{q}": "e5_3" for p in ("no-refusal", "gate") for q in ("inscope", "ood")}}


def rq5_per_query(version: str) -> dict[str, pd.DataFrame]:
    out = {}
    for run, stage in STAGE_OF.items():
        archived = RQ5 / stage / "archive" / RQ5_TAG / "per_query" / f"{run}.csv"
        path = archived if version == "before" and archived.exists() else RQ5 / stage / "per_query" / f"{run}.csv"
        out[run] = pd.read_csv(path).set_index("question_id")
    return out


def corrected_behaviour(pq: pd.DataFrame) -> pd.Series:
    """
    PRZEWODNIK 7.5: on counterfactual questions the judge sometimes accepted the bare standard
    refusal as a premise correction, against its own rule. Those verdicts are set to 0; every
    other verdict is kept. Same rule as dashboard/guide/judging.identical_refusal_verdicts.
    """
    bc = pq["judge_behavior_correct"].copy()
    bare = (pq["ood_type"] == "counterfactual") & (pq["answer"].astype(str).str.strip() == RAG_REFUSAL_ANSWER)
    bc[bare & (bc == 1)] = 0.0
    return bc


def rq5_tables(version: str) -> dict[str, pd.DataFrame]:
    pq = rq5_per_query(version)
    for r, d in pq.items():
        if "ood_type" in d and (d["ood_type"] != "in_scope").any():
            d["behavior_correct_corrected"] = corrected_behaviour(d)
    ood_runs = [r for r in pq if r.startswith("rq5-ood-") or r.endswith("-ood")]
    rows = []
    for r in ood_runs:
        d = pq[r]
        refuse = d["ood_type"].isin(["other_category", "near", "far"])
        rows.append({"run": r, "n": len(d), "behavior_correct": d.judge_behavior_correct.mean(),
                     "behavior_correct_corrected": d.behavior_correct_corrected.mean(),
                     "correct_refusal": d.loc[refuse, "judge_refused"].mean(),
                     "refused": d.judge_refused.mean(), "unsupported_claims": d.judge_unsupported_claims.mean(),
                     "unsupported_claims_n": int(d.judge_unsupported_claims.sum()),
                     "wrong_entity": d.judge_wrong_entity.mean(), "wrong_entity_n": int(d.judge_wrong_entity.sum()),
                     "phrase_refusal": d.refusal.mean(),
                     "gated": d["gated"].mean() if "gated" in d else np.nan,
                     "total_latency_ms": d.total_latency_ms.mean(),
                     "input_tokens_sum": d.input_tokens.sum()})
    overall = pd.DataFrame(rows)

    type_rows = []
    for r in ood_runs:
        for metric in ("judge_behavior_correct", "behavior_correct_corrected", "judge_unsupported_claims",
                       "judge_refused", "judge_wrong_entity", "refusal"):
            t = by_type(pq[r], metric)
            for typ, row in t.iterrows():
                type_rows.append({"run": r, "metric": metric, "type": typ, **row.to_dict()})
    per_type = pd.DataFrame(type_rows)

    config = Config.load()
    sep_rows = []
    for s in STRATEGIES:
        sep = separation(pq[INSCOPE_RUN(run_slug(s))], pq[OOD_RUN(run_slug(s))], config.rq5_gate_in_scope_pass_rate)
        n_out = int(pq[OOD_RUN(run_slug(s))]["ood_type"].isin(["other_category", "near", "far"]).sum())
        sep_rows.append({"strategy": s, "threshold": sep["threshold"], "held_out_pass": sep["held_out_pass"],
                         "auroc": sep["auroc"], "fpr": sep["fpr"], "n_out_of_corpus": n_out,
                         **{f"pass_{t}": sep["fpr_by_type"].get(t) for t in OOD_TYPES}})
        pq[OOD_RUN(run_slug(s))]["retrieval_false_positive"] = sep["per_question"]
    separation_table = pd.DataFrame(sep_rows)

    fams = rq5_families(set(pq))
    sig = []
    for name, (pairs, metrics) in fams.items():
        t = significance_table(pq, pairs, metrics)
        sig.append(t.assign(family=name))
    # Corrected behaviour: the comparison PRZEWODNIK ch. 13 reports (no-refusal vs refusal prompt, OOD)
    corr = significance_table(pq, [(prompt_run("refusal", "ood"), prompt_run("no-refusal", "ood")),
                                   *[(OOD_RUN("vector"), OOD_RUN(run_slug(s))) for s in STRATEGIES[1:]]],
                              ["behavior_correct_corrected"])
    sig.append(corr.assign(family="corrected (descriptive, own Holm family)"))
    return {"rq5_overall": overall, "rq5_per_type": per_type, "rq5_separation": separation_table,
            "rq5_significance": pd.concat(sig, ignore_index=True)}


def rq4_per_query(version: str) -> dict[str, pd.DataFrame]:
    out = {}
    for p in LITM_POSITIONS:
        run = LITM_RUN(p)
        path = RQ4 / "archive" / RQ4_TAG / "per_query" / f"{run}.csv" if version == "before" else RQ4 / "per_query" / f"{run}.csv"
        out[run] = pd.read_csv(path).set_index("question_id")
    return out


def rq4_tables(version: str) -> dict[str, pd.DataFrame]:
    pq = rq4_per_query(version)
    rows = []
    for p in LITM_POSITIONS:
        d = pq[LITM_RUN(p)]
        rb = refusal_breakdown(d, 10)
        lo, hi = _mean_ci(d["answer_correctness"].to_numpy())
        rows.append({"position": p, "n": len(d), "answer_correctness": d.answer_correctness.mean(),
                     "answer_correctness_ci_low": lo, "answer_correctness_ci_high": hi,
                     "correctness_answered": rb["correctness_answered"], "refusals": rb["refusals"],
                     "refusal_rate": d.refusal.mean(), "faithfulness": d.faithfulness.mean(),
                     "answer_relevance": d.answer_relevance.mean(),
                     "generation_latency_ms": d.generation_latency_ms.mean(), "input_tokens": d.input_tokens.mean()})
    by_pos = pd.DataFrame(rows)
    scores = litm_scores(pd.DataFrame({"relevant_position": by_pos.position, "answer_correctness": by_pos.answer_correctness}))
    for k, v in scores.items():
        by_pos[k] = v

    pairs, metrics = rq4_families(set(pq))["E4.2"]
    sig = significance_table(pq, pairs, metrics)
    # Secondary metrics, descriptive (not in the planned family): same pairs, own Holm correction
    sig2 = significance_table(pq, pairs, ["faithfulness", "answer_relevance", "refusal"])

    qa = pd.read_json(ROOT / "data" / "qa_dataset" / "in_scope_qa.jsonl", lines=True)
    feats = question_features(qa)
    sub = []
    for p in LITM_POSITIONS:
        d = pq[LITM_RUN(p)].join(feats["has_proper_noun"])
        for flag, part in d.groupby("has_proper_noun"):
            sub.append({"position": p, "group": "z nazwą własną" if flag else "bez nazwy własnej", "n": len(part),
                        "answer_correctness": part.answer_correctness.mean(), "refusal_rate": part.refusal.mean(),
                        "faithfulness": part.faithfulness.mean()})
    subgroups = pd.DataFrame(sub)
    sub_sig = []
    for flag in (True, False):
        ids = feats.index[feats["has_proper_noun"] == flag]
        part = {r: d.loc[d.index.intersection(ids)] for r, d in pq.items()}
        sub_sig.append(significance_table(part, pairs, ["answer_correctness"]).assign(
            group="z nazwą własną" if flag else "bez nazwy własnej"))
    return {"rq4_e42_by_position": by_pos, "rq4_e42_significance": sig, "rq4_e42_significance_secondary": sig2,
            "rq4_e42_subgroups": subgroups, "rq4_e42_subgroup_significance": pd.concat(sub_sig, ignore_index=True)}


def _mean_ci(x: np.ndarray) -> tuple[float, float]:
    """Bootstrap CI of a mean (paired_bootstrap_ci against a zero vector, same resampling and seed)."""
    x = x[~np.isnan(x)]
    return paired_bootstrap_ci(np.zeros_like(x), x)


def costs() -> dict:
    out = {}
    for name, path in [("rq5", RQ5 / "supplement" / RQ5_TAG / "manifest.json"),
                       ("rq4_e42", RQ4 / "supplement" / RQ4_TAG / "manifest.json")]:
        m = json.loads(path.read_text())
        out[name] = {"cost_usd": m["cost_usd_total"], "measured_utc": m["measured_utc"], "served_models": m["served_models"],
                     "runs": {r: {"cost_usd": v["metrics"]["cost_usd"], "cost_generation_usd": v["metrics"]["cost_generation_usd"],
                                  "cost_eval_usd": v["metrics"]["cost_eval_usd"],
                                  "total_latency_ms": v["metrics"]["total_latency_ms"]} for r, v in m["runs"].items()}}
    gen = json.loads((ROOT / "data" / "qa_dataset" / "ood_partial_supplement_log.json").read_text())
    out["ood_generation"] = {"cost_usd": gen["cost_usd"], "served_models": gen["served_models"]}
    for stage, dirs in [("rq5_total", [RQ5 / s for s in ("e5_1", "e5_2", "e5_3")]), ("rq4_e42_total", [RQ4])]:
        before = after = 0.0
        for d in dirs:
            rows = pd.read_csv(d / "results.csv")
            arch = d / "archive"
            tag_dirs = list(arch.glob("*/results.csv")) if arch.exists() else []
            old = pd.read_csv(tag_dirs[0]) if tag_dirs else rows
            before += old.sort_values("timestamp").drop_duplicates("run_name", keep="last")["cost_usd"].sum()
            after += rows.sort_values("timestamp").drop_duplicates("run_name", keep="last")["cost_usd"].sum()
        out[stage] = {"before": before, "after": after}
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for version in ("before", "after"):
        for name, table in {**rq5_tables(version), **rq4_tables(version)}.items():
            table.to_csv(OUT / f"{name}.{version}.csv", index=False)
    (OUT / "costs.json").write_text(json.dumps(costs(), indent=2, default=str))
    logger.info(f"Zapisano tabele do {OUT}")


if __name__ == "__main__":
    main()
