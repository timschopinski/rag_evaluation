"""
Reading experiment outputs back for analysis (notebooks, dashboard).

results.csv is append-only: pilot runs on smaller samples and reruns of the same
config all stay in it. Every consumer must apply the same selection rule, otherwise
the notebook and the dashboard could report different numbers for the same RQ.
"""

from pathlib import Path

import pandas as pd


def load_final_results(results_dir: Path) -> pd.DataFrame:
    """
    Runs at the largest eval sample only, and the latest run per config.

    The largest sample is taken per question set where runs record one (RQ5 mixes 300
    in-scope and 300 OOD questions in one stage), otherwise one OOD run would hide another.
    """
    raw = pd.read_csv(results_dir / "results.csv")
    if "question_set" in raw:
        final_sample = raw.groupby("question_set")["eval_sample"].transform("max")
    else:
        final_sample = raw["eval_sample"].max()
    return (
        raw[raw["eval_sample"] == final_sample]
        .sort_values("timestamp")
        .drop_duplicates("run_name", keep="last")
        .reset_index(drop=True)
    )


def per_query_runs(results_dir: Path) -> list[str]:
    per_query_dir = results_dir / "per_query"
    if not per_query_dir.exists():
        return []
    return sorted(p.stem for p in per_query_dir.glob("*.csv"))


def load_per_query(results_dir: Path, run_name: str) -> pd.DataFrame | None:
    path = results_dir / "per_query" / f"{run_name}.csv"
    return pd.read_csv(path).set_index("question_id") if path.exists() else None
