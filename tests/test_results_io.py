import pandas as pd

from shared.results_io import load_final_results, load_per_query, per_query_runs


def _write_results(tmp_path, rows):
    pd.DataFrame(rows).to_csv(tmp_path / "results.csv", index=False)


def test_keeps_final_sample_and_latest_rerun(tmp_path):
    _write_results(tmp_path, [
        {"run_name": "a", "timestamp": "2026-11-01 10:00:00", "eval_sample": 50, "score": 0.1},
        {"run_name": "a", "timestamp": "2026-11-02 10:00:00", "eval_sample": 300, "score": 0.2},
        {"run_name": "a", "timestamp": "2026-11-03 10:00:00", "eval_sample": 300, "score": 0.3},
        {"run_name": "b", "timestamp": "2026-11-01 10:00:00", "eval_sample": 50, "score": 0.9},
    ])
    df = load_final_results(tmp_path)
    assert df["run_name"].tolist() == ["a"]
    assert df["score"].iloc[0] == 0.3


def test_per_query_missing_dir_and_file(tmp_path):
    assert per_query_runs(tmp_path) == []
    assert load_per_query(tmp_path, "nope") is None


def test_per_query_indexed_by_question(tmp_path):
    (tmp_path / "per_query").mkdir()
    pd.DataFrame({"question_id": ["q1", "q2"], "faithfulness": [1.0, 0.5]}).to_csv(
        tmp_path / "per_query" / "run-x.csv", index=False
    )
    assert per_query_runs(tmp_path) == ["run-x"]
    assert load_per_query(tmp_path, "run-x").loc["q2", "faithfulness"] == 0.5
