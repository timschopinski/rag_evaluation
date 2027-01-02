import math

import pandas as pd
import pytest

from shared.results_merge import append_row, backup, merge_per_query, recompute_metrics, reproduction_errors


def _pq(ids, correct, latency):
    # The columns evaluate_queries always writes; retrieval + generation = total
    return pd.DataFrame({"question_id": ids, "answer_correctness": correct, "total_latency_ms": latency,
                         "retrieval_latency_ms": [0] * len(ids), "generation_latency_ms": latency,
                         "refusal": [0] * len(ids)})


COSTS = {"cost_chunking_usd": 0.0, "cost_indexing_usd": 0.0, "cost_query_embedding_usd": 0.0,
         "cost_retrieval_usd": 0.0, "cost_eval_usd": 0.0}


def test_merge_keeps_question_set_order_and_refuses_overlap():
    original = _pq(["a", "c"], [1, 0], [10, 30])
    merged = merge_per_query(original, _pq(["b"], [1], [20]), order=["a", "b", "c"])
    assert list(merged["question_id"]) == ["a", "b", "c"]
    with pytest.raises(ValueError):
        merge_per_query(original, _pq(["a"], [1], [5]), order=["a", "b", "c"])
    with pytest.raises(ValueError):
        merge_per_query(original, _pq(["z"], [1], [5]), order=["a", "b", "c"])


def test_recompute_reproduces_means_and_adds_supplement_costs():
    pq = _pq(["a", "b", "c", "d"], [1, 0, 1, 1], [10, 20, 30, 40])
    base = {"answer_correctness": 0.75, "total_latency_ms": 25.0, "refusal_rate": 0.0, "eval_pairs": 4,
            "cost_generation_usd": 0.4, "cost_usd": 0.4, **COSTS}
    assert reproduction_errors(recompute_metrics(pq, base), base) == {}
    merged = merge_per_query(pq, _pq(["e"], [0], [50]), order=list("abcde"))
    after = recompute_metrics(merged, base, supplement={"cost_generation_usd": 0.1})
    assert after["answer_correctness"] == pytest.approx(0.6)  # a mean of the 5 rows, not a reweighted old mean
    assert after["total_latency_ms"] == pytest.approx(30.0) and after["eval_pairs"] == 5
    assert after["cost_generation_usd"] == pytest.approx(0.5) and after["cost_usd"] == pytest.approx(0.5)
    assert set(after) == set(base)


def test_reproduction_errors_flags_a_mismatch():
    assert "answer_correctness" in reproduction_errors({"answer_correctness": 0.5}, {"answer_correctness": 0.6})


def test_backup_is_written_once_and_append_keeps_old_rows(tmp_path):
    (tmp_path / "per_query").mkdir()
    (tmp_path / "results.csv").write_text("run_name,eval_sample,x\nr,299,0.1000000\n")
    _pq(["a"], [1], [1]).to_csv(tmp_path / "per_query" / "r.csv", index=False)
    dest = backup(tmp_path, ["r"], "tag")
    (tmp_path / "results.csv").write_text("changed\n")
    assert backup(tmp_path, ["r"], "tag") == dest
    assert (dest / "results.csv").read_text().startswith("run_name,eval_sample,x\nr,299,0.1000000")
    (tmp_path / "results.csv").write_text("run_name,eval_sample,x\nr,299,0.1000000\n")
    append_row(tmp_path, {"run_name": "r", "eval_sample": 300, "x": math.nan, "y": 2})
    lines = (tmp_path / "results.csv").read_text().splitlines()
    assert lines == ["run_name,eval_sample,x,y", "r,299,0.1000000,", "r,300,,2"]
