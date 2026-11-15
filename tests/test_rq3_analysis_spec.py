import pandas as pd

from experiments.rq3_search.analysis_spec import planned_families, question_features, rerank_base_run


def _df():
    rows = [
        ("rq3-strategy-vector", "vector", "n/a", "n/a"),
        ("rq3-strategy-bm25", "bm25", "n/a", "n/a"),
        ("rq3-hybrid-alpha-0.3", "hybrid", "linear", "0.3"),
        ("rq3-hybrid-alpha-0.5", "hybrid", "linear", "0.5"),
        ("rq3-hybrid-rrf", "hybrid", "rrf", "0.5"),
        ("rq3-rerank-a", "hybrid_rerank", "linear", "0.5"),
        ("rq3-strategy-hyde", "hyde", "n/a", "n/a"),
    ]
    return pd.DataFrame(rows, columns=["run_name", "retrieval_strategy", "fusion", "alpha"])


def test_rerank_base_is_linear_hybrid_with_same_alpha():
    # RRF also has alpha 0.5 but is not what the rerankers were given
    assert rerank_base_run(_df()) == "rq3-hybrid-alpha-0.5"


def test_families_cover_planned_comparisons():
    fams = planned_families(_df())
    assert fams["E3.1"][0] == [("rq3-strategy-vector", "rq3-strategy-bm25")]
    assert len(fams["E3.2"][0]) == 3 * 2  # 3 hybrids × {vector, bm25}
    assert fams["E3.3"][0] == [("rq3-hybrid-alpha-0.5", "rq3-rerank-a")]
    assert "recall@10" in fams["E3.4"][1]


def test_question_features():
    qa = pd.DataFrame({
        "question_id": ["a", "b", "c"],
        "question": ["Does the WH-1000XM5 support multipoint?", "Is the Sony case waterproof?",
                     "What is the battery life?"],
        "question_type": ["factual"] * 3,
    })
    f = question_features(qa)
    assert f.loc["a", "has_model_number"] and f.loc["a", "keyword_question"]
    assert f.loc["b", "has_proper_noun"] and not f.loc["b", "has_model_number"]
    assert not f.loc["c", "keyword_question"]
