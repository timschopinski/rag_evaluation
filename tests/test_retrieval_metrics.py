import pytest

from shared.metrics import retrieval_metrics_at_ks


def test_metrics_cut_at_each_k():
    # Relevant doc first appears at rank 4
    retrieved = ["a", "b", "c", "rel", "rel", "d", "e", "f", "g", "h"]
    m = retrieval_metrics_at_ks(retrieved, ["rel"], ks=[1, 3, 5, 10])

    assert m["recall@1"] == 0.0 and m["recall@3"] == 0.0
    assert m["recall@5"] == 1.0 and m["recall@10"] == 1.0
    assert m["precision@5"] == pytest.approx(2 / 5)
    assert m["precision@10"] == pytest.approx(2 / 10)
    # MRR must not see beyond k, otherwise it depends on how many results were fetched
    assert m["mrr@3"] == 0.0
    assert m["mrr@5"] == pytest.approx(1 / 4)
    # A repeated relevant doc earns credit once, so NDCG stays <= 1
    assert m["ndcg@10"] <= 1.0


def test_no_relevant_ids_gives_zero_recall():
    m = retrieval_metrics_at_ks(["a", "b"], [], ks=[5])
    assert m["recall@5"] == 0.0
