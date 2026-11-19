from types import SimpleNamespace

import numpy as np
import pytest

import shared.rag_pipeline as rag_pipeline
from experiments.rq5_robustness.gate import calibrate_threshold, calibration_ids, score_gate
from experiments.rq5_robustness.run_experiment import CONFIGS, run_name
from shared.config import Config
from shared.llm_client import RAG_REFUSAL_ANSWER, RAG_SYSTEM_PROMPT, RAG_SYSTEM_PROMPT_NO_REFUSAL
from shared.metrics import _parse_behavior
from shared.rag_pipeline import IndexInfo, evaluate_queries
from shared.retrievers import BaseRetriever
from shared.types import Chunk, RetrievalResult

_INDEX = IndexInfo(num_chunks=2, dims=2, indexing_ms=1.0, indexing_cost_usd=0.0, avg_chunk_tokens=1.0)


class _Static(BaseRetriever):
    def __init__(self, score: float):
        super().__init__()
        self._score = score

    def retrieve(self, query, top_k=5):
        self.last_timings = {}
        return [RetrievalResult(Chunk(id="c", doc_id="d", text="ctx"), self._score, 1)]


class _FakeLLM:
    calls: list[str] = []

    def __init__(self, model, config):
        pass

    def generate(self, system_prompt, user_prompt, temperature=0.0):
        _FakeLLM.calls.append(system_prompt)
        return SimpleNamespace(text="An answer.", input_tokens=10, output_tokens=2, cost_usd=0.01, refused=False)


@pytest.fixture
def fake_llm(monkeypatch):
    _FakeLLM.calls = []
    monkeypatch.setattr(rag_pipeline, "LLMClient", _FakeLLM)
    return _FakeLLM


def test_prompts_differ_only_by_the_refusal_sentence():
    removed = set(RAG_SYSTEM_PROMPT.splitlines()) - set(RAG_SYSTEM_PROMPT_NO_REFUSAL.splitlines())
    assert len(removed) == 1 and RAG_REFUSAL_ANSWER in removed.pop()
    assert set(RAG_SYSTEM_PROMPT_NO_REFUSAL.splitlines()) < set(RAG_SYSTEM_PROMPT.splitlines())


def test_gate_refuses_without_calling_llm_and_ragas_can_be_skipped(fake_llm):
    qa = [{"question_id": "q", "question": "?", "source_product_id": None}]
    gate = lambda res: res[0].score >= 0.5
    metrics, rows = evaluate_queries(_Static(0.2), None, qa, Config(), _INDEX, ragas_metrics=(),
                                     system_prompt=RAG_SYSTEM_PROMPT_NO_REFUSAL, gate=gate)
    assert fake_llm.calls == []
    assert rows[0]["answer"] == RAG_REFUSAL_ANSWER and rows[0]["gated"] == 1.0 and rows[0]["refusal"] == 1.0
    assert metrics["gated_rate"] == 1.0 and metrics["cost_generation_usd"] == 0.0
    assert "faithfulness" not in metrics and rows[0]["top1_score"] == pytest.approx(0.2)

    evaluate_queries(_Static(0.9), None, qa, Config(), _INDEX, ragas_metrics=(),
                     system_prompt=RAG_SYSTEM_PROMPT_NO_REFUSAL, gate=gate)
    assert fake_llm.calls == [RAG_SYSTEM_PROMPT_NO_REFUSAL]


def test_behaviour_judge_rows_and_rates(fake_llm, monkeypatch):
    seen = []

    def fake_judge(samples, config):
        seen.extend(samples)
        verdicts = [{"refused": 0.0, "behavior_correct": 1.0, "unsupported_claims": 1.0, "wrong_entity": float("nan")}]
        return SimpleNamespace(per_sample=verdicts, input_tokens=5, output_tokens=1, cost_usd=0.002)

    monkeypatch.setattr(rag_pipeline, "judge_behavior", fake_judge)
    qa = [{"question_id": "q", "question": "?", "expected_behavior": "correct_premise",
           "false_premise": "it has Wi-Fi", "reference_answer": "Bluetooth only"}]
    metrics, rows = evaluate_queries(_Static(0.9), None, qa, Config(), _INDEX, ragas_metrics=(), judge_behaviour=True)
    assert seen[0].expected == "correct_premise" and seen[0].reference == "Bluetooth only"
    assert seen[0].contexts == ["ctx"]
    assert rows[0]["judge_unsupported_claims"] == 1.0
    assert metrics["judge_behavior_correct_rate"] == 1.0 and metrics["behaviour_failed_samples"] == 1
    assert metrics["judge_wrong_entity_rate"] != metrics["judge_wrong_entity_rate"]  # NaN, no valid verdict


def test_behaviour_verdict_parsing():
    out = _parse_behavior('Sure: {"refused": true, "behavior_correct": false, "unsupported_claims": false, '
                          '"wrong_entity": "maybe"}')
    assert out["refused"] == 1.0 and out["behavior_correct"] == 0.0
    assert out["wrong_entity"] != out["wrong_entity"]
    assert all(v != v for v in _parse_behavior("no json").values())


def test_gate_threshold_keeps_the_requested_share():
    scores = np.linspace(0.0, 1.0, 101)
    t = calibrate_threshold(scores, pass_rate=0.95)
    assert (scores >= t).mean() == pytest.approx(0.95, abs=0.01)
    assert calibration_ids(["q_0003", "q_0001", "q_0002", "q_0000"]) == ["q_0000", "q_0001"]
    assert not score_gate([], t)


def test_run_plan():
    names = [run_name(p) for p in CONFIGS]
    assert len(names) == len(set(names)) == 12
    assert "rq5-inscope-vector" in names and "rq5-ood-hybrid-rerank" in names and "rq5-prompt-gate-ood" in names
