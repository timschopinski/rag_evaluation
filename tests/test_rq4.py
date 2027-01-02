from types import SimpleNamespace

import pytest

from experiments.rq4_topk_llm.lost_in_middle import arrange_context
from experiments.rq4_topk_llm.run_experiment import CONFIGS, estimate_cost, resolve, run_name
from shared.config import Config
from shared.cost_calculator import llm_cost
from shared.rag_pipeline import IndexInfo, evaluate_queries
from shared.retrievers import BaseRetriever
from shared.types import Chunk, RetrievalResult


def _res(*doc_ids: str) -> list[RetrievalResult]:
    return [RetrievalResult(Chunk(id=f"c{i}", doc_id=d, text=f"{d}#{i}"), 1.0 - i / 100, i + 1)
            for i, d in enumerate(doc_ids)]


# ── Lost in the Middle arrangement ───────────────────────────────────────────

def test_relevant_chunk_lands_at_requested_position_with_same_distractors():
    results = _res("x1", "src", "x2", "src", "x3", "x4")
    qa = {"source_product_id": "src"}
    by_pos = {p: arrange_context(qa, results, position=p, size=4) for p in (1, 2, 4)}
    for p, ctx in by_pos.items():
        assert len(ctx) == 4 and ctx[p - 1] == "src#1"
        # Only the best-ranked source chunk is used; the second one must not leak in
        assert "src#3" not in ctx
        assert [c for c in ctx if not c.startswith("src")] == ["x1#0", "x2#2", "x3#4"]


def test_unbuildable_questions_are_skipped():
    qa = {"source_product_id": "src"}
    assert arrange_context(qa, _res("x1", "x2", "x3"), position=1, size=3) is None  # source not retrieved
    assert arrange_context(qa, _res("src", "x1"), position=1, size=3) is None       # too few distractors
    with pytest.raises(ValueError):
        arrange_context(qa, _res("src", "x1", "x2"), position=4, size=3)


def test_pool_extension_fetches_the_source_only_when_it_is_missing():
    """One rule for every question: the lookup is consulted only if the pool has no source chunk."""
    qa = {"source_product_id": "src", "question": "q"}
    calls = []

    def lookup(question, source):
        calls.append((question, source))
        return RetrievalResult(Chunk(id="deep", doc_id=source, text="src#deep"), 0.5, 36)

    # Source in the pool: identical to the call without a lookup, and the lookup is never used
    in_pool = _res("x1", "src", "x2", "x3")
    assert arrange_context(qa, in_pool, 2, 4, lookup) == arrange_context(qa, in_pool, 2, 4)
    assert calls == []
    # Source missing: the looked-up chunk goes to the requested position, distractors are unchanged
    missing = _res("x1", "x2", "x3", "x4")
    by_pos = {p: arrange_context(qa, missing, p, 4, lookup) for p in (1, 2, 4)}
    for p, ctx in by_pos.items():
        assert ctx[p - 1] == "src#deep"
        assert [c for c in ctx if c != "src#deep"] == ["x1#0", "x2#1", "x3#2"]
    assert calls == [("q", "src")] * 3
    # A lookup that finds nothing leaves the question unbuildable, as before
    assert arrange_context(qa, missing, 1, 4, lambda q, s: None) is None


# ── evaluate_queries extensions ──────────────────────────────────────────────

class _Static(BaseRetriever):
    def __init__(self, results):
        super().__init__()
        self._results = results
        self.asked_k: list[int] = []

    def retrieve(self, query, top_k=5):
        self.asked_k.append(top_k)
        self.last_timings = {}
        return self._results[:top_k]


_INDEX = IndexInfo(num_chunks=6, dims=2, indexing_ms=1.0, indexing_cost_usd=0.0, avg_chunk_tokens=1.0)


def test_top_k_and_retrieve_k_override_config():
    r = _Static(_res("a", "b", "c", "d"))
    qa = [{"question_id": "q", "question": "?", "source_product_id": "c"}]
    metrics, _ = evaluate_queries(r, None, qa, Config(), _INDEX, generate=False, top_k=3, retrieve_k=4)
    assert r.asked_k == [4]
    assert metrics["recall_at_3"] == 1.0 and "recall_at_5" not in metrics


def test_context_builder_none_drops_question_from_metrics():
    r = _Static(_res("a", "b"))
    qa = [{"question_id": "q1", "question": "?", "source_product_id": "a"},
          {"question_id": "q2", "question": "?", "source_product_id": "zzz"}]
    builder = lambda q, res: None if q["source_product_id"] == "zzz" else [x.chunk.text for x in res]
    metrics, rows = evaluate_queries(r, None, qa, Config(), _INDEX, generate=False, context_builder=builder)
    assert [row["question_id"] for row in rows] == ["q1"]
    assert metrics["eval_pairs"] == 1 and metrics["skipped_questions"] == 1


# ── Answer-correctness judge ─────────────────────────────────────────────────

def test_correctness_verdict_parsing(monkeypatch):
    import shared.llm_client as llm_client
    from shared.metrics import judge_answer_correctness

    verdicts = iter(["Correct", "incorrect", "maybe"])

    class _FakeLLM:
        def __init__(self, model, config):
            pass

        def generate(self, system_prompt, user_prompt, temperature=0.0):
            return SimpleNamespace(text=next(verdicts), input_tokens=10, output_tokens=1, cost_usd=0.001)

    monkeypatch.setattr(llm_client, "LLMClient", _FakeLLM)
    cfg = Config(answer_judge_max_workers=1)  # sequential, so verdicts map to samples in order
    out = judge_answer_correctness(["q"] * 3, ["a"] * 3, ["r"] * 3, cfg)
    assert out.per_sample[:2] == [1.0, 0.0] and out.per_sample[2] != out.per_sample[2]  # NaN
    assert out.cost_usd == pytest.approx(0.003)


def test_ragas_rejects_unknown_metric_names():
    from shared.metrics import evaluate_ragas_batch
    with pytest.raises(ValueError):
        evaluate_ragas_batch([], Config(openai_api_key="x"), ["answer_correctness"])


# ── Claude 5.5 request shape ─────────────────────────────────────────────────

def _anthropic_client(model: str, stop_reason: str = "end_turn", thinking: str = "off"):
    from shared.llm_client import LLMClient

    sent: dict = {}

    def create(**kwargs):
        sent.update(kwargs)
        content = [SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text="answer")]
        return SimpleNamespace(content=content, stop_reason=stop_reason, stop_details=None,
                               usage=SimpleNamespace(input_tokens=1000, output_tokens=10))

    client = LLMClient.__new__(LLMClient)
    client.model, client._is_anthropic = model, True
    client._config = Config(claude_thinking=thinking)
    client._client = SimpleNamespace(messages=SimpleNamespace(create=create))
    return client, sent


@pytest.mark.parametrize("model,expected", [("claude-haiku-5-5", "disabled"), ("claude-sonnet-5-5", "between_tools")])
def test_claude_request_turns_thinking_off_and_sends_no_sampling(model, expected):
    client, sent = _anthropic_client(model)
    r = client.generate("sys", "user")
    assert sent["thinking"] == {"type": expected}
    assert "temperature" not in sent
    # The thinking block comes first; the answer is the text block
    assert r.text == "answer" and not r.refused
    assert r.cost_usd == pytest.approx(llm_cost(model, 1000, 10)) and r.cost_usd > 0


def test_claude_default_thinking_and_refusal_flag():
    client, sent = _anthropic_client("claude-sonnet-5-5", stop_reason="refusal", thinking="default")
    r = client.generate("sys", "user")
    assert "thinking" not in sent and r.refused


# ── Run plan ─────────────────────────────────────────────────────────────────

def test_run_names_unique_and_e43_uses_configured_k():
    names = [run_name(p) for p in CONFIGS]
    assert len(names) == len(set(names)) == 14
    cfg = Config(rq4_llm_top_k=7)
    e43 = [resolve(p, cfg) for p in CONFIGS if p["experiment"] == "e4.3"]
    assert {p["top_k"] for p in e43} == {7}
    assert all(resolve(p, cfg)["top_k"] == 10 for p in CONFIGS if p["experiment"] == "e4.2")


def test_cost_estimate_matches_rq3_measurement():
    # RQ3 vector, k = 5, n = 300: generation $0.094 + RAGAS $0.725
    p = resolve({"experiment": "e4.1", "top_k": 5}, Config())
    assert estimate_cost(p, Config(), 300) == pytest.approx(0.82, rel=0.15)
