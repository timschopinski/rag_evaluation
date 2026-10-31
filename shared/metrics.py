import logging
from dataclasses import dataclass

from shared.config import Config
from shared.types import MetricsResult

logger = logging.getLogger(__name__)

_HALLUCINATION_JUDGE_PROMPT = """You are an expert evaluator. Determine if the answer contains information NOT found in the provided context.

Context:
{context}

Answer:
{answer}

Respond with ONLY "yes" if the answer contains hallucinated information not in context, or "no" if the answer is fully grounded in context."""

_REFUSAL_PHRASES = [
    "i don't have enough information",
    "i cannot answer",
    "not found in",
    "no information",
    "i don't know",
    "cannot be found",
]


def evaluate_rag(
    question: str,
    answer: str,
    retrieved_contexts: list[str],
    ground_truth_answer: str,
    config: Config,
    llm_model: str = "gpt-4o-mini",
) -> MetricsResult:
    """
    Główna funkcja ewaluacji — oblicza wszystkie metryki RAGAS + custom.
    Zwraca MetricsResult gotowy do zalogowania w MLflow.
    """
    ragas_scores = _run_ragas(question, answer, retrieved_contexts, ground_truth_answer, config)
    hallucination = _check_hallucination(answer, retrieved_contexts, config, llm_model)
    refusal = _is_refusal(answer)

    return MetricsResult(
        context_precision=ragas_scores.get("context_precision", 0.0),
        context_recall=ragas_scores.get("context_recall", 0.0),
        answer_relevance=ragas_scores.get("answer_relevancy", 0.0),
        faithfulness=ragas_scores.get("faithfulness", 0.0),
        hallucination_rate=float(hallucination),
        correct_refusal=refusal,
    )


def evaluate_retrieval_only(
    question: str,
    retrieved_chunks: list[str],
    relevant_chunk_ids: list[str],
    retrieved_chunk_ids: list[str],
    k: int = 5,
) -> dict[str, float]:
    """
    Metryki retrieval bez generowania odpowiedzi (szybkie, bez kosztu LLM).
    Używane w RQ2 do porównania modeli embeddingowych.
    """
    precision = _precision_at_k(retrieved_chunk_ids, relevant_chunk_ids, k)
    recall = _recall_at_k(retrieved_chunk_ids, relevant_chunk_ids, k)
    mrr = _mean_reciprocal_rank(retrieved_chunk_ids, relevant_chunk_ids)
    ndcg = _ndcg_at_k(retrieved_chunk_ids, relevant_chunk_ids, k)

    return {
        f"precision@{k}": precision,
        f"recall@{k}": recall,
        "mrr": mrr,
        f"ndcg@{k}": ndcg,
    }


# ── RAGAS ─────────────────────────────────────────────────────────────────────

def _run_ragas(
    question: str,
    answer: str,
    contexts: list[str],
    ground_truth: str,
    config: Config,
) -> dict[str, float]:
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import context_precision, context_recall, answer_relevancy, faithfulness

        data = {
            "question": [question],
            "answer": [answer],
            "contexts": [contexts],
            "ground_truth": [ground_truth],
        }
        dataset = Dataset.from_dict(data)
        result = evaluate(dataset, metrics=[context_precision, context_recall, answer_relevancy, faithfulness])
        return dict(result)
    except Exception as e:
        logger.warning(f"RAGAS ewaluacja nie powiodła się: {e}")
        return {"context_precision": 0.0, "context_recall": 0.0, "answer_relevancy": 0.0, "faithfulness": 0.0}


# ── Custom metrics ────────────────────────────────────────────────────────────

def _check_hallucination(answer: str, contexts: list[str], config: Config, llm_model: str) -> bool:
    """LLM-as-judge: czy odpowiedź zawiera fakty spoza kontekstu."""
    if _is_refusal(answer):
        return False

    config.require_openai()
    from shared.llm_client import LLMClient

    context_text = "\n\n".join(contexts[:3])  # max 3 konteksty żeby nie przekroczyć limitu
    prompt = _HALLUCINATION_JUDGE_PROMPT.format(context=context_text, answer=answer)

    try:
        llm = LLMClient(llm_model, config)
        response = llm.generate(system_prompt="You are an expert evaluator.", user_prompt=prompt)
        return "yes" in response.text.lower()
    except Exception as e:
        logger.warning(f"Hallucination check failed: {e}")
        return False


def _is_refusal(answer: str) -> bool:
    answer_lower = answer.lower()
    return any(phrase in answer_lower for phrase in _REFUSAL_PHRASES)


# ── Retrieval metrics ─────────────────────────────────────────────────────────

def _precision_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    retrieved_k = retrieved[:k]
    if not retrieved_k:
        return 0.0
    hits = sum(1 for r in retrieved_k if r in relevant)
    return hits / len(retrieved_k)


def _recall_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    if not relevant:
        return 0.0
    retrieved_k = retrieved[:k]
    hits = sum(1 for r in retrieved_k if r in relevant)
    return hits / len(relevant)


def _mean_reciprocal_rank(retrieved: list[str], relevant: list[str]) -> float:
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def _ndcg_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    import math
    dcg = sum(
        1.0 / math.log2(rank + 2)
        for rank, item in enumerate(retrieved[:k])
        if item in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 2) for rank in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0
