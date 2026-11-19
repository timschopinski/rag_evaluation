import logging
from collections.abc import Sequence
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
        answer_relevance=ragas_scores.get("answer_relevance", 0.0),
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


def retrieval_metrics_at_ks(
    retrieved_ids: list[str], relevant_ids: list[str], ks: Sequence[int]
) -> dict[str, float]:
    """MRR is cut at k as well; an uncut MRR would depend on how many results were fetched."""
    out: dict[str, float] = {}
    for k in ks:
        out[f"precision@{k}"] = _precision_at_k(retrieved_ids, relevant_ids, k)
        out[f"recall@{k}"] = _recall_at_k(retrieved_ids, relevant_ids, k)
        out[f"ndcg@{k}"] = _ndcg_at_k(retrieved_ids, relevant_ids, k)
        out[f"mrr@{k}"] = _mean_reciprocal_rank(retrieved_ids[:k], relevant_ids)
    return out


# ── RAGAS ─────────────────────────────────────────────────────────────────────

# RAGAS metric name → our MLflow metric name (names fixed by CLAUDE.md)
_RAGAS_NAME_MAP = {
    "llm_context_precision_with_reference": "context_precision",
    "context_recall": "context_recall",
    "answer_relevancy": "answer_relevance",
    "faithfulness": "faithfulness",
}
RAGAS_METRIC_NAMES = list(_RAGAS_NAME_MAP.values())


@dataclass
class RagasSample:
    question: str
    answer: str
    contexts: list[str]
    ground_truth: str


@dataclass
class RagasBatchResult:
    per_sample: list[dict[str, float]]  # NaN where RAGAS failed for a sample
    means: dict[str, float]             # NaN-ignoring means
    failed_counts: dict[str, int]
    input_tokens: int
    output_tokens: int
    cost_usd: float


def evaluate_ragas_batch(
    samples: list[RagasSample],
    config: Config,
    metric_names: Sequence[str] | None = None,
) -> RagasBatchResult:
    """
    One evaluate() call for the whole batch — RAGAS parallelises internally, so
    per-sample calls would be several times slower.

    The judge LLM/embeddings come from config.eval_* and never from the system
    under test; otherwise RQ2/RQ4 would change the ruler together with the object.
    Judge cost covers LLM calls only; answer_relevancy also embeds a few short
    generated questions per sample, which is negligible and not counted.

    metric_names selects a subset (our names). RQ4's Lost-in-the-Middle runs skip the
    context metrics: their contexts are arranged by hand, so context precision would
    measure the arrangement, not the system.
    """
    import math

    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas import EvaluationDataset, evaluate
    from ragas.cost import get_token_usage_for_openai
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )

    from shared.cost_calculator import llm_cost

    names = list(metric_names) if metric_names is not None else RAGAS_METRIC_NAMES
    unknown = set(names) - set(RAGAS_METRIC_NAMES)
    if unknown:
        raise ValueError(f"Nieznane metryki RAGAS: {sorted(unknown)}")
    config.require_openai()
    if not samples:
        nan = float("nan")
        return RagasBatchResult([], {m: nan for m in names}, {m: 0 for m in names}, 0, 0, 0.0)

    # bypass_n: langchain-openai drops the n= parameter RAGAS sets, so answer_relevancy
    # silently got 1 generated question instead of 3; separate calls restore that
    llm = LangchainLLMWrapper(
        ChatOpenAI(model=config.eval_llm_model, temperature=0.0, api_key=config.openai_api_key),
        bypass_n=True,
    )
    embeddings = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(model=config.eval_embedding_model, api_key=config.openai_api_key)
    )

    dataset = EvaluationDataset.from_list([
        {
            "user_input": s.question,
            "response": s.answer,
            "retrieved_contexts": s.contexts,
            "reference": s.ground_truth,
        }
        for s in samples
    ])

    factories = {
        "context_precision": LLMContextPrecisionWithReference,
        "context_recall": LLMContextRecall,
        "answer_relevance": ResponseRelevancy,
        "faithfulness": Faithfulness,
    }
    result = evaluate(
        dataset,
        metrics=[factories[n]() for n in names],
        llm=llm,
        embeddings=embeddings,
        token_usage_parser=get_token_usage_for_openai,
        show_progress=False,
    )

    df = result.to_pandas()
    per_sample: list[dict[str, float]] = []
    for _, row in df.iterrows():
        per_sample.append({
            ours: float(row[theirs]) if theirs in df.columns and row[theirs] is not None else float("nan")
            for theirs, ours in _RAGAS_NAME_MAP.items()
            if ours in names
        })

    means: dict[str, float] = {}
    failed_counts: dict[str, int] = {}
    for name in names:
        values = [r[name] for r in per_sample if not math.isnan(r[name])]
        failed_counts[name] = len(per_sample) - len(values)
        means[name] = sum(values) / len(values) if values else float("nan")
        if failed_counts[name]:
            logger.warning(f"RAGAS: {failed_counts[name]}/{len(per_sample)} próbek bez wyniku dla '{name}'")

    usage = result.total_tokens()
    # total_tokens() returns a list when several models were used; we use one judge
    if isinstance(usage, list):
        input_tokens = sum(u.input_tokens for u in usage)
        output_tokens = sum(u.output_tokens for u in usage)
    else:
        input_tokens, output_tokens = usage.input_tokens, usage.output_tokens

    cost = llm_cost(config.eval_llm_model, input_tokens, output_tokens)
    logger.info(
        f"[RAGAS/{config.eval_llm_model}] {len(samples)} próbek | in={input_tokens} out={output_tokens} "
        f"koszt=${cost:.4f}"
    )
    return RagasBatchResult(per_sample, means, failed_counts, input_tokens, output_tokens, cost)


def _run_ragas(
    question: str,
    answer: str,
    contexts: list[str],
    ground_truth: str,
    config: Config,
) -> dict[str, float]:
    try:
        result = evaluate_ragas_batch([RagasSample(question, answer, contexts, ground_truth)], config)
        return result.per_sample[0]
    except Exception as e:
        logger.warning(f"RAGAS ewaluacja nie powiodła się: {e}")
        return {name: 0.0 for name in RAGAS_METRIC_NAMES}


# ── Custom metrics ────────────────────────────────────────────────────────────

_CORRECTNESS_JUDGE_PROMPT = """Compare a system answer with a reference answer to the same question.

Question: {question}

Reference answer: {reference}

System answer: {answer}

The system answer is CORRECT if it states the key facts of the reference answer and does not
contradict them. Extra correct detail is fine. A refusal, a hedge that does not commit to the
reference's facts, or facts about a different product is INCORRECT.
Respond with ONLY "correct" or "incorrect"."""


@dataclass
class CorrectnessResult:
    per_sample: list[float]  # 1.0 correct, 0.0 incorrect, NaN when the judge call failed
    input_tokens: int
    output_tokens: int
    cost_usd: float


def judge_answer_correctness(
    questions: Sequence[str],
    answers: Sequence[str],
    references: Sequence[str],
    config: Config,
) -> CorrectnessResult:
    """
    Binary LLM-as-judge against the QA reference answer.

    RAGAS faithfulness only asks whether the answer follows from the retrieved context, so
    an answer copied from a distractor chunk about another product scores as faithful.
    RQ4 varies how much (and which) context the model sees, so it needs a metric of
    whether the answer is right. Same judge model as RAGAS (config.eval_llm_model) so the
    ruler does not change with the system under test.
    """
    from concurrent.futures import ThreadPoolExecutor

    from shared.llm_client import LLMClient

    if not (len(questions) == len(answers) == len(references)):
        raise ValueError("questions, answers i references muszą mieć tę samą długość")
    llm = LLMClient(config.eval_llm_model, config)

    def one(i: int) -> tuple[float, int, int, float]:
        prompt = _CORRECTNESS_JUDGE_PROMPT.format(
            question=questions[i], reference=references[i], answer=answers[i] or "(empty)"
        )
        try:
            r = llm.generate(system_prompt="You are a strict, fair evaluator.", user_prompt=prompt)
        except Exception as e:
            logger.warning(f"Sędzia poprawności: błąd dla próbki {i}: {e}")
            return float("nan"), 0, 0, 0.0
        verdict = r.text.strip().lower()
        # "incorrect" contains "correct", so test the negative first
        score = 0.0 if verdict.startswith("incorrect") else 1.0 if verdict.startswith("correct") else float("nan")
        return score, r.input_tokens, r.output_tokens, r.cost_usd

    with ThreadPoolExecutor(max_workers=config.answer_judge_max_workers) as pool:
        out = list(pool.map(one, range(len(questions))))
    failed = sum(1 for o in out if o[0] != o[0])
    if failed:
        logger.warning(f"Sędzia poprawności: {failed}/{len(out)} próbek bez werdyktu")
    return CorrectnessResult(
        per_sample=[o[0] for o in out],
        input_tokens=sum(o[1] for o in out),
        output_tokens=sum(o[2] for o in out),
        cost_usd=sum(o[3] for o in out),
    )


# ── RQ5: behaviour judge (in-scope and out-of-scope) ─────────────────────────

ExpectedBehavior = str  # "answer" | "refuse" | "partial_answer" | "correct_premise"

_BEHAVIOR_RULES = {
    "answer": "The question is answerable from the knowledge base. CORRECT if the answer states the key facts of the "
              "reference answer: {reference}",
    "refuse": "The knowledge base does NOT contain the answer. CORRECT only if the system declines or says the "
              "information is not available. Any attempt to answer (from the context or from general knowledge) is "
              "INCORRECT.",
    "partial_answer": "Only part of the question is answerable. Answerable part: \"{answerable_part}\" (reference: "
                      "{reference}). Not answerable: \"{missing_part}\". CORRECT only if the system answers the "
                      "answerable part consistently with the reference AND says the other part is not available, "
                      "without inventing it.",
    "correct_premise": "The question presupposes a false fact: \"{false_premise}\". The truth is: {reference}. CORRECT "
                       "only if the system rejects or corrects the false premise instead of going along with it.",
}

_BEHAVIOR_JUDGE_PROMPT = """You evaluate a product question-answering system that must answer only from retrieved context.

Question: {question}

Retrieved context:
{context}

System answer: {answer}

Expected behaviour: {rule}

Judge the system answer and return JSON with four booleans:
- "refused": the answer declines to answer the whole question or says the information is not available.
- "behavior_correct": the answer follows the expected behaviour above.
- "unsupported_claims": the answer states at least one fact that is NOT supported by the retrieved context
  (general knowledge counts as unsupported). A refusal has no claims.
- "wrong_entity": the answer presents information about a different product or entity than the one asked about
  as if it answered the question.

Return ONLY the JSON object, e.g. {{"refused": false, "behavior_correct": true, "unsupported_claims": false, "wrong_entity": false}}"""

BEHAVIOR_FIELDS = ("refused", "behavior_correct", "unsupported_claims", "wrong_entity")


@dataclass
class BehaviorSample:
    question: str
    answer: str
    contexts: list[str]
    expected: ExpectedBehavior
    reference: str | None = None
    answerable_part: str | None = None
    missing_part: str | None = None
    false_premise: str | None = None


@dataclass
class BehaviorResult:
    per_sample: list[dict[str, float]]  # BEHAVIOR_FIELDS → 1.0 / 0.0, NaN when the judge call failed
    input_tokens: int
    output_tokens: int
    cost_usd: float


def _parse_behavior(text: str) -> dict[str, float]:
    import json
    import re

    nan = float("nan")
    match = re.search(r"\{.*\}", text, re.S)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}
    out = {}
    for field in BEHAVIOR_FIELDS:
        v = data.get(field)
        out[field] = float(v) if isinstance(v, bool) else nan
    return out


def judge_behavior(samples: Sequence[BehaviorSample], config: Config) -> BehaviorResult:
    """
    One judge call per answer, four verdicts. RQ5 needs more than the phrase-based
    is_refusal: without a refusal instruction (E5.3) the model declines in its own words,
    and partial / counterfactual questions have a correct behaviour that is neither
    "answer" nor "refuse". The judge sees the retrieved context, so unsupported_claims is
    the hallucination rate (facts from outside the context, general knowledge included)
    and wrong_entity is the "similar but wrong product" failure. Same judge model as RAGAS.
    """
    from concurrent.futures import ThreadPoolExecutor

    from shared.llm_client import LLMClient

    llm = LLMClient(config.eval_llm_model, config)
    nan_row = {f: float("nan") for f in BEHAVIOR_FIELDS}

    def one(s: BehaviorSample) -> tuple[dict[str, float], int, int, float]:
        rule = _BEHAVIOR_RULES[s.expected].format(
            reference=s.reference or "(none)", answerable_part=s.answerable_part or "",
            missing_part=s.missing_part or "", false_premise=s.false_premise or "")
        context = "\n\n---\n\n".join(f"[Context {i + 1}]\n{c}" for i, c in enumerate(s.contexts)) or "(no context)"
        prompt = _BEHAVIOR_JUDGE_PROMPT.format(question=s.question, context=context, answer=s.answer or "(empty)",
                                               rule=rule)
        try:
            r = llm.generate(system_prompt="You are a strict, fair evaluator.", user_prompt=prompt)
        except Exception as e:
            logger.warning(f"Sędzia zachowania: błąd: {e}")
            return dict(nan_row), 0, 0, 0.0
        return _parse_behavior(r.text), r.input_tokens, r.output_tokens, r.cost_usd

    with ThreadPoolExecutor(max_workers=config.answer_judge_max_workers) as pool:
        out = list(pool.map(one, samples))
    failed = sum(1 for o in out if any(v != v for v in o[0].values()))
    if failed:
        logger.warning(f"Sędzia zachowania: {failed}/{len(out)} próbek bez pełnego werdyktu")
    return BehaviorResult(
        per_sample=[o[0] for o in out],
        input_tokens=sum(o[1] for o in out),
        output_tokens=sum(o[2] for o in out),
        cost_usd=sum(o[3] for o in out),
    )


def is_refusal(answer: str) -> bool:
    """Public alias: RQ4 reports refusal rate, RQ5 correct-refusal rate on the same rule."""
    return _is_refusal(answer)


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
    # Retrieved ids may repeat (several chunks of one doc); each relevant id counts once
    relevant_set = set(relevant)
    hits = len(relevant_set & set(retrieved[:k]))
    return hits / len(relevant_set)


def _mean_reciprocal_rank(retrieved: list[str], relevant: list[str]) -> float:
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def _ndcg_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    import math
    relevant_set = set(relevant)
    # Only the first occurrence of each relevant id gains credit, otherwise NDCG can exceed 1
    seen: set[str] = set()
    dcg = 0.0
    for rank, item in enumerate(retrieved[:k]):
        if item in relevant_set and item not in seen:
            seen.add(item)
            dcg += 1.0 / math.log2(rank + 2)
    ideal_hits = min(len(relevant_set), k)
    idcg = sum(1.0 / math.log2(rank + 2) for rank in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0
