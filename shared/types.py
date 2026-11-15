from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Document:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class Chunk:
    id: str
    doc_id: str
    text: str
    metadata: dict = field(default_factory=dict)
    embedding: Optional[list[float]] = None
    chunk_index: int = 0


@dataclass
class RetrievalResult:
    chunk: Chunk
    score: float
    rank: int


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    model: str
    refused: bool = False  # provider-side safety refusal (Claude stop_reason == "refusal")


@dataclass
class MetricsResult:
    context_precision: float = 0.0
    context_recall: float = 0.0
    answer_relevance: float = 0.0
    faithfulness: float = 0.0
    # RQ5 custom
    hallucination_rate: float = 0.0
    correct_refusal: bool = False
    # Efficiency
    latency_ms: float = 0.0
    token_count_input: int = 0
    token_count_output: int = 0
    cost_usd: float = 0.0

    def to_dict(self) -> dict:
        return {
            "context_precision": self.context_precision,
            "context_recall": self.context_recall,
            "answer_relevance": self.answer_relevance,
            "faithfulness": self.faithfulness,
            "hallucination_rate": self.hallucination_rate,
            "correct_refusal": int(self.correct_refusal),
            "latency_ms": self.latency_ms,
            "token_count_input": self.token_count_input,
            "token_count_output": self.token_count_output,
            "cost_usd": self.cost_usd,
        }

    @property
    def composite_quality(self) -> float:
        """Równoważona metryka jakości używana w RQ6 do Pareto frontier."""
        return (
            0.25 * self.context_precision
            + 0.25 * self.context_recall
            + 0.25 * self.faithfulness
            + 0.25 * self.answer_relevance
        )
