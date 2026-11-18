"""Oblicza koszty API na podstawie liczby tokenów i cennika modeli (USD)."""

# Cennik per 1M tokenów (stan: 2024/2025)
# Format: {"input": koszt_per_1M, "output": koszt_per_1M}
_LLM_COSTS: dict[str, dict[str, float]] = {
    "gpt-4o-mini": {"input": 0.150, "output": 0.600},
    "gpt-4o": {"input": 2.500, "output": 10.000},
    "gpt-4o-2024-11-20": {"input": 2.500, "output": 10.000},
    "claude-3-5-haiku-20241022": {"input": 0.800, "output": 4.000},
    "claude-3-5-sonnet-20241022": {"input": 3.000, "output": 15.000},
    "claude-3-opus-20240229": {"input": 15.000, "output": 75.000},
    # Current Claude models (Anthropic pricing, 2026-11). Haiku 5.5 doubles to $0.50/$2.50
    # above 100K prompt tokens; RQ4 prompts stay far below that (<= ~5K tokens)
    "claude-haiku-5-5": {"input": 0.100, "output": 0.500},
    "claude-sonnet-5-5": {"input": 2.000, "output": 10.000},
    "claude-opus-5-5": {"input": 4.000, "output": 20.000},
}

# Cennik embeddingów per 1M tokenów
_EMBEDDING_COSTS: dict[str, float] = {
    "text-embedding-3-small": 0.020,
    "text-embedding-3-large": 0.130,
    "voyage-3": 0.060,
    "voyage-3-lite": 0.020,
    "cohere-embed-v4.0": 0.100,
    "jina-embeddings-v3": 0.020,
    # Modele lokalne — brak kosztu API
    "BAAI/bge-m3": 0.0,
    "nomic-embed-text-v1.5": 0.0,
    "Qwen/Qwen3-Embedding": 0.0,
}

# Rerankers are billed in different units, so each provider has its own table.
# Cohere: per 1K "search units" (one query with up to 100 documents of <= 500 tokens)
_RERANKER_SEARCH_COSTS: dict[str, float] = {
    "cohere-rerank-3.5": 2.000,
}
# Jina: per 1M tokens (query + documents), drawn from the same token pool as embeddings
_RERANKER_TOKEN_COSTS: dict[str, float] = {
    "jina-reranker-v2-base-multilingual": 0.020,
}
# Local cross-encoders (cross-encoder/ms-marco-MiniLM-L-12-v2, BAAI/bge-reranker-v2-m3) cost $0


def llm_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    pricing = _LLM_COSTS.get(model)
    if pricing is None:
        return 0.0
    return (input_tokens * pricing["input"] + output_tokens * pricing["output"]) / 1_000_000


def embedding_cost(model: str, token_count: int) -> float:
    cost_per_million = _EMBEDDING_COSTS.get(model, 0.0)
    return token_count * cost_per_million / 1_000_000


def reranker_cost(model: str, search_units: int = 0, tokens: int = 0) -> float:
    return (
        search_units * _RERANKER_SEARCH_COSTS.get(model, 0.0) / 1_000
        + tokens * _RERANKER_TOKEN_COSTS.get(model, 0.0) / 1_000_000
    )
