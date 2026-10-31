import logging
import time
from abc import ABC, abstractmethod
from typing import Literal

from shared.config import Config
from shared.cost_calculator import embedding_cost

logger = logging.getLogger(__name__)

EmbeddingModel = Literal[
    "text-embedding-3-small",
    "text-embedding-3-large",
    "voyage-3",
    "voyage-3-lite",
    "jina-embeddings-v3",
    "BAAI/bge-m3",
    "nomic-embed-text-v1.5",
    "Qwen/Qwen3-Embedding",
]

# Wymiary wyjściowe per model
MODEL_DIMS: dict[str, int] = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "voyage-3": 1024,
    "voyage-3-lite": 512,
    "jina-embeddings-v3": 1024,
    "BAAI/bge-m3": 1024,
    "nomic-embed-text-v1.5": 768,
    "Qwen/Qwen3-Embedding": 1024,
}


class BaseEmbedder(ABC):
    def __init__(self, model: str):
        self.model = model
        self.total_tokens = 0
        self.total_cost_usd = 0.0
        self.total_latency_ms = 0.0

    @abstractmethod
    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed(self, texts: list[str], batch_size: int = 100) -> list[list[float]]:
        """Embedduje listę tekstów w batchach, śledzi koszty i latency."""
        all_embeddings = []
        t0 = time.perf_counter()
        cost_before = self.total_cost_usd

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            all_embeddings.extend(self._embed_batch(batch))

        elapsed = (time.perf_counter() - t0) * 1000
        self.total_latency_ms += elapsed
        call_cost = self.total_cost_usd - cost_before
        log = logger.info if len(texts) > 1 else logger.debug  # single query embeds would flood INFO
        log(
            f"[{self.model}] Embeddingi: {len(texts)} tekstów w {elapsed:.0f}ms | "
            f"koszt: ${call_cost:.6f} (łącznie: ${self.total_cost_usd:.4f})"
        )
        return all_embeddings

    @property
    def dims(self) -> int:
        return MODEL_DIMS.get(self.model, 1024)


# ── OpenAI ────────────────────────────────────────────────────────────────────

class OpenAIEmbedder(BaseEmbedder):
    def __init__(self, model: str, config: Config):
        super().__init__(model)
        config.require_openai()
        from openai import OpenAI
        self._client = OpenAI(api_key=config.openai_api_key)

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        response = self._client.embeddings.create(model=self.model, input=texts)
        tokens = response.usage.total_tokens
        self.total_tokens += tokens
        self.total_cost_usd += embedding_cost(self.model, tokens)
        return [item.embedding for item in sorted(response.data, key=lambda x: x.index)]


# ── Voyage AI ─────────────────────────────────────────────────────────────────

class VoyageEmbedder(BaseEmbedder):
    def __init__(self, model: str, config: Config):
        super().__init__(model)
        config.require_voyage()
        import voyageai
        self._client = voyageai.Client(api_key=config.voyage_api_key)

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        result = self._client.embed(texts, model=self.model, input_type="document")
        tokens = result.total_tokens
        self.total_tokens += tokens
        self.total_cost_usd += embedding_cost(self.model, tokens)
        return result.embeddings


# ── Jina ──────────────────────────────────────────────────────────────────────

class JinaEmbedder(BaseEmbedder):
    def __init__(self, model: str, config: Config):
        super().__init__(model)
        if not config.jina_api_key:
            raise ValueError("JINA_API_KEY nie ustawiony")
        self._api_key = config.jina_api_key

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        import requests
        response = requests.post(
            "https://api.jina.ai/v1/embeddings",
            headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
            json={"model": self.model, "input": texts, "task": "retrieval.passage"},
            timeout=60,
        )
        response.raise_for_status()
        data = response.json()
        tokens = data.get("usage", {}).get("total_tokens", 0)
        self.total_tokens += tokens
        self.total_cost_usd += embedding_cost(self.model, tokens)
        return [item["embedding"] for item in sorted(data["data"], key=lambda x: x["index"])]


# ── Sentence Transformers (lokalne) ───────────────────────────────────────────

class LocalEmbedder(BaseEmbedder):
    def __init__(self, model: str, truncate_dim: int | None = None):
        super().__init__(model)
        from sentence_transformers import SentenceTransformer
        kwargs = {}
        if truncate_dim:
            kwargs["truncate_dim"] = truncate_dim
        self._model = SentenceTransformer(model, **kwargs)

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        embeddings = self._model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return embeddings.tolist()

    @property
    def dims(self) -> int:
        return self._model.get_sentence_embedding_dimension() or super().dims


# ── Factory ───────────────────────────────────────────────────────────────────

def get_embedder(model: str, config: Config, truncate_dim: int | None = None) -> BaseEmbedder:
    """Zwraca odpowiedni embedder dla podanego modelu."""
    if model.startswith("text-embedding-"):
        return OpenAIEmbedder(model, config)
    if model.startswith("voyage-"):
        return VoyageEmbedder(model, config)
    if model.startswith("jina-"):
        return JinaEmbedder(model, config)
    # Wszystkie inne traktujemy jako sentence-transformers (lokalne)
    return LocalEmbedder(model, truncate_dim=truncate_dim)
