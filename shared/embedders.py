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

    def embed_query(self, query: str) -> list[float]:
        """Asymmetric models (Jina, Voyage) override this to use their query mode."""
        return self.embed([query])[0]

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

    def _embed_batch(self, texts: list[str], input_type: str = "document") -> list[list[float]]:
        result = self._client.embed(texts, model=self.model, input_type=input_type)
        tokens = result.total_tokens
        self.total_tokens += tokens
        self.total_cost_usd += embedding_cost(self.model, tokens)
        return result.embeddings

    def embed_query(self, query: str) -> list[float]:
        return self._embed_batch([query], input_type="query")[0]


# ── Jina ──────────────────────────────────────────────────────────────────────

class JinaEmbedder(BaseEmbedder):
    def __init__(self, model: str, config: Config):
        super().__init__(model)
        if not config.jina_api_key:
            raise ValueError("JINA_API_KEY nie ustawiony")
        self._api_key = config.jina_api_key

    def _embed_batch(
        self, texts: list[str], task: str = "retrieval.passage", late_chunking: bool = False
    ) -> list[list[float]]:
        data = jina_embed_request(self._api_key, self.model, texts, task=task, late_chunking=late_chunking)
        tokens = data.get("usage", {}).get("total_tokens", 0)
        self.total_tokens += tokens
        self.total_cost_usd += embedding_cost(self.model, tokens)
        return [item["embedding"] for item in sorted(data["data"], key=lambda x: x["index"])]

    def embed_query(self, query: str) -> list[float]:
        # jina-embeddings-v3 uses task-specific LoRA adapters; queries embedded with
        # the passage adapter land in the wrong region and hurt retrieval
        return self._embed_batch([query], task="retrieval.query")[0]


def jina_embed_request(
    api_key: str,
    model: str,
    texts: list[str],
    task: str = "retrieval.passage",
    late_chunking: bool = False,
    retries: int = 8,
) -> dict:
    payload = {"model": model, "input": texts, "task": task, "late_chunking": late_chunking}
    return jina_post(api_key, "embeddings", payload, retries=retries)


def jina_post(api_key: str, endpoint: str, payload: dict, retries: int = 8) -> dict:
    """Shared by embeddings and the reranker: both hit the same rate limiter."""
    import requests

    for attempt in range(retries):
        response = None
        try:
            response = requests.post(
                f"https://api.jina.ai/v1/{endpoint}",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=120,
            )
            response.raise_for_status()
            return response.json()
        except requests.RequestException as e:
            status = response.status_code if response is not None else None
            # Other 4xx (bad key, input too long) will not get better with retries
            if status is not None and status < 500 and status != 429:
                raise
            if attempt == retries - 1:
                raise
            retry_after = response.headers.get("Retry-After") if response is not None else None
            wait = float(retry_after) if retry_after and retry_after.isdigit() else min(60.0, 2.0 ** (attempt + 1))
            logger.warning(f"Jina API: {status or e} — ponawiam za {wait:.0f}s ({attempt + 1}/{retries})")
            time.sleep(wait)
    raise RuntimeError("unreachable")


# ── Sentence Transformers (lokalne) ───────────────────────────────────────────

# Asymmetric local models were trained with these prefixes; without them query and
# document vectors land in different regions and the model is unfairly penalised
# against API models, which apply their query mode server-side. Values follow each
# model card verbatim. (query_prefix, document_prefix)
LOCAL_PROMPTS: dict[str, tuple[str, str]] = {
    "Qwen/Qwen3-Embedding-0.6B": (
        "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:",
        "",
    ),
}

class LocalEmbedder(BaseEmbedder):
    def __init__(self, model: str, truncate_dim: int | None = None, device: str = "cpu"):
        super().__init__(model)
        from sentence_transformers import SentenceTransformer
        # trust_remote_code stays off: models that need their own modelling code break
        # across transformers releases (nomic-embed-text-v1.5 fails on transformers 5.x)
        kwargs: dict = {"device": device}
        if device == "cpu":
            # Qwen3 ships bfloat16 weights; Apple-silicon CPUs have no bf16 kernels, so
            # bf16 there is several times slower and numerically coarser than float32
            import torch
            kwargs["model_kwargs"] = {"dtype": torch.float32}
        if truncate_dim:
            kwargs["truncate_dim"] = truncate_dim
        self._model = SentenceTransformer(model, **kwargs)
        self._query_prefix, self._document_prefix = LOCAL_PROMPTS.get(model, ("", ""))

    def _encode(self, texts: list[str]) -> list[list[float]]:
        # Normalised after truncation: a cut Matryoshka vector is no longer unit length
        embeddings = self._model.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
        )
        return embeddings.tolist()

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        return self._encode([self._document_prefix + t for t in texts])

    def embed_query(self, query: str) -> list[float]:
        t0 = time.perf_counter()
        vector = self._encode([self._query_prefix + query])[0]
        self.total_latency_ms += (time.perf_counter() - t0) * 1000
        return vector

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
    return LocalEmbedder(model, truncate_dim=truncate_dim, device=config.local_embedding_device)
