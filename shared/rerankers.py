"""
Rerankers behind one interface: score (query, document) pairs, return one score per document.

Every backend scores the whole candidate list instead of returning only top_n, so the
retriever applies the same cut-off to all of them and API and local models differ only
in the scores they produce.
"""

import logging
import time
from abc import ABC, abstractmethod

from shared.config import Config
from shared.cost_calculator import reranker_cost

logger = logging.getLogger(__name__)

# Our model names (docs/RQ3_search_strategies.md) → provider API model ids
_COHERE_MODEL_IDS = {"cohere-rerank-3.5": "rerank-v3.5"}


class BaseReranker(ABC):
    def __init__(self, model: str):
        self.model = model
        self.total_cost_usd = 0.0
        self.total_tokens = 0
        # Time lost to rate-limit backoff in the last score() call; excluded from rerank latency
        # so a trial-key throttle does not pose as model latency
        self.last_backoff_ms = 0.0

    @abstractmethod
    def score(self, query: str, documents: list[str]) -> list[float]:
        ...


class CohereReranker(BaseReranker):
    def __init__(self, model: str, config: Config, retries: int = 8):
        super().__init__(model)
        config.require_cohere()
        import cohere
        self._client = cohere.ClientV2(api_key=config.cohere_api_key)
        self._api_model = _COHERE_MODEL_IDS.get(model, model)
        self._retries = retries

    def score(self, query: str, documents: list[str]) -> list[float]:
        response = self._call_with_retry(query, documents)
        units = getattr(getattr(getattr(response, "meta", None), "billed_units", None), "search_units", None)
        # Fallback when the SDK omits billing: one query with <= 100 documents is one search unit
        self.total_cost_usd += reranker_cost(self.model, search_units=int(units) if units else 1)
        scores = [0.0] * len(documents)
        for hit in response.results:
            scores[hit.index] = float(hit.relevance_score)
        return scores

    def _call_with_retry(self, query: str, documents: list[str]):
        t_start = time.perf_counter()
        self.last_backoff_ms = 0.0
        for attempt in range(self._retries):
            t_attempt = time.perf_counter()
            try:
                # SDK-internal retries disabled: they would hide backoff inside a "successful" call
                response = self._client.rerank(
                    model=self._api_model, query=query, documents=documents, top_n=len(documents),
                    request_options={"max_retries": 0},
                )
                self.last_backoff_ms = (t_attempt - t_start) * 1000
                return response
            except Exception as e:
                # Trial keys allow 10 rerank calls per minute; anything but 429/5xx is final
                status = getattr(e, "status_code", None)
                if (status is not None and status < 500 and status != 429) or attempt == self._retries - 1:
                    raise
                wait = min(60.0, 2.0 ** (attempt + 1))
                logger.warning(f"Cohere rerank: {status or e} — ponawiam za {wait:.0f}s ({attempt + 1}/{self._retries})")
                time.sleep(wait)
        raise RuntimeError("unreachable")


class JinaReranker(BaseReranker):
    def __init__(self, model: str, config: Config):
        super().__init__(model)
        config.require_jina()
        self._api_key = config.jina_api_key

    def score(self, query: str, documents: list[str]) -> list[float]:
        from shared.embedders import jina_post

        data = jina_post(
            self._api_key,
            "rerank",
            {"model": self.model, "query": query, "documents": documents,
             "top_n": len(documents), "return_documents": False},
        )
        tokens = data.get("usage", {}).get("total_tokens", 0)
        self.total_tokens += tokens
        self.total_cost_usd += reranker_cost(self.model, tokens=tokens)
        scores = [0.0] * len(documents)
        for hit in data["results"]:
            scores[hit["index"]] = float(hit["relevance_score"])
        return scores


class CrossEncoderReranker(BaseReranker):
    def __init__(self, model: str, device: str = "cpu"):
        super().__init__(model)
        from sentence_transformers import CrossEncoder
        # max_length is left at the model's own limit: 512 for ms-marco-MiniLM (its
        # position embeddings end there), 8192 for bge-reranker-v2-m3. A common cap
        # would truncate 512-token chunks for the model that can read them whole
        self._model = CrossEncoder(model, device=device)

    def score(self, query: str, documents: list[str]) -> list[float]:
        scores = self._model.predict([(query, d) for d in documents], show_progress_bar=False)
        return [float(s) for s in scores]


def get_reranker(model: str, config: Config) -> BaseReranker:
    if model.startswith("cohere-"):
        return CohereReranker(model, config)
    if model.startswith("jina-reranker"):
        return JinaReranker(model, config)
    return CrossEncoderReranker(model, device=config.local_embedding_device)
