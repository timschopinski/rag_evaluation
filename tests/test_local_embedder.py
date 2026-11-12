import sys
import types

import numpy as np

from shared import embedders


class _FakeSentenceTransformer:
    def __init__(self, model, **kwargs):
        self.kwargs = kwargs
        self.seen: list[str] = []

    def encode(self, texts, **kwargs):
        self.seen.extend(texts)
        return np.ones((len(texts), 4))

    def get_sentence_embedding_dimension(self):
        return 4


def _make(monkeypatch, model: str) -> embedders.LocalEmbedder:
    fake_module = types.SimpleNamespace(SentenceTransformer=_FakeSentenceTransformer)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    return embedders.LocalEmbedder(model)


def test_nomic_gets_query_and_document_prefixes(monkeypatch):
    emb = _make(monkeypatch, "nomic-ai/nomic-embed-text-v1.5")
    emb.embed(["a battery"])
    emb.embed_query("how long does it last?")
    assert emb._model.seen == ["search_document: a battery", "search_query: how long does it last?"]
    assert emb._model.kwargs["trust_remote_code"] is True


def test_qwen_instructs_only_queries(monkeypatch):
    emb = _make(monkeypatch, "Qwen/Qwen3-Embedding-0.6B")
    emb.embed(["doc"])
    emb.embed_query("q")
    doc, query = emb._model.seen
    assert doc == "doc"
    assert query.startswith("Instruct: ") and query.endswith("\nQuery:q")


def test_symmetric_model_is_unchanged(monkeypatch):
    emb = _make(monkeypatch, "BAAI/bge-m3")
    emb.embed(["doc"])
    emb.embed_query("q")
    assert emb._model.seen == ["doc", "q"]
    assert emb._model.kwargs["trust_remote_code"] is False
    assert emb._model.kwargs["device"] == "cpu"
