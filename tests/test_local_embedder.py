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


def _make(monkeypatch, model: str, truncate_dim: int | None = None) -> embedders.LocalEmbedder:
    fake_module = types.SimpleNamespace(SentenceTransformer=_FakeSentenceTransformer)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    return embedders.LocalEmbedder(model, truncate_dim=truncate_dim)


def test_matryoshka_dim_passed_and_no_remote_code(monkeypatch):
    emb = _make(monkeypatch, "Qwen/Qwen3-Embedding-0.6B", truncate_dim=128)
    assert emb._model.kwargs["truncate_dim"] == 128
    assert "trust_remote_code" not in emb._model.kwargs


def test_cpu_forces_float32(monkeypatch):
    import torch
    emb = _make(monkeypatch, "Qwen/Qwen3-Embedding-0.6B")
    assert emb._model.kwargs["model_kwargs"] == {"dtype": torch.float32}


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
    assert emb._model.kwargs["device"] == "cpu"
