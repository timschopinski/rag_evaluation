# Architektura systemu RAG Evaluation

## Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│                        INDEXING PHASE                           │
│                                                                 │
│  Raw Docs  →  Chunker  →  Embedder  →  Qdrant Vector Store      │
│  (data/raw)   (shared/      (shared/     (Docker local)         │
│               chunkers.py)  embedders.py)                       │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                         QUERY PHASE                             │
│                                                                 │
│  Question  →  [HyDE?]  →  Retriever  →  [Reranker?]  →  LLM    │
│                           (Vector /       (Cohere /    (OpenAI/ │
│                            BM25 /         Jina /       Anthropic)│
│                            Hybrid)        CrossEnc.)            │
│                                ↓                                │
│                          top-k Chunks                           │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                      EVALUATION PHASE                           │
│                                                                 │
│  Answer + Context + Ground Truth  →  RAGAS  →  Metrics          │
│                                      + Custom metrics           │
│                                      → MLflow log               │
└─────────────────────────────────────────────────────────────────┘
```

## Komponenty

### shared/config.py
Centralna konfiguracja jako dataclass. Ładowana z `.env`.

```python
@dataclass
class Config:
    # API Keys
    openai_api_key: str
    anthropic_api_key: str
    cohere_api_key: str
    voyage_api_key: str

    # Qdrant
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333

    # MLflow
    mlflow_tracking_uri: str = "sqlite:///results/mlflow.db"

    # Experiment defaults
    default_chunk_size: int = 512
    default_chunk_overlap: float = 0.1
    default_top_k: int = 5
    default_embedding_model: str = "BAAI/bge-m3"   # z RQ2; RQ1: rq1_embedding_model
    default_llm_model: str = "gpt-4o-mini"
```

### shared/chunkers.py
Interfejs: `chunk(documents: List[Document], strategy: str, **kwargs) -> List[Chunk]`

Strategie:
- `fixed` — tokenizer-based, `chunk_size` + `overlap`
- `semantic` — embedding similarity breakpoints
- `propositional` — LLM splits text into atomic propositions
- `late` — full-doc embedding then late pooling (wymaga `voyage-3` lub `jina-embeddings-v3`)

### shared/retrievers.py
Interfejs: `retrieve(query: str, strategy: str, top_k: int, **kwargs) -> List[Chunk]`

Strategie:
- `vector` — Qdrant dense search
- `bm25` — rank_bm25 over chunk texts
- `hybrid` — dense (Qdrant) + BM25, fuzja liniowa na znormalizowanych wynikach (`alpha`) albo RRF
- `hybrid_rerank` — hybrid + reranker (`shared/rerankers.py`: Cohere, Jina, lokalne cross-encodery)
- `hyde` — LLM hypothetical doc → embed → vector search

### shared/metrics.py
Wraps RAGAS + custom metrics. Zwraca dict z wszystkimi metrykami per query.

### shared/experiment_runner.py
Automatycznie:
- Inicjalizuje MLflow experiment per RQ
- Loguje params + metrics + artifacts
- Zapisuje CSV do `results/rqN/`
- Oblicza `cost_usd` ze znanych cenników API

## Zależności między modułami

```
config.py
    ↑
    ├── document_loader.py
    ├── chunkers.py  ←→  embedders.py
    ├── vector_store.py ← embedders.py
    ├── retrievers.py ← vector_store.py + embedders.py
    ├── llm_client.py
    ├── metrics.py ← llm_client.py
    └── experiment_runner.py ← metrics.py + llm_client.py
```

## Infrastruktura lokalna

```bash
# Qdrant Vector Database
docker run -p 6333:6333 -p 6334:6334 \
  -v $(pwd)/data/qdrant_storage:/qdrant/storage \
  qdrant/qdrant

# MLflow Tracking Server
mlflow server \
  --backend-store-uri sqlite:///results/mlflow.db \
  --default-artifact-root ./results/mlflow/artifacts \
  --port 5000

# Streamlit Dashboard
streamlit run dashboard/app.py --server.port 8501
```
