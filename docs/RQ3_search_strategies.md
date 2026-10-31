# RQ3 — Wpływ strategii wyszukiwania na jakość odpowiedzi

## Pytanie badawcze

Jak strategia wyszukiwania informacji wpływa na jakość odpowiedzi systemu RAG?

## Hipoteza

Hybrid Search + Reranking osiągnie najwyższą jakość odpowiedzi. BM25 przewyższy Vector Search przy pytaniach zawierających specyficzne słowa kluczowe i nazwy własne. HyDE poprawi recall kosztem latency. Poprawa jakości w Hybrid+Reranking będzie nieproporcjonalna do wzrostu kosztów.

## Zmienne

| Typ | Zmienna | Wartości |
|-----|---------|---------|
| **Niezależna** | Strategia retrieval | Vector, BM25, Hybrid, Hybrid+Reranking, HyDE |
| **Kontrolowana** | Chunking | Najlepsza z RQ1 |
| **Kontrolowana** | Model embeddingowy | Najlepszy z RQ2 |
| **Kontrolowana** | top-k | 5 |
| **Kontrolowana** | Model LLM | `gpt-4o-mini` |
| **Zależna** | Metryki jakości | patrz niżej |

## Porównywane warianty

| Wariant | Opis |
|---------|------|
| **Vector Search** | Dense retrieval — cosine similarity w przestrzeni wektorowej |
| **BM25** | Sparse retrieval — TF-IDF based, dobre dla słów kluczowych |
| **Hybrid Search** | Linear combination: α·vector + (1-α)·BM25, α=0.5 |
| **Hybrid + Reranking** | Hybrid candidates → cross-encoder reranker → top-k |
| **HyDE** | Query → LLM generuje hipotetyczną odpowiedź → embed odpowiedź → retrieve |

### Modele rerankerów (E3.3)

| Reranker | Provider | Typ | Latency |
|----------|----------|-----|---------|
| `cohere-rerank-3.5` | Cohere | API | ~150ms |
| `jina-reranker-v2-base-multilingual` | Jina | API | ~120ms |
| `cross-encoder/ms-marco-MiniLM-L-12-v2` | HuggingFace | Local | ~40ms |

## Eksperymenty

### Experiment 3.1 — Vector Search vs. BM25
Izolowane porównanie dwóch podejść. Analiza typów pytań gdzie każde wygrywa.

### Experiment 3.2 — Hybrid Search: sweep α
Porównanie Vector vs. BM25 vs. Hybrid z α ∈ {0.3, 0.5, 0.7}. Czy zawsze Hybrid > oba?

### Experiment 3.3 — Reranking
Hybrid jako base → porównanie 3 rerankerów. Analiza: jakość vs. latency vs. koszt.

### Experiment 3.4 — HyDE (⭐ rozszerzenie)
HyDE vs. standard Vector Search. Ile kosztuje 10% poprawa recall?

## Metryki

| Metryka | Narzędzie |
|---------|-----------|
| `precision@k` (k=1,3,5) | custom |
| `recall@k` (k=1,3,5) | custom |
| `mrr` | custom |
| `ndcg@5` | custom |
| `context_precision` | RAGAS |
| `answer_relevance` | RAGAS |
| `faithfulness` | RAGAS |
| `retrieval_latency_ms` | custom |
| `total_latency_ms` | custom |
| `cost_usd` | custom |

## Kod

- Implementacja: `experiments/rq3_search/run_experiment.py`
- Analiza: `experiments/rq3_search/analysis.ipynb`
- Retrievers: `shared/retrievers.py`

## Wyniki

> Uzupełnić po przeprowadzeniu eksperymentów.
