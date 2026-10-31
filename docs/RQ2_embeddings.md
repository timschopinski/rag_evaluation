# RQ2 — Wpływ modelu embeddingowego na jakość wyszukiwania

## Pytanie badawcze

Jak wybór modelu embeddingowego wpływa na jakość wyszukiwania informacji w systemie RAG?

## Hipoteza

Nowsze, większe modele embeddingowe osiągają wyższe wyniki retrieval (precision@k, recall@k, nDCG), ale kosztem wyższej latency i kosztu. Modele open-source (bge-m3, Qwen3) zbliżyły się do jakości modeli API w 2025–2026. Matryoshka embedding pozwala na redukcję wymiarów przy minimalnej stracie jakości.

## Zmienne

| Typ | Zmienna | Wartości |
|-----|---------|---------|
| **Niezależna** | Model embeddingowy | patrz tabela modeli |
| **Kontrolowana** | Strategia chunkingu | Najlepsza z RQ1 |
| **Kontrolowana** | Strategia retrieval | Vector Search, top-k=5 |
| **Kontrolowana** | Model LLM | `gpt-4o-mini` |
| **Zależna** | Metryki jakości | patrz niżej |

## Modele do przetestowania

| Model | Provider | Dims | Context | Typ | Priorytet |
|-------|----------|------|---------|-----|-----------|
| `text-embedding-3-small` | OpenAI | 1536 | 8K | API | ✅ Baseline |
| `text-embedding-3-large` | OpenAI | 3072 | 8K | API | ✅ |
| `voyage-3` | Voyage AI | 1024 | 32K | API | ✅ (długi kontekst) |
| `jina-embeddings-v3` | Jina AI | 1024 | 8K | API | ✅ |
| `BAAI/bge-m3` | BAAI | 1024 | 8K | Local | ✅ (multilingual, free) |
| `nomic-embed-text-v1.5` | Nomic | 768 | 8K | Local | ✅ (Matryoshka) |
| `Qwen/Qwen3-Embedding` | Alibaba | 1024 | 32K | Local | ⭐ MTEB #1 2026 |

### Pod-eksperyment: Matryoshka Truncation (nomic-embed-text-v1.5)
Testowanie `nomic` z wymiarami: 768 → 512 → 256 → 128. Analiza quality vs. memory trade-off.

## Eksperymenty

### Experiment 2.1 — Porównanie modeli (retrieval quality)
Indeksowanie korpusu każdym modelem, retrieval z top-k=5, pomiar precision@k i recall@k bez generowania odpowiedzi.

### Experiment 2.2 — Wpływ embeddingu na end-to-end RAG
Pełny pipeline z LLM — czy lepsza retrieval jakość przekłada się na lepszą faithfulness?

### Experiment 2.3 — Matryoshka: jakość vs. zasoby
`nomic-embed-text-v1.5` z różnymi wymiarami, pomiar jakości + rozmiaru indeksu + szybkości wyszukiwania.

## Metryki

| Metryka | Narzędzie | Opis |
|---------|-----------|------|
| `precision@k` | custom | Precision przy k=1,3,5,10 |
| `recall@k` | custom | Recall przy k=1,3,5,10 |
| `mrr` | custom | Mean Reciprocal Rank |
| `ndcg@k` | custom | Normalized Discounted Cumulative Gain |
| `context_precision` | RAGAS | Jakość kontekstu |
| `faithfulness` | RAGAS | Anti-hallucination |
| `retrieval_latency_ms` | custom | Czas samego wyszukiwania |
| `index_size_mb` | custom | Rozmiar indeksu na dysku |
| `embedding_cost_usd` | custom | Koszt osadzenia całego korpusu |

## Kod

- Implementacja: `experiments/rq2_embeddings/run_experiment.py`
- Analiza: `experiments/rq2_embeddings/analysis.ipynb`
- Embedders: `shared/embedders.py`

## Wyniki

> Uzupełnić po przeprowadzeniu eksperymentów.
