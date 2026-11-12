# RQ2 — Wpływ modelu embeddingowego na jakość wyszukiwania

## Pytanie badawcze

Jak wybór modelu embeddingowego wpływa na jakość wyszukiwania informacji w systemie RAG?

## Hipoteza

Nowsze, większe modele embeddingowe osiągają wyższe wyniki retrieval (precision@k, recall@k, nDCG), ale kosztem wyższej latency i kosztu. Modele open-source (bge-m3, Qwen3) zbliżyły się do jakości modeli API w 2025–2026. Matryoshka embedding pozwala na redukcję wymiarów przy minimalnej stracie jakości.

## Zmienne

| Typ | Zmienna | Wartości |
|-----|---------|---------|
| **Niezależna** | Model embeddingowy | patrz tabela modeli |
| **Kontrolowana** | Strategia chunkingu | Najlepsza z RQ1: fixed-size, 512 tokenów, overlap 0% |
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
| ~~`nomic-ai/nomic-embed-text-v1.5`~~ | Nomic | 768 | 8K | Local | ❌ odrzucony — patrz niżej |
| `Qwen/Qwen3-Embedding-0.6B` | Alibaba | 1024 | 32K | Local | ⭐ (wariant 0.6B — 4B/8B zbyt wolne na M1 16 GB; Matryoshka) |

**Dlaczego bez nomic:** `nomic-embed-text-v1.5` wymaga własnego kodu modelu z HuggingFace (`trust_remote_code`), który jest niezgodny z `transformers` 5.x (`get_extended_attention_mask` usunięte). Obniżenie `transformers` zmieniłoby środowisko, w którym policzono RQ1, więc Matryoshkę badamy na Qwen3-Embedding, trenowanym z MRL. Modele lokalne liczone na CPU (`LOCAL_EMBEDDING_DEVICE`): MPS w torch 2.15 przerywa proces na macOS 14.

### Uczciwość porównania

- **Tryb zapytanie/dokument:** modele asymetryczne dostają swój tryb zapytania — Jina (`retrieval.query` / `retrieval.passage`),
  Voyage (`input_type`), Qwen3 (instrukcja tylko dla zapytań, wg model card); bge-m3 jest symetryczny.
  Bez tego modele lokalne byłyby sztucznie gorsze od API (`shared/embedders.py: LOCAL_PROMPTS`).
- **Dataset QA** został wygenerowany bezpośrednio przez `gpt-4o-mini` z opisów produktów, bez żadnego modelu embeddingowego,
  więc nie faworyzuje embeddingów OpenAI.
- **Sędzia RAGAS** (`config.eval_*`) jest stały i niezależny od testowanego modelu.
- **Latencja retrievalu** obejmuje embedding zapytania — dla modeli API zawiera round-trip sieciowy, dla lokalnych czas na MPS.
- **Rozmiar indeksu** = liczba wektorów × wymiar × 4 B (float32), bez grafu HNSW.
- **MRR** liczony do k (`mrr@k`), żeby nie zależał od liczby pobranych wyników; `mrr` bez sufiksu = MRR@5 (jak w RQ1).

### Pod-eksperyment: Matryoshka Truncation (Qwen3-Embedding-0.6B)
Testowanie Qwen3-Embedding z wymiarami: 1024 → 512 → 256 → 128 (wektory normalizowane po obcięciu).
Analiza quality vs. memory trade-off.

## Eksperymenty

### Experiment 2.1 — Porównanie modeli (retrieval quality)
Indeksowanie korpusu każdym modelem, retrieval z top-k=5, pomiar precision@k i recall@k bez generowania odpowiedzi.

### Experiment 2.2 — Wpływ embeddingu na end-to-end RAG
Pełny pipeline z LLM — czy lepsza retrieval jakość przekłada się na lepszą faithfulness?

### Experiment 2.3 — Matryoshka: jakość vs. zasoby
`Qwen3-Embedding-0.6B` z różnymi wymiarami, pomiar jakości + rozmiaru indeksu + szybkości wyszukiwania.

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
  - E2.1 + E2.3 (bez LLM): `--no-generate` → `results/rq2_embeddings/retrieval/`
  - E2.2 (z LLM + RAGAS): `--config <run names>` → `results/rq2_embeddings/end_to_end/`
- Wspólny pipeline (indeksowanie → retrieval → generacja → RAGAS): `shared/rag_pipeline.py`
- Analiza: `experiments/rq2_embeddings/analysis.ipynb`
- Embedders: `shared/embedders.py`

## Wyniki

> Uzupełnić po przeprowadzeniu eksperymentów.
