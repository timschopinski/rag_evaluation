# RQ3 — Wpływ strategii wyszukiwania na jakość odpowiedzi

## Pytanie badawcze

Jak strategia wyszukiwania informacji wpływa na jakość odpowiedzi systemu RAG?

## Hipoteza

Hybrid Search + Reranking osiągnie najwyższą jakość odpowiedzi. BM25 przewyższy Vector Search przy pytaniach zawierających specyficzne słowa kluczowe i nazwy własne. HyDE poprawi recall kosztem latency. Poprawa jakości w Hybrid+Reranking będzie nieproporcjonalna do wzrostu kosztów.

## Zmienne

| Typ | Zmienna | Wartości |
|-----|---------|---------|
| **Niezależna** | Strategia retrieval | Vector, BM25, Hybrid, Hybrid+Reranking, HyDE |
| **Kontrolowana** | Chunking | Najlepsza z RQ1: fixed-size, 512 tokenów, overlap 0% |
| **Kontrolowana** | Model embeddingowy | Najlepszy z RQ2: `BAAI/bge-m3` (jeden indeks dla wszystkich strategii) |
| **Kontrolowana** | top-k | 5 |
| **Kontrolowana** | Model LLM | `gpt-4o-mini` |
| **Zależna** | Metryki jakości | patrz niżej |

## Porównywane warianty

| Wariant | Opis |
|---------|------|
| **Vector Search** | Dense retrieval — cosine similarity w przestrzeni wektorowej |
| **BM25** | Sparse retrieval — TF-IDF based, dobre dla słów kluczowych |
| **Hybrid Search** | Linear combination: α·vector + (1-α)·BM25 na wynikach znormalizowanych min-max; RRF jako punkt odniesienia |
| **Hybrid + Reranking** | Hybrid candidates → cross-encoder reranker → top-k |
| **HyDE** | Query → LLM generuje hipotetyczną odpowiedź → embed odpowiedź → retrieve |

### Modele rerankerów (E3.3)

| Reranker | Provider | Typ | Latency |
|----------|----------|-----|---------|
| `cohere-rerank-3.5` | Cohere | API | ~150ms |
| `jina-reranker-v2-base-multilingual` | Jina | API | ~120ms |
| `cross-encoder/ms-marco-MiniLM-L-12-v2` | HuggingFace | Local | ~40ms |
| `BAAI/bge-reranker-v2-m3` | BAAI | Local | ~60ms (GPU); na CPU wolniej — z README, ta sama rodzina co bge-m3 |

## Eksperymenty

### Experiment 3.1 — Vector Search vs. BM25
Izolowane porównanie dwóch podejść. Analiza typów pytań gdzie każde wygrywa.

### Experiment 3.2 — Hybrid Search: sweep α
Porównanie Vector vs. BM25 vs. Hybrid z α ∈ {0.3, 0.5, 0.7}. Czy zawsze Hybrid > oba?
Dodatkowo RRF (k = 60) — metoda bez wag, standard w Qdrant/Elasticsearch. α = 0 to BM25, α = 1 to vector search,
więc runy E3.1 zamykają sweep z obu stron.

### Experiment 3.3 — Reranking
Hybrid jako base → porównanie 4 rerankerów. Analiza: jakość vs. latency vs. koszt.
Reranker przestawia top-20 kandydatów z hybrid (α = `config.rerank_base_alpha`, domyślnie 0.5 —
**po E3.2 ustawić na najlepsze α** w `.env`: `RERANK_BASE_ALPHA=...`).

### Experiment 3.4 — HyDE (⭐ rozszerzenie)
HyDE vs. standard Vector Search. Ile kosztuje 10% poprawa recall?

## Metryki

| Metryka | Narzędzie |
|---------|-----------|
| `precision@k` (k=1,3,5,10) | custom |
| `recall@k` (k=1,3,5,10) | custom |
| `mrr`, `mrr@k` | custom |
| `ndcg@k` | custom |
| `context_precision` | RAGAS |
| `answer_relevance` | RAGAS |
| `faithfulness` | RAGAS |
| `avg/p50/p95_retrieval_latency_ms` | custom — plus rozbicie na etapy (`avg_<etap>_latency_ms`) |
| `total_latency_ms` | custom |
| `cost_retrieval_usd` | custom — wywołanie LLM w HyDE, reranker API |
| `cost_usd`, `cost_per_query_usd` | custom |

## Uczciwość porównania

- **Jeden indeks.** Wszystkie strategie odpytują ten sam indeks Qdrant (bge-m3, te same 1128 chunki). Nazwa kolekcji
  zawiera odcisk (hash) chunków i modelu, więc indeks jest budowany raz (~10.6 min na CPU) i ponownie używany tylko,
  jeśli chunki się nie zmieniły (`shared/rag_pipeline.py: ensure_index`). Czas i koszt pierwszego zbudowania
  są zapisywane w `results/rq3_search/index_meta.json` i raportowane przy każdym runie.
- **Wspólna pula kandydatów.** Hybrid bierze po 50 kandydatów z vector search i BM25 (`hybrid_candidate_k`), niezależnie
  od α i metody fuzji — zmiana α nie zmienia, które chunki są w ogóle dostępne.
- **Fuzja liniowa.** Wyniki cosinusowe i BM25 są w innych skalach, więc każda lista jest normalizowana min-max po własnych
  kandydatach; chunk nieobecny na jednej liście dostaje tam 0 (jak `relativeScoreFusion` w Weaviate).
- **Tokenizacja BM25.** Małe litery + `\w+` (bez interpunkcji). Wcześniejszy podział po spacjach zostawiał przecinki
  przy słowach („headphones,” ≠ „headphones”), co sztucznie osłabiało BM25. Bez stemmingu i stopwords — numery modeli
  muszą przetrwać w całości.
- **Rerankery** oceniają całą listę kandydatów, a ucięcie do top-k jest wspólne. Każdy czyta chunk do własnego limitu
  kontekstu (ms-marco: 512 tokenów, bge-reranker: 8192, Cohere: 4096) — wspólny limit obcinałby chunki modelom,
  które mogą przeczytać je w całości. Rerankery lokalne liczone na CPU (`LOCAL_EMBEDDING_DEVICE`).
- **HyDE**: jedna hipotetyczna odpowiedź na pytanie (`gpt-4o-mini`, temperatura 0, nie kilka próbkowanych jak w oryginale)
  — powtarzalne i jedno wywołanie LLM na zapytanie. Odpowiedź jest embeddowana w trybie dokumentu
  (bge-m3 jest symetryczny). Koszt i tokeny HyDE wchodzą do `cost_retrieval_usd` / `token_count_*`.
- **Sanity check:** `rq3-strategy-vector` musi dać per pytanie dokładnie te same wyniki co `rq2-embedding-bge-m3` (notebook).
- **Istotność:** jak w RQ2 — test sparowany (bootstrap CI + Wilcoxon), korekta Holma w obrębie rodziny każdego
  eksperymentu. Rodziny są zdefiniowane raz w `experiments/rq3_search/analysis_spec.py` (notebook i dashboard).
- **Pytania „z kluczowymi słowami”** (hipoteza E3.1) to heurystyka: token z literami i cyframi (numer modelu, 64GB)
  albo wielka litera w środku zdania (marka). Raportowane obok `question_type` z generatora QA.

## Kod

- Implementacja: `experiments/rq3_search/run_experiment.py`
- Analiza: `experiments/rq3_search/analysis.ipynb` (porównania: `analysis_spec.py`)
- Dashboard: `dashboard/pages/4_RQ3_Search.py`
- Retrievers: `shared/retrievers.py`, rerankery: `shared/rerankers.py`, pipeline: `shared/rag_pipeline.py`

## Uruchomienie

Wymaga: Qdrant, `OPENAI_API_KEY` (HyDE + generacja + sędzia RAGAS), `COHERE_API_KEY`, `JINA_API_KEY`.
Runy bez klucza są pomijane z ostrzeżeniem.

```bash
# 1. Retrieval (wszystkie 11 configów, bez generacji) → results/rq3_search/retrieval/
python experiments/rq3_search/run_experiment.py --no-generate
#    albo po kolei: --experiment e3.1 e3.2   (potem RERANK_BASE_ALPHA=<najlepsze α>)   --experiment e3.3 e3.4

# 2. End-to-end (RAGAS) dla wybranych → results/rq3_search/end_to_end/
python experiments/rq3_search/run_experiment.py --config rq3-strategy-vector rq3-strategy-bm25 \
    rq3-hybrid-alpha-<best> rq3-rerank-<best> rq3-strategy-hyde
```

Nazwy runów: `rq3-strategy-{vector,bm25,hyde}`, `rq3-hybrid-alpha-{0.3,0.5,0.7}`, `rq3-hybrid-rrf`,
`rq3-rerank-{cohere-rerank-3.5,jina-reranker-v2-base-multilingual,ms-marco-minilm-l-12-v2,bge-reranker-v2-m3}`.

Szacowany koszt i czas (n = 300):

| Etap | Koszt | Czas |
|---|---|---|
| Indeks bge-m3 (raz) | $0 | ~11 min (CPU) |
| Retrieval: vector, BM25, 4× hybrid | $0 | ~1 min / config |
| Retrieval: Cohere rerank | ~$0.60 (300 search units) | ~2 min; klucz trial (10 req/min) → ~30 min |
| Retrieval: Jina rerank | < $0.01 | kilka minut (limity Jina) |
| Retrieval: ms-marco-MiniLM (CPU) | $0 | kilka minut |
| Retrieval: bge-reranker-v2-m3 (CPU) | $0 | najwolniejszy — rzędu 15–30 min |
| Retrieval: HyDE | ~$0.02 | ~5 min |
| End-to-end, za config | ~$0.8 (jak w RQ2) + rerank/HyDE | ~10 min |

## Wyniki

> Uzupełnić po przeprowadzeniu eksperymentów.
