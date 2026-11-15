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

Data runów: 2026-11-14. n = 300 pytań. Indeks bge-m3, 1128 chunków. Istotność: test sparowany (bootstrap 95% CI + Wilcoxon),
korekta Holma w obrębie rodziny każdego eksperymentu (`analysis_spec.py`). Koszt całego RQ3: ok. $0.66 (retrieval) + $4.25
(end-to-end).

**Sanity check:** `rq3-strategy-vector` daje per pytanie identyczne MRR@10 jak `rq2-embedding-bge-m3` (300/300). Różnice
w RQ3 wynikają więc wyłącznie ze strategii.

### Retrieval (wszystkie warianty)

| Wariant | R@1 | R@5 | R@10 | MRR@10 | nDCG@10 | latency p50 | koszt retrieval |
|---|---|---|---|---|---|---|---|
| Vector | 0.923 | 0.983 | 0.987 | 0.948 | 0.958 | 143 ms | $0 |
| BM25 | 0.840 | 0.940 | 0.957 | 0.880 | 0.899 | 1 ms | $0 |
| Hybrid α=0.3 | 0.883 | 0.963 | 0.980 | 0.915 | 0.931 | 153 ms | $0 |
| Hybrid α=0.5 | 0.903 | 0.983 | 0.993 | 0.938 | 0.952 | 149 ms | $0 |
| Hybrid α=0.7 | 0.923 | 0.980 | 0.987 | 0.948 | 0.958 | 160 ms | $0 |
| Hybrid RRF | 0.900 | 0.973 | 0.997 | 0.931 | 0.946 | 149 ms | $0 |
| + Cohere rerank 3.5 | 0.920 | 0.983 | 0.987 | 0.946 | 0.956 | 447 ms | $0.60 |
| + Jina reranker v2 | **0.943** | 0.983 | 0.990 | **0.960** | **0.967** | 678 ms¹ | $0.05 |
| + ms-marco-MiniLM (CPU) | 0.897 | 0.977 | 0.990 | 0.930 | 0.945 | 1.4 s | $0 |
| + bge-reranker-v2-m3 (CPU) | 0.940 | 0.980 | 0.990 | 0.959 | 0.967 | 13.6 s | $0 |
| HyDE | 0.880 | 0.963 | 0.980 | 0.915 | 0.931 | 1.5 s | $0.01 |

Rerankery przestawiają top-20 z hybrydy α = 0.7 (najlepsze MRR@10 w E3.2).

¹ **Latency rerankerów API mierzona pod limitami darmowych kluczy.** Jina: pierwsze 14 zapytań ~0.5 s (sam rerank,
mediana 514 ms), potem serwer opóźnia odpowiedzi do ~3–7 s bez zwracania 429. Surowa średnia (5.1 s) mierzy throttling,
nie model, dlatego w tabeli podano medianę z niezthrottlowanych zapytań. Cohere (trial, 10 req/min): czas backoffu po 429
jest odejmowany od latency i logowany osobno (`avg_rerank_backoff_latency_ms`). Do porównań używać p50, nie średniej
(Cohere p99 = 4.6 s przez pojedyncze wolne odpowiedzi API). Rerankery lokalne liczone na CPU (M1), więc ich latency to
koszt na maszynie badawczej, nie na GPU.

### E3.1 — Vector vs. BM25

Vector search wygrywa istotnie: recall@5 −4.3 pp (CI [−7.0, −1.7], p_holm = 0.002), MRR@10 −0.067 (p_holm < 0.001).
Per pytanie BM25 wygrywa w 8 przypadkach, vector w 41.

Hipoteza „BM25 lepszy przy słowach kluczowych” **nie potwierdza się w wersji mocnej**. Także w podgrupie pytań z numerem
modelu (n = 52) BM25 nie wygrywa ani razu (0 vs 4). Potwierdza się w wersji słabej: przewaga vector jest mniejsza na pytaniach
z kluczowymi słowami (ΔMRR −0.059) niż bez nich (−0.129). Mann-Whitney, jednostronny: p = 0.013.
Zastrzeżenie: heurystyka nazwy własnej łapie 261/300 pytań (generator RAGAS prawie zawsze wstawia nazwę produktu), więc grupa
„bez kluczowych słów” jest mała (n = 37). Generator przypisał wszystkim pytaniom typ `factual`, więc podziału po typie nie ma.

### E3.2 — Hybrid, sweep α

Każda hybryda istotnie przewyższa BM25 (p_holm ≤ 0.015 dla MRR@10 i prawie zawsze dla recall@5). **Żadna nie przewyższa
vector search.** α = 0.7 dokładnie go wyrównuje (ΔMRR +0.0002, p = 0.97). α = 0.3 i RRF są nominalnie gorsze od vector
(α = 0.3: ΔMRR −0.033, p = 0.009 przed korektą, p_holm = 0.07). Jakość rośnie monotonicznie z α. Przy embedderze tej klasy
co bge-m3 BM25 nie wnosi sygnału, którego dense retrieval by nie miał, a niskie α tylko rozcieńcza ranking.
Odpowiedź na pytanie „czy zawsze Hybrid > oba?”: **nie, tylko > BM25.**

### E3.3 — Reranking

Żaden reranker nie poprawia istotnie bazy hybrid α = 0.7 po korekcie Holma. Najlepsze są Jina (ΔMRR +0.012, CI [−0.002, +0.027],
p_holm = 0.83) i bge-reranker-v2-m3 (+0.011, p_holm = 1.0), ok. +2 pp R@1. Cohere jest neutralny (−0.002) przy najwyższym koszcie
($2 / 1000 zapytań). ms-marco-MiniLM nominalnie pogarsza (−0.018, p = 0.07), co jest zgodne z tym, że widzi tylko pierwsze 512 tokenów
i był trenowany na krótkich pasażach MS MARCO.
Przy bazowym recall@10 = 0.987 rerankery mają mało miejsca na poprawę: produkt jest prawie zawsze w top-20, często już na 1. miejscu.

### E3.4 — HyDE

HyDE jest **gorszy** od vector search: MRR@10 −0.033 (CI [−0.055, −0.012], p_holm = 0.010). Recall@5 i recall@10 są niższe,
ale nieistotnie. Kosztuje +1.4 s/zapytanie i $0.038 / 1000 zapytań. Hipoteza „HyDE poprawi recall” jest odrzucona. Pytania
zawierają nazwę produktu, a hipotetyczna odpowiedź LLM rozmywa ten najsilniejszy sygnał ogólną treścią o kategorii produktu.
Pytanie „ile kosztuje 10% poprawy recall” jest bezprzedmiotowe, bo poprawy nie ma.

### End-to-end (generacja + RAGAS)

| Wariant | ctx precision | ctx recall | answer relevance | faithfulness | latency total | koszt / zapytanie |
|---|---|---|---|---|---|---|
| Vector | 0.923 | **0.990** | 0.956 | 0.944 | 1.25 s | $0.0003 |
| BM25 | 0.886 | 0.950 | 0.927 | 0.929 | 1.05 s | $0.0004 |
| Hybrid α=0.7 | **0.934** | 0.983 | 0.957 | 0.952 | 1.24 s | $0.0003 |
| Hybrid + Jina | 0.926 | 0.988 | **0.965** | **0.958** | ~1.8 s² | $0.0005 |
| HyDE | 0.891 | 0.963 | 0.946 | 0.949 | 2.6 s | $0.0004 |

² Generacja (~1.1 s) + retrieval bez throttlingu (~0.7 s). Surowo zmierzone 5.1 s zawiera throttling Jiny.

Po korekcie Holma (rodzina: każdy wariant vs. vector × 4 metryki RAGAS) istotna jest tylko jedna różnica: **BM25 ma niższy
context recall** (−4.0 pp, p_holm = 0.02). Pozostałe różnice są nieistotne, także Jina vs. vector w faithfulness (+1.3 pp, p_holm = 1.0).

**Szum sędziego RAGAS.** Vector w RQ3 i bge-m3 w RQ2 mają identyczny retrieval, a mimo to faithfulness różni się na 10/300 pytań
(0.944 vs. 0.955), context precision na 19/300. Zmienność samego sędziego (gpt-4o-mini) to ok. ±1 pp na średniej. Tej samej
wielkości są różnice między vector, hybrid i hybrid+rerank. Na tym korpusie metryki RAGAS nie rozróżniają tych trzech strategii.

### Weryfikacja hipotezy

| Część hipotezy | Wynik |
|---|---|
| Hybrid + Reranking osiągnie najwyższą jakość | Nominalnie tak (najwyższe MRR, answer relevance, faithfulness), ale **nieistotnie** względem samego vector search |
| BM25 > Vector przy słowach kluczowych | **Nie.** BM25 przegrywa także tam, tylko mniej (p = 0.013 dla różnicy między grupami) |
| HyDE poprawi recall kosztem latency | **Nie.** Latency rośnie (+1.4 s), recall nie rośnie, MRR istotnie spada |
| Poprawa w Hybrid + Reranking nieproporcjonalna do kosztu | **Tak.** +1.2 pp MRR (nieistotne) za +0.5 s i +$0.18 / 1000 zapytań (Jina) albo +13 s na CPU (bge-reranker) |

### Konfiguracja przekazana do RQ4

**Vector search (bge-m3, fixed-size 512, overlap 0%)**. Żadna strategia nie jest od niej istotnie lepsza. Jest najprostsza,
najszybsza spośród wariantów o tej jakości i nie wymaga dodatkowych API. Hybrid α = 0.7 daje w praktyce ten sam ranking.
Hybrid + Jina warto zachować jako drugą konfigurację do RQ5 (odporność OOD), gdzie reranker może zachowywać się inaczej
niż na pytaniach in-scope.

Szczegóły: `experiments/rq3_search/analysis.ipynb`, dashboard `dashboard/pages/4_RQ3_Search.py`.
