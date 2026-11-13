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
- **Latencja retrievalu** obejmuje embedding zapytania — dla modeli API zawiera round-trip sieciowy, dla lokalnych czas inferencji na CPU.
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

n = 300 pytań, te same chunki (1128, fixed-512, overlap 0%) dla wszystkich modeli. Trafienie = chunk pochodzi z produktu,
z którego wygenerowano pytanie. Istotność: test sparowany (bootstrapowy 95% CI + Wilcoxon, `shared/stats.py`), korekta
Holma w obrębie rodziny testów każdego eksperymentu (`significance_table`). Analiza: `experiments/rq2_embeddings/analysis.ipynb`.

### E2.1 — Porównanie modeli (retrieval)

| Model | recall@1 | recall@5 | recall@10 | MRR@10 | nDCG@10 | wymiary | indeks | latencja zapytania | indeksowanie | koszt indeksu |
|---|---|---|---|---|---|---|---|---|---|---|
| **BAAI/bge-m3** (lokalny) | **0.923** | 0.983 | 0.987 | **0.948** | **0.958** | 1024 | 4.6 MB | 137 ms | 10.6 min (CPU) | $0 |
| text-embedding-3-large | 0.900 | **0.987** | **0.997** | 0.932 | 0.948 | 3072 | 13.9 MB | 233 ms | 13 s | $0.052 |
| jina-embeddings-v3 | 0.880 | 0.970 | 0.980 | 0.915 | 0.931 | 1024 | 4.6 MB | 489 ms | 3.7 min | $0.009 |
| text-embedding-3-small (baseline) | 0.860 | 0.960 | 0.983 | 0.902 | 0.922 | 1536 | 6.9 MB | 167 ms | 9 s | $0.008 |
| Qwen3-Embedding-0.6B (lokalny) | 0.853 | 0.960 | 0.983 | 0.899 | 0.920 | 1024 | 4.6 MB | 208 ms | 22.6 min (CPU) | $0 |

`voyage-3` nie został uruchomiony (konto bez metody płatności: limit 3 RPM); można go dodać `--config rq2-embedding-voyage-3`.

Rodzina: 10 par modeli × {recall@5, MRR@10} = 20 testów. nDCG@10 nie wchodzi do rodziny — przy jednym relewantnym
produkcie jest, jak MRR, monotoniczną funkcją pozycji trafienia. Istotne po korekcie Holma (wszystkie w MRR@10):

| B vs A | Różnica MRR@10 [95% CI] | p | p (Holm) |
|---|---|---|---|
| bge-m3 vs text-embedding-3-small | +0.046 [+0.022, +0.071] | 0.0002 | 0.005 |
| bge-m3 vs Qwen3-0.6B | +0.049 [+0.027, +0.072] | <0.0001 | 0.001 |
| bge-m3 vs jina-embeddings-v3 | +0.033 [+0.013, +0.053] | 0.003 | 0.049 |
| text-embedding-3-large vs text-embedding-3-small | +0.030 [+0.011, +0.051] | 0.003 | 0.049 |

bge-m3 vs text-embedding-3-large: +0.016 [−0.003, +0.034], p = 0.09 — bez istotnej różnicy. Różnice w recall@5
(maks. +0.027 dla 3-large vs 3-small, p = 0.005) nie przetrwają korekty (p Holm ≥ 0.07). Pokrycie jest bliskie
nasycenia: wszystkie modele mają recall@5 ≥ 0.96, a tylko jedno pytanie (`q_0044`) nie ma trafienia w top-5
u żadnego modelu. **Modele różnią się więc kolejnością wyników, nie tym, czy właściwy produkt w ogóle trafi do kontekstu.**

### E2.3 — Matryoshka (Qwen3-Embedding-0.6B)

| Wymiary | recall@1 | recall@5 | MRR@10 | nDCG@10 | indeks | Δ recall@5 vs 1024 | Δ MRR@10 vs 1024 |
|---|---|---|---|---|---|---|---|
| 1024 | 0.853 | 0.960 | 0.899 | 0.920 | 4.62 MB | — | — |
| 512 | 0.810 | 0.950 | 0.873 | 0.898 | 2.31 MB | −0.010 [−0.027, +0.003] ns | −0.026 [−0.041, −0.013] |
| 256 | 0.803 | 0.910 | 0.853 | 0.878 | 1.16 MB | −0.050 [−0.077, −0.027] | −0.046 [−0.069, −0.024] |
| 128 | 0.750 | 0.907 | 0.814 | 0.846 | 0.58 MB | −0.053 [−0.083, −0.027] | −0.085 [−0.115, −0.056] |

Rodzina: 3 obcięcia × 2 metryki = 6 testów; wszystkie poza recall@5 przy 512 istotne po korekcie Holma (p Holm ≤ 0.002).
Połowa wymiarów zachowuje pokrycie, ale pogarsza ranking; od 256 wymiarów spada też pokrycie (~5 pp).
Latencja zapytania się nie zmienia (179–208 ms): przy 1128 wektorach dominuje ją inferencja modelu, nie wyszukiwanie.

### E2.2 — End-to-end (generacja + RAGAS)

Modele wybrane po E2.1: baseline, najlepszy model API i najlepszy ogółem.

| Model | Context Precision | Context Recall | Answer Relevance | Faithfulness | koszt runu |
|---|---|---|---|---|---|
| **bge-m3** | **0.925** | **0.987** | **0.952** | **0.955** | $0.82 |
| text-embedding-3-large | 0.897 | 0.980 | 0.949 | 0.955 | $0.87 |
| text-embedding-3-small | 0.880 | 0.960 | 0.949 | 0.947 | $0.80 |

Rodzina: 3 pary × 4 metryki = 12 testów. Istotna po korekcie Holma jest tylko jedna różnica:
**bge-m3 vs text-embedding-3-small w context precision: +0.045 [+0.022, +0.069], p = 0.0003, p Holm = 0.004.**
Bez korekty CI nie obejmuje 0 także dla: bge-m3 vs 3-small w context recall (+0.027 [+0.007, +0.050]) i bge-m3 vs 3-large
w context precision (+0.028 [+0.009, +0.047]). Faithfulness i answer relevance — wszystkie różnice ≤ 0.008, CI obejmują 0.

**Szum pomiaru.** `rq2-embedding-text-embedding-3-small` to dokładnie config RQ1 `fixed-512-overlap0pct` (identyczne
pobrane konteksty — sprawdzone w notebooku). Dwa runy różnią się średnio o ≤ 0.008 w każdej metryce RAGAS (CI obejmują 0),
a różnica per pytanie wynosi średnio 0.003–0.021. Różnica context precision bge-m3 vs 3-small (+0.045) jest ~5× większa
niż szum średniej — to efekt modelu, nie niedeterminizmu sędziego.

**Dlaczego lepszy ranking nie poprawia odpowiedzi.** Context precision jest ważony pozycją, więc śledzi MRR
(korelacja per pytanie 0.68–0.75). Gdy właściwy produkt jest na pozycji 1, context precision wynosi ~0.95, gdy niżej
~0.46–0.56. Faithfulness też spada, gdy trafienia nie ma na pozycji 1 (~0.96 → 0.80–0.88), ale takich pytań jest mało
(23 dla bge-m3 vs 42 dla 3-small, z 300), więc oczekiwany zysk faithfulness to ~0.006 — poniżej rozdzielczości testu przy n = 300.

### Wnioski

- **Hipoteza częściowo potwierdzona.** Model embeddingowy istotnie zmienia jakość rankingu (MRR@10 do +0.05), ale przy
  top-5 i korpusie 800 produktów pokrycie jest nasycone, więc jakość odpowiedzi (faithfulness, answer relevance) się nie zmienia.
- **„Większy = lepszy” nie zachodzi:** lokalny bge-m3 (568M parametrów, 1024 wymiary, darmowy) dorównuje text-embedding-3-large
  (3072 wymiary) i jest od niego nieistotnie lepszy. Qwen3-Embedding-0.6B — najnowszy z testowanych, wysoko w rankingu MTEB — nie jest lepszy od baseline.
- **Open-source vs API:** najlepszy model jest lokalny; koszt to czas indeksowania na CPU (10.6 min vs 9–13 s dla OpenAI).
- **Matryoshka:** obcięcie do 512 wymiarów jest akceptowalne, jeśli liczy się tylko pokrycie top-5; do 256 i niżej — nie.
- **Ograniczenie:** różnice ujawniają się w kolejności wyników, więc mogą mieć większe znaczenie przy mniejszym top-k (RQ4)
  i przy większym korpusie. Bez voyage-3.

### Konfiguracja przekazana do RQ3

**BAAI/bge-m3** (`shared/config.py`: `default_embedding_model`), chunking bez zmian (fixed-size, 512 tokenów, overlap 0%).
Najlepszy ranking i jedyna istotna poprawa w RAGAS (context precision), bez kosztu API; koszt to ~10.6 min indeksowania
korpusu na CPU. RQ1 pozostaje na `text-embedding-3-small` (`rq1_embedding_model`), żeby jego wyniki były odtwarzalne.
Sędzia RAGAS (`eval_embedding_model`) się nie zmienia.
