# RAG Evaluation — Badanie Jakości Systemów Retrieval-Augmented Generation

> Praca magisterska |  Uniwersytet WSB | 2025–2026

## Temat

**„Wpływ strategii przetwarzania i wyszukiwania informacji na jakość systemów Retrieval-Augmented Generation"**

### Hipoteza badawcza

Odpowiednio dobrane strategie przetwarzania dokumentów, reprezentacji wektorowej i wyszukiwania informacji istotnie wpływają na jakość odpowiedzi systemów RAG, przy czym poprawa jakości odpowiedzi może wiązać się ze zwiększeniem czasu odpowiedzi, zużycia zasobów oraz kosztu przetwarzania.

### Cel badawczy i scenariusz

Celem jest zmierzenie, jak chunking, model embeddingowy, strategia wyszukiwania, top-k i model LLM wpływają na jakość
odpowiedzi, odporność na pytania spoza bazy i koszt systemu RAG. Scenariuszem zastosowania (założeniem projektowym) jest
asystent wielomarkowego sklepu z elektroniką, który odpowiada na pytania klientów o funkcje i parametry produktów
wyłącznie na podstawie kart produktowych o nierównej jakości i kompletności, musi rozróżniać podobne produkty, odmawiać,
gdy karta nie zawiera odpowiedzi, i działać przy ograniczonym koszcie.

### Dane

- **Korpus:** 800 kart produktowych z `McAuley-Lab/Amazon-Reviews-2023` (`raw_meta_Electronics`): pierwsze 800 produktów
  spełniających filtr, 662 wartości pola `store`, 21 kategorii pierwszego poziomu, 47.6% kart bez opisu słownego,
  mediana 452.5 tokena na kartę; przy fixed-512 1128 fragmentów (477 kart mieści się w 512 tokenach w całości, 502
  produkty mają jeden fragment). Korpus nie jest reprezentatywną próbą rynku. Szczegóły i wykresy:
  [docs/dataset.md](docs/dataset.md).
- **Pytania:** 300 pytań in-scope (RQ1–RQ6) i 300 pytań OOD w pięciu typach (RQ5).

---

## Pytania badawcze

| # | Pytanie | Status |
|---|---------|--------|
| [RQ1](docs/RQ1_chunking.md) | Jak strategia podziału dokumentów wpływa na jakość systemu RAG? | ✅ Zakończone |
| [RQ2](docs/RQ2_embeddings.md) | Jak wybór modelu embeddingowego wpływa na jakość wyszukiwania? | ✅ Zakończone |
| [RQ3](docs/RQ3_search_strategies.md) | Jak strategia wyszukiwania wpływa na jakość odpowiedzi? | ✅ Zakończone |
| [RQ4](docs/RQ4_topk_llm.md) | Jak top-k i model LLM wpływają na jakość i wydajność? | ✅ Zakończone |
| [RQ5](docs/RQ5_robustness.md) | Jak system radzi sobie z pytaniami OOD (poza bazą wiedzy)? | ✅ Zakończone |
| [RQ6](docs/RQ6_cost_quality.md) | Jaki jest trade-off jakość vs. koszt dla różnych konfiguracji? | ✅ Zakończone |

---

## Metodologia

Eksperymenty projektowane są wg zasady **jednej zmiennej** — każdy RQ zmienia dokładnie jeden wymiar systemu, fixując pozostałe według najlepszej konfiguracji z poprzedniego etapu.

```
Dokument → Chunking (RQ1) → Embedding (RQ2) → Retrieval (RQ3) → Top-k/LLM (RQ4) → Odpowiedź
                                                                        ↓
                                                              Robustność OOD (RQ5)
                                                              Cost-Quality Pareto (RQ6)
```

### Kolejność implementacji

```
0. Foundation   →  shared/, data/, QA dataset
1. RQ1          →  fix: baseline embedding (text-embedding-3-small)
2. RQ2          →  fix: najlepszy chunking z RQ1
3. RQ3          →  fix: chunking (RQ1) + embedding (RQ2)
4. RQ4          →  fix: chunking + embedding + retrieval strategy z RQ1-3
5. RQ5          →  porównanie kilku konfiguracji z RQ1-4 na OOD dataset
6. RQ6          →  analiza kosztów zebranych przy okazji wszystkich RQ
```

---

## Stack technologiczny

| Warstwa | Biblioteki |
|---------|-----------|
| RAG Pipeline | LangChain / LlamaIndex |
| Vector Store | Qdrant (lokalny, hybrid search out-of-the-box) |
| BM25 | `rank_bm25` |
| Embeddingi | `sentence-transformers`, `openai`, `voyageai`, `cohere` |
| Rerankery | `cohere`, `sentence-transformers` cross-encoders |
| Ewaluacja | RAGAS, DeepEval |
| Experiment Tracking | MLflow (lokalny) |
| Wizualizacja | Streamlit + Plotly |
| Notebooki | Jupyter (.ipynb) per RQ |

---

## Modele do przetestowania

### Embeddingi

| Model | Provider | Typ | Priorytet |
|-------|----------|-----|-----------|
| `text-embedding-3-small` | OpenAI | API | ✅ Baseline |
| `text-embedding-3-large` | OpenAI | API | ✅ |
| `voyage-3` | Voyage AI | API | ✅ (długi kontekst) |
| `jina-embeddings-v3` | Jina AI | API/local | ✅ |
| `BAAI/bge-m3` | BAAI | Local | ✅ (multilingual) |
| `nomic-embed-text-v1.5` | Nomic | Local | ✅ (Matryoshka) |
| `Qwen/Qwen3-Embedding` | Alibaba | Local | ⭐ MTEB #1 2026 |

### Rerankery

| Model | Provider | Latency |
|-------|----------|---------|
| `cohere-rerank-3.5` | Cohere | ~150ms |
| `jina-reranker-v2-base-multilingual` | Jina | ~120ms |
| `cross-encoder/ms-marco-MiniLM-L-12-v2` | HuggingFace | ~40ms (local) |
| `BAAI/bge-reranker-v2-m3` | BAAI | ~60ms (local) |

### Strategie chunkingu

| Strategia | Nowość |
|-----------|--------|
| Fixed-size (256 / 512 / 1024 tokenów) | Baseline |
| Fixed-size z overlap (0% / 10% / 20%) | Standard |
| Semantic chunking | Zbadane — weryfikacja |
| **Propositional chunking** | ⭐ Słabo zbadane empirycznie |
| **Late chunking** (Jina 2024) | ⭐ Bardzo nowe |

### LLM

| Model | Provider | Rozmiar |
|-------|----------|---------|
| `gpt-4o-mini` | OpenAI | Mały / tani |
| `gpt-4o` | OpenAI | Duży |
| `claude-haiku-5-5` | Anthropic | Mały / szybki |
| `claude-sonnet-5-5` | Anthropic | Średni |

---

## Metryki

| Metryka | RQ1 | RQ2 | RQ3 | RQ4 | RQ5 | RQ6 |
|---------|-----|-----|-----|-----|-----|-----|
| Context Precision@k | ✅ | ✅ | ✅ | ✅ | ✅ | — |
| Context Recall@k | ✅ | ✅ | ✅ | ✅ | ✅ | — |
| MRR / nDCG | — | ✅ | ✅ | — | — | — |
| Answer Relevance | ✅ | ✅ | ✅ | ✅ | ✅ | — |
| Faithfulness | ✅ | ✅ | ✅ | ✅ | ✅ | — |
| Hallucination Rate | — | — | — | — | ✅ | — |
| Refusal Rate | — | — | — | — | ✅ | — |
| Latency (ms) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Token Count | ✅ | — | — | ✅ | ✅ | ✅ |
| Cost ($) | — | — | — | — | — | ✅ |

---

## Struktura projektu

```
rag_evaluation/
├── README.md
├── CLAUDE.md                        # Konwencje projektu dla Claude Code
├── docs/
│   ├── RQ1_chunking.md
│   ├── RQ2_embeddings.md
│   ├── RQ3_search_strategies.md
│   ├── RQ4_topk_llm.md
│   ├── RQ5_robustness.md
│   ├── RQ6_cost_quality.md
│   └── architecture.md
├── shared/                          # Współdzielona logika
│   ├── config.py
│   ├── document_loader.py
│   ├── chunkers.py
│   ├── embedders.py
│   ├── vector_store.py
│   ├── retrievers.py
│   ├── llm_client.py
│   ├── metrics.py
│   └── experiment_runner.py
├── experiments/
│   ├── rq1_chunking/
│   │   ├── run_experiment.py
│   │   └── analysis.ipynb
│   ├── rq2_embeddings/
│   ├── rq3_search/
│   ├── rq4_topk_llm/
│   └── rq5_robustness/
├── data/
│   ├── raw/
│   ├── processed/
│   └── qa_dataset/                  # Pytania + ground truth
├── results/                         # MLflow artifacts + CSV
├── dashboard/                       # Streamlit app
│   ├── app.py
│   └── pages/
└── requirements.txt
```

---

## Quick Start

```bash
# 1. Klonowanie i środowisko
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Zmienne środowiskowe
cp .env.example .env
# uzupełnij klucze API: OPENAI_API_KEY, COHERE_API_KEY, VOYAGE_API_KEY

# 3. Uruchomienie Qdrant (Docker)
docker run -p 6333:6333 qdrant/qdrant

# 4. MLflow UI
mlflow ui --port 5000

# 5. Streamlit dashboard
streamlit run dashboard/app.py

# 6. Uruchomienie eksperymentu
python experiments/rq1_chunking/run_experiment.py
```

---

## Dokumentacja

- [Dataset — Amazon Reviews 2023 Electronics](docs/dataset.md)
- [RQ1 — Chunking](docs/RQ1_chunking.md)
- [RQ2 — Embeddingi](docs/RQ2_embeddings.md)
- [RQ3 — Strategie wyszukiwania](docs/RQ3_search_strategies.md)
- [RQ4 — Top-k i LLM](docs/RQ4_topk_llm.md)
- [RQ5 — Robustność OOD](docs/RQ5_robustness.md)
- [RQ6 — Cost-Quality Pareto](docs/RQ6_cost_quality.md)
- [Architektura systemu](docs/architecture.md)
