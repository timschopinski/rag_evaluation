# CLAUDE.md — Konwencje projektu RAG Evaluation

Praca magisterska. Wszystkie eksperymenty muszą być **reprodukowalne**, **udokumentowane** i **logowane do MLflow**.

---

## Kontekst projektu

Temat: „Wpływ strategii przetwarzania i wyszukiwania informacji na jakość systemów RAG"

6 pytań badawczych (RQ1–RQ6). Szczegóły w `docs/`. Przegląd w `README.md`.

**Zasada nadrzędna:** każdy eksperyment zmienia dokładnie jedną zmienną; reszta jest zafixowana na najlepszej konfiguracji z poprzedniego RQ.

---

## Stack technologiczny (ustalone decyzje — nie zmieniać bez pytania)

| Komponent | Wybór | Powód |
|-----------|-------|-------|
| Vector store | **Qdrant** (lokalny Docker) | Natywny hybrid search, Python SDK, łatwy setup |
| BM25 | **rank_bm25** | Prosta biblioteka, bez zależności |
| Evaluation | **RAGAS** (primary) + **DeepEval** (CI gate) | RAGAS = metryki RAG, DeepEval = asserty |
| Experiment tracking | **MLflow** (lokalny) | Darmowy, offline, dobry do akademickiego projektu |
| Dashboard | **Streamlit** + **Plotly** | Szybki prototyp, interaktywne wykresy |
| Notebooki | **Jupyter .ipynb** per RQ | Analiza po każdym RQ |
| Python | **3.11** | Stabilna wersja z venv już skonfigurowanym |

---

## Struktura projektu

```
shared/          ← współdzielona logika (NIE duplikować w experiments/)
experiments/     ← jeden katalog per RQ, izolowany
data/            ← surowe dokumenty, processed chunks, QA dataset
results/         ← MLflow artifacts, CSV z wynikami
dashboard/       ← Streamlit app
docs/            ← dokumentacja każdego RQ
```

### Zasady struktury

- Logika wspólna dla ≥2 eksperymentów **zawsze** trafia do `shared/`
- Każdy eksperyment ma: `run_experiment.py` (kod) + `analysis.ipynb` (analiza)
- Żadnych hardcoded wartości — wszystko przez `shared/config.py`
- Żadnych commitów z kluczami API (`.env` jest w `.gitignore`)

---

## Wzorzec eksperymentu

Każdy `experiments/rqN_name/run_experiment.py` musi:

1. Załadować konfigurację z `shared/config.py`
2. Uruchomić MLflow run z nazwą `rqN-experiment-name`
3. Zalogować wszystkie **parametry** (`mlflow.log_param`)
4. Zalogować wszystkie **metryki** (`mlflow.log_metric`) — w tym zawsze: latency, token_count, cost_usd
5. Zapisać surowe wyniki do `results/rqN/` jako CSV
6. Być uruchamialny samodzielnie: `python experiments/rq1_chunking/run_experiment.py`

```python
# Minimalny szablon run_experiment.py
import mlflow
from shared.config import Config
from shared.experiment_runner import ExperimentRunner

def run():
    config = Config.load()
    with mlflow.start_run(run_name="rq1-fixed-size-512"):
        mlflow.log_params({...})
        # ... logika eksperymentu ...
        mlflow.log_metrics({
            "context_precision": ...,
            "context_recall": ...,
            "answer_relevance": ...,
            "faithfulness": ...,
            "latency_ms": ...,
            "token_count": ...,
            "cost_usd": ...,
        })

if __name__ == "__main__":
    run()
```

---

## Konwencje kodu

- **Typowanie** — wszystkie funkcje publiczne mają type hints
- **Docstringi** — tylko gdy logika jest nieoczywista; nie opisujemy "co robi", tylko "dlaczego"
- **Konfiguracja** — `shared/config.py` jako dataclass, ładowana z `.env` przez `python-dotenv`
- **Logowanie** — `logging` (nie `print`) z poziomem INFO, format: `[timestamp] [level] message`
- **Testy** — nie piszemy unit testów dla eksperymentów; piszemy asserty dla `shared/` (pytest)
- **Nazwy MLflow runs** — format: `rqN-<variable>-<value>`, np. `rq1-chunk-size-512`
- **Nazwy MLflow experiments** — format: `RQ1_chunking`, `RQ2_embeddings`, itd.

---

## Moduły shared/ — odpowiedzialność

| Moduł | Odpowiedzialność |
|-------|-----------------|
| `config.py` | Wszystkie parametry, API keys, ścieżki — centrum konfiguracji |
| `document_loader.py` | Ładowanie plików (PDF, TXT, MD) → `List[Document]` |
| `chunkers.py` | Fixed-size, semantic, propositional, late chunking |
| `embedders.py` | Jednolity interfejs dla wszystkich modeli embeddingowych |
| `vector_store.py` | Qdrant wrapper — indeksowanie, wyszukiwanie |
| `retrievers.py` | Vector, BM25, Hybrid, Hybrid+Reranking, HyDE |
| `rerankers.py` | Cohere, Jina, lokalne cross-encodery — jeden interfejs `score(query, docs)` |
| `rag_pipeline.py` | Indeksowanie → retrieval → generacja → RAGAS dla jednej konfiguracji |
| `llm_client.py` | Wrapper OpenAI/Anthropic z licznikiem tokenów i kosztów |
| `metrics.py` | RAGAS metrics, custom metrics (hallucination rate, refusal rate) |
| `experiment_runner.py` | MLflow setup, logowanie, zapis do CSV |

---

## Kolejność implementacji (USTALONA — nie zmieniać)

```
0. Foundation   →  shared/ + data pipeline + QA dataset
1. RQ1          →  chunking strategies (baseline: text-embedding-3-small)
2. RQ2          →  embedding models (fix: best chunking z RQ1)
3. RQ3          →  search strategies (fix: best chunking + embedding)
4. RQ4          →  top-k + LLM comparison (fix: best z RQ1–3)
5. RQ5          →  robustness OOD (fix: kilka konfiguracji z RQ1–4)
6. RQ6          →  cost-quality Pareto (analiza danych z RQ1–5)
```

---

## Dataset (USTALONY)

**Korpus:** McAuley-Lab/Amazon-Reviews-2023, kategoria `Electronics`, ~800 produktów  
**Link i opis:** `docs/dataset.md`  
**QA pary:** syntetyczne, generowane przez RAGAS `TestsetGenerator`  
**OOD dataset (RQ5):** pytania o produkty z kategorii Kitchen/Sports (spoza korpusu)

Szczegóły ładowania:
```python
from datasets import load_dataset
dataset = load_dataset(
    "McAuley-Lab/Amazon-Reviews-2023",
    "raw_meta_Electronics",
    split="full",
    trust_remote_code=True
)
```

**Opcja PL:** tłumaczenie korpusu + polskie QA pary → sub-eksperyment w RQ2, **po** ukończeniu pełnego pipeline EN.

---

## Metryki — implementacja

Używaj **RAGAS** przez `ragas.evaluate()`:
- `context_precision` — czy retrieved chunks są relevantne
- `context_recall` — czy wszystkie relevantne chunki zostały pobrane
- `answer_relevance` — czy odpowiedź odpowiada na pytanie
- `faithfulness` — czy odpowiedź wynika z kontekstu (anti-hallucination)

Custom metryki (RQ5):
- `hallucination_rate` — % odpowiedzi zawierających info spoza kontekstu
- `false_positive_retrieval_rate` — % retrieved chunks irrelevantnych przy OOD pytaniach
- `correct_refusal_rate` — % poprawnych "nie wiem" dla OOD pytań

**Zawsze loguj** razem z metrykami jakości: `latency_ms`, `token_count_input`, `token_count_output`, `cost_usd`.

---

## Wizualizacja — wytyczne

Każdy RQ ma:
1. **Jupyter notebook** (`analysis.ipynb`) z Plotly — szczegółowa analiza
2. **Stronę w Streamlit** (`dashboard/pages/N_RQx.py`) — interaktywny przegląd

Typy wykresów per RQ:
- RQ1: Heatmapa (chunk_size × overlap × metric), bar chart porównanie strategii
- RQ2: Bar chart precision@k per model, scatter latency vs. quality
- RQ3: Grouped bar chart (Vector/BM25/Hybrid/+Reranking) per metryka
- RQ4: Line chart (top-k vs. faithfulness), dual-axis (quality + cost)
- RQ5: Confusion-style matrix (OOD vs in-scope), hallucination rate bar
- RQ6: Scatter plot cost vs. quality z Pareto frontier linią

---

## Konwencje komentarzy i docstringów

- Komentarze i docstringi w kodzie piszemy **wyłącznie po angielsku**
- Komentarze piszemy tylko gdy logika jest nieoczywista — nie opisujemy co robi kod, tylko dlaczego
- Polskiego używamy wyłącznie w: logach (`logger.info`), komunikatach błędów dla użytkownika, plikach `.md`

---

## Co NIE robić

- Nie używaj `print()` do debugowania — użyj `logging`
- Nie hardcoduj modeli ani parametrów poza `config.py`
- Nie duplikuj logiki retrieval/embedding między eksperymentami — idź do `shared/`
- Nie commituj `.env`, kluczy API, dużych plików danych (`.gitignore` pokrywa)
- Nie zmieniaj parametrów baseline między RQ — zaburzałoby porównywalność wyników
- Nie uruchamiaj drogich eksperymentów (GPT-4o, duże embedding batche) bez świadomego kosztu

---

## Uruchamianie projektu

```bash
# Docker Qdrant
docker run -p 6333:6333 -v $(pwd)/data/qdrant:/qdrant/storage qdrant/qdrant

# MLflow UI
mlflow ui --port 5000 --backend-store-uri sqlite:///results/mlflow.db

# Streamlit
streamlit run dashboard/app.py

# Konkretny eksperyment
python experiments/rq1_chunking/run_experiment.py --config experiments/rq1_chunking/configs/fixed_512.yaml
```
