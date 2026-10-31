# RQ6 — Analiza trade-off jakość vs. koszt

## Pytanie badawcze

Jaki jest trade-off między jakością odpowiedzi a kosztem obliczeniowym/finansowym dla różnych konfiguracji systemu RAG?

## Hipoteza

Zależność jakość–koszt nie jest liniowa — istnieje punkt nasycenia po którym dodatkowy koszt przynosi marginalny wzrost jakości. Konfiguracja osiągająca 90% maksymalnej jakości kosztuje znacznie mniej niż 10% maksymalnej konfiguracji. Pareto-optymalna konfiguracja to Hybrid Search z lokalnym embeddingiem.

## Charakter tego RQ

RQ6 **nie wymaga własnych eksperymentów**. Dane są zbierane automatycznie podczas RQ1–RQ5 (każdy run loguje `cost_usd`, `latency_ms`, `token_count`). RQ6 to **analiza przekrojowa** zebranych danych.

## Wymiary analizy

### 1. Pareto Frontier: jakość vs. koszt per run
Scatter plot wszystkich MLflow runs: oś X = `cost_usd`, oś Y = `faithfulness` (lub composite score). Linia Pareto frontier wyróżniona kolorem.

### 2. Cost breakdown per konfiguracja
- Embedding cost (indexing)
- Retrieval cost (query time)  
- Reranking cost
- LLM generation cost
- **Total cost per query**

### 3. Quality per dollar ($)
Metryka: `faithfulness / cost_usd` — "ile jakości kupujesz za każdy dolar"

### 4. Latency vs. jakość
Scatter: `total_latency_ms` vs. `faithfulness`. Pareto frontier latency.

### 5. "90/20 Rule" — 90% jakości za 20% kosztu
Identyfikacja najtańszej konfiguracji, która osiąga ≥90% max faithfulness z wszystkich eksperymentów.

## Kompozytowy wynik jakości

```python
composite_quality_score = (
    0.25 * context_precision +
    0.25 * context_recall +
    0.25 * faithfulness +
    0.25 * answer_relevance
)
```

## Dane wejściowe

Wszystkie MLflow runs z RQ1–RQ5, zawierające pola:
- `cost_usd` (embedding + retrieval + reranking + LLM)
- `total_latency_ms`
- `faithfulness`, `answer_relevance`, `context_precision`, `context_recall`
- `token_count_input`, `token_count_output`

## Wizualizacja (Streamlit + Plotly)

1. **Pareto scatter** — interaktywny, możliwość filtrowania po RQ
2. **Cost breakdown stacked bar** — per konfiguracja
3. **Quality/dollar ranking** — poziomy bar chart
4. **Latency-quality tradeoff** — dual scatter
5. **"Best bang for buck" recommendation box** — highlight optymalnej konfiguracji

## Kod

- Analiza: `experiments/rq6_cost_quality/analysis.ipynb`
- Dashboard: `dashboard/pages/6_RQ6_Cost_Quality.py`
- Helper: `shared/cost_calculator.py`

## Wyniki

> Uzupełnić po przeprowadzeniu eksperymentów RQ1–RQ5.

### Tabela wyników (do uzupełnienia)

| Konfiguracja | Composite Quality | Cost/query ($) | Quality/$ | Latency (ms) | Pareto? |
|---|---|---|---|---|---|
| ... | — | — | — | — | — |
