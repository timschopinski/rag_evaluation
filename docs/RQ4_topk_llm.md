# RQ4 — Wpływ top-k i modelu LLM na jakość i wydajność

## Pytanie badawcze

Jak liczba wyszukiwanych fragmentów (top-k) oraz model językowy wpływają na jakość i wydajność systemu RAG?

## Hipoteza

Zwiększanie top-k poprawia recall do pewnego punktu, po czym wprowadzony szum obniża faithfulness. Efekt "Lost in the Middle" (Liu et al. 2023) jest widoczny przy k≥7. Większe modele LLM dają wyższy faithfulness, ale niekoniecznie wyższą answer relevance. Istnieje wyraźna knee-curve w wykresie quality vs. cost.

## Zmienne

| Typ | Zmienna | Wartości |
|-----|---------|---------|
| **Niezależna** | top-k | 3 / 5 / 10 |
| **Niezależna** | Model LLM | gpt-4o-mini, gpt-4o, claude-3-5-haiku, claude-3-5-sonnet |
| **Kontrolowana** | Chunking | Najlepsza z RQ1 |
| **Kontrolowana** | Model embeddingowy | Najlepszy z RQ2 |
| **Kontrolowana** | Strategia retrieval | Najlepsza z RQ3 |
| **Zależna** | Metryki jakości | patrz niżej |

## Eksperymenty

### Experiment 4.1 — top-k sweep
top-k ∈ {3, 5, 10} przy tym samym LLM (`gpt-4o-mini`). Analiza precision/recall/faithfulness per k.

### Experiment 4.2 — "Lost in the Middle" analysis (⭐)
Przy top-k=10: sprawdzenie czy pozycja relevantnego chunka w kontekście wpływa na faithfulness.
- Celowo przestawić kolejność chunków (relevant na pozycji 1, 5, 10)
- Heatmapa: pozycja × faithfulness score
- Dokumentacja efektu w kontekście polskich/angielskich dokumentów

### Experiment 4.3 — Porównanie modeli LLM
Przy optymalnym top-k z E4.1: porównanie 4 modeli LLM. Analiza jakość vs. koszt vs. latency.

## Metryki

| Metryka | Narzędzie |
|---------|-----------|
| `answer_relevance` | RAGAS |
| `faithfulness` | RAGAS |
| `context_precision` | RAGAS |
| `context_recall` | RAGAS |
| `token_count_input` | custom |
| `token_count_output` | custom |
| `generation_latency_ms` | custom |
| `total_latency_ms` | custom |
| `cost_usd` | custom |
| `lost_in_middle_score` | custom |

## "Lost in the Middle" — metodologia

```python
# Pseudokod eksperymentu 4.2
for position in [0, 2, 4, 7, 9]:  # pozycja relevantnego chunku
    context = build_context(
        relevant_chunk=relevant,
        noise_chunks=irrelevant[:9],
        relevant_position=position
    )
    answer = llm.generate(query, context)
    score = ragas.faithfulness(answer, relevant_chunk)
    log(position=position, faithfulness=score)
```

## Modele LLM

| Model | Provider | Input $/1M | Output $/1M | Context |
|-------|----------|-----------|------------|---------|
| `gpt-4o-mini` | OpenAI | $0.15 | $0.60 | 128K |
| `gpt-4o` | OpenAI | $2.50 | $10.00 | 128K |
| `claude-3-5-haiku-20241022` | Anthropic | $0.80 | $4.00 | 200K |
| `claude-3-5-sonnet-20241022` | Anthropic | $3.00 | $15.00 | 200K |

## Kod

- Implementacja: `experiments/rq4_topk_llm/run_experiment.py`
- Analiza: `experiments/rq4_topk_llm/analysis.ipynb`
- LLM wrapper: `shared/llm_client.py`

## Wyniki

> Uzupełnić po przeprowadzeniu eksperymentów.
