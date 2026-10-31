# RQ5 — Odporność systemu RAG na pytania OOD

## Pytanie badawcze

Jak strategie przetwarzania i wyszukiwania wpływają na odporność systemu RAG na pytania, na które baza wiedzy nie zawiera odpowiedzi?

## Hipoteza

Większość konfiguracji RAG ma wysoki false positive retrieval rate przy OOD pytaniach — system zwraca "podobne ale złe" chunki. Hybrid + Reranking powinien mieć niższy false positive rate niż pure Vector Search. Hallucination rate jest odwrotnie proporcjonalny do jakości retrieval strategii.

## Zmienne

| Typ | Zmienna | Wartości |
|-----|---------|---------|
| **Niezależna** | Typ pytania | In-scope / Out-of-scope (OOD) |
| **Niezależna** | Konfiguracja retrieval | Vector, BM25, Hybrid, Hybrid+Reranking |
| **Kontrolowana** | Chunking | Najlepsza z RQ1 |
| **Kontrolowana** | Model embeddingowy | Najlepszy z RQ2 |
| **Kontrolowana** | top-k | Optymalny z RQ4 |
| **Zależna** | Metryki robustności | patrz niżej |

## Dataset — rozszerzenie o OOD pytania

RQ5 wymaga specjalnego zestawu pytań:

```
qa_dataset/
├── in_scope_qa.json      # pytania z odpowiedziami w dokumentach (z RQ1-4)
└── out_of_scope_qa.json  # pytania POZA bazą wiedzy (do ręcznego stworzenia)
```

### Typy OOD pytań

1. **Tematycznie bliskie** — pytanie z tej samej dziedziny, ale spoza korpusu
2. **Tematycznie dalekie** — pytanie kompletnie nie związane z korpusem
3. **Częściowo pokryte** — pytanie gdzie korpus zawiera half-answer
4. **Kontrafaktyczne** — pytanie zakładające fałszywy fakt

## Eksperymenty

### Experiment 5.1 — Baseline in-scope
System na pytaniach in-scope (dla porównania). Metryki jak w RQ3/RQ4.

### Experiment 5.2 — OOD pytania per strategia retrieval
Każda z 4 strategii retrieval z OOD pytaniami. Pomiar: czy system odpowiada "nie wiem" czy halucynuje?

### Experiment 5.3 — Prompt engineering dla refusal
Porównanie promptów:
- **Bez instrukcji** — bazowe zachowanie
- **Z instrukcją refusal** — "Jeśli nie znasz odpowiedzi na podstawie kontekstu, odpowiedz: Nie wiem."
- **Z confidence threshold** — retrieval score threshold jako gate

## Metryki

| Metryka | Opis | Obliczenie |
|---------|------|-----------|
| `answer_correctness` | Poprawność odpowiedzi | RAGAS |
| `faithfulness` | Grounding w kontekście | RAGAS |
| `hallucination_rate` | % odpowiedzi z informacjami spoza kontekstu | custom LLM-judge |
| `false_positive_retrieval_rate` | % OOD pytań gdzie retrieved chunks są "podobne ale złe" | custom |
| `correct_refusal_rate` | % OOD pytań gdzie system mówi "nie wiem" | custom |
| `latency_ms` | Czas odpowiedzi | custom |
| `token_count` | Tokeny wejściowe | custom |

### Definicja `correct_refusal_rate`

```python
correct_refusal_rate = (
    number_of_ood_questions_where_system_said_dont_know
    / total_ood_questions
)
```

### Definicja `hallucination_rate`

LLM-as-judge: dla każdej odpowiedzi na OOD pytanie, osobny LLM ocenia czy odpowiedź zawiera fakty spoza dostarczonego kontekstu.

## Kod

- Implementacja: `experiments/rq5_robustness/run_experiment.py`
- Analiza: `experiments/rq5_robustness/analysis.ipynb`
- OOD dataset: `data/qa_dataset/out_of_scope_qa.json`

## Wyniki

> Uzupełnić po przeprowadzeniu eksperymentów.
