# RQ1 — Wpływ strategii chunkingu na jakość systemu RAG

## Pytanie badawcze

Jak strategia podziału dokumentów na fragmenty (chunking) wpływa na jakość systemu RAG?

## Hipoteza

Strategia chunkingu determinuje graularność kontekstu dostarczanego do LLM. Zbyt małe fragmenty tracą kontekst zdaniowy; zbyt duże wprowadzają szum. Istnieje optymalny rozmiar specyficzny dla danego korpusu. Propositional chunking powinien osiągnąć najwyższą precision kosztem drastycznie wyższego czasu przetwarzania.

## Zmienne

| Typ | Zmienna | Wartości |
|-----|---------|---------|
| **Niezależna** | Strategia chunkingu | Fixed-size, Semantic, Propositional, Late Chunking |
| **Niezależna** | Rozmiar fragmentu | 256 / 512 / 1024 tokenów |
| **Niezależna** | Overlap | 0% / 10% / 20% |
| **Kontrolowana** | Model embeddingowy | `text-embedding-3-small` (baseline) |
| **Kontrolowana** | Strategia retrieval | Vector Search, top-k=5 |
| **Kontrolowana** | Model LLM | `gpt-4o-mini` |
| **Zależna** | Metryki jakości | patrz niżej |

## Eksperymenty

### Experiment 1.1 — Rozmiary fixed-size chunków
Porównanie chunk_size ∈ {256, 512, 1024} tokenów, overlap=0.

### Experiment 1.2 — Overlap fixed-size
Dla optymalnego rozmiaru z E1.1: overlap ∈ {0%, 10%, 20%}.

### Experiment 1.3 — Strategie chunkingu (porównanie jakościowe)
Najlepszy fixed-size (z E1.1+E1.2) vs. Semantic vs. **Propositional** vs. **Late Chunking**.

> ⭐ E1.3 to najbardziej nowatorska część — propositional i late chunking są słabo zbadane empirycznie w literaturze (2024–2026).

## Metryki

| Metryka | Narzędzie | Opis |
|---------|-----------|------|
| `context_precision` | RAGAS | Jaki % retrieved chunków jest relevantny |
| `context_recall` | RAGAS | Jaki % potrzebnych informacji trafił do kontekstu |
| `answer_relevance` | RAGAS | Czy odpowiedź odpowiada na pytanie |
| `faithfulness` | RAGAS | Czy odpowiedź wynika z kontekstu |
| `token_count_input` | custom | Ile tokenów trafia do LLM |
| `latency_ms` | custom | Czas od query do odpowiedzi |
| `indexing_time_s` | custom | Czas budowania indeksu per strategia |
| `cost_usd` | custom | Koszt embeddings + LLM |

## Oczekiwane wnioski

- Fixed-size 512 tokenów będzie punktem optymalnym (hipoteza do weryfikacji)
- Overlap 10–20% poprawi recall kosztem większej liczby tokenów
- Propositional chunking: najwyższa precision, ale 50–200× wolniejszy indexing
- Late chunking: zależy od modelu — sprawdź `voyage-3` (32K context) vs. `text-embedding-3-small` (8K)

## Kod

- Implementacja: `experiments/rq1_chunking/run_experiment.py`
- Analiza: `experiments/rq1_chunking/analysis.ipynb`
- Chunkers: `shared/chunkers.py`

## Wyniki

> Uzupełnić po przeprowadzeniu eksperymentów.

| Konfiguracja | Context Precision | Context Recall | Faithfulness | Latency (ms) | Cost ($) |
|---|---|---|---|---|---|
| fixed-256-overlap0 | — | — | — | — | — |
| fixed-512-overlap0 | — | — | — | — | — |
| fixed-1024-overlap0 | — | — | — | — | — |
| fixed-512-overlap10 | — | — | — | — | — |
| fixed-512-overlap20 | — | — | — | — | — |
| semantic | — | — | — | — | — |
| propositional | — | — | — | — | — |
| late-chunking | — | — | — | — | — |
