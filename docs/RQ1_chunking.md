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

**Długość kart a rozmiar chunka (statystyki: `docs/dataset.md`, *Charakterystyka korpusu*).** Karty mają mediana
452.5 tokena (średnio 500.6, max 2922). W całości mieści się w 256 / 512 / 1024 tokenach odpowiednio 84 / 477 / 778 kart
(10.5 / 59.6 / 97.3%). Przy fixed-512 bez overlapu 502 produkty (62.75%) dają dokładnie jeden chunk: 477 mieszczących
się w całości oraz 25 kart o długości 513–531 tokenów, których końcówka (< 20 tokenów) jest pomijana przez chunker.
Takich końcówek jest łącznie 27 (272 tokeny, 0.068% korpusu), więc pominięcie nie wpływa praktycznie na pokrycie
treści. Liczba 502 opisuje więc *liczbę chunków*, a nie to, że cała karta mieści się w limicie. Chunker i historyczne
wyniki RQ1 pozostały bez zmian.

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

Próba: 300 pytań QA (`in_scope_qa.jsonl`), top-k=5, `gpt-4o-mini` (generacja i sędzia RAGAS).
Configi fixed-512, fixed-1024, fixed-512+10% oraz para late chunking zostały uruchomione ponownie 2026-11-11
z zapisem wyników per pytanie (`results/rq1_chunking/per_query/`); pozostałe pochodzą z runu 2026-11-01.

| Konfiguracja | Embedding | Context Precision | Context Recall | Answer Relevance | Faithfulness | Koszt / zapytanie ($) | Koszt runu ($) |
|---|---|---|---|---|---|---|---|
| fixed-256, 0% | text-embedding-3-small | 0.817 | 0.930 | 0.936 | 0.928 | 0.00019 | 0.68 |
| **fixed-512, 0%** | text-embedding-3-small | 0.879 | 0.957 | **0.950** | 0.940 | 0.00029 | 0.80 |
| fixed-1024, 0% | text-embedding-3-small | **0.897** | 0.960 | 0.944 | **0.946** | 0.00040 | 0.93 |
| fixed-512, 10% | text-embedding-3-small | 0.860 | **0.967** | 0.948 | 0.933 | 0.00030 | 0.81 |
| fixed-512, 20% | text-embedding-3-small | 0.854 | 0.940 | 0.934 | 0.932 | 0.00028 | 0.79 |
| semantic | text-embedding-3-small | 0.837 | 0.957 | 0.939 | 0.938 | 0.00025 | 0.74 |
| propositional | text-embedding-3-small | 0.624 | 0.713 | 0.699 | 0.821 | 0.00004 | 0.78 |
| sentence-512 (kontrola) | jina-embeddings-v3 | 0.906 | 0.970 | 0.950 | 0.944 | 0.00030 | 0.81 |
| late-512 | jina-embeddings-v3 | 0.879 | 0.957 | 0.946 | 0.935 | 0.00028 | 0.79 |

Koszt runu obejmuje chunking, indeksowanie, generację i ocenę RAGAS. Latencji nie porównujemy między dniami
(~950 ms 2026-11-01 vs ~1225 ms 2026-11-11 przy tych samych configach), bo dominuje ją czas odpowiedzi API.

### Istotność statystyczna

Różnica B − A na tych samych 300 pytaniach, 95% bootstrapowy przedział ufności (10 000 próbek), test Wilcoxona
(`shared/stats.py`). ns = przedział obejmuje 0.

| B vs A | Context Precision | Context Recall | Answer Relevance | Faithfulness |
|---|---|---|---|---|
| 1024 vs 512 | +0.018 [+0.003, +0.034], p=0.027 | ns | ns | ns |
| 512+10% vs 512 | −0.019 [−0.036, −0.003], p=0.024 | ns | ns | ns |
| 1024 vs 512+10% | +0.037 [+0.019, +0.056], p=0.0002 | ns | ns | ns |
| late vs sentence (Jina) | −0.027 [−0.047, −0.008], p=0.023 | −0.013 [−0.027, −0.003], p=0.046 | ns | ns |

Przy 18 testach dla configów fixed po korekcie Holma istotna zostaje tylko różnica 1024 vs 512+10% w context precision.
Para late chunking to osobna rodzina 6 testów; po korekcie Holma żadna z jej różnic nie zostaje istotna
(najmniejsze p = 0.023 > 0.05/6).
Dla porównania: ten sam config fixed-512 w dwóch runach dał faithfulness 0.949 i 0.940 — różnice rzędu 1 pp
są na poziomie szumu pomiaru (niedeterminizm generacji i sędziego).

### Wnioski

- **Rozmiar chunka:** 256 wyraźnie najgorszy. 512 vs 1024 — jakość odpowiedzi (faithfulness, answer relevance)
  bez istotnej różnicy; 1024 daje marginalnie lepszy context precision kosztem +39% tokenów wejściowych (+37% kosztu zapytania).
- **Overlap:** nie poprawia żadnej metryki; 10% obniża context precision, 20% jest gorszy we wszystkich metrykach.
- **Semantic:** brak przewagi nad fixed-512.
- **Propositional:** zdecydowanie najgorszy — propozycje gubią kontekst produktu, a chunking wymaga wywołań LLM.
- **Late chunking:** na jina-embeddings-v3 nie poprawił wyników względem naiwnego chunkingu po zdaniach z tymi samymi
  granicami — wręcz obniżył context precision (−0.027) i context recall (−0.013); przedziały ufności nie obejmują 0,
  ale efekt nie przetrwa korekty Holma. Jakość odpowiedzi bez różnicy. Hipoteza niepotwierdzona. Prawdopodobne
  wyjaśnienie: opisy produktów są krótkie (średnio ~355 tokenów na chunk przy 512; 502 z 800 produktów to jeden chunk), więc kontekst całego dokumentu
  wnosi mało, a uśrednianie go w embeddingu chunka rozmywa jego specyficzną treść.

### Konfiguracja przekazana do RQ2

**fixed-size, 512 tokenów, overlap 0%** (`shared/config.py`: `default_chunk_size`, `default_chunk_overlap`).
Ta sama jakość odpowiedzi co 1024 przy niższym koszcie zapytania; jedyna przewaga 1024 (context precision)
jest na granicy istotności i nie przekłada się na jakość odpowiedzi.
