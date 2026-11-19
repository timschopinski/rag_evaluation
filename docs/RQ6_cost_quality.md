# RQ6 — Analiza trade-off jakość vs. koszt

## Pytanie badawcze

Jaki jest trade-off między jakością odpowiedzi a kosztem obliczeniowym/finansowym dla różnych konfiguracji systemu RAG?

## Hipoteza

Zależność jakość–koszt nie jest liniowa — istnieje punkt nasycenia po którym dodatkowy koszt przynosi marginalny wzrost jakości. Konfiguracja osiągająca 90% maksymalnej jakości kosztuje znacznie mniej niż 10% maksymalnej konfiguracji. Pareto-optymalna konfiguracja to Hybrid Search z lokalnym embeddingiem.

## Charakter tego RQ

RQ6 **nie ma własnych eksperymentów**. Każdy run end-to-end z RQ1–RQ5 to jedna konfiguracja. Wszystkie odpowiadają na
te same 300 pytań in-scope i są oceniane przez tych samych sędziów (`gpt-4o-mini`, `text-embedding-3-small`), więc ich
wyniki są porównywalne. RQ6 to analiza przekrojowa: `experiments/rq6_cost_quality/analysis.ipynb`.

## Metoda

### Dane

| Widok | Runy | Jakość |
|---|---|---|
| **główny** | 26 runów z RQ1, RQ2 (end-to-end), RQ3 (end-to-end), RQ4 E4.1 i E4.3 → 22 różne konfiguracje | composite RAGAS |
| pomocniczy | 15 runów z RQ4 E4.1, E4.3 i RQ5 (in-scope: E5.1, E5.3) → 13 różnych konfiguracji | answer correctness |

- E4.2 (Lost in the Middle) jest pominięty: sztucznie przestawia kolejność kontekstu, więc nie jest konfiguracją,
  którą ktoś by wdrożył. Runy RQ5 nie mają pełnego RAGAS (tylko faithfulness), dlatego są tylko w widoku pomocniczym.
- **Powtórzenia:** baseline każdego RQ to zwycięzca poprzedniego, więc ta sama konfiguracja występuje kilka razy
  (np. `rq2-embedding-bge-m3` = `rq3-strategy-vector` = `rq4-top-k-5`). Konfiguracje są rozpoznawane po
  znormalizowanych parametrach (`analysis_spec.describe`). Na wykresach jest pierwszy run, a pozostałe mierzą szum
  między runami.

### Jakość

```python
composite = mean(context_precision, context_recall, faithfulness, answer_relevance)   # wagi 0.25, jak w planie
```

Widok pomocniczy: `answer_correctness` (binarny sędzia z RQ4). Composite i correctness różnie oceniają modele LLM:
composite karze dłuższe odpowiedzi Claude (answer relevance), a correctness stawia Claude Sonnet najwyżej (RQ4).

### Koszt

- **Koszt na zapytanie** = embedding zapytania + retrieval (API rerankera, LLM w HyDE) + generacja. Koszt sędziego
  (`cost_eval_usd`) to koszt pomiaru, nie systemu, więc go pomijamy.
- **Koszt jednorazowy** = chunking (LLM w propositional) + embedding dokumentów. Jest doliczany do kosztu na zapytanie po
  rozłożeniu na `config.rq6_amortized_queries` = 10 000 zapytań (w dashboardzie suwak: 1 000 – 1 000 000).
- Modele lokalne (bge-m3, bge-reranker) kosztują $0 w API. Ich ceną jest latencja (CPU M1).

### Front Pareto i niepewność

- Front: konfiguracje, dla których żadna inna nie jest jednocześnie co najmniej tak tania i co najmniej tak dobra
  (`analysis_spec.pareto_mask`).
- **P(front):** odsetek z 1000 resampli bootstrapowych 300 pytań (wspólnych dla wszystkich runów), w których
  konfiguracja leży na froncie. Średnie różniące się o szum sędziego zamieniają się miejscami między resamplami.
  4 runy z pierwszej partii RQ1 nie zapisały wyników per pytanie, więc w bootstrapie mają stałą średnią.
- **„Tak dobra jak najlepsza”:** sparowany bootstrap różnicy (300 pytań) między konfiguracją a najlepszą. Najtańsza
  konfiguracja, której 95% CI różnicy zawiera 0, jest nieodróżnialna od najlepszej przy tej liczbie pytań.

### Ograniczenia

- **Efekt selekcji.** Baseline (k = 3) został wybrany sekwencyjnie w RQ1–RQ4 na tych samych 300 pytaniach, więc jego
  przewaga jest optymistyczna (winner's curse). Nie ma osobnego zbioru testowego.
- **Latencja** pochodzi z runów z różnych dni na publicznych API. Pierwsza partia RQ1 (1.11) jest ok. 250 ms szybsza
  w każdej konfiguracji. Różnice rzędu kilkuset ms to wariancja API, a nie konfiguracji.
- Nie wszystkie kombinacje są zmierzone. Np. hybrid występuje z composite tylko przy k = 5. Front jest frontem
  zmierzonych konfiguracji, a nie całej przestrzeni.

## Kod

- Analiza: `experiments/rq6_cost_quality/analysis.ipynb`
- Definicje (konfiguracje, koszt, front, bootstrap): `experiments/rq6_cost_quality/analysis_spec.py`
- Dashboard: `dashboard/pages/7_RQ6_Cost_Quality.py`
- Cennik: `shared/cost_calculator.py` (koszty były liczone w runach RQ1–RQ5)

## Wyniki

### Szum między powtórzeniami

| Konfiguracja | Runy | Composite min–max | Rozrzut |
|---|---|---|---|
| fixed 512/0%, text-embedding-3-small, k = 5 | RQ1, RQ2 | 0.932–0.934 | 0.26 pp |
| fixed 512/0%, bge-m3, vector, k = 5 | RQ2, RQ3, RQ4 | 0.953–0.955 | 0.17 pp |
| fixed 512/0%, bge-m3, vector, k = 3 | RQ4 (E4.1, E4.3) | 0.962–0.963 | 0.12 pp |

Ta sama konfiguracja daje composite powtarzalny co do ±0.1–0.3 pp. Answer correctness (binarny, 300 pytań) jest mniej
stabilny: 0.923–0.930 dla k = 3 w trzech runach (RQ4 ×2, RQ5).

### Composite vs koszt (widok główny)

| Konfiguracja | Composite | $ / 1000 zapytań | Latencja | Front | P(front) |
|---|---|---|---|---|---|
| **baseline: fixed 512/0%, bge-m3, vector, k = 3, gpt-4o-mini** | **0.963** | 0.20 | 1.3 s | ✓ | 1.00 |
| hybrid α = 0.7 + Jina reranker, k = 5 | 0.959 | 0.50 | 5.1 s | | 0.13 |
| hybrid α = 0.7, k = 5 | 0.956 | 0.33 | 1.2 s | | 0.09 |
| vector, k = 5 | 0.955 | 0.31 | 1.5 s | | 0.01 |
| text-embedding-3-large, k = 5 | 0.945 | 0.32 | 1.5 s | | 0 |
| gpt-4o | 0.941 | 3.34 | 1.1 s | | 0 |
| k = 1 | 0.939 | 0.09 | 1.1 s | ✓ | 1.00 |
| claude-haiku-5-5 | 0.930 | 0.24 | 1.0 s | | 0 |
| claude-sonnet-5-5 | 0.929 | 5.02 | 1.7 s | | 0 |
| propositional chunking, k = 5 | 0.714 | 0.07 | 1.0 s | ✓ | 1.00 |

Pełna tabela 22 konfiguracji jest w notebooku.

- **Front ma trzy punkty:** propositional (najtańszy, bo krótkie propozycje to mało tokenów w prompcie, ale najgorszy),
  k = 1 i baseline k = 3. Wszystkie trzy są na froncie w 100% resampli.
- **Baseline jest najlepszy i prawie najtańszy.** Żadna droższa konfiguracja nie jest lepsza: większe k (5, 7, 10),
  większe modele (gpt-4o, Sonnet), reranker, HyDE, większy embedding. Składowe wyjaśniają dlaczego: większe k obniża
  context precision (więcej chunków innych produktów), a dłuższe odpowiedzi Claude obniżają answer relevance.
- Od baseline nie są istotnie gorsze tylko hybrid α = 0.7 przy k = 5 (−0.65 pp, CI [−1.6, +0.3]) i hybrid + Jina przy
  k = 5 (−0.38 pp, CI [−1.1, +0.4]). Oba są droższe (o 63% i 147%).
- **Przyrost wzdłuż frontu:** k = 1 → k = 3 daje +2.4 pp za +$0.11 / 1000 zapytań. Dalej front się kończy, bo każdy
  dodatkowy dolar obniża composite.
- Koszt jednorazowy ma znaczenie tylko dla propositional: $0.29 za indeksowanie (LLM rozbija dokumenty na propozycje)
  wobec $0.008 dla text-embedding-3-small i $0 dla bge-m3. Przy 10 000 zapytań to $0.03 / 1000 zapytań.
- **Jakość na dolara** to przy composite 0.90–0.96 prawie dokładnie odwrotność kosztu. Ranking: propositional, k = 1,
  baseline. Front Pareto jest bardziej informatywny.

### Answer correctness vs koszt (widok pomocniczy)

| Konfiguracja | Correctness | $ / 1000 zapytań | Front | P(front) |
|---|---|---|---|---|
| k = 1 | 0.897 | 0.09 | ✓ | 1.00 |
| baseline k = 3 bez instrukcji odmowy (E5.3) | 0.930 | 0.197 | ✓ | 0.99 |
| baseline k = 3 | 0.930 | 0.201 | | 0.36 |
| hybrid α = 0.7 + bge-reranker, k = 3 | 0.937 | 0.20 (+21 s CPU) | ✓ | 0.58 |
| hybrid α = 0.7, k = 3 | 0.933 | 0.21 | | 0.21 |
| claude-haiku-5-5 | 0.933 | 0.24 | | 0.25 |
| **claude-sonnet-5-5** | **0.950** | 5.02 | ✓ | 0.66 |
| gpt-4o | 0.890 | 3.34 | | 0 |

- Tu nasycenie jest widoczne wprost. k = 1 → k = 3 daje +3.3 pp za +$0.11 / 1000 zapytań (≈ 31 pp za $1). Przejście
  na Claude Sonnet daje kolejne +1.3–2.0 pp za +$4.8 / 1000 zapytań (≈ 0.3 pp za $1), czyli ok. 100× mniej jakości za
  dolara. Przewaga Sonneta nad baseline (+2.0 pp, CI [−0.7, +5.0]) nie jest istotna.
- Konfiguracje w klastrze $0.19–0.24 różnią się kosztem o mniej niż 25%, a correctness w granicach szumu, więc ich
  kolejność na froncie jest przypadkowa (P(front) 0.2–0.6). Wariant bez instrukcji odmowy jest na froncie tylko dlatego,
  że prompt jest o jedno zdanie krótszy. W RQ5 halucynował na 12.7% pytań OOD, więc nie jest brany pod uwagę
  w rekomendacji.
- Reranker bge kosztuje $0, ale na CPU dodaje ok. 21 s na zapytanie. Na froncie kosztowym jest, na froncie latencji nie.

### Latencja vs jakość

Wszystkie konfiguracje poza rerankerami i HyDE mieszczą się w 0.95–1.95 s na zapytanie, a większość czasu to generacja
(~1.0 s). Rerankery API (Jina: 5.1 s pod limitami darmowego klucza) i lokalne (bge na CPU: 13–23 s) oraz HyDE (2.6 s,
dodatkowe wywołanie LLM) są jedynymi wyraźnie wolniejszymi wariantami, a żaden z nich nie jest istotnie lepszy od
baseline.

### Weryfikacja hipotezy

1. **„Zależność jakość–koszt nie jest liniowa, jest punkt nasycenia”:** potwierdzona, i to mocniej niż zakładano.
   Nasycenie następuje przy ok. $0.20 / 1000 zapytań (vector, k = 3, gpt-4o-mini). Według composite każdy dodatkowy koszt
   obniża jakość. Według correctness 25× wyższy koszt (Sonnet) daje +2 pp, nieistotnie.
2. **„90% maksymalnej jakości za znacznie mniej niż 10% kosztu maksymalnej konfiguracji”:** potwierdzona.
   - Najtańsza konfiguracja z ≥ 90% najlepszej jakości to k = 1: 97.5% composite (94.4% correctness) za 1.8% kosztu
     najdroższej konfiguracji (Sonnet).
   - Przy surowszym kryterium (nieodróżnialna od najlepszej, prompt z instrukcją odmowy) to baseline k = 3: 100%
     composite za 4.0% kosztu najdroższej. Przy correctness to 97.9% wyniku Sonneta (różnica nieistotna) za 4.0% jego
     kosztu.
3. **„Pareto-optymalna konfiguracja to Hybrid Search z lokalnym embeddingiem”:** częściowo.
   - Lokalny embedding tak: wszystkie konfiguracje na froncie (poza skrajnymi tanimi) używają bge-m3, który był też
     najlepszy w RQ2 i kosztuje $0.
   - Hybrid nie: front tworzy vector search. Hybrid α = 0.7 jest od niego nieodróżnialny (composite przy k = 5,
     correctness przy k = 3), ale nie lepszy, i nieco droższy (przy k = 5: $0.33 vs $0.31 / 1000 zapytań).

**Rekomendacja:** fixed-size 512 tokenów / 0% overlap, `BAAI/bge-m3` (lokalnie), vector search, k = 3, `gpt-4o-mini`
z instrukcją odmowy. Composite 0.963, correctness 0.93, ok. $0.20 na 1000 zapytań, 1.3 s. Droższe warianty (Claude
Sonnet, reranker, większe k) nie dają istotnej poprawy przy tej liczbie pytań.
