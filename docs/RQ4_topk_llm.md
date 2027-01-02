# RQ4 — Wpływ top-k i modelu LLM na jakość i wydajność

## Pytanie badawcze

Jak liczba wyszukiwanych fragmentów (top-k) oraz model językowy wpływają na jakość i wydajność systemu RAG?

## Hipoteza

Zwiększanie top-k poprawia recall do pewnego punktu, po czym wprowadzony szum obniża faithfulness. Efekt "Lost in the Middle" (Liu et al. 2023) jest widoczny przy k≥7. Większe modele LLM dają wyższy faithfulness, ale niekoniecznie wyższą answer relevance. Istnieje wyraźna knee-curve w wykresie quality vs. cost.

## Zmienne

| Typ | Zmienna | Wartości |
|-----|---------|---------|
| **Niezależna** | top-k | 1 / 3 / 5 / 7 / 10 |
| **Niezależna** | Pozycja relevantnego chunka (E4.2) | 1 / 3 / 5 / 8 / 10 z 10 |
| **Niezależna** | Model LLM | gpt-4o-mini, gpt-4o, claude-haiku-5-5, claude-sonnet-5-5 |
| **Kontrolowana** | Chunking | Najlepsza z RQ1: fixed-size, 512 tokenów, overlap 0% |
| **Kontrolowana** | Model embeddingowy | Najlepszy z RQ2: `BAAI/bge-m3` (indeks z RQ3, ten sam odcisk) |
| **Kontrolowana** | Strategia retrieval | Najlepsza z RQ3: vector search (`config.default_retrieval_strategy`) |
| **Kontrolowana** | Sędzia | `gpt-4o-mini` (RAGAS i sędzia poprawności), jak w RQ1–RQ3 |
| **Zależna** | Metryki jakości | patrz niżej |

**Zmiany względem pierwotnego planu:**
- **Zakres top-k** rozszerzony z {3, 5, 10} do {1, 3, 5, 7, 10}. Trzy punkty nie pokazują kształtu krzywej („knee”), a k = 7 to próg z hipotezy.
- **Modele Claude 3.5** (`claude-3-5-haiku-20241022`, `claude-3-5-sonnet-20241022`) zostały wycofane z API (19.02.2026 i 28.10.2025). Zastępują je aktualne odpowiedniki z tej samej klasy: Haiku 5.5 i Sonnet 5.5. Układ „mały + średni model od każdego providera” zostaje.

## Eksperymenty

### Experiment 4.1 — top-k sweep
top-k ∈ {1, 3, 5, 7, 10} przy tym samym LLM (`gpt-4o-mini`). LLM widzi dokładnie k chunków w kolejności rankingu.
Metryki retrieval (recall@k) rosną z k z definicji. Pytanie brzmi, czy jakość odpowiedzi (`answer_correctness`, `faithfulness`)
rośnie razem z nimi, czy szum od pewnego k ją obniża. Koszt generacji rośnie liniowo z k (tokeny wejściowe).

Run `rq4-top-k-5` to ta sama konfiguracja co `rq3-strategy-vector`. Retrieval musi się zgadzać per pytanie (sanity check),
a różnica w RAGAS to kolejny pomiar szumu sędziego.

### Experiment 4.2 — "Lost in the Middle" (⭐)
10 chunków w kontekście, z czego dokładnie jeden pochodzi z produktu, o który pyta pytanie. Ten chunk stoi na pozycji
1, 3, 5, 8 albo 10 (w pierwotnym pseudokodzie: 0-based [0, 2, 4, 7, 9]).
- **Relevantny chunk:** najwyżej oceniony (ten sam embedder bge-m3, cosine) chunk produktu źródłowego. Pozostałe chunki
  tego produktu są usuwane, więc tylko jeden kontekst niesie odpowiedź.
- **Dystraktory:** 9 najwyżej ocenionych chunków *innych* produktów (hard negatives, jak w realnym retrievalu), w kolejności
  rankingu.
- **Parowanie:** dla danego pytania wszystkie pozycje mają ten sam relevantny chunk i te same dystraktory w tej samej kolejności.
  Zmienia się wyłącznie pozycja, więc porównanie jest sparowane per pytanie.
- **Pula kandydatów (jedna reguła dla wszystkich pytań):** relevantny chunk i dystraktory pochodzą z top-30 vector search.
  Jeśli produktu źródłowego nie ma w top-30, pula jest deterministycznie rozszerzana: jego najlepszy chunk jest pobierany
  tym samym zapytaniem (ten sam wektor, cosine) zawężonym filtrem do tego produktu, co daje pierwszy chunk tego produktu
  w głębszym rankingu. Dystraktory zawsze są 9 najlepszymi chunkami innych produktów z top-30, więc rozszerzenie ich nie
  zmienia. Pytanie byłoby pomijane (`skipped_questions`) tylko wtedy, gdyby nie dało się zbudować kontekstu.
- **Historia reguły.** Pierwotne runy (15–16.11.2026) nie miały rozszerzenia i pominęły jedno pytanie: `q_0044`
  („Which models are compatible with the case?”, B07RJXBFBW), którego jedyny chunk jest na 36. miejscu rankingu (cosine
  0.594); 10 pierwszych to inne etui na tablety i laptopy. 30.12.2026 regułę rozszerzono i sprawdzono
  (`run_litm_supplement.py verify`), że dla pozostałych 299 pytań konteksty na każdej pozycji są identyczne bajt po bajcie,
  a chunk z lookupu jest tym samym, który wskazuje ranking. Zmierzono tylko 5 brakujących pomiarów (q_0044 × 5 pozycji,
  $0.011). Obecność q_0044 w kontekście jest wymuszona przez eksperyment i nie świadczy o jakości retrievera: jego naturalne
  metryki retrievalu (recall@10 = 0) pozostają w plikach per-query bez zmian. RQ1–RQ3 oraz E4.1 i E4.3 nie używają tej
  reguły i nie zostały zmienione.
- **Metryka główna** to `answer_correctness`, a nie `faithfulness`. Odpowiedź przepisana z dystraktora o innym produkcie jest
  „faithful” wobec kontekstu, ale błędna. Faithfulness mierzy ugruntowanie w całym kontekście, nie trafienie w właściwy chunk.
  Raportowane są też `faithfulness`, `answer_relevance` i `refusal_rate`. Context precision i context recall są pominięte,
  bo przy ręcznie ułożonym kontekście mierzyłyby układ, a nie system.
- **Efekt pierwszeństwa** = poprawność na pozycji 1 minus średnia z pozycji środkowych (3, 5, 8). **Efekt końca** = to samo
  dla pozycji 10. U-kształt wymaga, żeby oba były > 0. Pierwotny `lost_in_middle_score` (najlepsza krawędź minus najgorszy
  środek) jest nadal raportowany, ale sam nie odróżnia U-kształtu od samego efektu pierwszeństwa.
- Wersja PL (polskie dokumenty) zostaje na sub-eksperyment po pełnym pipeline EN, jak w CLAUDE.md.

Uwaga do interpretacji: 10 chunków po ~355 tokenów to ~3.6K tokenów kontekstu. Liu et al. obserwowali efekt przy 10–30
dokumentach i dłuższych kontekstach, więc słaby efekt przy 10 chunkach na nowszym modelu też jest wynikiem.

### Experiment 4.3 — Porównanie modeli LLM
Przy optymalnym top-k z E4.1 (`RQ4_LLM_TOP_K` w `.env`, domyślnie 5) porównanie 4 modeli LLM. Ten sam retrieval, prompt
systemowy i sędzia. Analiza: jakość vs. koszt vs. latency.

- **Thinking wyłączony na Claude** (`CLAUDE_THINKING=off`). gpt-4o i gpt-4o-mini nie rozumują przed odpowiedzią, więc włączony
  adaptive thinking porównywałby model rozumujący z nierozumującym, a nie rodziny modeli. Haiku 5.5: `thinking: disabled`.
  Sonnet 5.5 odrzuca `disabled` i wyłącza thinking przez `between_tools` (bez narzędzi w zapytaniu nie myśli wcale).
  `CLAUDE_THINKING=default` uruchamia modele z ich domyślnym thinkingiem (opcjonalny run dodatkowy).
- **Determinizm.** OpenAI: temperatura 0. Claude: bez parametru temperatury, bo API 2026-10-21 (SDK `anthropic` ≥ 2.x) odrzuca
  `temperature`/`top_p`/`top_k` na każdym modelu. Odpowiedzi Claude mogą się więc różnić między powtórzeniami bardziej niż OpenAI.
- **Bez fallbacku po odmowie.** Serwerowy fallback odpowiedziałby innym modelem i po cichu zmieszał dwa modele w jednym runie.
  Odmowy (`stop_reason = refusal`) są liczone jako `provider_refusal_rate`.
- **Tokenizery są różne.** Ten sam prompt ma u Claude inną liczbę tokenów wejściowych niż u OpenAI, dlatego koszty liczymy
  z liczników zwróconych przez każde API, a nie z jednego tokenizera.
- **Stronniczość sędziego.** Sędzia `gpt-4o-mini` ocenia też odpowiedzi `gpt-4o-mini`, a modele z tej samej rodziny mogą być
  oceniane łagodniej (self-preference). Sędzia jest stały, żeby wyniki były porównywalne z RQ1–RQ3. Przewagę modeli OpenAI
  na metrykach sędziowskich trzeba czytać z tym zastrzeżeniem.

## Metryki

| Metryka | Narzędzie | Uwagi |
|---------|-----------|-------|
| `answer_correctness` | custom LLM-judge (`gpt-4o-mini`) | binarna zgodność z odpowiedzią referencyjną; metryka główna RQ4 |
| `answer_relevance` | RAGAS | |
| `faithfulness` | RAGAS | |
| `context_precision` | RAGAS | E4.1, E4.3 |
| `context_recall` | RAGAS | E4.1, E4.3 |
| `refusal_rate` | custom | odpowiedź „I don't have enough information…” (te same frazy co w RQ5) |
| `provider_refusal_rate` | custom | odmowa po stronie API (Claude) |
| `recall@k`, `mrr@k` | custom | E4.1, E4.3 |
| `token_count_input`, `token_count_output`, `avg_input_tokens` | custom | |
| `avg_generation_latency_ms`, `total_latency_ms` | custom | |
| `cost_usd`, `cost_per_query_usd`, `cost_generation_usd`, `cost_eval_usd` | custom | |
| `primacy`, `recency`, `lost_in_middle_score` | custom | E4.2, liczone w `analysis_spec.litm_scores` |

## Modele LLM

| Model | Provider | Input $/1M | Output $/1M | Context |
|-------|----------|-----------|------------|---------|
| `gpt-4o-mini` | OpenAI | $0.15 | $0.60 | 128K |
| `gpt-4o` | OpenAI | $2.50 | $10.00 | 128K |
| `claude-haiku-5-5` | Anthropic | $0.10 | $0.50 (do 100K tokenów promptu) | 1M |
| `claude-sonnet-5-5` | Anthropic | $2.00 | $10.00 | 1M |

## Kod

- Implementacja: `experiments/rq4_topk_llm/run_experiment.py`
- Układ kontekstu E4.2: `experiments/rq4_topk_llm/lost_in_middle.py`
- Analiza: `experiments/rq4_topk_llm/analysis.ipynb`, rodziny testów: `experiments/rq4_topk_llm/analysis_spec.py`
- Dashboard: `dashboard/pages/5_RQ4_TopK_LLM.py`
- Uzupełnianie nieudanych ocen RAGAS: `experiments/rq4_topk_llm/rescore_ragas.py`
- LLM wrapper: `shared/llm_client.py`; sędzia poprawności: `shared/metrics.py: judge_answer_correctness`

## Uruchomienie

Wymaga: Qdrant (z indeksem z RQ3, inaczej indeks zbuduje się ponownie w ~11 min) i `OPENAI_API_KEY`. E4.3 wymaga też
`ANTHROPIC_API_KEY`. Runy Claude bez klucza są pomijane z ostrzeżeniem.

```bash
# Szacunek kosztu bez wywołań API
python experiments/rq4_topk_llm/run_experiment.py --dry-run

# 1. E4.1 → results/rq4_topk_llm/e4_1/
python experiments/rq4_topk_llm/run_experiment.py --experiment e4.1
#    potem w .env: RQ4_LLM_TOP_K=<najlepsze k>

# 2. E4.2 i E4.3 (niezależne od siebie; RQ4_LLM_TOP_K wpływa tylko na E4.3)
python experiments/rq4_topk_llm/run_experiment.py --experiment e4.2
python experiments/rq4_topk_llm/run_experiment.py --experiment e4.3

# 3. Uzupełnienie ocen RAGAS, które nie przeszły (timeouty sędziego)
python experiments/rq4_topk_llm/rescore_ragas.py --dry-run
python experiments/rq4_topk_llm/rescore_ragas.py
```

RAGAS zapisuje NaN, gdy wywołanie sędziego się nie uda. Przy dużym k to częste (context precision robi jedno wywołanie
na każdy kontekst), więc brakujące próbki nie są losowe i średnia bez nich jest obciążona. `rescore_ragas.py` dolicza
tylko brakujące metryki, aktualizuje per_query, `results.csv` i run w MLflow, a oryginały zostawia jako `*.before_rescore.csv`.

Nazwy runów: `rq4-top-k-{1,3,5,7,10}`, `rq4-litm-position-{1,3,5,8,10}`,
`rq4-llm-{gpt-4o-mini,gpt-4o,claude-haiku-5-5,claude-sonnet-5-5}`.

Szacowany koszt (n = 300, z `--dry-run`, na podstawie tokenów zmierzonych w RQ3):

| Etap | Koszt | Czas |
|---|---|---|
| E4.1 (5 runów) | ~$4.3 (k = 1: $0.36 … k = 10: $1.44) | ~1 h na run |
| E4.2 (5 runów) | ~$4.6 | ~1 h na run |
| E4.3 przy k = 5 | ~$6.0 (gpt-4o $2.3, Sonnet 5.5 $2.0, Haiku 5.5 $0.8, mini $0.8) | ~1 h na run |
| **Razem** | **~$15** | |

## Wyniki

Runy z 15–17.11.2026, n = 300. E4.2 miał pierwotnie 299 pytań (`q_0044` pominięte, bo produkt źródłowy nie trafił do
top-30); 30.12.2026 dołączono 5 pomiarów `q_0044` (reguła rozszerzenia puli, patrz metoda), więc E4.2 ma też 300 pytań. Testy sparowane
(bootstrap CI + Wilcoxon), korekta Holma w obrębie każdego eksperymentu (`analysis_spec.planned_families`). Szczegóły
i wykresy: `experiments/rq4_topk_llm/analysis.ipynb` i strona RQ4 w dashboardzie.

### Kontrole poprawności

- `rq4-top-k-5` vs `rq3-strategy-vector` (ta sama konfiguracja): retrieval identyczny dla 300/300 pytań. Średnie RAGAS
  różnią się o ≤ 0.3 pp.
- `rq4-llm-gpt-4o-mini` vs `rq4-top-k-3` (ta sama konfiguracja): retrieval i odmowy identyczne (300/300),
  answer correctness różni się na 2/300 pytaniach, faithfulness na 6/300. Szum sędziego to ok. ±1 pp, tak jak w RQ3.
- E4.1: 137 ocen RAGAS przy k = 7 i k = 10 nie przeszło (timeouty sędziego) i zostało uzupełnionych przez
  `rescore_ragas.py` ($0.43). Brakujące próbki nie były losowe: context precision przy k = 10 spadł po uzupełnieniu
  z 0.878 do 0.866.
- Przy uzupełnianiu odpowiedzi odtworzono przy temperaturze 0: 12/100 przy k = 10 różniło się od oryginału liczbą tokenów
  lub odmową. Na wynik to nie wpływa (przy k = 10 liczony był tylko context precision, który nie patrzy na odpowiedź),
  ale pokazuje, że gpt-4o-mini przy temperaturze 0 nie jest w pełni deterministyczny. Od tej poprawki per_query
  zapisuje tekst odpowiedzi.

### E4.1 — top-k

| k | Answer correctness | Faithfulness | Context recall | Context precision | Answer relevance | Odmowy | Tokeny wej./zap. | $ / 1000 zap. |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.897 | 0.969 | 0.920 | 0.937 | 0.929 | 3.7% | 488 | 0.09 |
| **3** | **0.930** | 0.961 | 0.982 | 0.950 | 0.959 | 0.7% | 1231 | 0.20 |
| 5 | 0.923 | 0.946 | 0.987 | 0.924 | 0.956 | 1.0% | 1984 | 0.31 |
| 7 | 0.930 | 0.948 | 0.993 | 0.892 | 0.956 | 0.7% | 2756 | 0.43 |
| 10 | 0.927 | 0.956 | 0.993 | 0.866 | 0.958 | 0.3% | 3927 | 0.61 |

- Po korekcie Holma istotny jest tylko wzrost context recall z k = 1 do k = 3 (+6.2 pp, p_holm < 0.001). Answer correctness
  rośnie o +3.3 pp (p = 0.012, po korekcie p_holm = 0.12). Przy k = 1 model częściej odmawia (11 odmów), bo produkt
  źródłowy jest na 1. miejscu tylko w 92% pytań.
- Powyżej k = 3 nic nie zmienia się istotnie. Correctness zostaje na 0.92–0.93, faithfulness na 0.94–0.96, a koszt
  generacji rośnie liniowo (k = 10 to 3× koszt k = 3). Context precision spada z k, bo dochodzą chunki innych produktów.
- **Hipoteza częściowo potwierdzona.** Recall rośnie do pewnego punktu (k = 3, potem nasycenie przy 0.98–0.99). Spadku
  faithfulness od szumu nie ma: gpt-4o-mini przy 10 kontekstach jest tak samo wierny kontekstowi jak przy 3. Krzywa jakość
  vs koszt ma wyraźne kolano przy k = 3, dlatego E4.3 używa `RQ4_LLM_TOP_K = 3`.

### E4.2 — Lost in the Middle

| Pozycja relevantnego chunka | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|
| Answer correctness | **0.940** | 0.787 | 0.787 | 0.780 | 0.780 |
| 95% CI (bootstrap) | 0.913–0.963 | 0.740–0.833 | 0.740–0.830 | 0.733–0.827 | 0.733–0.827 |
| Correctness bez odmów | 0.959 | 0.861 | 0.852 | 0.851 | 0.867 |
| Odmowy (z 300) | 6 | 26 | 23 | 25 | 30 |
| Faithfulness | 0.942 | 0.864 | 0.860 | 0.872 | 0.881 |
| Answer relevance | 0.948 | 0.870 | 0.878 | 0.873 | 0.862 |

- **Silny efekt pierwszeństwa:** pozycja 1 jest o 15.3–16.0 pp lepsza od każdej innej (p_holm < 0.001 dla 3, 5, 8 i 10;
  np. 1 vs 10: −16.0 pp, 95% CI [−20.3, −11.7] pp). Efekt pierwszeństwa = +0.156.
- **Brak efektu końca:** pozycja 10 jest tak samo słaba jak środek (różnice 0–0.7 pp, p_holm = 1). Efekt końca = −0.004.
  U-kształtu z pracy Liu et al. nie odtworzono. Spadek jest schodkowy: liczy się tylko to, czy relevantny chunk jest
  pierwszy.
- Poza pozycją 1 model jednocześnie częściej odmawia (4–5× więcej odmów, zawsze przy odpowiedzi obecnej w kontekście)
  i częściej się myli, gdy odpowiada (correctness bez odmów 0.96 → 0.85–0.87). Prawdopodobnie bierze pierwszy chunk
  o pasującym typie produktu, bo pytania często nie podają nazwy produktu (patrz E4.3).
- `lost_in_middle_score` z pierwotnej definicji wynosi +0.160, ale tę wartość daje sam efekt pierwszeństwa. Dlatego
  raportujemy oba efekty osobno.
- **Pytania bez nazwy produktu.** Efekt skupia się w pytaniach, które nie podają nazwy własnej produktu (heurystyka
  `question_features.has_proper_noun` z RQ3): 39 pytań, correctness 0.897 na pozycji 1 i 0.41–0.49 na pozostałych
  (−41 do −49 pp, p_holm < 0.001), wobec 0.946 i 0.83–0.84 (−11 do −12 pp, p_holm < 0.001) dla 261 pytań z nazwą.
  `q_0044` należy do grupy bez nazwy (pierwotnie 38 pytań).
- **Analiza wrażliwości (299 vs 300 pytań).** Na pierwotnych 299 pytaniach: correctness 0.940 / 0.789 / 0.789 / 0.783 /
  0.783, efekt pierwszeństwa +0.153, efekt końca −0.004, `lost_in_middle_score` +0.157. Wszystkie decyzje o istotności
  (Holm, rodzina E4.2, metryki dodatkowe i podgrupy) są identyczne dla 299 i 300 pytań; wnioski się nie zmieniły.
  Tabele: `results/supplement_2026-12/rq4_e42_*.{before,after}.csv`, oryginalne pliki:
  `results/rq4_topk_llm/e4_2/archive/2026-12-30_q_0044/`.
- Kontekst miał ok. 3.6K tokenów (cały prompt: średnio 3954 tokeny wejściowe). Brak efektu końca może wynikać z krótkiego kontekstu albo z nowszego modelu.

### E4.3 — Porównanie modeli LLM (k = 3)

| Model | Answer correctness | Correctness bez odmów | Faithfulness | Answer relevance | Odmowy | Tokeny wej. / wyj. | Generacja (ms) | $ / 1000 zap. |
|---|---|---|---|---|---|---|---|---|
| gpt-4o-mini | 0.923 | 0.930 | **0.964** | **0.959** | 2 | 1231 / 27 | 1231 | **0.20** |
| gpt-4o | 0.890 | 0.947 | 0.920 | 0.910 | 18 | 1231 / 27 | 969 | 3.34 |
| claude-haiku-5-5 | 0.933 | 0.933 | 0.947 | 0.848 | 0 | 2096 / 62 | **849** | 0.24 |
| claude-sonnet-5-5 | **0.950** | **0.953** | 0.943 | 0.843 | 2 | 2096 / 83 | 1551 | 5.02 |

Istotne po korekcie Holma (rodzina: 6 par × 3 metryki):
- Sonnet 5.5 i Haiku 5.5 mają wyższą correctness niż gpt-4o (+6.0 pp, p_holm = 0.006; +4.3 pp, p_holm = 0.034).
- gpt-4o ma niższe faithfulness niż gpt-4o-mini (−4.5 pp, p_holm = 0.023).
- Oba modele Claude mają niższe answer relevance niż oba modele OpenAI (−6 do −12 pp, p_holm < 0.001).
- **Nieistotne:** wszystkie pozostałe różnice correctness. W szczególności żaden model nie jest istotnie lepszy od
  gpt-4o-mini (Sonnet +2.7 pp, p_holm = 0.52).

Interpretacja:
- **gpt-4o jest ostrożny, a nie gorszy.** Odmawia w 18 pytaniach, pozostałe modele w 0–2. W 13 z tych 18 produkt źródłowy
  jest w kontekście, ale tylko jako 1 z 3 chunków, obok dwóch innych produktów. Do tego pytanie nie podaje nazwy produktu
  („What is the maximum output power of the power supply?”). Na pytaniach, na które odpowiada, gpt-4o ma correctness 0.947,
  czyli więcej niż gpt-4o-mini. Niższe answer relevance gpt-4o wynika tylko z odmów (na poprawnych odpowiedziach 0.971).
  Słabość leży częściowo w syntetycznym datasecie i jest dobrym wstępem do RQ5 (poprawne odmowy).
- **Niższe answer relevance Claude to artefakt metryki.** Odpowiedzi Claude są 2–3× dłuższe (mediana 44–55 vs 19–20
  tokenów), a answer relevance spada z długością odpowiedzi (Spearman do −0.50 dla Sonnet). Różnica utrzymuje się także
  na odpowiedziach poprawnych (0.87 vs 0.97). RAGAS generuje pytania z odpowiedzi, więc dodatkowe szczegóły obniżają wynik,
  mimo że odpowiedź jest trafna.
- **Hipoteza „większe modele = wyższy faithfulness” odrzucona.** Najwyższy faithfulness ma najmniejszy gpt-4o-mini, a gpt-4o
  jest istotnie niższy. Większy model z tej samej rodziny nie poprawia też correctness (mini vs 4o, Haiku vs Sonnet:
  nieistotne).
- **Koszt rzeczywisty ≠ cena z cennika.** Tokenizer Claude liczy ten sam prompt jako 1.70× więcej tokenów, a odpowiedzi są
  dłuższe. Dlatego Haiku 5.5 kosztuje na zapytanie 1.2× tyle co gpt-4o-mini, mimo niższej ceny za 1M tokenów.
  gpt-4o kosztuje 16.6×, a Sonnet 5.5 25× tyle co gpt-4o-mini.
- **Latencja:** najszybszy jest Haiku 5.5 (849 ms), najwolniejszy Sonnet 5.5 (1551 ms, dłuższe odpowiedzi). Latencja
  gpt-4o-mini (1231 ms) była wyższa niż gpt-4o; to zmienność API między dniami, a nie właściwość modelu.
- Zastrzeżenie: sędzia gpt-4o-mini może łagodniej oceniać odpowiedzi modeli OpenAI. Claude wygrywa correctness mimo tego.

### Wnioski i konfiguracja dla RQ5

- **top-k = 3:** kolano krzywej jakość vs koszt. Więcej kontekstów nie poprawia odpowiedzi, a kosztuje liniowo więcej.
- **Pozycja ma znaczenie tylko na pierwszym miejscu.** Relevantny chunk poza pierwszą pozycją obniża correctness o ok. 15 pp.
  To argument za dobrym rankingiem (reranking) bardziej niż za większym k.
- **LLM:** gpt-4o-mini zostaje generatorem. Jest najtańszy i nie jest istotnie gorszy od żadnego modelu. Sonnet 5.5 daje
  najwyższą correctness (+2.7 pp, nieistotne) za 25× wyższy koszt. Haiku 5.5 to równorzędna alternatywa w podobnej cenie.
- Do RQ5 przechodzi: fixed 512 / overlap 0%, bge-m3, vector search, k = 3, gpt-4o-mini. Druga konfiguracja z RQ3
  (hybrid + Jina) zostaje.
