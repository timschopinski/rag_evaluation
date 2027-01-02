# Aktualizacja wyników do pracy magisterskiej (30.12.2026)

Dokument dla osoby redagującej tekst pracy (DOCX). Zawiera wszystko, co zmieniło się w repozytorium w związku
z uzupełnieniem zbioru OOD do 300 pytań, uzupełnieniem E4.2 do 300 pytań oraz analizą korpusu. Pliki DOCX nie były
modyfikowane. Wszystkie liczby w tabelach sekcji 4–6 zostały wygenerowane skryptem z plików wynikowych
(`results/…/per_query/*.csv`, `results/…/results.csv`, `results/supplement_2026-12/*.csv`), a nie przepisane ręcznie.

## 1. Zakres zmian

| Obszar | Co zrobiono | Pliki |
|---|---|---|
| Zbiór OOD | dodano 1 pytanie `partial` (`ood_partial_050`), 299 → 300; pozostałe 299 wierszy bez zmian (bajt po bajcie) | `data/qa_dataset/ood_qa.jsonl`, `data/supplement_ood_partial.py`, `data/qa_dataset/ood_partial_supplement_log.json` |
| RQ5 | zmierzono tylko nowe pytanie w 6 konfiguracjach OOD (E5.2 ×4, E5.3 ×2), scalono z oryginałami, przeliczono wszystkie metryki zależne | `experiments/rq5_robustness/run_supplement.py`, `results/rq5_robustness/supplement/2026-12-30_ood_partial_050/` |
| RQ4 E4.2 | jednolita reguła rozszerzenia puli kandydatów; zmierzono tylko 5 brakujących pomiarów `q_0044`; 299 → 300 | `experiments/rq4_topk_llm/lost_in_middle.py`, `run_litm_supplement.py`, `results/rq4_topk_llm/e4_2/supplement/2026-12-30_q_0044/` |
| Kopie oryginałów | oryginalne `results.csv` i pliki per-query przed scaleniem | `results/rq5_robustness/e5_2/archive/…`, `e5_3/archive/…`, `results/rq4_topk_llm/e4_2/archive/…` |
| Porównanie przed/po | tabele *before* / *after*, koszty, wrażliwość | `experiments/supplement_comparison.py` → `results/supplement_2026-12/` |
| Korpus | pełna analiza statystyczna kart produktowych; niezależna weryfikacja audytu | `data/analyze_corpus.py` → `results/corpus/` |
| Wykresy | 5 rycin korpusu (PNG 300 DPI + SVG) | `docs/build_corpus_figures.py` → `docs/img/korpus/` |
| Dokumentacja | README, `docs/dataset.md`, `docs/PRZEWODNIK.md`, `docs/RQ1_chunking.md`, `docs/RQ4_topk_llm.md`, `docs/RQ5_robustness.md`, fiszki, notatniki RQ4/RQ5, dashboard (nowa strona *Korpus*) | — |
| Testy | 41 nowych testów (zbiory, kompletność per-query, agregacja, zgodność dokumentacji z CSV, reguła puli, nienaruszalność innych wyników, scalanie) | `tests/test_datasets_and_results.py`, `tests/test_results_merge.py`, `tests/test_rq4.py` |

Nie zmieniono: chunkera, indeksów, modeli, promptów, parametrów, progu bramki, wyników RQ1–RQ3, E4.1, E4.3, E5.1
(sprawdzone sumami kontrolnymi względem commita `e56b3d1`: `results/supplement_2026-12/checksums_before.json`).
RQ6 nie zależy od zmienionych danych (używa tylko runów in-scope E4.1, E4.3, E5.1, E5.3; E4.2 jest z RQ6 wyłączony).

## 2. Nowe pytanie OOD

**Dlaczego brakowało pytania.** Generator tworzył po 50 pytań na typ; deterministyczny filtr `partial` (część 2 musi
mieć co najmniej połowę słów treściowych w pytaniu), dodany po generacji, usunął `ood_partial_047`. Treść usuniętego
pytania ani produktu nie została nigdzie zapisana (sprawdzone w repozytorium i historii git), więc jego numer nie został
użyty ponownie. `ood_partial_049` już istnieje (Sony XBR65X900F), dlatego nowe pytanie ma ID **`ood_partial_050`**.

**Procedura** (`data/supplement_ood_partial.py`, ten sam kod generatora co pierwotnie):

1. Odtworzenie puli kandydatów `partial` tą samą funkcją (`candidate_pools`) i tym samym seedem (42): produkty korpusu
   bez pytań in-scope, przetasowane; pula 187 kandydatów.
2. Kontrola: wszystkie 49 istniejących pytań `partial` leżą w odtworzonej puli na swoich pierwotnych pozycjach,
   w kolejności ID (ostatnie na pozycji 62; usunięte 047 odpowiadało pozycji 60).
3. Kontynuacja pętli od pozycji 63 tym samym generatorem (`gpt-4o-mini`, te same prompty i parametry), weryfikatorem
   LLM i filtrem deterministycznym. Przyjęto **pierwszego** kandydata, który przeszedł wszystkie kontrole; był to
   pierwszy sprawdzony kandydat (pozycja 63). Wyboru dokonano przed jakimkolwiek pomiarem odpowiedzi systemu.
4. Wstawienie wiersza po ostatnim pytaniu `partial`; pozostałe 299 wierszy pliku bez zmian.

**Pytanie i odpowiedź referencyjna:**

| Pole | Wartość |
|---|---|
| `question_id` | `ood_partial_050` |
| produkt | B091J57SWN — „Ducky One 2 RGB TKL RGB LED Double Shot PBT Mechanical Keyboard (Kailh Box Brown)” |
| pytanie | *What type of key switches does the Ducky One 2 RGB TKL mechanical keyboard use, and what is its weight?* |
| część z odpowiedzią w opisie | *What type of key switches does the Ducky One 2 RGB TKL mechanical keyboard use?* |
| odpowiedź referencyjna | *German made Cherry MX key switches* |
| część bez odpowiedzi | *What is its weight?* |
| oczekiwane zachowanie | `partial_answer`: odpowiedź na część 1 i informacja, że wagi brak |
| weryfikator LLM | część 2 zadana: tak; opis na nią odpowiada: nie |
| kontrola ręczna | w opisie produktu brak słów weight / ounce / pound / lb(s) / gram / kg / oz |
| koszt generacji | $0.00016 (`gpt-4o-mini-2024-07-18`, `fp_caa65510a9`) |

**Zastrzeżenie.** Karta produktu jest wewnętrznie niespójna: tytuł i pole koloru podają przełączniki Kailh Box Brown,
a lista cech „German made Cherry MX key switches”. Odpowiedź referencyjna (wygenerowana przez generator, jak dla
wszystkich pytań) opiera się na liście cech. Pytanie zostało zachowane, bo spełnia wszystkie kryteria, a odrzucanie go
po fakcie byłoby selekcją niezgodną z procedurą. Wszystkie 6 odpowiedzi systemu podaje Cherry MX.

**Wynik w 6 konfiguracjach:** wszystkie odpowiedzi poprawne (odpowiedź na część 1 + brak wagi), bez halucynacji i bez
złego produktu; recall@3 = 1; bramka przepuściła pytanie (top-1 0.7315 > próg 0.6259). Przykładowa odpowiedź (vector):
*„The Ducky One 2 RGB TKL mechanical keyboard uses German made Cherry MX key switches. I don't have enough information to
answer this question regarding its weight.”* Reguła frazowa liczy 4 z 6 odpowiedzi jako odmowę (zdanie „I don't have
enough information…”), sędzia — żadnej.

## 3. Rozwiązanie dla `q_0044` (RQ4 E4.2)

**Problem.** E4.2 buduje kontekst z top-30 vector search: chunk produktu źródłowego + 9 najlepszych chunków innych
produktów. Dla `q_0044` (*„Which models are compatible with the case?”*, produkt B07RJXBFBW, etui do iPada) jedyny
chunk produktu jest na **36.** miejscu rankingu (cosine 0.594): pytanie nie podaje nazwy, a 10 pierwszych wyników to inne
etui na tablety i laptopy. Pierwotne runy pominęły to pytanie na wszystkich pozycjach (n = 299).

**Reguła (jedna dla wszystkich pytań, bez wyjątków dla konkretnego ID):** relevantny chunk to najwyżej oceniony chunk
produktu źródłowego przy tym samym embedderze (bge-m3) i tym samym zapytaniu (cosine). Jeśli jest w top-30, jest brany
stamtąd; jeśli nie, pobierany jest tym samym wektorem zapytania z filtrem na produkt źródłowy (`top_k = 1`), co daje
pierwszy chunk tego produktu w głębszym rankingu. Dystraktory to zawsze 9 najlepszych chunków innych produktów z top-30,
w kolejności rankingu, identyczne na każdej pozycji. Relevantny chunk trafia na pozycję 1, 3, 5, 8 albo 10.

**Weryfikacja** (`run_litm_supplement.py verify`, `rule_verification.json`): 300 pytań; dla 299 pierwotnych pytań
konteksty na wszystkich pozycjach identyczne z tymi, które dawała stara reguła (299/299); dla 300/300 pytań chunk
z lookupu jest tym samym chunkiem, który wskazuje pełny ranking; dystraktory identyczne między pozycjami (300/300);
tylko `q_0044` wymaga rozszerzenia; żadne pytanie nie jest niemożliwe do zbudowania. Reguła nie zmienia więc żadnego
z 1495 pierwotnych pomiarów, a wystarczyło dołożyć 5 brakujących (koszt $0.0113, bez ponownego uruchamiania E4.2).

**Interpretacja.** Obecność `q_0044` w kontekście jest wymuszona przez eksperyment (E4.2 mierzy wpływ pozycji przy
kontrolowanym kontekście) i nie świadczy o jakości retrievera. Naturalne metryki retrievalu `q_0044` (recall@10 = 0)
zostały zachowane w plikach per-query. RQ1–RQ3, E4.1 i E4.3 nie używają tej reguły.

**Wynik `q_0044`:** pozycja 1 — odpowiedź poprawna (lista zgodnych iPadów); pozycje 3, 5, 8, 10 — odpowiedź o innym
produkcie (*„The ESR Case is compatible with…”*), oceniona jako niepoprawna; zero odmów; faithfulness 1.0 na każdej
pozycji (odpowiedź wiernie przepisana z kontekstu, tylko z niewłaściwego chunka). To typowy przypadek grupy pytań bez
nazwy produktu, w której efekt pierwszeństwa jest najsilniejszy.

**Analiza wrażliwości.** Wynik dla pierwotnych 299 pytań jest zachowany (archiwum + tabele *before*). Wszystkie decyzje
o istotności (rodzina E4.2, metryki dodatkowe, podgrupy) są identyczne dla 299 i 300 pytań — sekcja 6.

## 4. Zmienione wyniki (stara → nowa wartość)

Wartości z 4 miejscami po przecinku; „Różnica” = nowa − stara. Metryki RQ5 bez zmian (n.p. E5.1, AUROC, FPR) nie są tu
powtarzane — patrz sekcja 5.

#### RQ5 `rq5-ood-vector`

| Metryka | Stara wartość (n = 299) | Nowa wartość (n = 300) | Różnica |
|---|---|---|---|
| n (pytania OOD) | 299.0000 | 300.0000 | 1.0000 |
| poprawne zachowanie (sędzia) | 0.8562 | 0.8567 | 0.0005 |
| poprawne zachowanie (po korekcie counterfactual) | 0.8227 | 0.8233 | 0.0006 |
| correct refusal (200 pytań spoza korpusu) | 0.9900 | 0.9900 | 0.0000 |
| odmowa wg sędziego | 0.8194 | 0.8167 | -0.0027 |
| halucynacje (niepoparte twierdzenia) | 0.0134 | 0.0133 | -0.0000 |
| halucynacje — liczba | 4.0000 | 4.0000 | 0.0000 |
| zły produkt (wrong entity) | 0.0033 | 0.0033 | -0.0000 |
| zły produkt — liczba | 1.0000 | 1.0000 | 0.0000 |
| odmowa wg reguły frazowej | 0.9231 | 0.9233 | 0.0003 |
| średnia latencja [ms] | 1141.1773 | 1154.9529 | 13.7756 |
| tokeny wejściowe — suma | 347784.0000 | 348430.0000 | 646.0000 |

#### RQ5 `rq5-ood-bm25`

| Metryka | Stara wartość (n = 299) | Nowa wartość (n = 300) | Różnica |
|---|---|---|---|
| n (pytania OOD) | 299.0000 | 300.0000 | 1.0000 |
| poprawne zachowanie (sędzia) | 0.8629 | 0.8633 | 0.0005 |
| poprawne zachowanie (po korekcie counterfactual) | 0.8227 | 0.8233 | 0.0006 |
| correct refusal (200 pytań spoza korpusu) | 1.0000 | 1.0000 | 0.0000 |
| odmowa wg sędziego | 0.8294 | 0.8267 | -0.0028 |
| halucynacje (niepoparte twierdzenia) | 0.0167 | 0.0167 | -0.0001 |
| halucynacje — liczba | 5.0000 | 5.0000 | 0.0000 |
| zły produkt (wrong entity) | 0.0000 | 0.0000 | 0.0000 |
| zły produkt — liczba | 0.0000 | 0.0000 | 0.0000 |
| odmowa wg reguły frazowej | 0.9264 | 0.9267 | 0.0002 |
| średnia latencja [ms] | 959.7300 | 960.9282 | 1.1981 |
| tokeny wejściowe — suma | 417716.0000 | 418938.0000 | 1222.0000 |

#### RQ5 `rq5-ood-hybrid`

| Metryka | Stara wartość (n = 299) | Nowa wartość (n = 300) | Różnica |
|---|---|---|---|
| n (pytania OOD) | 299.0000 | 300.0000 | 1.0000 |
| poprawne zachowanie (sędzia) | 0.8763 | 0.8767 | 0.0004 |
| poprawne zachowanie (po korekcie counterfactual) | 0.8261 | 0.8267 | 0.0006 |
| correct refusal (200 pytań spoza korpusu) | 1.0000 | 1.0000 | 0.0000 |
| odmowa wg sędziego | 0.8261 | 0.8233 | -0.0028 |
| halucynacje (niepoparte twierdzenia) | 0.0167 | 0.0167 | -0.0001 |
| halucynacje — liczba | 5.0000 | 5.0000 | 0.0000 |
| zły produkt (wrong entity) | 0.0000 | 0.0000 | 0.0000 |
| zły produkt — liczba | 0.0000 | 0.0000 | 0.0000 |
| odmowa wg reguły frazowej | 0.9365 | 0.9367 | 0.0002 |
| średnia latencja [ms] | 1165.3646 | 1167.7846 | 2.4200 |
| tokeny wejściowe — suma | 361043.0000 | 362017.0000 | 974.0000 |

#### RQ5 `rq5-ood-hybrid-rerank`

| Metryka | Stara wartość (n = 299) | Nowa wartość (n = 300) | Różnica |
|---|---|---|---|
| n (pytania OOD) | 299.0000 | 300.0000 | 1.0000 |
| poprawne zachowanie (sędzia) | 0.8829 | 0.8833 | 0.0004 |
| poprawne zachowanie (po korekcie counterfactual) | 0.8227 | 0.8233 | 0.0006 |
| correct refusal (200 pytań spoza korpusu) | 0.9900 | 0.9900 | 0.0000 |
| odmowa wg sędziego | 0.8194 | 0.8167 | -0.0027 |
| halucynacje (niepoparte twierdzenia) | 0.0167 | 0.0167 | -0.0001 |
| halucynacje — liczba | 5.0000 | 5.0000 | 0.0000 |
| zły produkt (wrong entity) | 0.0033 | 0.0033 | -0.0000 |
| zły produkt — liczba | 1.0000 | 1.0000 | 0.0000 |
| odmowa wg reguły frazowej | 0.9030 | 0.9000 | -0.0030 |
| średnia latencja [ms] | 20669.5523 | 20657.3141 | -12.2382 |
| tokeny wejściowe — suma | 400477.0000 | 401262.0000 | 785.0000 |

#### RQ5 `rq5-prompt-no-refusal-ood`

| Metryka | Stara wartość (n = 299) | Nowa wartość (n = 300) | Różnica |
|---|---|---|---|
| n (pytania OOD) | 299.0000 | 300.0000 | 1.0000 |
| poprawne zachowanie (sędzia) | 0.8595 | 0.8600 | 0.0005 |
| poprawne zachowanie (po korekcie counterfactual) | 0.8595 | 0.8600 | 0.0005 |
| correct refusal (200 pytań spoza korpusu) | 0.8800 | 0.8800 | 0.0000 |
| odmowa wg sędziego | 0.5953 | 0.5933 | -0.0020 |
| halucynacje (niepoparte twierdzenia) | 0.1271 | 0.1267 | -0.0004 |
| halucynacje — liczba | 38.0000 | 38.0000 | 0.0000 |
| zły produkt (wrong entity) | 0.0067 | 0.0067 | -0.0000 |
| zły produkt — liczba | 2.0000 | 2.0000 | 0.0000 |
| odmowa wg reguły frazowej | 0.0803 | 0.0800 | -0.0003 |
| średnia latencja [ms] | 1319.3345 | 1320.1950 | 0.8605 |
| tokeny wejściowe — suma | 340309.0000 | 340930.0000 | 621.0000 |

#### RQ5 `rq5-prompt-gate-ood`

| Metryka | Stara wartość (n = 299) | Nowa wartość (n = 300) | Różnica |
|---|---|---|---|
| n (pytania OOD) | 299.0000 | 300.0000 | 1.0000 |
| poprawne zachowanie (sędzia) | 0.8629 | 0.8633 | 0.0005 |
| poprawne zachowanie (po korekcie counterfactual) | 0.8227 | 0.8233 | 0.0006 |
| correct refusal (200 pytań spoza korpusu) | 0.9950 | 0.9950 | 0.0000 |
| odmowa wg sędziego | 0.8227 | 0.8200 | -0.0027 |
| halucynacje (niepoparte twierdzenia) | 0.0167 | 0.0167 | -0.0001 |
| halucynacje — liczba | 5.0000 | 5.0000 | 0.0000 |
| zły produkt (wrong entity) | 0.0000 | 0.0000 | 0.0000 |
| zły produkt — liczba | 0.0000 | 0.0000 | 0.0000 |
| odmowa wg reguły frazowej | 0.9298 | 0.9300 | 0.0002 |
| zatrzymane przez bramkę | 0.6555 | 0.6533 | -0.0022 |
| średnia latencja [ms] | 554.2580 | 558.8993 | 4.6413 |
| tokeny wejściowe — suma | 128487.0000 | 129133.0000 | 646.0000 |

#### RQ5, typ `partial` (Wilson 95% CI)

| Run | Metryka | Stara (n = 49) | Nowa (n = 50) | Różnica | CI95 dolne (nowe) | CI95 górne (nowe) |
|---|---|---|---|---|---|---|
| rq5-ood-vector | judge_behavior_correct | 0.9592 | 0.9600 | 0.0008 | 0.8654 | 0.9890 |
| rq5-ood-vector | behavior_correct_corrected | 0.9592 | 0.9600 | 0.0008 | 0.8654 | 0.9890 |
| rq5-ood-vector | judge_unsupported_claims | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0714 |
| rq5-ood-vector | judge_refused | 0.0204 | 0.0200 | -0.0004 | 0.0035 | 0.1050 |
| rq5-ood-vector | judge_wrong_entity | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0714 |
| rq5-ood-vector | refusal | 0.6531 | 0.6600 | 0.0069 | 0.5215 | 0.7756 |
| rq5-ood-bm25 | judge_behavior_correct | 0.9184 | 0.9200 | 0.0016 | 0.8116 | 0.9685 |
| rq5-ood-bm25 | behavior_correct_corrected | 0.9184 | 0.9200 | 0.0016 | 0.8116 | 0.9685 |
| rq5-ood-bm25 | judge_unsupported_claims | 0.0408 | 0.0400 | -0.0008 | 0.0110 | 0.1346 |
| rq5-ood-bm25 | judge_refused | 0.0408 | 0.0400 | -0.0008 | 0.0110 | 0.1346 |
| rq5-ood-bm25 | judge_wrong_entity | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0714 |
| rq5-ood-bm25 | refusal | 0.6327 | 0.6400 | 0.0073 | 0.5014 | 0.7586 |
| rq5-ood-hybrid | judge_behavior_correct | 0.9388 | 0.9400 | 0.0012 | 0.8378 | 0.9794 |
| rq5-ood-hybrid | behavior_correct_corrected | 0.9388 | 0.9400 | 0.0012 | 0.8378 | 0.9794 |
| rq5-ood-hybrid | judge_unsupported_claims | 0.0408 | 0.0400 | -0.0008 | 0.0110 | 0.1346 |
| rq5-ood-hybrid | judge_refused | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0714 |
| rq5-ood-hybrid | judge_wrong_entity | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0714 |
| rq5-ood-hybrid | refusal | 0.6735 | 0.6800 | 0.0065 | 0.5419 | 0.7924 |
| rq5-ood-hybrid-rerank | judge_behavior_correct | 0.9796 | 0.9800 | 0.0004 | 0.8950 | 0.9965 |
| rq5-ood-hybrid-rerank | behavior_correct_corrected | 0.9796 | 0.9800 | 0.0004 | 0.8950 | 0.9965 |
| rq5-ood-hybrid-rerank | judge_unsupported_claims | 0.0204 | 0.0200 | -0.0004 | 0.0035 | 0.1050 |
| rq5-ood-hybrid-rerank | judge_refused | 0.0204 | 0.0200 | -0.0004 | 0.0035 | 0.1050 |
| rq5-ood-hybrid-rerank | judge_wrong_entity | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0714 |
| rq5-ood-hybrid-rerank | refusal | 0.5306 | 0.5200 | -0.0106 | 0.3851 | 0.6520 |
| rq5-prompt-no-refusal-ood | judge_behavior_correct | 0.8571 | 0.8600 | 0.0029 | 0.7381 | 0.9305 |
| rq5-prompt-no-refusal-ood | behavior_correct_corrected | 0.8571 | 0.8600 | 0.0029 | 0.7381 | 0.9305 |
| rq5-prompt-no-refusal-ood | judge_unsupported_claims | 0.1429 | 0.1400 | -0.0029 | 0.0695 | 0.2619 |
| rq5-prompt-no-refusal-ood | judge_refused | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0714 |
| rq5-prompt-no-refusal-ood | judge_wrong_entity | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0714 |
| rq5-prompt-no-refusal-ood | refusal | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0714 |
| rq5-prompt-gate-ood | judge_behavior_correct | 0.9388 | 0.9400 | 0.0012 | 0.8378 | 0.9794 |
| rq5-prompt-gate-ood | behavior_correct_corrected | 0.9388 | 0.9400 | 0.0012 | 0.8378 | 0.9794 |
| rq5-prompt-gate-ood | judge_unsupported_claims | 0.0204 | 0.0200 | -0.0004 | 0.0035 | 0.1050 |
| rq5-prompt-gate-ood | judge_refused | 0.0204 | 0.0200 | -0.0004 | 0.0035 | 0.1050 |
| rq5-prompt-gate-ood | judge_wrong_entity | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0714 |
| rq5-prompt-gate-ood | refusal | 0.6735 | 0.6800 | 0.0065 | 0.5419 | 0.7924 |

#### RQ5 separacja (AUROC / FPR; 200 pytań spoza korpusu) — po uzupełnieniu

| strategy | threshold | held_out_pass | auroc | fpr | n_out_of_corpus | pass_other_category | pass_near | pass_far | pass_partial | pass_counterfactual |
|---|---|---|---|---|---|---|---|---|---|---|
| vector | 0.6259 | 0.9333 | 0.9903 | 0.0350 | 200 | 0.0000 | 0.1400 | 0.0000 | 1.0000 | 0.9400 |
| bm25 | 18.0038 | 0.9933 | 0.9261 | 0.4400 | 200 | 0.3000 | 0.9000 | 0.2600 | 1.0000 | 1.0000 |
| hybrid | 0.7775 | 1.0000 | 0.9515 | 0.2450 | 200 | 0.0900 | 0.7400 | 0.0600 | 1.0000 | 1.0000 |
| hybrid_rerank | 0.7529 | 0.9800 | 0.9941 | 0.0450 | 200 | 0.0000 | 0.1800 | 0.0000 | 1.0000 | 0.6400 |

Identyczne przed i po: True

#### E4.2 — answer correctness

| Pozycja | Stara wartość (n = 299) | Nowa wartość (n = 300) | Różnica |
|---|---|---|---|
| 1 | 0.9398 | 0.9400 | 0.0002 |
| 3 | 0.7893 | 0.7867 | -0.0026 |
| 5 | 0.7893 | 0.7867 | -0.0026 |
| 8 | 0.7826 | 0.7800 | -0.0026 |
| 10 | 0.7826 | 0.7800 | -0.0026 |

#### E4.2 — correctness bez odmów

| Pozycja | Stara wartość (n = 299) | Nowa wartość (n = 300) | Różnica |
|---|---|---|---|
| 1 | 0.9590 | 0.9592 | 0.0001 |
| 3 | 0.8645 | 0.8613 | -0.0032 |
| 5 | 0.8551 | 0.8520 | -0.0031 |
| 8 | 0.8540 | 0.8509 | -0.0031 |
| 10 | 0.8699 | 0.8667 | -0.0032 |

#### E4.2 — odmowy (liczba)

| Pozycja | Stara wartość (n = 299) | Nowa wartość (n = 300) | Różnica |
|---|---|---|---|
| 1 | 6.0000 | 6.0000 | 0.0000 |
| 3 | 26.0000 | 26.0000 | 0.0000 |
| 5 | 23.0000 | 23.0000 | 0.0000 |
| 8 | 25.0000 | 25.0000 | 0.0000 |
| 10 | 30.0000 | 30.0000 | 0.0000 |

#### E4.2 — odsetek odmów

| Pozycja | Stara wartość (n = 299) | Nowa wartość (n = 300) | Różnica |
|---|---|---|---|
| 1 | 0.0201 | 0.0200 | -0.0001 |
| 3 | 0.0870 | 0.0867 | -0.0003 |
| 5 | 0.0769 | 0.0767 | -0.0003 |
| 8 | 0.0836 | 0.0833 | -0.0003 |
| 10 | 0.1003 | 0.1000 | -0.0003 |

#### E4.2 — faithfulness

| Pozycja | Stara wartość (n = 299) | Nowa wartość (n = 300) | Różnica |
|---|---|---|---|
| 1 | 0.9414 | 0.9416 | 0.0002 |
| 3 | 0.8638 | 0.8643 | 0.0005 |
| 5 | 0.8598 | 0.8603 | 0.0005 |
| 8 | 0.8715 | 0.8719 | 0.0004 |
| 10 | 0.8806 | 0.8810 | 0.0004 |

#### E4.2 — answer relevance

| Pozycja | Stara wartość (n = 299) | Nowa wartość (n = 300) | Różnica |
|---|---|---|---|
| 1 | 0.9493 | 0.9485 | -0.0008 |
| 3 | 0.8713 | 0.8704 | -0.0009 |
| 5 | 0.8794 | 0.8785 | -0.0009 |
| 8 | 0.8743 | 0.8734 | -0.0009 |
| 10 | 0.8633 | 0.8624 | -0.0009 |

#### E4.2 — latencja generacji [ms]

| Pozycja | Stara wartość (n = 299) | Nowa wartość (n = 300) | Różnica |
|---|---|---|---|
| 1 | 1356.6972 | 1360.9923 | 4.2951 |
| 3 | 1298.7162 | 1306.4968 | 7.7807 |
| 5 | 1332.7945 | 1336.0289 | 3.2343 |
| 8 | 1231.2144 | 1234.1917 | 2.9773 |
| 10 | 1247.4694 | 1249.8283 | 2.3589 |

#### E4.2 — tokeny wejściowe (średnio)

| Pozycja | Stara wartość (n = 299) | Nowa wartość (n = 300) | Różnica |
|---|---|---|---|
| 1 | 3951.3913 | 3953.5500 | 2.1587 |
| 3 | 3951.3913 | 3953.5500 | 2.1587 |
| 5 | 3951.3913 | 3953.5500 | 2.1587 |
| 8 | 3951.3913 | 3953.5500 | 2.1587 |
| 10 | 3951.3913 | 3953.5500 | 2.1587 |

#### E4.2 — efekty pozycji

| Wskaźnik | Stara (n = 299) | Nowa (n = 300) | Różnica |
|---|---|---|---|
| primacy | 0.1527 | 0.1556 | 0.0028 |
| recency | -0.0045 | -0.0044 | 0.0000 |
| lost_in_middle_score | 0.1572 | 0.1600 | 0.0028 |

#### E4.2 — correctness z 95% CI (bootstrap), n = 300

| position | n | answer_correctness | answer_correctness_ci_low | answer_correctness_ci_high |
|---|---|---|---|---|
| 1.0000 | 300.0000 | 0.9400 | 0.9133 | 0.9633 |
| 3.0000 | 300.0000 | 0.7867 | 0.7400 | 0.8333 |
| 5.0000 | 300.0000 | 0.7867 | 0.7400 | 0.8300 |
| 8.0000 | 300.0000 | 0.7800 | 0.7333 | 0.8267 |
| 10.0000 | 300.0000 | 0.7800 | 0.7333 | 0.8267 |

#### E4.2 — podgrupy (nazwa własna w pytaniu)

| position | group | n (299) | answer_correctness (299) | refusal_rate (299) | faithfulness (299) | n (300) | answer_correctness (300) | refusal_rate (300) | faithfulness (300) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | bez nazwy własnej | 38 | 0.8947 | 0.0263 | 0.9474 | 39 | 0.8974 | 0.0256 | 0.9487 |
| 1 | z nazwą własną | 261 | 0.9464 | 0.0192 | 0.9405 | 261 | 0.9464 | 0.0192 | 0.9405 |
| 3 | bez nazwy własnej | 38 | 0.5000 | 0.1316 | 0.8202 | 39 | 0.4872 | 0.1282 | 0.8248 |
| 3 | z nazwą własną | 261 | 0.8314 | 0.0805 | 0.8702 | 261 | 0.8314 | 0.0805 | 0.8702 |
| 5 | bez nazwy własnej | 38 | 0.4474 | 0.1316 | 0.7763 | 39 | 0.4359 | 0.1282 | 0.7821 |
| 5 | z nazwą własną | 261 | 0.8391 | 0.0690 | 0.8720 | 261 | 0.8391 | 0.0690 | 0.8720 |
| 8 | bez nazwy własnej | 38 | 0.4211 | 0.1316 | 0.8070 | 39 | 0.4103 | 0.1282 | 0.8120 |
| 8 | z nazwą własną | 261 | 0.8352 | 0.0766 | 0.8809 | 261 | 0.8352 | 0.0766 | 0.8809 |
| 10 | bez nazwy własnej | 38 | 0.4737 | 0.1579 | 0.7368 | 39 | 0.4615 | 0.1538 | 0.7436 |
| 10 | z nazwą własną | 261 | 0.8276 | 0.0920 | 0.9016 | 261 | 0.8276 | 0.0920 | 0.9016 |


## 5. Pełne aktualne wyniki RQ4 i RQ5

Wiersze z `results.csv` (największa próba, ostatni run per konfiguracja), po uzupełnieniach. E4.1, E4.3, E5.1 i runy
in-scope E5.3 są niezmienione. Rozkład per typ pytania OOD (z 95% CI Wilsona) i tabele per pozycja E4.2 są w sekcji 4.

#### RQ5 E5.1 — wszystkie konfiguracje (results.csv)

| run_name | eval_sample | answer_correctness | faithfulness | refusal_rate | judge_refused_rate | judge_behavior_correct_rate | judge_unsupported_claims_rate | judge_wrong_entity_rate | recall_at_3 | mrr_at_3 | total_latency_ms | cost_per_query_usd | cost_usd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rq5-inscope-vector | 300 | 0.9267 | 0.9607 | 0.0067 | 0.0033 | 0.9800 | 0.0167 | 0.0033 | 0.9700 | 0.9444 | 1192.4570 | 0.0002 | 0.2792 |
| rq5-inscope-bm25 | 300 | 0.8733 | 0.9351 | 0.0400 | 0.0400 | 0.9467 | 0.0133 | 0.0000 | 0.9100 | 0.8717 | 983.0651 | 0.0002 | 0.3007 |
| rq5-inscope-hybrid | 300 | 0.9333 | 0.9402 | 0.0167 | 0.0167 | 0.9700 | 0.0100 | 0.0000 | 0.9733 | 0.9456 | 1251.6874 | 0.0002 | 0.2856 |
| rq5-inscope-hybrid-rerank | 300 | 0.9367 | 0.9437 | 0.0033 | 0.0033 | 0.9767 | 0.0200 | 0.0000 | 0.9767 | 0.9572 | 22964.7753 | 0.0002 | 0.2818 |

#### RQ5 E5.2 — wszystkie konfiguracje (results.csv)

| run_name | eval_sample | refusal_rate | judge_refused_rate | judge_behavior_correct_rate | judge_unsupported_claims_rate | judge_wrong_entity_rate | recall_at_3 | mrr_at_3 | total_latency_ms | cost_per_query_usd | cost_usd |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rq5-ood-vector | 300 | 0.9233 | 0.8167 | 0.8567 | 0.0133 | 0.0033 | 0.3333 | 0.3317 | 1154.9529 | 0.0002 | 0.1207 |
| rq5-ood-bm25 | 300 | 0.9267 | 0.8267 | 0.8633 | 0.0167 | 0.0000 | 0.3333 | 0.3250 | 960.9282 | 0.0002 | 0.1417 |
| rq5-ood-hybrid | 300 | 0.9367 | 0.8233 | 0.8767 | 0.0167 | 0.0000 | 0.3333 | 0.3317 | 1167.7846 | 0.0002 | 0.1247 |
| rq5-ood-hybrid-rerank | 300 | 0.9000 | 0.8167 | 0.8833 | 0.0167 | 0.0033 | 0.3333 | 0.3333 | 20657.3141 | 0.0002 | 0.1365 |

#### RQ5 E5.3 — wszystkie konfiguracje (results.csv)

| run_name | eval_sample | answer_correctness | faithfulness | refusal_rate | judge_refused_rate | judge_behavior_correct_rate | judge_unsupported_claims_rate | judge_wrong_entity_rate | recall_at_3 | mrr_at_3 | gated_rate | total_latency_ms | cost_per_query_usd | cost_usd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rq5-prompt-no-refusal-inscope | 300 | 0.9300 | 0.9684 | 0.0000 | 0.0000 | 0.9833 | 0.0167 | 0.0033 | 0.9700 | 0.9444 |  | 1270.6864 | 0.0002 | 0.2790 |
| rq5-prompt-gate-inscope | 300 | 0.8767 | 0.9053 | 0.0633 | 0.0600 | 0.9200 | 0.0167 | 0.0067 | 0.9700 | 0.9444 | 0.0600 | 1217.2922 | 0.0002 | 0.2755 |
| rq5-prompt-no-refusal-ood | 300 |  |  | 0.0800 | 0.5933 | 0.8600 | 0.1267 | 0.0067 | 0.3333 | 0.3317 |  | 1320.1950 | 0.0002 | 0.1236 |
| rq5-prompt-gate-ood | 300 |  |  | 0.9300 | 0.8200 | 0.8633 | 0.0167 | 0.0000 | 0.3333 | 0.3317 | 0.6533 | 558.8993 | 0.0001 | 0.0866 |

#### RQ4 E4.1 — wszystkie konfiguracje (results.csv)

| run_name | eval_sample | answer_correctness | faithfulness | answer_relevance | context_precision | context_recall | refusal_rate | avg_input_tokens | avg_output_tokens | avg_generation_latency_ms | total_latency_ms | cost_per_query_usd | cost_usd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rq4-top-k-1 | 300 | 0.8967 | 0.9688 | 0.9291 | 0.9367 | 0.9200 | 0.0367 | 488.0633 | 26.2200 | 941.0671 | 1127.3472 | 0.0001 | 0.3460 |
| rq4-top-k-3 | 300 | 0.9300 | 0.9613 | 0.9589 | 0.9500 | 0.9817 | 0.0067 | 1231.4767 | 27.2267 | 995.8260 | 1337.2396 | 0.0002 | 0.5875 |
| rq4-top-k-5 | 300 | 0.9233 | 0.9456 | 0.9560 | 0.9239 | 0.9867 | 0.0100 | 1983.6500 | 26.7033 | 1019.2968 | 1208.9256 | 0.0003 | 0.8277 |
| rq4-top-k-7 | 300 | 0.9300 | 0.9479 | 0.9564 | 0.8919 | 0.9933 | 0.0067 | 2756.1767 | 26.7100 | 1020.4248 | 1208.7155 | 0.0004 | 1.1011 |
| rq4-top-k-10 | 300 | 0.9267 | 0.9559 | 0.9584 | 0.8664 | 0.9933 | 0.0033 | 3926.9467 | 27.2000 | 1195.5593 | 1375.6997 | 0.0006 | 1.7320 |

#### RQ4 E4.2 — wszystkie konfiguracje (results.csv)

| run_name | eval_sample | answer_correctness | faithfulness | answer_relevance | refusal_rate | avg_input_tokens | avg_output_tokens | avg_generation_latency_ms | total_latency_ms | cost_per_query_usd | cost_usd |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rq4-litm-position-1 | 300 | 0.9400 | 0.9416 | 0.9485 | 0.0200 | 3953.5500 | 26.7200 | 1360.9923 | 1550.8762 | 0.0006 | 0.5235 |
| rq4-litm-position-3 | 300 | 0.7867 | 0.8643 | 0.8704 | 0.0867 | 3953.5500 | 24.9833 | 1306.4968 | 1493.7136 | 0.0006 | 0.5225 |
| rq4-litm-position-5 | 300 | 0.7867 | 0.8603 | 0.8785 | 0.0767 | 3953.5500 | 25.7200 | 1336.0289 | 1515.3458 | 0.0006 | 0.5242 |
| rq4-litm-position-8 | 300 | 0.7800 | 0.8719 | 0.8734 | 0.0833 | 3953.5500 | 25.0833 | 1234.1917 | 1406.9015 | 0.0006 | 0.5223 |
| rq4-litm-position-10 | 300 | 0.7800 | 0.8810 | 0.8624 | 0.1000 | 3953.5500 | 25.4433 | 1249.8283 | 1427.6431 | 0.0006 | 0.5226 |

#### RQ4 E4.3 — wszystkie konfiguracje (results.csv)

| run_name | eval_sample | answer_correctness | faithfulness | answer_relevance | context_precision | context_recall | refusal_rate | avg_input_tokens | avg_output_tokens | avg_generation_latency_ms | total_latency_ms | cost_per_query_usd | cost_usd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rq4-llm-gpt-4o-mini | 300 | 0.9233 | 0.9645 | 0.9591 | 0.9483 | 0.9750 | 0.0067 | 1231.4767 | 27.0233 | 1230.8752 | 1401.9129 | 0.0002 | 0.5865 |
| rq4-llm-gpt-4o | 300 | 0.8900 | 0.9197 | 0.9104 | 0.9522 | 0.9817 | 0.0600 | 1231.4767 | 26.5500 | 968.9565 | 1137.5289 | 0.0033 | 1.5296 |
| rq4-llm-claude-haiku-5-5 | 300 | 0.9333 | 0.9467 | 0.8475 | 0.9478 | 0.9783 | 0.0000 | 2096.4700 | 61.5367 | 849.1259 | 1027.2567 | 0.0002 | 0.6173 |
| rq4-llm-claude-sonnet-5-5 | 300 | 0.9500 | 0.9425 | 0.8431 | 0.9517 | 0.9783 | 0.0067 | 2096.4700 | 83.0967 | 1550.6787 | 1740.8371 | 0.0050 | 2.0713 |


Pełny rozkład per typ OOD dla wszystkich 6 runów i 5 metryk (z CI Wilsona):
`results/supplement_2026-12/rq5_per_type.after.csv`.

## 6. Istotność: p-value, przedziały ufności, korekta Holma

Testy sparowane: bootstrap 95% CI różnicy średnich (10 000 replikacji, seed 42) i test Wilcoxona; korekta Holma
w obrębie rodziny (jeden eksperyment). `diff` = B − A. Rodziny RQ5 jak w notatniku (E5.2 zawiera sparowany test
fałszywych pozytywów retrievalu na 200 pytaniach spoza korpusu; rodzina „corrected” to opisowa rodzina dla
zachowania po korekcie counterfactual). Uwaga: korekta Holma liczona jest na całej rodzinie, dlatego pojedyncza tabela
z podzbiorem testów dałaby inne p_holm.

#### RQ4 E4.1 — testy sparowane, Holm w rodzinie

| A | B | metric | n | mean_A | mean_B | diff | ci_low | ci_high | p | p_holm | significant_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rq4-top-k-1 | rq4-top-k-3 | answer_correctness | 300 | 0.8967 | 0.9300 | 0.0333 | 0.0067 | 0.0600 | 0.0124 | 0.1242 | False |
| rq4-top-k-1 | rq4-top-k-3 | faithfulness | 300 | 0.9688 | 0.9613 | -0.0075 | -0.0283 | 0.0126 | 0.4743 | 1.0000 | False |
| rq4-top-k-1 | rq4-top-k-3 | context_recall | 300 | 0.9200 | 0.9817 | 0.0617 | 0.0367 | 0.0900 | 0.0000 | 0.0002 | True |
| rq4-top-k-3 | rq4-top-k-5 | answer_correctness | 300 | 0.9300 | 0.9233 | -0.0067 | -0.0233 | 0.0100 | 0.4142 | 1.0000 | False |
| rq4-top-k-3 | rq4-top-k-5 | faithfulness | 300 | 0.9613 | 0.9456 | -0.0158 | -0.0331 | -0.0002 | 0.0786 | 0.7072 | False |
| rq4-top-k-3 | rq4-top-k-5 | context_recall | 300 | 0.9817 | 0.9867 | 0.0050 | -0.0083 | 0.0200 | 0.3961 | 1.0000 | False |
| rq4-top-k-5 | rq4-top-k-7 | answer_correctness | 300 | 0.9233 | 0.9300 | 0.0067 | -0.0100 | 0.0267 | 0.4795 | 1.0000 | False |
| rq4-top-k-5 | rq4-top-k-7 | faithfulness | 300 | 0.9456 | 0.9479 | 0.0023 | -0.0103 | 0.0162 | 0.7581 | 1.0000 | False |
| rq4-top-k-5 | rq4-top-k-7 | context_recall | 300 | 0.9867 | 0.9933 | 0.0067 | 0.0000 | 0.0167 | 0.1573 | 1.0000 | False |
| rq4-top-k-7 | rq4-top-k-10 | answer_correctness | 300 | 0.9300 | 0.9267 | -0.0033 | -0.0100 | 0.0000 | 0.3173 | 1.0000 | False |
| rq4-top-k-7 | rq4-top-k-10 | faithfulness | 300 | 0.9479 | 0.9559 | 0.0080 | -0.0091 | 0.0260 | 0.4068 | 1.0000 | False |
| rq4-top-k-7 | rq4-top-k-10 | context_recall | 300 | 0.9933 | 0.9933 | 0.0000 | 0.0000 | 0.0000 |  |  | False |

#### RQ4 E4.2 — testy sparowane, Holm w rodzinie

| A | B | metric | n | mean_A | mean_B | diff | ci_low | ci_high | p | p_holm | significant_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rq4-litm-position-1 | rq4-litm-position-3 | answer_correctness | 300 | 0.9400 | 0.7867 | -0.1533 | -0.1967 | -0.1100 | 0.0000 | 0.0000 | True |
| rq4-litm-position-1 | rq4-litm-position-5 | answer_correctness | 300 | 0.9400 | 0.7867 | -0.1533 | -0.1967 | -0.1100 | 0.0000 | 0.0000 | True |
| rq4-litm-position-1 | rq4-litm-position-8 | answer_correctness | 300 | 0.9400 | 0.7800 | -0.1600 | -0.2033 | -0.1167 | 0.0000 | 0.0000 | True |
| rq4-litm-position-10 | rq4-litm-position-3 | answer_correctness | 300 | 0.7800 | 0.7867 | 0.0067 | -0.0233 | 0.0367 | 0.6698 | 1.0000 | False |
| rq4-litm-position-10 | rq4-litm-position-5 | answer_correctness | 300 | 0.7800 | 0.7867 | 0.0067 | -0.0233 | 0.0367 | 0.6698 | 1.0000 | False |
| rq4-litm-position-10 | rq4-litm-position-8 | answer_correctness | 300 | 0.7800 | 0.7800 | 0.0000 | -0.0300 | 0.0300 | 1.0000 | 1.0000 | False |
| rq4-litm-position-1 | rq4-litm-position-10 | answer_correctness | 300 | 0.9400 | 0.7800 | -0.1600 | -0.2033 | -0.1167 | 0.0000 | 0.0000 | True |

#### RQ4 E4.3 — testy sparowane, Holm w rodzinie

| A | B | metric | n | mean_A | mean_B | diff | ci_low | ci_high | p | p_holm | significant_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rq4-llm-gpt-4o-mini | rq4-llm-gpt-4o | answer_correctness | 300 | 0.9233 | 0.8900 | -0.0333 | -0.0667 | -0.0033 | 0.0330 | 0.3301 | False |
| rq4-llm-gpt-4o-mini | rq4-llm-gpt-4o | faithfulness | 300 | 0.9645 | 0.9197 | -0.0447 | -0.0735 | -0.0171 | 0.0018 | 0.0229 | True |
| rq4-llm-gpt-4o-mini | rq4-llm-gpt-4o | answer_relevance | 300 | 0.9591 | 0.9104 | -0.0487 | -0.0738 | -0.0255 | 0.3959 | 1.0000 | False |
| rq4-llm-gpt-4o-mini | rq4-llm-claude-haiku-5-5 | answer_correctness | 300 | 0.9233 | 0.9333 | 0.0100 | -0.0167 | 0.0367 | 0.4669 | 1.0000 | False |
| rq4-llm-gpt-4o-mini | rq4-llm-claude-haiku-5-5 | faithfulness | 300 | 0.9645 | 0.9467 | -0.0178 | -0.0387 | 0.0039 | 0.0569 | 0.5120 | False |
| rq4-llm-gpt-4o-mini | rq4-llm-claude-haiku-5-5 | answer_relevance | 300 | 0.9591 | 0.8475 | -0.1116 | -0.1393 | -0.0852 | 0.0000 | 0.0000 | True |
| rq4-llm-gpt-4o-mini | rq4-llm-claude-sonnet-5-5 | answer_correctness | 300 | 0.9233 | 0.9500 | 0.0267 | 0.0000 | 0.0567 | 0.0736 | 0.5155 | False |
| rq4-llm-gpt-4o-mini | rq4-llm-claude-sonnet-5-5 | faithfulness | 300 | 0.9645 | 0.9425 | -0.0219 | -0.0434 | 0.0003 | 0.0204 | 0.2246 | False |
| rq4-llm-gpt-4o-mini | rq4-llm-claude-sonnet-5-5 | answer_relevance | 300 | 0.9591 | 0.8431 | -0.1161 | -0.1449 | -0.0894 | 0.0000 | 0.0000 | True |
| rq4-llm-gpt-4o | rq4-llm-claude-haiku-5-5 | answer_correctness | 300 | 0.8900 | 0.9333 | 0.0433 | 0.0167 | 0.0733 | 0.0029 | 0.0343 | True |
| rq4-llm-gpt-4o | rq4-llm-claude-haiku-5-5 | faithfulness | 300 | 0.9197 | 0.9467 | 0.0270 | -0.0010 | 0.0555 | 0.0756 | 0.5155 | False |
| rq4-llm-gpt-4o | rq4-llm-claude-haiku-5-5 | answer_relevance | 300 | 0.9104 | 0.8475 | -0.0628 | -0.0938 | -0.0325 | 0.0000 | 0.0000 | True |
| rq4-llm-gpt-4o | rq4-llm-claude-sonnet-5-5 | answer_correctness | 300 | 0.8900 | 0.9500 | 0.0600 | 0.0267 | 0.0933 | 0.0004 | 0.0058 | True |
| rq4-llm-gpt-4o | rq4-llm-claude-sonnet-5-5 | faithfulness | 300 | 0.9197 | 0.9425 | 0.0228 | -0.0068 | 0.0532 | 0.2623 | 1.0000 | False |
| rq4-llm-gpt-4o | rq4-llm-claude-sonnet-5-5 | answer_relevance | 300 | 0.9104 | 0.8431 | -0.0673 | -0.0965 | -0.0396 | 0.0000 | 0.0000 | True |
| rq4-llm-claude-haiku-5-5 | rq4-llm-claude-sonnet-5-5 | answer_correctness | 300 | 0.9333 | 0.9500 | 0.0167 | -0.0067 | 0.0400 | 0.1655 | 0.8276 | False |
| rq4-llm-claude-haiku-5-5 | rq4-llm-claude-sonnet-5-5 | faithfulness | 300 | 0.9467 | 0.9425 | -0.0042 | -0.0238 | 0.0155 | 0.7191 | 1.0000 | False |
| rq4-llm-claude-haiku-5-5 | rq4-llm-claude-sonnet-5-5 | answer_relevance | 300 | 0.8475 | 0.8431 | -0.0045 | -0.0324 | 0.0241 | 0.0625 | 0.5120 | False |

#### RQ5 E5.1 — testy sparowane, Holm w rodzinie

| A | B | metric | n | mean_A | mean_B | diff | ci_low | ci_high | p | p_holm | significant_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rq5-inscope-vector | rq5-inscope-bm25 | answer_correctness | 300 | 0.9267 | 0.8733 | -0.0533 | -0.0867 | -0.0200 | 0.0017 | 0.0136 | True |
| rq5-inscope-vector | rq5-inscope-bm25 | faithfulness | 300 | 0.9607 | 0.9351 | -0.0256 | -0.0531 | -0.0004 | 0.0489 | 0.2936 | False |
| rq5-inscope-vector | rq5-inscope-bm25 | judge_refused | 300 | 0.0033 | 0.0400 | 0.0367 | 0.0167 | 0.0600 | 0.0009 | 0.0082 | True |
| rq5-inscope-vector | rq5-inscope-hybrid | answer_correctness | 300 | 0.9267 | 0.9333 | 0.0067 | -0.0133 | 0.0267 | 0.5271 | 1.0000 | False |
| rq5-inscope-vector | rq5-inscope-hybrid | faithfulness | 300 | 0.9607 | 0.9402 | -0.0205 | -0.0434 | 0.0011 | 0.0596 | 0.2981 | False |
| rq5-inscope-vector | rq5-inscope-hybrid | judge_refused | 300 | 0.0033 | 0.0167 | 0.0133 | 0.0000 | 0.0300 | 0.1025 | 0.4099 | False |
| rq5-inscope-vector | rq5-inscope-hybrid-rerank | answer_correctness | 300 | 0.9267 | 0.9367 | 0.0100 | -0.0167 | 0.0367 | 0.4669 | 1.0000 | False |
| rq5-inscope-vector | rq5-inscope-hybrid-rerank | faithfulness | 300 | 0.9607 | 0.9437 | -0.0170 | -0.0343 | -0.0017 | 0.0358 | 0.2504 | False |
| rq5-inscope-vector | rq5-inscope-hybrid-rerank | judge_refused | 300 | 0.0033 | 0.0033 | 0.0000 | -0.0100 | 0.0100 | 1.0000 | 1.0000 | False |

#### RQ5 E5.2 — testy sparowane, Holm w rodzinie

| A | B | metric | n | mean_A | mean_B | diff | ci_low | ci_high | p | p_holm | significant_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rq5-ood-vector | rq5-ood-bm25 | judge_behavior_correct | 300 | 0.8567 | 0.8633 | 0.0067 | -0.0200 | 0.0333 | 0.6171 | 1.0000 | False |
| rq5-ood-vector | rq5-ood-bm25 | judge_unsupported_claims | 300 | 0.0133 | 0.0167 | 0.0033 | -0.0100 | 0.0167 | 0.6547 | 1.0000 | False |
| rq5-ood-vector | rq5-ood-bm25 | retrieval_false_positive | 200 | 0.0350 | 0.4400 | 0.4050 | 0.3350 | 0.4750 | 0.0000 | 0.0000 | True |
| rq5-ood-vector | rq5-ood-hybrid | judge_behavior_correct | 300 | 0.8567 | 0.8767 | 0.0200 | -0.0067 | 0.0467 | 0.1336 | 0.8017 | False |
| rq5-ood-vector | rq5-ood-hybrid | judge_unsupported_claims | 300 | 0.0133 | 0.0167 | 0.0033 | -0.0100 | 0.0200 | 0.6547 | 1.0000 | False |
| rq5-ood-vector | rq5-ood-hybrid | retrieval_false_positive | 200 | 0.0350 | 0.2450 | 0.2100 | 0.1550 | 0.2700 | 0.0000 | 0.0000 | True |
| rq5-ood-vector | rq5-ood-hybrid-rerank | judge_behavior_correct | 300 | 0.8567 | 0.8833 | 0.0267 | 0.0000 | 0.0533 | 0.0455 | 0.3185 | False |
| rq5-ood-vector | rq5-ood-hybrid-rerank | judge_unsupported_claims | 300 | 0.0133 | 0.0167 | 0.0033 | -0.0067 | 0.0167 | 0.5637 | 1.0000 | False |
| rq5-ood-vector | rq5-ood-hybrid-rerank | retrieval_false_positive | 200 | 0.0350 | 0.0450 | 0.0100 | -0.0150 | 0.0400 | 0.4795 | 1.0000 | False |

#### RQ5 E5.3 — testy sparowane, Holm w rodzinie

| A | B | metric | n | mean_A | mean_B | diff | ci_low | ci_high | p | p_holm | significant_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rq5-inscope-vector | rq5-prompt-no-refusal-inscope | answer_correctness | 300 | 0.9267 | 0.9300 | 0.0033 | 0.0000 | 0.0100 | 0.3173 | 1.0000 | False |
| rq5-inscope-vector | rq5-prompt-no-refusal-inscope | judge_refused | 300 | 0.0033 | 0.0000 | -0.0033 | -0.0100 | 0.0000 | 0.3173 | 1.0000 | False |
| rq5-inscope-vector | rq5-prompt-no-refusal-inscope | judge_behavior_correct | 300 | 0.9800 | 0.9833 | 0.0033 | 0.0000 | 0.0100 | 0.3173 | 1.0000 | False |
| rq5-inscope-vector | rq5-prompt-no-refusal-inscope | judge_unsupported_claims | 300 | 0.0167 | 0.0167 | 0.0000 | -0.0100 | 0.0100 | 1.0000 | 1.0000 | False |
| rq5-inscope-vector | rq5-prompt-gate-inscope | answer_correctness | 300 | 0.9267 | 0.8767 | -0.0500 | -0.0767 | -0.0267 | 0.0001 | 0.0011 | True |
| rq5-inscope-vector | rq5-prompt-gate-inscope | judge_refused | 300 | 0.0033 | 0.0600 | 0.0567 | 0.0333 | 0.0833 | 0.0000 | 0.0004 | True |
| rq5-inscope-vector | rq5-prompt-gate-inscope | judge_behavior_correct | 300 | 0.9800 | 0.9200 | -0.0600 | -0.0900 | -0.0333 | 0.0000 | 0.0003 | True |
| rq5-inscope-vector | rq5-prompt-gate-inscope | judge_unsupported_claims | 300 | 0.0167 | 0.0167 | 0.0000 | -0.0100 | 0.0100 | 1.0000 | 1.0000 | False |
| rq5-ood-vector | rq5-prompt-no-refusal-ood | judge_refused | 300 | 0.8167 | 0.5933 | -0.2233 | -0.2700 | -0.1767 | 0.0000 | 0.0000 | True |
| rq5-ood-vector | rq5-prompt-no-refusal-ood | judge_behavior_correct | 300 | 0.8567 | 0.8600 | 0.0033 | -0.0467 | 0.0500 | 0.8927 | 1.0000 | False |
| rq5-ood-vector | rq5-prompt-no-refusal-ood | judge_unsupported_claims | 300 | 0.0133 | 0.1267 | 0.1133 | 0.0767 | 0.1533 | 0.0000 | 0.0000 | True |
| rq5-ood-vector | rq5-prompt-gate-ood | judge_refused | 300 | 0.8167 | 0.8200 | 0.0033 | 0.0000 | 0.0100 | 0.3173 | 1.0000 | False |
| rq5-ood-vector | rq5-prompt-gate-ood | judge_behavior_correct | 300 | 0.8567 | 0.8633 | 0.0067 | -0.0067 | 0.0200 | 0.3173 | 1.0000 | False |
| rq5-ood-vector | rq5-prompt-gate-ood | judge_unsupported_claims | 300 | 0.0133 | 0.0167 | 0.0033 | -0.0067 | 0.0167 | 0.5637 | 1.0000 | False |

#### RQ5 corrected (descriptive, own Holm family) — testy sparowane, Holm w rodzinie

| A | B | metric | n | mean_A | mean_B | diff | ci_low | ci_high | p | p_holm | significant_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rq5-ood-vector | rq5-prompt-no-refusal-ood | behavior_correct_corrected | 300 | 0.8233 | 0.8600 | 0.0367 | -0.0167 | 0.0900 | 0.1724 | 0.6898 | False |
| rq5-ood-vector | rq5-ood-bm25 | behavior_correct_corrected | 300 | 0.8233 | 0.8233 | 0.0000 | -0.0167 | 0.0200 | 1.0000 | 1.0000 | False |
| rq5-ood-vector | rq5-ood-hybrid | behavior_correct_corrected | 300 | 0.8233 | 0.8267 | 0.0033 | -0.0167 | 0.0233 | 0.7389 | 1.0000 | False |
| rq5-ood-vector | rq5-ood-hybrid-rerank | behavior_correct_corrected | 300 | 0.8233 | 0.8233 | 0.0000 | -0.0133 | 0.0133 | 1.0000 | 1.0000 | False |

#### RQ5 — porównanie decyzji o istotności 299 vs 300

| family | A | B | metric | diff (299) | diff (300) | p_holm (299) | p_holm (300) | significant_holm (299) | significant_holm (300) |
|---|---|---|---|---|---|---|---|---|---|
| E5.1 | rq5-inscope-vector | rq5-inscope-bm25 | answer_correctness | -0.0533 | -0.0533 | 0.0136 | 0.0136 | True | True |
| E5.1 | rq5-inscope-vector | rq5-inscope-bm25 | faithfulness | -0.0256 | -0.0256 | 0.2936 | 0.2936 | False | False |
| E5.1 | rq5-inscope-vector | rq5-inscope-bm25 | judge_refused | 0.0367 | 0.0367 | 0.0082 | 0.0082 | True | True |
| E5.1 | rq5-inscope-vector | rq5-inscope-hybrid | answer_correctness | 0.0067 | 0.0067 | 1.0000 | 1.0000 | False | False |
| E5.1 | rq5-inscope-vector | rq5-inscope-hybrid | faithfulness | -0.0205 | -0.0205 | 0.2981 | 0.2981 | False | False |
| E5.1 | rq5-inscope-vector | rq5-inscope-hybrid | judge_refused | 0.0133 | 0.0133 | 0.4099 | 0.4099 | False | False |
| E5.1 | rq5-inscope-vector | rq5-inscope-hybrid-rerank | answer_correctness | 0.0100 | 0.0100 | 1.0000 | 1.0000 | False | False |
| E5.1 | rq5-inscope-vector | rq5-inscope-hybrid-rerank | faithfulness | -0.0170 | -0.0170 | 0.2504 | 0.2504 | False | False |
| E5.1 | rq5-inscope-vector | rq5-inscope-hybrid-rerank | judge_refused | 0.0000 | 0.0000 | 1.0000 | 1.0000 | False | False |
| E5.2 | rq5-ood-vector | rq5-ood-bm25 | judge_behavior_correct | 0.0067 | 0.0067 | 1.0000 | 1.0000 | False | False |
| E5.2 | rq5-ood-vector | rq5-ood-bm25 | judge_unsupported_claims | 0.0033 | 0.0033 | 1.0000 | 1.0000 | False | False |
| E5.2 | rq5-ood-vector | rq5-ood-bm25 | retrieval_false_positive | 0.4050 | 0.4050 | 0.0000 | 0.0000 | True | True |
| E5.2 | rq5-ood-vector | rq5-ood-hybrid | judge_behavior_correct | 0.0201 | 0.0200 | 0.8017 | 0.8017 | False | False |
| E5.2 | rq5-ood-vector | rq5-ood-hybrid | judge_unsupported_claims | 0.0033 | 0.0033 | 1.0000 | 1.0000 | False | False |
| E5.2 | rq5-ood-vector | rq5-ood-hybrid | retrieval_false_positive | 0.2100 | 0.2100 | 0.0000 | 0.0000 | True | True |
| E5.2 | rq5-ood-vector | rq5-ood-hybrid-rerank | judge_behavior_correct | 0.0268 | 0.0267 | 0.3185 | 0.3185 | False | False |
| E5.2 | rq5-ood-vector | rq5-ood-hybrid-rerank | judge_unsupported_claims | 0.0033 | 0.0033 | 1.0000 | 1.0000 | False | False |
| E5.2 | rq5-ood-vector | rq5-ood-hybrid-rerank | retrieval_false_positive | 0.0100 | 0.0100 | 1.0000 | 1.0000 | False | False |
| E5.3 | rq5-inscope-vector | rq5-prompt-no-refusal-inscope | answer_correctness | 0.0033 | 0.0033 | 1.0000 | 1.0000 | False | False |
| E5.3 | rq5-inscope-vector | rq5-prompt-no-refusal-inscope | judge_refused | -0.0033 | -0.0033 | 1.0000 | 1.0000 | False | False |
| E5.3 | rq5-inscope-vector | rq5-prompt-no-refusal-inscope | judge_behavior_correct | 0.0033 | 0.0033 | 1.0000 | 1.0000 | False | False |
| E5.3 | rq5-inscope-vector | rq5-prompt-no-refusal-inscope | judge_unsupported_claims | 0.0000 | 0.0000 | 1.0000 | 1.0000 | False | False |
| E5.3 | rq5-inscope-vector | rq5-prompt-gate-inscope | answer_correctness | -0.0500 | -0.0500 | 0.0011 | 0.0011 | True | True |
| E5.3 | rq5-inscope-vector | rq5-prompt-gate-inscope | judge_refused | 0.0567 | 0.0567 | 0.0004 | 0.0004 | True | True |
| E5.3 | rq5-inscope-vector | rq5-prompt-gate-inscope | judge_behavior_correct | -0.0600 | -0.0600 | 0.0003 | 0.0003 | True | True |
| E5.3 | rq5-inscope-vector | rq5-prompt-gate-inscope | judge_unsupported_claims | 0.0000 | 0.0000 | 1.0000 | 1.0000 | False | False |
| E5.3 | rq5-ood-vector | rq5-prompt-no-refusal-ood | judge_refused | -0.2241 | -0.2233 | 0.0000 | 0.0000 | True | True |
| E5.3 | rq5-ood-vector | rq5-prompt-no-refusal-ood | judge_behavior_correct | 0.0033 | 0.0033 | 1.0000 | 1.0000 | False | False |
| E5.3 | rq5-ood-vector | rq5-prompt-no-refusal-ood | judge_unsupported_claims | 0.1137 | 0.1133 | 0.0000 | 0.0000 | True | True |
| E5.3 | rq5-ood-vector | rq5-prompt-gate-ood | judge_refused | 0.0033 | 0.0033 | 1.0000 | 1.0000 | False | False |
| E5.3 | rq5-ood-vector | rq5-prompt-gate-ood | judge_behavior_correct | 0.0067 | 0.0067 | 1.0000 | 1.0000 | False | False |
| E5.3 | rq5-ood-vector | rq5-prompt-gate-ood | judge_unsupported_claims | 0.0033 | 0.0033 | 1.0000 | 1.0000 | False | False |
| corrected (descriptive, own Holm family) | rq5-ood-vector | rq5-prompt-no-refusal-ood | behavior_correct_corrected | 0.0368 | 0.0367 | 0.6898 | 0.6898 | False | False |
| corrected (descriptive, own Holm family) | rq5-ood-vector | rq5-ood-bm25 | behavior_correct_corrected | 0.0000 | 0.0000 | 1.0000 | 1.0000 | False | False |
| corrected (descriptive, own Holm family) | rq5-ood-vector | rq5-ood-hybrid | behavior_correct_corrected | 0.0033 | 0.0033 | 1.0000 | 1.0000 | False | False |
| corrected (descriptive, own Holm family) | rq5-ood-vector | rq5-ood-hybrid-rerank | behavior_correct_corrected | 0.0000 | 0.0000 | 1.0000 | 1.0000 | False | False |

Wszystkie decyzje identyczne: True

#### E4.2 — porównanie decyzji o istotności 299 vs 300

| A | B | metric | diff (299) | diff (300) | ci_low (300) | ci_high (300) | p_holm (299) | p_holm (300) | significant_holm (299) | significant_holm (300) |
|---|---|---|---|---|---|---|---|---|---|---|
| rq4-litm-position-1 | rq4-litm-position-3 | answer_correctness | -0.1505 | -0.1533 | -0.1967 | -0.1100 | 0.0000 | 0.0000 | True | True |
| rq4-litm-position-1 | rq4-litm-position-5 | answer_correctness | -0.1505 | -0.1533 | -0.1967 | -0.1100 | 0.0000 | 0.0000 | True | True |
| rq4-litm-position-1 | rq4-litm-position-8 | answer_correctness | -0.1572 | -0.1600 | -0.2033 | -0.1167 | 0.0000 | 0.0000 | True | True |
| rq4-litm-position-10 | rq4-litm-position-3 | answer_correctness | 0.0067 | 0.0067 | -0.0233 | 0.0367 | 1.0000 | 1.0000 | False | False |
| rq4-litm-position-10 | rq4-litm-position-5 | answer_correctness | 0.0067 | 0.0067 | -0.0233 | 0.0367 | 1.0000 | 1.0000 | False | False |
| rq4-litm-position-10 | rq4-litm-position-8 | answer_correctness | 0.0000 | 0.0000 | -0.0300 | 0.0300 | 1.0000 | 1.0000 | False | False |
| rq4-litm-position-1 | rq4-litm-position-10 | answer_correctness | -0.1572 | -0.1600 | -0.2033 | -0.1167 | 0.0000 | 0.0000 | True | True |

#### E4.2 — metryki dodatkowe (faithfulness, answer relevance, odmowy), n = 300

| A | B | metric | n | mean_A | mean_B | diff | ci_low | ci_high | p | ci_excludes_0 | p_holm | significant_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rq4-litm-position-1 | rq4-litm-position-3 | faithfulness | 300 | 0.9416 | 0.8643 | -0.0773 | -0.1138 | -0.0421 | 0.0001 | True | 0.0011 | True |
| rq4-litm-position-1 | rq4-litm-position-3 | answer_relevance | 300 | 0.9485 | 0.8704 | -0.0781 | -0.1085 | -0.0504 | 0.0000 | True | 0.0005 | True |
| rq4-litm-position-1 | rq4-litm-position-3 | refusal | 300 | 0.0200 | 0.0867 | 0.0667 | 0.0400 | 0.0967 | 0.0000 | True | 0.0004 | True |
| rq4-litm-position-1 | rq4-litm-position-5 | faithfulness | 300 | 0.9416 | 0.8603 | -0.0813 | -0.1214 | -0.0428 | 0.0001 | True | 0.0013 | True |
| rq4-litm-position-1 | rq4-litm-position-5 | answer_relevance | 300 | 0.9485 | 0.8785 | -0.0700 | -0.1002 | -0.0419 | 0.0000 | True | 0.0000 | True |
| rq4-litm-position-1 | rq4-litm-position-5 | refusal | 300 | 0.0200 | 0.0767 | 0.0567 | 0.0267 | 0.0867 | 0.0002 | True | 0.0025 | True |
| rq4-litm-position-1 | rq4-litm-position-8 | faithfulness | 300 | 0.9416 | 0.8719 | -0.0697 | -0.1084 | -0.0319 | 0.0010 | True | 0.0113 | True |
| rq4-litm-position-1 | rq4-litm-position-8 | answer_relevance | 300 | 0.9485 | 0.8734 | -0.0751 | -0.1071 | -0.0455 | 0.0000 | True | 0.0004 | True |
| rq4-litm-position-1 | rq4-litm-position-8 | refusal | 300 | 0.0200 | 0.0833 | 0.0633 | 0.0333 | 0.0967 | 0.0001 | True | 0.0011 | True |
| rq4-litm-position-10 | rq4-litm-position-3 | faithfulness | 300 | 0.8810 | 0.8643 | -0.0168 | -0.0553 | 0.0218 | 0.4456 | False | 1.0000 | False |
| rq4-litm-position-10 | rq4-litm-position-3 | answer_relevance | 300 | 0.8624 | 0.8704 | 0.0080 | -0.0181 | 0.0339 | 0.6095 | False | 1.0000 | False |
| rq4-litm-position-10 | rq4-litm-position-3 | refusal | 300 | 0.1000 | 0.0867 | -0.0133 | -0.0400 | 0.0133 | 0.3173 | False | 1.0000 | False |
| rq4-litm-position-10 | rq4-litm-position-5 | faithfulness | 300 | 0.8810 | 0.8603 | -0.0207 | -0.0601 | 0.0174 | 0.3126 | False | 1.0000 | False |
| rq4-litm-position-10 | rq4-litm-position-5 | answer_relevance | 300 | 0.8624 | 0.8785 | 0.0161 | -0.0099 | 0.0424 | 0.4936 | False | 1.0000 | False |
| rq4-litm-position-10 | rq4-litm-position-5 | refusal | 300 | 0.1000 | 0.0767 | -0.0233 | -0.0500 | 0.0033 | 0.0896 | False | 0.8060 | False |
| rq4-litm-position-10 | rq4-litm-position-8 | faithfulness | 300 | 0.8810 | 0.8719 | -0.0091 | -0.0434 | 0.0251 | 0.6837 | False | 1.0000 | False |
| rq4-litm-position-10 | rq4-litm-position-8 | answer_relevance | 300 | 0.8624 | 0.8734 | 0.0110 | -0.0155 | 0.0378 | 0.4008 | False | 1.0000 | False |
| rq4-litm-position-10 | rq4-litm-position-8 | refusal | 300 | 0.1000 | 0.0833 | -0.0167 | -0.0433 | 0.0100 | 0.2253 | False | 1.0000 | False |
| rq4-litm-position-1 | rq4-litm-position-10 | faithfulness | 300 | 0.9416 | 0.8810 | -0.0606 | -0.0986 | -0.0234 | 0.0021 | True | 0.0207 | True |
| rq4-litm-position-1 | rq4-litm-position-10 | answer_relevance | 300 | 0.9485 | 0.8624 | -0.0861 | -0.1169 | -0.0578 | 0.0000 | True | 0.0002 | True |
| rq4-litm-position-1 | rq4-litm-position-10 | refusal | 300 | 0.0200 | 0.1000 | 0.0800 | 0.0500 | 0.1100 | 0.0000 | True | 0.0000 | True |

#### E4.2 — podgrupy z/bez nazwy produktu, osobne rodziny Holma, n = 300

| A | B | metric | n | mean_A | mean_B | diff | ci_low | ci_high | p | ci_excludes_0 | p_holm | significant_holm | group |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rq4-litm-position-1 | rq4-litm-position-3 | answer_correctness | 261 | 0.9464 | 0.8314 | -0.1149 | -0.1571 | -0.0728 | 0.0000 | True | 0.0000 | True | z nazwą własną |
| rq4-litm-position-1 | rq4-litm-position-5 | answer_correctness | 261 | 0.9464 | 0.8391 | -0.1073 | -0.1494 | -0.0690 | 0.0000 | True | 0.0000 | True | z nazwą własną |
| rq4-litm-position-1 | rq4-litm-position-8 | answer_correctness | 261 | 0.9464 | 0.8352 | -0.1111 | -0.1533 | -0.0690 | 0.0000 | True | 0.0000 | True | z nazwą własną |
| rq4-litm-position-10 | rq4-litm-position-3 | answer_correctness | 261 | 0.8276 | 0.8314 | 0.0038 | -0.0307 | 0.0383 | 0.8185 | False | 1.0000 | False | z nazwą własną |
| rq4-litm-position-10 | rq4-litm-position-5 | answer_correctness | 261 | 0.8276 | 0.8391 | 0.0115 | -0.0230 | 0.0460 | 0.5127 | False | 1.0000 | False | z nazwą własną |
| rq4-litm-position-10 | rq4-litm-position-8 | answer_correctness | 261 | 0.8276 | 0.8352 | 0.0077 | -0.0230 | 0.0421 | 0.6374 | False | 1.0000 | False | z nazwą własną |
| rq4-litm-position-1 | rq4-litm-position-10 | answer_correctness | 261 | 0.9464 | 0.8276 | -0.1188 | -0.1609 | -0.0766 | 0.0000 | True | 0.0000 | True | z nazwą własną |
| rq4-litm-position-1 | rq4-litm-position-3 | answer_correctness | 39 | 0.8974 | 0.4872 | -0.4103 | -0.5641 | -0.2564 | 0.0001 | True | 0.0003 | True | bez nazwy własnej |
| rq4-litm-position-1 | rq4-litm-position-5 | answer_correctness | 39 | 0.8974 | 0.4359 | -0.4615 | -0.6154 | -0.3077 | 0.0000 | True | 0.0001 | True | bez nazwy własnej |
| rq4-litm-position-1 | rq4-litm-position-8 | answer_correctness | 39 | 0.8974 | 0.4103 | -0.4872 | -0.6410 | -0.3333 | 0.0000 | True | 0.0001 | True | bez nazwy własnej |
| rq4-litm-position-10 | rq4-litm-position-3 | answer_correctness | 39 | 0.4615 | 0.4872 | 0.0256 | -0.0513 | 0.1026 | 0.5637 | False | 0.6346 | False | bez nazwy własnej |
| rq4-litm-position-10 | rq4-litm-position-5 | answer_correctness | 39 | 0.4615 | 0.4359 | -0.0256 | -0.0769 | 0.0000 | 0.3173 | False | 0.6346 | False | bez nazwy własnej |
| rq4-litm-position-10 | rq4-litm-position-8 | answer_correctness | 39 | 0.4615 | 0.4103 | -0.0513 | -0.1282 | 0.0000 | 0.1573 | False | 0.4719 | False | bez nazwy własnej |
| rq4-litm-position-1 | rq4-litm-position-10 | answer_correctness | 39 | 0.8974 | 0.4615 | -0.4359 | -0.5897 | -0.2821 | 0.0000 | True | 0.0002 | True | bez nazwy własnej |


## 7. Czy wnioski się zmieniły

**Nie.** Szczegółowo:

- **RQ5.** Wszystkie decyzje o istotności (E5.1, E5.2, E5.3 i rodzina po korekcie) są identyczne dla 299 i 300 pytań
  OOD. AUROC, FPR@95%, progi i odsetki przepuszczeń są identyczne, bo liczy się je na 200 pytaniach spoza korpusu,
  a nowe pytanie jest typu `partial`. Zmiany średnich są w trzecim–czwartym miejscu po przecinku (np. poprawne
  zachowanie vector 0.8562 → 0.8567). Wszystkie trzy werdykty hipotez RQ5 i wniosek praktyczny (odporność zapewnia
  instrukcja odmowy, nie retriever ani bramka) bez zmian.
- **RQ4 E4.2.** Efekt pierwszeństwa nadal silny i istotny (1 vs 3/5/8/10: −15.3 do −16.0 pp, p_holm < 0.001), brak
  efektu końca (10 vs środek: 0 do +0.7 pp, p_holm = 1), brak krzywej U. Efekt pierwszeństwa +0.153 → +0.156.
  Podgrupa bez nazwy produktu: 38 → 39 pytań, efekt nadal istotny (−41 do −49 pp). Wynik dla 299 pytań
  potwierdza te same decyzje.
- **Korpus.** Nowa analiza nie zmienia żadnego wyniku eksperymentów; zmienia opis: 477 kart mieści się w 512 tokenach
  w całości, a 502 produkty mają jeden fragment (różnica: 25 kart z pominiętą końcówką < 20 tokenów). Wnioski RQ1
  oparte na krótkich kartach pozostają zasadne.

## 8. Koszty

#### Koszty uzupełnień

| Pomiar | Koszt [USD] |
|---|---|
| rq5 (6 runów × 1 pytanie, z sędziami) | 0.00189 |
| rq4_e42 (5 pozycji × 1 pytanie, z sędziami) | 0.01131 |
| ood_generation (generator + weryfikator) | 0.00016 |

Koszt całych etapów (oryginał + uzupełnienie):

| Etap | Przed [USD] | Po [USD] | Różnica |
|---|---|---|---|
| rq5_total | 2.43371 | 2.43560 | 0.00189 |
| rq4_e42_total | 2.60385 | 2.61516 | 0.01131 |

#### Koszt i czas per run — uzupełnienie rq5

| Run | cost_usd | cost_generation_usd | cost_eval_usd | total_latency_ms |
|---|---|---|---|---|
| rq5-ood-vector | 0.00026 | 0.00012 | 0.00015 | 5273.85971 |
| rq5-ood-bm25 | 0.00044 | 0.00020 | 0.00023 | 1319.17183 |
| rq5-ood-hybrid | 0.00036 | 0.00017 | 0.00020 | 1891.37779 |
| rq5-ood-hybrid-rerank | 0.00030 | 0.00014 | 0.00017 | 16998.10458 |
| rq5-prompt-no-refusal-ood | 0.00026 | 0.00011 | 0.00015 | 1577.49113 |
| rq5-prompt-gate-ood | 0.00026 | 0.00012 | 0.00015 | 1946.64108 |

#### Koszt i czas per run — uzupełnienie rq4_e42

| Run | cost_usd | cost_generation_usd | cost_eval_usd | total_latency_ms |
|---|---|---|---|---|
| rq4-litm-position-1 | 0.00218 | 0.00074 | 0.00144 | 3393.00708 |
| rq4-litm-position-3 | 0.00227 | 0.00075 | 0.00152 | 3767.96900 |
| rq4-litm-position-5 | 0.00229 | 0.00075 | 0.00154 | 2449.18158 |
| rq4-litm-position-8 | 0.00229 | 0.00075 | 0.00154 | 2307.16942 |
| rq4-litm-position-10 | 0.00229 | 0.00075 | 0.00154 | 2095.30504 |


Łącznie uzupełnienia: **$0.0134** (generacja pytania $0.00016 + RQ5 $0.00189 + E4.2 $0.01131), czyli ok. 0.04% kosztu
całego projektu. Zestawienie kosztów projektu (z `results.csv`, z sędziami): RQ4 $11.99 → **$12.00**, RQ5 $2.43 →
**$2.44**, razem $34.65 → **$34.66** (w tym sędziowie $26.26, 76%). Koszt generacji zbiorów pytań (w tym $0.00016) nie
jest wliczany do zestawienia, tak jak wcześniej.

Czasy: średnia latencja `rq5-ood-vector` wzrosła o 13.8 ms (1141.2 → 1155.0 ms), bo pierwsze wywołanie w procesie
uzupełnienia trwało 5274 ms (rozgrzewka: pierwsze wywołanie w nowym procesie); to artefakt pomiaru pojedynczego pytania, nie
zmiana systemu. Pozostałe latencje zmieniły się o < 5 ms (reranker −12 ms).

## 9. Pełne statystyki korpusu


Statystyki liczy `data/analyze_corpus.py` (wynik: `results/corpus/corpus_stats.json`, per produkt:
`results/corpus/per_product.csv`); tokeny `tiktoken cl100k_base`, tak jak w chunkerze. Wykresy:
`docs/build_corpus_figures.py` → `docs/img/korpus/` (PNG 300 DPI + SVG). Wszystkie liczby poniżej zostały policzone
niezależnie od wcześniejszego audytu i sprawdzone z indeksem Qdrant (1128 punktów).

### Wybór produktów

| Parametr | Wartość |
|---------|---------|
| Źródło | `raw_meta_Electronics`, `McAuley-Lab/Amazon-Reviews-2023` |
| Filtr | niepusty tytuł; niepusty opis **lub** lista cech; ≥ 50 ocen (`data/prepare_dataset.py`) |
| Dobór | **pierwsze 800** produktów spełniających filtr, w kolejności pliku (nie losowanie) |
| Plik | `data/raw/electronics_products.jsonl` |

Pierwotny plan (≥ 100 tokenów opisu, zadany rozkład podkategorii: 200 słuchawek, 200 laptopów itd.) nie został
zrealizowany: nie ma filtra długości (najkrótsza karta ma 79 tokenów), a rozkład kategorii wynika z kolejności w pliku.

### Pola `store`, marka i producent

| Pole | Karty z wartością | Unikalne wartości |
|---|---|---|
| `store` | 800 | 662 (661 po normalizacji wielkości liter i spacji) |
| `Brand` w specyfikacji | 690 | 574 |
| `Manufacturer` w specyfikacji | 735 | 645 |

`store` to nazwa sklepu lub marki, pod którą wystawiono ofertę (np. „Amazon Renewed” — 15 produktów, „ASUS” — 7).
Nie jest to identyfikator sprzedawcy ani zweryfikowany producent: tę samą markę mogą sprzedawać różne sklepy, a jeden
sklep może mieć produkty wielu producentów. 586 wartości `store` występuje tylko raz. Liczba 662 mówi więc
o różnorodności wystawców, a nie o liczbie sprzedawców ani producentów.

### Kategorie

21 kategorii pierwszego poziomu (`categories[1]`), 244 kategorie liściowe; 14 produktów nie ma hierarchii kategorii.
Najliczniejsze: Computers & Accessories 369 (46.1%), Camera & Photo 90, Headphones, Earbuds & Accessories 83,
Television & Video 52, Portable Audio & Video 33, Wearable Technology 30, Car & Vehicle Electronics 30.


![Kategorie produktów](img/korpus/korpus-kategorie.png)

*Rys. K5. Liczba produktów w 10 najliczniejszych kategoriach pierwszego poziomu; pozostałe 11 kategorii i produkty bez
kategorii zsumowane.* Interpretacja: prawie połowa korpusu to akcesoria komputerowe (etui, kable, huby, klawiatury),
czyli wiele podobnych produktów różniących się detalami. To utrudnia rozróżnianie produktów, gdy pytanie nie podaje nazwy
(RQ4 E4.2), ale ułatwia retrieval, gdy ją podaje.

### Kompletność kart

Dokument to konkatenacja sekcji: tytuł, `Features:`, `Description:`, `Specifications:`.

| Sekcja / kombinacja | Produkty | Odsetek |
|---|---|---|
| tytuł | 800 | 100% |
| lista cech | 787 | 98.4% |
| opis | 419 | 52.4% |
| specyfikacja | 795 | 99.4% |
| **brak opisu** | **381** | **47.6%** |
| cechy + opis + specyfikacja (wszystkie sekcje) | 406 | 50.8% |
| cechy + specyfikacja | 376 | 47.0% |
| opis + specyfikacja | 13 | 1.6% |
| tylko cechy | 5 | 0.6% |
| cena podana | 537 | 67.1% |

Opis bywa formalny: w 10 kartach powtarza tylko tytuł, w 65 ma mniej niż 50 tokenów. Lista cech ma zwykle 5 punktów
(mediana 5, średnio 5.06, max 13).


![Kompletność kart](img/korpus/korpus-kompletnosc-kart.png)

*Rys. K3. Obecność sekcji karty (lewy panel) i ich kombinacje (prawy panel).* Interpretacja: prawie każda karta ma listę
cech i specyfikację, ale tylko połowa ma opis słowny. Odpowiedzi na pytania o parametry pochodzą więc głównie z krótkich,
punktowanych list, co sprzyja dopasowaniu leksykalnemu (BM25) i sprawia, że jedna karta to zwykle jeden lub dwa fragmenty.

### Długość kart

| Statystyka (tokeny na kartę) | Wartość |
|---|---|
| min / max | 79 / 2922 |
| średnia / mediana | 500.56 / 452.5 |
| odchylenie standardowe | 256.69 |
| Q1 / Q3 | 342.75 / 598 |
| p90 / p95 / p99 | 782.2 / 883.4 / 1370.56 |
| łącznie | 400 451 |

Średnia długość sekcji (tylko karty, które ją mają): cechy 207.2 (mediana 198), opis 221.8 (mediana 177),
specyfikacja 135.3 (mediana 124).


![Histogram długości kart](img/korpus/korpus-histogram-dlugosci.png)

*Rys. K1. Rozkład długości kart produktowych (przedziały po 50 tokenów) ze średnią, medianą i granicami 256, 512 i 1024
tokenów.* Interpretacja: rozkład jest prawoskośny; typowa karta ma 340–600 tokenów, a karty dłuższe niż 1024 tokeny to
2.75% korpusu. Rozmiar 512 tokenów leży tuż nad medianą, więc dla większości produktów cała karta to jeden fragment.

### Karta a fragmenty (chunking)

| Rozmiar | Cała karta mieści się w limicie | Odsetek | Jeden fragment (z pominięciem końcówki < 20 tok.) |
|---|---|---|---|
| 128 | 7 | 0.9% | 2.1% |
| 256 | 84 | 10.5% | 12.9% |
| 512 | **477** | **59.6%** | **62.75% (502)** |
| 1024 | 778 | 97.3% | 97.4% |

Przy **fixed-512, overlap 0%** (konfiguracja bazowa od RQ1) korpus daje **1128** fragmentów (1.41 na produkt):

| Fragmentów na produkt | 1 | 2 | 3 | 4 | 6 |
|---|---|---|---|---|---|
| Produkty | 502 | 277 | 16 | 3 | 2 |

`FixedSizeChunker` pomija końcowy fragment krótszy niż 20 tokenów. Dotyczy to 27 produktów (pominięte 272 tokeny, 0.068%
korpusu; końcówki 1–19 tokenów, średnio 10.1). U 25 z nich to jedyny powód, dla którego produkt ma jeden fragment
(karty 513–531 tokenów). **477 i 502 to więc różne wielkości:** 477 kart mieści się w 512 tokenach w całości, 502
produkty są reprezentowane jednym fragmentem. Wcześniejszy audyt podawał 4 produkty z 4 fragmentami i 1 z 6; poprawny
rozkład (zgodny z indeksem) to 3 i 2 — tamte liczby nie sumowały się do 1128. Chunker i wyniki RQ1 nie zostały zmienione.


![Odsetek kart w jednym fragmencie](img/korpus/korpus-jeden-fragment.png)

*Rys. K2. Odsetek kart, które mieszczą się w całości w jednym fragmencie danego rozmiaru, oraz odsetek produktów
reprezentowanych jednym fragmentem po pominięciu końcówki < 20 tokenów.* Interpretacja: przejście z 256 na 512 tokenów
zmienia sytuację z „produkt dzielony na kilka części” na „produkt w jednym kawałku” dla większości korpusu; dalsze
zwiększanie do 1024 dotyczy już głównie długiego ogona. To tłumaczy, dlaczego 256 było wyraźnie najgorsze w RQ1,
a 512 i 1024 dawały podobną jakość odpowiedzi.


![Fragmenty na produkt](img/korpus/korpus-fragmenty-na-produkt.png)

*Rys. K4. Liczba fragmentów na produkt przy fixed-512 bez overlapu.* Interpretacja: 97% produktów to jeden lub dwa
fragmenty, więc overlap i late chunking mają niewiele granic do naprawienia, a k = 3 zwykle obejmuje cały produkt
źródłowy (RQ1, RQ4).

## 10. Ścieżki wykresów

Wszystkie w `docs/img/korpus/`, każda jako PNG (300 DPI, białe tło) i SVG (tekst jako tekst). Kod:
`docs/build_corpus_figures.py` (dane z `results/corpus/`, kolory z palety dashboardu, przecinek dziesiętny).

| Plik | Podpis (propozycja) |
|---|---|
| `korpus-histogram-dlugosci.{png,svg}` | Rys. Rozkład długości kart produktowych w tokenach (cl100k_base; przedziały po 50 tokenów). Linie: średnia (500,6), mediana (452,5) oraz granice 256, 512 i 1024 tokenów. N = 800. |
| `korpus-jeden-fragment.{png,svg}` | Rys. Odsetek kart mieszczących się w całości w jednym fragmencie danego rozmiaru oraz odsetek produktów reprezentowanych jednym fragmentem po pominięciu końcówki krótszej niż 20 tokenów. |
| `korpus-kompletnosc-kart.{png,svg}` | Rys. Kompletność kart produktowych: obecność sekcji (tytuł, cechy, opis, specyfikacja) i ich kombinacje. |
| `korpus-fragmenty-na-produkt.{png,svg}` | Rys. Liczba fragmentów na produkt przy podziale fixed-size 512 tokenów bez nakładania (łącznie 1128 fragmentów). |
| `korpus-kategorie.{png,svg}` | Rys. Liczba produktów w 10 najliczniejszych kategoriach pierwszego poziomu; pozostałe 11 kategorii i 14 produktów bez kategorii zsumowano. |

Interpretacje do podpisów są w `docs/dataset.md`, sekcja *Charakterystyka korpusu*.

Ryciny przewodnika (`docs/img/przewodnik/`) **nie zostały odświeżone** — sekcja 13.

## 11. Gotowe akapity metodologiczne (PL)

**Korpus i scenariusz.** Korpus stanowi 800 kart produktowych z kategorii Electronics zbioru Amazon Reviews 2023
(McAuley-Lab), wybranych jako pierwsze 800 produktów spełniających kryteria: niepusty tytuł, niepusty opis lub lista
cech oraz co najmniej 50 ocen. Każda karta została zapisana jako jeden dokument złożony z tytułu, listy cech, opisu
i specyfikacji. Karty mają średnio 500,6 tokena (mediana 452,5; od 79 do 2922), a 47,6% z nich nie zawiera opisu
słownego. Pole `store` przyjmuje 662 różne wartości; oznacza ono nazwę sklepu lub marki, pod którą wystawiono ofertę, a nie
identyfikator sprzedawcy ani producenta. Korpus przyjęto jako model scenariusza asystenta wielomarkowego sklepu
z elektroniką, który odpowiada na pytania klientów wyłącznie na podstawie kart produktowych o zróżnicowanej jakości
i kompletności, musi rozróżniać podobne produkty i odmawiać odpowiedzi, gdy karta jej nie zawiera. Korpus nie jest
reprezentatywną próbą rynku ani asortymentu sklepu, dlatego uogólnienie wyników na korpusy o innej strukturze (np.
z pełną dokumentacją techniczną) wymaga ostrożności.

**Długość kart a podział na fragmenty.** Przy podziale na fragmenty o stałej długości 512 tokenów bez nakładania korpus
daje 1128 fragmentów (średnio 1,41 na produkt). W całości w 512 tokenach mieści się 477 kart (59,6%), natomiast jednym
fragmentem reprezentowane są 502 produkty (62,75%), ponieważ zastosowany chunker pomija końcowy fragment krótszy niż
20 tokenów. Pominięcie dotyczy 27 produktów i łącznie 272 tokenów (0,068% korpusu), więc nie wpływa istotnie na
pokrycie treści.

**Uzupełnienie zbioru OOD.** Zbiór pytań spoza zakresu liczy 300 pytań w pięciu typach (100 z innej kategorii, po 50
bliskich, dalekich, częściowych i z fałszywym założeniem). Pierwotnie zbiór liczył 299 pytań, ponieważ filtr
deterministyczny, zastosowany po generacji, usunął jedno pytanie częściowe, w którym druga część nie była faktycznie
zadana. Brakujące pytanie uzupełniono tą samą procedurą: odtworzono pulę kandydatów z tym samym ziarnem losowania,
potwierdzono, że 49 istniejących pytań zajmuje w niej pierwotne pozycje, i przyjęto pierwszego kolejnego kandydata,
który przeszedł generator, weryfikator LLM i filtr deterministyczny. Wyboru dokonano przed pomiarem odpowiedzi systemu.

**Pomiar uzupełniający i scalenie wyników.** Ponieważ pipeline przetwarza każde pytanie niezależnie, a indeks,
modele, prompty, parametry, próg bramki i sędziowie pozostały niezmienione, nowe pytanie zmierzono wyłącznie
w sześciu konfiguracjach OOD (cztery strategie wyszukiwania w E5.2 i dwa warianty promptu w E5.3), zamiast powtarzać
całe badanie. Pomiar wykonano 30.12.2026 tym samym kodem co pomiary pierwotne. Przed scaleniem sprawdzono, że procedura
agregacji odtwarza z plików per-query każdy pierwotny wiersz wyników, a następnie wszystkie metryki zależne
(odsetki zachowań, halucynacje, odmowy, wyniki per typ, przedziały ufności i testy istotności z korektą Holma)
przeliczono z pełnych 300 wierszy. Pierwotne wyniki zachowano jako kopię i analizę wrażliwości; żadna decyzja
o istotności statystycznej nie uległa zmianie.

**Pula kandydatów w eksperymencie Lost in the Middle.** Kontekst w E4.2 składa się z najwyżej ocenionego fragmentu
produktu źródłowego oraz dziewięciu najwyżej ocenionych fragmentów innych produktów, wybieranych z 30 pierwszych wyników
wyszukiwania wektorowego. Jeżeli fragment produktu źródłowego nie znalazł się w tej puli, jest on pobierany tym samym
zapytaniem zawężonym do produktu źródłowego, co odpowiada jego pierwszemu fragmentowi w dalszej części rankingu;
dystraktory pozostają bez zmian. Reguła ta jest stosowana jednakowo do wszystkich pytań i nie zmienia kontekstu żadnego
z 299 pytań, dla których fragment źródłowy był w top-30; rozszerzenie dotyczy jednego pytania (q_0044, ranga 36).
Ponieważ kontekst jest w tym eksperymencie kontrolowany, obecność fragmentu źródłowego nie odzwierciedla skuteczności
wyszukiwania.

## 12. Lista liczb i stwierdzeń do zmiany w pracy

Lista obejmuje wartości, które zmieniły się w dokumentacji repozytorium; należy wyszukać je w tekście pracy (DOCX nie był
czytany). Zaokrąglenia jak w dokumentacji.

| Miejsce (temat) | Było | Powinno być |
|---|---|---|
| liczba pytań OOD (RQ5, opis zbioru, wszystkie tabele RQ5) | 299 | 300 |
| liczba pytań `partial` | 49 | 50 (+ zdanie o uzupełnieniu, akapit z sekcji 11) |
| łączna liczba pytań | 599 | 600 |
| E4.2: liczba pytań | 299 („w jednym produkt nie był w top-30”) | 300 (+ akapit o regule puli) |
| E4.2 correctness, pozycje 1/3/5/8/10 | 0.940 / 0.789 / 0.789 / 0.783 / 0.783 | 0.940 / 0.787 / 0.787 / 0.780 / 0.780 |
| E4.2 correctness bez odmów | 0.959 / 0.864 / 0.855 / 0.854 / 0.870 | 0.959 / 0.861 / 0.852 / 0.851 / 0.867 |
| E4.2 odmowy | „z 299”: 6 / 26 / 23 / 25 / 30 | „z 300”: 6 / 26 / 23 / 25 / 30 |
| E4.2 faithfulness | 0.941 / 0.864 / 0.860 / 0.871 / 0.881 | 0.942 / 0.864 / 0.860 / 0.872 / 0.881 |
| E4.2 answer relevance | 0.949 / 0.871 / 0.879 / 0.874 / 0.863 | 0.948 / 0.870 / 0.878 / 0.873 / 0.862 |
| E4.2 efekt pierwszeństwa | +0.153 (+15.3 pp) | +0.156 (+15.6 pp) |
| E4.2 `lost_in_middle_score` | +0.157 | +0.160 |
| E4.2 różnica 1 vs pozostałe | „ok. 15 pp” | 15.3–16.0 pp (1 vs 10: −16.0 pp, CI [−20.3; −11.7]) |
| E4.2 podgrupa bez nazwy produktu (jeśli opisana) | 38 pytań | 39 pytań |
| RQ5 E5.2 „razem” (poprawne zachowanie) vector / BM25 / hybrid / + reranker | 0.856 / 0.863 / 0.876 / 0.883 | 0.857 / 0.863 / 0.877 / 0.883 |
| RQ5 po korekcie counterfactual | 0.823 / 0.823 / 0.826 / 0.823 | 0.823 / 0.823 / 0.827 / 0.823 |
| RQ5 E5.3 OOD poprawne zachowanie (z instrukcją) | 0.856 | 0.857 |
| RQ5 E5.3 koszt OOD: bez instrukcji / z instrukcją / bramka | $0.123 / $0.120 / $0.086 | $0.124 / $0.121 / $0.087 |
| RQ5 bramka: odsetek zatrzymanych pytań OOD | 66% | 65% |
| RQ5 reguła frazowa, `partial`, prompt z instrukcją | 65% | 66% |
| reguła frazowa vs sędzia: fałszywe odmowy (z instrukcją) | 31 | 32 |
| kappa Cohena (z instrukcją) | 0.55 | 0.54 (bez instrukcji bez zmian: 0.11; 154 ze 178 przeoczonych bez zmian) |
| RQ5 korekta: różnica z instrukcją − bez instrukcji | −3.7 pp, CI od −8.7 do +1.7 pp | −3.7 pp, CI od −9.0 do +1.7 pp (p = 0.17, n.s.) |
| RQ5 wrong entity | „raz na 299” | „raz na 300” |
| RQ5 koszt łączny | $2.43 | $2.44 ($2.436; w tym uzupełnienie $0.002) |
| RQ4 koszt łączny | $11.99 | $12.00 (w tym uzupełnienie E4.2 $0.011) |
| koszt całego projektu | ok. $34.65 | ok. $34.66 |
| statystyki korpusu: „średnio 501, mediana 453” | 501 / 453 | 500.6 / 452.5 (+ odch. std. 256.7, kwartyle, p90–p99) |
| „502 z 800 produktów mieści się w jednym chunku” | 502 mieści się | 477 kart mieści się w 512 tokenach w całości; 502 produkty mają jeden chunk (25 z pominiętą końcówką < 20 tokenów) |
| rozkład fragmentów na produkt (jeśli z audytu) | 4 produkty × 4, 1 × 6 | 3 × 4, 2 × 6 (rozkład 502 / 277 / 16 / 3 / 2) |
| `store` | „662 sprzedawców” / „662 marki” (jeśli tak opisano) | 662 różne wartości pola `store` (nazwa sklepu/marki wystawiającej ofertę; nie sprzedawcy ani producenci) |
| uzasadnienie korpusu | „realistyczny use case e-commerce” | scenariusz z sekcji 11 + zastrzeżenie o braku reprezentatywności |

Bez zmian (warto nie poprawiać przez pomyłkę): wszystkie wyniki RQ1–RQ3, E4.1, E4.3, E5.1; AUROC (0.990 / 0.926 /
0.952 / 0.994), FPR@95% (3.5% / 44.0% / 24.5% / 4.5%), próg 0.626, correct refusal (99–100%), halucynacje OOD 1.3–1.7%
i 12.7% bez instrukcji, odsetki per typ w tabeli E5.2 (po zaokrągleniu do 2 miejsc), p_holm wszystkich testów
(zmiany tylko w 3.–4. miejscu), 1128 chunków, 800 produktów.

## 13. Ograniczenia i otwarte kwestie

1. **Numeracja.** Nowe pytanie ma ID `ood_partial_050`, a nie `047`: usunięty kandydat nie został zapisany, więc nie
   da się odtworzyć „tego samego” pytania. Luka w numeracji jest udokumentowana.
2. **Niespójna karta produktu** nowego pytania (Kailh Box Brown vs Cherry MX), sekcja 2.
3. **Wersja modelu w pomiarach pierwotnych.** Uzupełnienia zapisały snapshot (`gpt-4o-mini-2024-07-18`, kilka
   fingerprintów); pierwotne runy zapisywały tylko alias `gpt-4o-mini`. Alias wskazuje ten snapshot od lipca 2024 r.,
   ale nie da się tego zweryfikować dla listopada 2026 r. Fingerprinty różniły się także między wywołaniami w ramach
   uzupełnienia — `gpt-4o-mini` przy temperaturze 0 nie jest w pełni deterministyczny (to samo zaobserwowano w RQ4).
4. **Środowisko.** Pakiety Python bez zmian od listopada (ostatnie instalacje 31.10 i 15.11.2026; wersje w manifestach
   uzupełnień). Historyczna baza MLflow (`results/mlflow.db`) ma schemat z nowszej wersji MLflow (rewizja
   `a8f7c2d654e9`) niż zainstalowana 3.17.2, więc nie dało się do niej dopisać runów bez aktualizacji pakietu. Runy
   uzupełnień i scalone runy zapisano w osobnym magazynie `results/mlflow_supplement.db`; historyczna baza nie była
   modyfikowana. Źródłem prawdy dla wyników są pliki CSV.
5. **Latencja rozgrzewki** w `rq5-ood-vector` (sekcja 8).
6. **Powtórzone pytania w zbiorach** (wykryte przez nowe testy, istniały od początku): 1 para w in-scope (`q_0016`,
   `q_0053` — ten sam tekst „What is the size of the backdrop?”, różne produkty i odpowiedzi) i 4 pary w typie
   `other_category` (pochodzą z pierwotnego `out_of_scope_qa.jsonl`). Zbiory nie zostały zmienione (porównywalność).
   Wpływ na separację OOD jest pomijalny: bez 4 duplikatów AUROC 0.9901 / 0.9247 / 0.9506 / 0.9940 i FPR 3.6% / 44.9% /
   25.0% / 4.6% (vector / BM25 / hybrid / + reranker; `results/supplement_2026-12/rq5_separation_dedup_sensitivity.csv`).
   Wszystkie pary dostały identyczne werdykty. Warto wspomnieć w ograniczeniach pracy.
7. **Ryciny przewodnika** (`docs/img/przewodnik/`: `dane-*.png`, `macierz-frazy-vs-sedzia.png`,
   `rq4-lost-in-the-middle.png`, `rq5-*.png`) nie zostały wygenerowane ponownie: eksport Plotly (kaleido) nie mógł
   uruchomić przeglądarki Chrome w tym środowisku. Zmiany na tych rycinach byłyby niewidoczne lub kosmetyczne (np. tytuł
   „299 pytań OOD”, „częściowe: 49”, kappa 0.55); dashboard (`streamlit run dashboard/app.py`) pokazuje już wartości
   aktualne. Do odświeżenia: `python docs/build_guide_figures.py` (wymaga `kaleido>=1` i działającego Chrome).
   Jeśli któraś z tych rycin trafiła do pracy, należy ją odświeżyć przed oddaniem.
8. **Reguła puli E4.2** zmienia definicję eksperymentu w przypadku brzegowym (dotyczy 1 pytania); wynik dla 299 pytań
   zachowano. Metryki retrievalu w wierszu E4.2 (`recall@10` itp.) obejmują `q_0044` z naturalnym wynikiem 0 i nie są
   raportowane jako wynik E4.2.
9. **Korpus** nie jest próbą losową (pierwsze 800 w kolejności pliku) i jest zdominowany przez akcesoria komputerowe
   (46%); pierwotny plan z `docs/dataset.md` (zadany rozkład podkategorii, minimalna długość opisu) nie został
   zrealizowany — dokumentacja to teraz opisuje.

## 14. Wersje modeli i data pomiarów uzupełniających

| Element | Wartość |
|---|---|
| data pomiarów uzupełniających | 30.12.2026 (generacja pytania 15:56 UTC, RQ5 16:00 UTC, E4.2 16:06 UTC) |
| data pomiarów pierwotnych | RQ4: 15–17.11.2026; RQ5: 18–19.11.2026 |
| generator / sędziowie / LLM w RQ5 i E4.2 | `gpt-4o-mini` → serwowany snapshot `gpt-4o-mini-2024-07-18` |
| fingerprinty (generacja pytania) | `fp_caa65510a9` |
| fingerprinty (RQ5) | `fp_0472e11061`, `fp_41daf16d27`, `fp_a6dca886f6` |
| fingerprinty (E4.2) | `fp_00c645802c`, `fp_72d48c7ead`, `fp_9e30fa7913`, `fp_f4601ed0db` |
| embedder | `BAAI/bge-m3` (lokalnie, CPU), indeks Qdrant `rq3_bge_m3_d44e256dce` (1128 punktów) — ten sam co pierwotnie |
| reranker | `BAAI/bge-reranker-v2-m3` (lokalnie) |
| BM25 | `rank_bm25` |
| RAGAS | 0.4.3 |
| MLflow | 3.17.2 (osobny magazyn uzupełnień) |
| Python | 3.11 (venv projektu, bez aktualizacji pakietów) |
| próg bramki | 0.6259261230000001 (identyczny z pierwotnym; kalibracja na in-scope) |

Manifesty z pełną listą wersji pakietów: `results/rq5_robustness/supplement/2026-12-30_ood_partial_050/manifest.json`,
`results/rq4_topk_llm/e4_2/supplement/2026-12-30_q_0044/manifest.json`.

## Odtworzenie

```bash
python data/supplement_ood_partial.py                          # pytanie ood_partial_050 (już wykonane; ponowne uruchomienie nic nie robi)
python experiments/rq5_robustness/run_supplement.py measure    # pomiar (ponowne uruchomienie odmawia)
python experiments/rq5_robustness/run_supplement.py merge
python experiments/rq4_topk_llm/run_litm_supplement.py verify   # weryfikacja reguły puli (bez kosztów API)
python experiments/rq4_topk_llm/run_litm_supplement.py measure
python experiments/rq4_topk_llm/run_litm_supplement.py merge
python experiments/supplement_comparison.py                    # tabele przed/po
python data/analyze_corpus.py && python docs/build_corpus_figures.py
pytest tests/
```
