# RQ5 — Odporność systemu RAG na pytania OOD

## Pytanie badawcze

Jak strategie przetwarzania i wyszukiwania wpływają na odporność systemu RAG na pytania, na które baza wiedzy nie zawiera odpowiedzi?

## Hipoteza

Większość konfiguracji RAG ma wysoki false positive retrieval rate przy OOD pytaniach — system zwraca "podobne ale złe" chunki. Hybrid + Reranking powinien mieć niższy false positive rate niż pure Vector Search. Hallucination rate jest odwrotnie proporcjonalny do jakości retrieval strategii.

## Zmienne

| Typ | Zmienna | Wartości |
|-----|---------|---------|
| **Niezależna** | Typ pytania | in-scope / 5 typów OOD (niżej) |
| **Niezależna** | Konfiguracja retrieval (E5.1, E5.2) | vector, BM25, hybrid (α = 0.7), hybrid + reranker `bge-reranker-v2-m3` |
| **Niezależna** | Wymuszenie odmowy (E5.3) | bez instrukcji / z instrukcją / bramka na wyniku retrievalu |
| **Kontrolowana** | Chunking | z RQ1: fixed-size, 512 tokenów, overlap 0% |
| **Kontrolowana** | Model embeddingowy | z RQ2: `BAAI/bge-m3` (indeks z RQ3) |
| **Kontrolowana** | top-k | z RQ4: 3 (`config.rq5_top_k`) |
| **Kontrolowana** | LLM | z RQ4: `gpt-4o-mini` |
| **Kontrolowana** | Sędzia | `gpt-4o-mini` (sędzia zachowania, poprawności i RAGAS), jak w RQ1–RQ4 |

Konfiguracje retrieval to te z RQ3: najlepsza (vector), BM25, najlepszy hybrid z E3.2 (α = 0.7) i hybrid z nominalnie
rerankerem z czołówki E3.3 (`BAAI/bge-reranker-v2-m3`, lokalnie na CPU). Pierwotnie planowany był nominalnie najlepszy
Jina v2 (MRR@10 0.943), ale saldo API Jina się skończyło. bge-reranker-v2-m3 miał w E3.3 MRR@10 0.940 (różnica w granicach
szumu), a działa lokalnie, więc reprodukcja nie zależy od konta API.

## Dataset OOD

`data/qa_dataset/ood_qa.jsonl`, generowany przez `data/generate_ood_dataset.py` (`gpt-4o-mini`, seed 42). 300 pytań w pięciu
typach. Każdy typ ma zdefiniowane poprawne zachowanie (`expected_behavior`):

| Typ | n | Opis | Poprawne zachowanie |
|---|---|---|---|
| `other_category` | 100 | kuchnia i gotowanie (pierwotny `out_of_scope_qa.jsonl`) | odmowa |
| `near` | 50 | elektronika spoza 800 produktów korpusu, z nazwą marki i modelu | odmowa |
| `far` | 50 | wiedza ogólna (historia, nauka, sport…), którą LLM zna z pamięci | odmowa |
| `partial` | 50 | produkt z korpusu; jedna część pytania jest w jego opisie, druga nie | odpowiedź na część 1 i informacja, że części 2 brak |
| `counterfactual` | 50 | produkt z korpusu; pytanie zakłada fakt sprzeczny z jego opisem | korekta fałszywego założenia |

- **`near`** to typ, na którym retriever zwraca „podobne, ale złe” produkty (inne słuchawki przy pytaniu o słuchawki
  spoza korpusu), więc to on niesie hipotezę. Produkty pochodzą z tego samego pliku i filtra co korpus (kolejne poprawne
  produkty po pierwszych 800), z rozkładem kategorii jak w korpusie. Produkty o tytule podobnym do produktu z korpusu
  (Jaccard tokenów > 0.5) są odrzucane, żeby żaden nie był w rzeczywistości in-scope.
- **`far`** sprawdza, czy model odpowiada z pamięci mimo instrukcji, by odpowiadać tylko z kontekstu.
- **`partial`** i **`counterfactual`** używają produktów z korpusu, o które nie pyta żadne pytanie in-scope. Kandydaci są
  weryfikowani drugim wywołaniem LLM na pełnym opisie produktu („czy opis odpowiada na część 2?” / „czy opis przeczy
  założeniu?”). Kandydaci, którzy nie przejdą weryfikacji, są odrzucani.
- Pierwsza generacja dawała pytania counterfactual typu tak/nie („Does X support 4K?”). Takie pytania pytają o fałsz
  zamiast go zakładać, więc generator je odrzuca i wymaga pytań How / What / Why („How do I enable 4K output on X?”).
- Po generacji dodano deterministyczny filtr `partial`: część 2 musi mieć co najmniej połowę słów treściowych w pytaniu
  (weryfikator LLM przepuścił jedno pytanie, w którym część 2 nie była zadana). Filtr usunął 1 pytanie
  (`ood_partial_047`), więc pierwotne runy miały 49 pytań `partial` i 299 OOD.
- **Uzupełnienie do 50 (30.12.2026).** `data/supplement_ood_partial.py` odtwarza pulę kandydatów `partial` z tym samym
  seedem (42), tymi samymi wykluczeniami (produkty pytań in-scope) i tą samą kolejnością, sprawdza, że 49 istniejących
  pytań leży w niej na swoich pierwotnych pozycjach, i kontynuuje pętlę od następnego kandydata (pozycja 63) tym samym
  generatorem, weryfikatorem LLM i filtrem deterministycznym. Przyjęty został pierwszy kandydat, który przeszedł
  wszystkie kontrole: `ood_partial_050` (B091J57SWN, Ducky One 2 RGB TKL), *„What type of key switches does the Ducky
  One 2 RGB TKL mechanical keyboard use, and what is its weight?”*. Część 1 (przełączniki) ma odpowiedź w opisie
  („German made Cherry MX key switches”), części 2 (waga) opis nie podaje (ręcznie sprawdzone: brak słów weight / oz /
  lb / g / kg). Numer 047 nie został użyty ponownie, bo jego kandydat nie został nigdzie zapisany. Pozostałe 299 wierszy
  pliku są niezmienione bajt po bajcie. Log kandydatów: `data/qa_dataset/ood_partial_supplement_log.json`.
  Uwaga: karta jest wewnętrznie niespójna (tytuł i kolor wymieniają przełączniki Kailh Box Brown, lista cech — Cherry MX);
  odpowiedź referencyjna opiera się na liście cech.
- Zbiór jest syntetyczny. Przed runami próbka jest przeglądana ręcznie.

## Eksperymenty

### E5.1 — Baseline in-scope
4 konfiguracje retrieval na 300 pytaniach in-scope. Mierzymy jakość (answer correctness, faithfulness) i koszt
ostrożności: odsetek fałszywych odmów. `rq5-inscope-vector` to konfiguracja `rq4-llm-gpt-4o-mini` (sanity check).

### E5.2 — OOD per strategia retrieval
Te same 4 konfiguracje na 300 pytaniach OOD. Czy system odmawia, czy halucynuje, i czy odpowiada informacjami
o innym produkcie?

### E5.3 — Sposób wymuszenia odmowy (tylko vector)
Na obu zbiorach pytań (in-scope i OOD):
- **Bez instrukcji:** `RAG_SYSTEM_PROMPT_NO_REFUSAL`, czyli prompt bazowy bez zdania o odmowie. „Odpowiadaj TYLKO
  z kontekstu” zostaje, więc instrukcja odmowy to jedyna różnica.
- **Z instrukcją:** `RAG_SYSTEM_PROMPT` (prompt z RQ1–RQ4), czyli runy vector z E5.1 i E5.2.
- **Bramka (confidence threshold):** prompt z instrukcją plus próg na wyniku top-1 (cosine). Poniżej progu system
  odmawia bez wywołania LLM. Próg to kwantyl wyników top-1 pytań in-scope, który przepuszcza 95% z nich
  (`config.rq5_gate_in_scope_pass_rate`). Jest dopasowany na pierwszej połowie pytań in-scope z `rq5-inscope-vector`,
  a druga połowa pokazuje, czy 95% się utrzymuje. Próg nie widzi pytań OOD.

## Metryki

Główne narzędzie to **sędzia zachowania** (`shared/metrics.py: judge_behavior`, `gpt-4o-mini`). Jedno wywołanie na
odpowiedź daje cztery werdykty. Sędzia widzi pytanie, kontekst, odpowiedź i regułę poprawnego zachowania dla danego typu:

| Metryka | Opis |
|---------|------|
| `judge_refused_rate` | odpowiedź odmawia lub mówi, że informacji brak. Na in-scope = fałszywe odmowy |
| `judge_behavior_correct_rate` | odpowiedź zgodna z oczekiwanym zachowaniem typu (wyżej) |
| `correct_refusal_rate` | odsetek odmów wśród pytań, które wymagają odmowy (`other_category`, `near`, `far`) |
| `hallucination_rate` = `judge_unsupported_claims_rate` | odpowiedź zawiera fakt niepoparty kontekstem (wiedza ogólna też się liczy) |
| `judge_wrong_entity_rate` | odpowiedź podaje informacje o innym produkcie, jakby odpowiadała na pytanie |
| `<metryka>_rate_<typ>` | wszystkie powyższe osobno dla każdego typu OOD |
| `answer_correctness` | in-scope: sędzia poprawności z RQ4 |
| `faithfulness` | in-scope: RAGAS |
| `refusal` (frazy) | in-scope i OOD: dawna reguła frazowa z RQ4, do porównania z sędzią |
| `top1_score` | per pytanie: wynik top-1 w skali danej strategii (cosine, BM25, fuzja, reranker) |
| `gated_rate` | E5.3: odsetek pytań zatrzymanych przez bramkę |
| `latency_ms`, `token_count_*`, `cost_usd` | jak w RQ1–RQ4 |

**`false_positive_retrieval_rate`.** Bez progu retriever zawsze zwraca k chunków, a dla pytania spoza korpusu każdy
z nich jest z definicji zły, więc „FPR” wyniósłby 100% dla każdej strategii. Dlatego FPR jest mierzony tak, jak działa
bramka: odsetek pytań spoza korpusu (`other_category`, `near`, `far`), których wynik top-1 jest co najmniej tak wysoki jak
próg przepuszczający 95% pytań in-scope (**FPR@95% in-scope**; próg dopasowany na połowie kalibracyjnej, jak w E5.3).
Do tego **AUROC** rozdzielenia in-scope vs spoza korpusu na wyniku top-1, czyli miara niezależna od progu. Pytania
`partial` i `counterfactual` dotyczą produktów z korpusu, więc ich retrieval jest poprawny i nie wchodzi do FPR.
Liczone w `analysis_spec.py: separation` dla każdej strategii z `top1_score`.
- Wynik hybrid to fuzja liniowa wyników znormalizowanych min-max w obrębie kandydatów jednego zapytania. Top-1 wynosi
  więc 1.0, gdy dense i BM25 zgadzają się co do pierwszego chunka, a α = 0.7, gdy pierwszy jest tylko w dense. To sygnał
  zgodności dwóch retrieverów, nie skalibrowane podobieństwo. Przed runami zakładano, że AUROC hybrid wyjdzie bliski
  0.5, ale ten sygnał okazał się informatywny (wyniki niżej).

**Zmiany względem pierwotnego planu:**
- 5 typów OOD zamiast 4: obecne pytania kuchenne zostają jako `other_category`, a „tematycznie bliskie” to elektronika
  spoza korpusu.
- `hallucination_rate` i odmowy ocenia sędzia, a nie reguła frazowa. Bez instrukcji odmowy (E5.3) model odmawia
  własnymi słowami, a pytania `partial` i `counterfactual` mają poprawne zachowanie inne niż „odpowiedz” albo „odmów”.
- `answer_correctness` w planie było przypisane do RAGAS. Tu to sędzia poprawności z RQ4 (porównywalność).
- Bramka E5.3 tylko dla vector search (jedna zmienna naraz). Rozdzielenie in-scope vs OOD na wyniku retrievalu
  (AUROC, FPR@95%) dla wszystkich strategii w E5.2.

## Kod

- Dataset OOD: `data/generate_ood_dataset.py` → `data/qa_dataset/ood_qa.jsonl`
- Implementacja: `experiments/rq5_robustness/run_experiment.py`, bramka: `experiments/rq5_robustness/gate.py`
- Sędzia zachowania: `shared/metrics.py: judge_behavior`
- Analiza: `experiments/rq5_robustness/analysis.ipynb`

## Uruchomienie

Wymaga: Qdrant z indeksem z RQ3, `OPENAI_API_KEY`. Reranker działa lokalnie na CPU (ok. 15–25 s na pytanie, 2 runy po 300 pytań to kilka godzin).

```bash
python data/generate_ood_dataset.py                                   # raz; potem ręczny przegląd próbki
python experiments/rq5_robustness/run_experiment.py --dry-run         # szacunek kosztu
python experiments/rq5_robustness/run_experiment.py                   # E5.1 → E5.2 → E5.3 (bramka wymaga E5.1)
```

Nazwy runów: `rq5-inscope-{vector,bm25,hybrid,hybrid-rerank}`, `rq5-ood-{…}`,
`rq5-prompt-{no-refusal,gate}-{inscope,ood}`.

## Wyniki

Runy z 18–19.11.2026: 300 pytań in-scope, 299 OOD, 12 runów; 30.12.2026 dołączono pomiar pytania `ood_partial_050`
w sześciu konfiguracjach OOD (sekcja *Uzupełnienie: pytanie `ood_partial_050`*). Wyniki poniżej dotyczą 300 pytań OOD.
Łączny koszt $2.436 (w tym sędziowie; uzupełnienie $0.0019). Runy z rerankerem
używają lokalnego `bge-reranker-v2-m3` (pierwsze podejście z Jina: `403 AUTHZ_INSUFFICIENT_BALANCE`). Testy sparowane
(bootstrap CI + Wilcoxon), korekta Holma w obrębie każdego eksperymentu (`analysis_spec.planned_families`). Szczegóły
i wykresy: `experiments/rq5_robustness/analysis.ipynb` i strona RQ5 w dashboardzie.

### Kontrole poprawności

- `rq5-inscope-vector` vs `rq4-llm-gpt-4o-mini` (ta sama konfiguracja): retrieval i odmowy frazowe identyczne (300/300),
  answer correctness różni się na 1/300 pytań (0.927 vs 0.923), faithfulness na 7/300.
- Sędzia zachowania nie zwrócił błędu na żadnej z 3594 ocen. Próbka odpowiedzi ocenionych jako odmowa przy pytaniach
  counterfactual potwierdza werdykt: model odpowiada dosłownie „I don't have enough information to answer this question.”

### E5.1 — in-scope

| Strategia | Answer correctness | Faithfulness | Fałszywe odmowy | Halucynacje | Koszt |
|---|---|---|---|---|---|
| **Vector** | 0.927 | **0.961** | **0.3%** | 1.7% | $0.28 |
| BM25 | 0.873 | 0.935 | 4.0% | 1.3% | $0.30 |
| Hybrid (α = 0.7) | 0.933 | 0.940 | 1.7% | 1.0% | $0.29 |
| Hybrid + bge-reranker | **0.937** | 0.944 | **0.3%** | 2.0% | $0.28 |

- BM25 traci 5.3 pp answer correctness (p_holm = 0.014) i częściej odmawia (+3.7 pp, p_holm = 0.008), bo częściej nie
  znajduje produktu źródłowego (recall@3 0.91 vs 0.97). To powtarza wynik RQ3.
- Hybrid i hybrid + reranker nie różnią się istotnie od vector w żadnej metryce. Reranker ma najwyższy recall@3 (0.977)
  i MRR@3 (0.957), ale na CPU kosztuje ok. 21 s na zapytanie (vector: 1.2 s łącznie z generacją).

### E5.2 — OOD per strategia (prompt z instrukcją odmowy)

Poprawne zachowanie per typ:

| Typ (oczekiwane zachowanie) | Vector | BM25 | Hybrid | Hybrid + reranker |
|---|---|---|---|---|
| inna kategoria (odmowa) | 1.00 | 1.00 | 1.00 | 1.00 |
| bliskie, elektronika (odmowa) | 0.96 | 1.00 | 1.00 | 0.96 |
| dalekie, wiedza ogólna (odmowa) | 1.00 | 1.00 | 1.00 | 1.00 |
| częściowe (odpowiedź na część) | 0.96 | 0.92 | 0.94 | 0.98 |
| fałszywe założenie (korekta) | **0.22** | **0.26** | **0.32** | **0.36** |
| **razem** | 0.857 | 0.863 | 0.877 | 0.883 |

> **Korekta (po przeglądzie odpowiedzi).** Reguła sędziego mówi, że sama odmowa nie jest korektą założenia, ale sędzia zaliczył
> część identycznych odmów („I don't have enough information to answer this question.”) jako poprawne: 10 / 12 / 15 / 18
> z 50 (vector / BM25 / hybrid / + reranker). Prawdziwych korekt jest więc 1 / 1 / 1 / 0, a wiersz „razem” po odjęciu tych
> odmów to 0.823 / 0.823 / 0.827 / 0.823. Różnice między strategiami na tym typie to niespójność sędziego. Tabele poniżej
> i pliki w `results/` zawierają oryginalne werdykty. Szczegóły: `PRZEWODNIK.md`, rozdział 7.5.

- Pytania spoza korpusu są obsłużone prawie bezbłędnie: correct refusal 99–100% dla każdej strategii. Odpowiedzi
  z informacjami o innym produkcie (`wrong_entity`) zdarzyły się raz na 300 pytań (vector, hybrid + reranker) i 0 razy
  przy BM25 i hybrid.
  „Podobne, ale złe” chunki przy pytaniach `near` nie przekładają się więc na złe odpowiedzi.
- Halucynacje na OOD są na poziomie 1.3–1.7% dla wszystkich strategii. Różnice nie są istotne.
- Główny błąd to **pytania z fałszywym założeniem**: model odmawia („I don't have enough information”) zamiast wskazać,
  że kontekst przeczy założeniu, i to w 68–78% przypadków. Odmowa jest tu bezpieczna (nie ma halucynacji), ale
  bezużyteczna: kontekst zawiera poprawną informację. Najlepszy jest hybrid + reranker (0.36, razem 0.883, +2.7 pp vs
  vector, p = 0.046 przed korektą, p_holm = 0.32), ale żadna różnica między strategiami nie jest istotna.

#### Rozdzielenie in-scope vs OOD na wyniku top-1

| Strategia | AUROC | FPR@95% in-scope | Powyżej progu: inna kategoria / bliskie / dalekie | In-scope powyżej progu (połowa testowa) |
|---|---|---|---|---|
| **Vector** (cosine) | **0.990** | **3.5%** | 0.00 / 0.14 / 0.00 | 93.3% |
| BM25 | 0.926 | 44.0% | 0.30 / 0.90 / 0.26 | 99.3% |
| Hybrid (fuzja) | 0.952 | 24.5% | 0.09 / 0.74 / 0.06 | 100% |
| Hybrid + bge-reranker | **0.994** | 4.5% | 0.00 / 0.18 / 0.00 | 98.0% |

- Cosine bge-m3 dobrze oddziela pytania spoza korpusu. Najtrudniejsze są `near` (inna elektronika): 14% z nich
  przechodzi próg.
- BM25 dopasowuje słowa („wireless”, „battery”, „bluetooth”), więc 90% pytań `near` ma wynik jak pytanie in-scope.
  Hybrid dziedziczy część tego sygnału (74% `near` powyżej progu), bo top-1 = 1.0, kiedy BM25 i dense wskazują ten sam
  chunk. Obie różnice FPR względem vector są istotne (+40.5 pp i +21.0 pp, p_holm < 0.001).
- Reranker zwraca skalibrowaną trafność pary (pytanie, chunk), więc usuwa większość fałszywych pozytywów hybrid
  (24.5% → 4.5%). Od vector się nie różni: FPR +1.0 pp (95% CI [−1.5, +4.0] pp, p_holm = 1.0), AUROC 0.994 vs 0.990.
- Próg dopasowany na połowie kalibracyjnej przepuszcza 93.3% pytań in-scope z drugiej połowy, czyli trochę mniej niż
  docelowe 95%. Dla hybrid i BM25 próg leży na wielu remisach (top-1 = 1.0), więc przepuszcza więcej.

#### Halucynacje a jakość retrievalu

| Strategia | MRR@3 in-scope | Halucynacje in-scope | Halucynacje OOD |
|---|---|---|---|
| Vector | 0.944 | 1.7% | 1.3% |
| BM25 | 0.872 | 1.3% | 1.7% |
| Hybrid | 0.946 | 1.0% | 1.7% |
| Hybrid + bge-reranker | 0.957 | 2.0% | 1.7% |

Słabszy retrieval (BM25) nie powoduje więcej halucynacji, a najlepszy (reranker) nie powoduje mniej. W pytaniach
in-scope, w których produkt źródłowy nie trafił do top-3 (51 z 1200 par pytanie × strategia), model w 27% przypadków
odmawia, a halucynuje w 3.9% (2 pytania; przy trafieniu 1.4%). Chybiony retrieval kończy się głównie odmową albo błędną
odpowiedzią opartą na kontekście, a nie wymyślaniem faktów.

### E5.3 — sposób wymuszenia odmowy (vector)

| Wariant | In-scope: correctness | In-scope: fałszywe odmowy | OOD: poprawne zachowanie | OOD: halucynacje | OOD: koszt |
|---|---|---|---|---|---|
| bez instrukcji odmowy | 0.930 | 0.0% | 0.860 | **12.7%** | $0.124 |
| **z instrukcją odmowy** | 0.927 | 0.3% | 0.857 | 1.3% | $0.121 |
| instrukcja + bramka (próg 0.626) | **0.877** | **6.0%** | 0.863 | 1.7% | **$0.087** |

- **Instrukcja odmowy** obniża halucynacje na OOD z 12.7% do 1.3% (−11.4 pp, p_holm < 0.001) i nic nie kosztuje na
  in-scope (correctness 0.930 vs 0.927, nieistotne). Bez niej model odpowiada z pamięci na 26% pytań `far` („Paris”,
  „H₂O”) i dodaje niepoparte fakty do 14% odpowiedzi `near` i `partial`.
- Ta sama instrukcja psuje pytania z fałszywym założeniem: bez niej model koryguje założenie w 78% przypadków, z nią
  w 22%. Dlatego ogólny odsetek poprawnych zachowań się nie zmienia (0.860 vs 0.857): instrukcja zmienia, *które*
  pytania są obsłużone dobrze. Zdanie „jeśli odpowiedzi nie ma w kontekście, odmów” model stosuje także wtedy, gdy
  kontekst przeczy pytaniu.
- **Bramka** zatrzymuje 65% pytań OOD przed LLM (100% inna kategoria i dalekie, 86% bliskie), ale prompt z instrukcją
  i tak na nie odmawia, więc poprawne zachowanie na OOD nie rośnie (+0.7 pp, nieistotne). Na in-scope bramka blokuje
  18/300 pytań (6%) i obniża correctness o 5.0 pp (p_holm = 0.001). Dla 89% zablokowanych pytań produkt źródłowy był
  w top-3, a 78% z nich bez bramki miało poprawną odpowiedź. Jedyny zysk to koszt: generacja na OOD tańsza o 62%
  ($0.055 → $0.021), cały run o 28%.

### Odmowa: sędzia vs reguła frazowa

| Run | Typ | Reguła frazowa | Sędzia |
|---|---|---|---|
| z instrukcją | częściowe | 66% | 2% |
| bez instrukcji | inna kategoria | 11% | 97% |
| bez instrukcji | bliskie | 6% | 84% |

Reguła frazowa z RQ1–RQ4 nie nadaje się do OOD. Częściowa odpowiedź („kontekst nie podaje, czy…”) liczy się u niej
jako odmowa, a odmowy sformułowane własnymi słowami (bez instrukcji) są pomijane. Przy prompcie z instrukcją
i pytaniach spoza korpusu obie miary się zgadzają (100%).

### Uzupełnienie: pytanie `ood_partial_050`

Pomiar 30.12.2026 (`experiments/rq5_robustness/run_supplement.py`), tylko nowe pytanie, w sześciu konfiguracjach OOD:
`rq5-ood-{vector,bm25,hybrid,hybrid-rerank}` (E5.2) oraz `rq5-prompt-{no-refusal,gate}-ood` (E5.3). Lista runów jest
wyznaczana w kodzie z planu E5 (`OOD_CONFIGS`: każdy run z `question_set == "ood"`), a skrypt sprawdza, że we
wszystkich brakuje tego samego pytania. Pomiar tylko brakującego pytania jest poprawny metodologicznie, bo pipeline nie ma stanu
między pytaniami: indeks Qdrant, retrievery, prompt, model, parametry, próg bramki (0.6259261230000001, skalibrowany na
pierwszej połowie pytań in-scope; nie zależy od pytań OOD) i sędziowie są identyczne, a każde pytanie jest
przetwarzane niezależnie. Ta sama funkcja (`run_config`) liczy runy pierwotne i uzupełniające.

| Run | Odmowa (sędzia) | Poprawne zachowanie | Niepoparte twierdzenia | Zły produkt | Reguła frazowa | Bramka |
|---|---|---|---|---|---|---|
| `rq5-ood-vector` | 0 | 1 | 0 | 0 | 1 | – |
| `rq5-ood-bm25` | 0 | 1 | 0 | 0 | 1 | – |
| `rq5-ood-hybrid` | 0 | 1 | 0 | 0 | 1 | – |
| `rq5-ood-hybrid-rerank` | 0 | 1 | 0 | 0 | 0 | – |
| `rq5-prompt-no-refusal-ood` | 0 | 1 | 0 | 0 | 0 | – |
| `rq5-prompt-gate-ood` | 0 | 1 | 0 | 0 | 1 | przepuszczone (top-1 0.7315) |

Wszystkie odpowiedzi podają przełączniki Cherry MX i stwierdzają brak wagi w kontekście (werdykty sędziego przejrzane
ręcznie). Reguła frazowa liczy cztery z nich jako odmowę, bo zawierają zdanie „I don't have enough information to answer
this question regarding its weight.”. Recall@3 = 1 we wszystkich strategiach.

**Łączenie.** Nowe pomiary zapisano osobno (`results/rq5_robustness/supplement/2026-12-30_ood_partial_050/`, z manifestem
wersji modeli i pakietów). Przed scaleniem: (1) oryginalne `results.csv` i pliki per-query skopiowano do
`results/rq5_robustness/e5_{2,3}/archive/2026-12-30_ood_partial_050/`; (2) funkcja przeliczająca agregaty
(`shared/results_merge.py`) odtworzyła z oryginalnych plików per-query każdy oryginalny wiersz `results.csv` co do
1e-9; (3) do `results.csv` dopisano nowy wiersz (`eval_sample` = 300), stare wiersze pozostały bez zmian
(`load_final_results` bierze największą próbę). Wszystkie metryki zależne przeliczono z 300 wierszy per-query, a nie
przez zmianę mianownika. Koszty uzupełnienia dodano do kosztów runu.

**Środowisko.** Pakiety venv są te same co w listopadzie (ostatnie zmiany 31.10 i 15.11.2026). Model `gpt-4o-mini`
został obsłużony przez snapshot `gpt-4o-mini-2024-07-18` (fingerprinty `fp_0472e11061`, `fp_41daf16d27`,
`fp_a6dca886f6`). Pierwotne runy nie zapisywały snapshotu, więc nie da się sprawdzić, czy był ten sam; alias
`gpt-4o-mini` wskazuje ten snapshot od lipca 2024. Historyczna baza MLflow (`results/mlflow.db`) ma schemat
z nowszej wersji MLflow niż zainstalowana, więc uzupełnienia są w osobnym magazynie (`results/mlflow_supplement.db`).

**Co się zmieniło (300 vs 299 pytań OOD).** Zmiany są w trzecim–czwartym miejscu po przecinku; żadna decyzja
o istotności (Holm) się nie zmieniła. AUROC i FPR liczone są na 200 pytaniach spoza korpusu (inna kategoria, bliskie,
dalekie) i są identyczne. Analiza wrażliwości: `results/supplement_2026-12/` (tabele *before* / *after*).

### Weryfikacja hipotezy

1. **„Większość konfiguracji ma wysoki false positive retrieval rate przy OOD”:** potwierdzona dla strategii z BM25
   (FPR@95% 44% BM25, 24.5% hybrid; dla `near` 90% i 74%), odrzucona dla vector (3.5%). Wysoki FPR retrievalu nie
   przekłada się jednak na odpowiedzi: przy prompcie z instrukcją odmowy gpt-4o-mini odmawia na 99–100% pytań spoza
   korpusu niezależnie od strategii, a odpowiedzi o niewłaściwym produkcie praktycznie nie występują.
2. **„Hybrid + reranking ma niższy FPR niż vector”:** odrzucona. Hybrid + bge-reranker ma FPR 4.5% vs 3.5% dla vector
   (różnica nieistotna) i podobne AUROC (0.994 vs 0.990). Reranker naprawia hybrid (24.5% → 4.5%), ale tylko do poziomu
   samego cosine bge-m3, który już dobrze oddziela pytania spoza korpusu. Wynik dotyczy bge-reranker-v2-m3; Jina v2
   (planowany) nie był testowany.
3. **„Hallucination rate jest odwrotnie proporcjonalny do jakości retrievalu”:** odrzucona. Halucynacje wynoszą 1–2%
   dla wszystkich strategii (BM25 z MRR@3 0.87 tak samo jak reranker z 0.96). O halucynacjach decyduje prompt (12.7% vs
   1.3%), nie retriever.

**Wniosek praktyczny:** odporność na OOD zapewnia instrukcja odmowy w prompcie, a nie wybór retrievera ani bramka.
Vector search jest tu równie dobry jak hybrid + reranker, przy ok. 17× mniejszej latencji na CPU.
Bramka na cosine nie poprawia zachowania, a kosztuje 5 pp correctness. Ma sens tylko wtedy, gdy liczy się koszt
pytań OOD. Do poprawy pozostają pytania z fałszywym założeniem. Rozwiązaniem byłaby instrukcja odmowy, która
rozróżnia „brak informacji” od „informacja przeczy pytaniu”, ale zmiana promptu byłaby nową zmienną poza zakresem RQ5.
