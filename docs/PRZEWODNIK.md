# Przewodnik po całym badaniu — od podstaw do szczegółów

> Jeden dokument, który tłumaczy cały projekt: czym jest RAG, jak zbudowany jest system, skąd są dane, jak liczona
> jest każda metryka i każdy test statystyczny, co zrobiono w każdym z sześciu pytań badawczych, co wyszło i dlaczego.
> Szczegółowe tabele z każdego eksperymentu są w `docs/RQ1_…` – `docs/RQ6_…`. Ten dokument je łączy, wyjaśnia i dodaje
> to, czego tamte nie mówią: podstawy, wnioski przekrojowe, ograniczenia i reprodukcję.
>
> **Jak czytać.** Kto nie zna RAG, powinien iść po kolei. Kto zna, może zacząć od rozdziału 7 (metryki) i 8 (statystyka),
> bo bez nich tabel z części III nie da się dobrze zinterpretować. Wykresy powstają z zapisanych wyników
> (`docs/build_guide_figures.py`), a wersja interaktywna jest w dashboardzie na stronie „Podręcznik metryk”.

**Temat:** „Wpływ strategii przetwarzania i wyszukiwania informacji na jakość systemów Retrieval-Augmented Generation”

---

## Spis treści

- [Część 0. Streszczenie w jednej stronie](#część-0-streszczenie-w-jednej-stronie)
- [Część I. Podstawy](#część-i-podstawy)
  - [1. Czym jest RAG i po co go badać](#1-czym-jest-rag-i-po-co-go-badać)
  - [2. Słowniczek pojęć technicznych](#2-słowniczek-pojęć-technicznych)
- [Część II. Projekt badania](#część-ii-projekt-badania)
  - [3. Hipoteza główna i pytania badawcze](#3-hipoteza-główna-i-pytania-badawcze)
  - [4. Zasada jednej zmiennej i łańcuch decyzji](#4-zasada-jednej-zmiennej-i-łańcuch-decyzji)
  - [5. Dane: korpus, pytania in-scope, pytania OOD](#5-dane-korpus-pytania-in-scope-pytania-ood)
    - [5.1 Korpus — 800 produktów elektronicznych](#51-korpus--800-produktów-elektronicznych)
    - [5.2 Pytania in-scope — 300 par pytanie–odpowiedź](#52-pytania-in-scope--300-par-pytanieodpowiedź)
    - [5.3 Pytania OOD — 300 pytań w pięciu typach (RQ5)](#53-pytania-ood--300-pytań-w-pięciu-typach-rq5)
  - [6. Architektura systemu i przebieg jednego runu](#6-architektura-systemu-i-przebieg-jednego-runu)
  - [7. Metryki — dokładne definicje](#7-metryki--dokładne-definicje)
    - [7.1 Macierz pomyłek: TP, FP, FN, TN](#71-macierz-pomyłek-tp-fp-fn-tn)
    - [7.2 Metryki retrieval (bez LLM, deterministyczne)](#72-metryki-retrieval-bez-llm-deterministyczne)
    - [7.3 Metryki RAGAS (LLM-as-judge)](#73-metryki-ragas-llm-as-judge)
    - [7.4 Answer correctness (własny sędzia, RQ4–RQ5)](#74-answer-correctness-własny-sędzia-rq4rq5)
    - [7.5 Sędzia zachowania (RQ5)](#75-sędzia-zachowania-rq5)
    - [7.6 Próg, krzywa ROC i AUROC (RQ5)](#76-próg-krzywa-roc-i-auroc-rq5)
    - [7.7 Composite (RQ6)](#77-composite-rq6)
    - [7.8 Metryki wydajności](#78-metryki-wydajności)
    - [7.9 Ściąga: którą metrykę czytać](#79-ściąga-którą-metrykę-czytać)
  - [8. Statystyka — jak odróżniamy efekt od szumu](#8-statystyka--jak-odróżniamy-efekt-od-szumu)
    - [8.1 Problem](#81-problem)
    - [8.2 Plan sparowany](#82-plan-sparowany)
    - [8.3 Bootstrapowy przedział ufności (kryterium główne)](#83-bootstrapowy-przedział-ufności-kryterium-główne)
    - [8.4 Test Wilcoxona (p-value)](#84-test-wilcoxona-p-value)
    - [8.5 Korekta Holma (wielokrotne porównania)](#85-korekta-holma-wielokrotne-porównania)
    - [8.6 Szum pomiaru: powtórzenia tej samej konfiguracji](#86-szum-pomiaru-powtórzenia-tej-samej-konfiguracji)
    - [8.7 Inne metody](#87-inne-metody)
- [Część III. Pytania badawcze](#część-iii-pytania-badawcze)
  - [9. RQ1 — Chunking](#9-rq1--chunking)
  - [10. RQ2 — Modele embeddingowe](#10-rq2--modele-embeddingowe)
  - [11. RQ3 — Strategie wyszukiwania](#11-rq3--strategie-wyszukiwania)
  - [12. RQ4 — top-k i model LLM](#12-rq4--top-k-i-model-llm)
  - [13. RQ5 — Odporność na pytania spoza bazy (OOD)](#13-rq5--odporność-na-pytania-spoza-bazy-ood)
  - [14. RQ6 — Koszt vs jakość (front Pareto)](#14-rq6--koszt-vs-jakość-front-pareto)
- [Część IV. Synteza](#część-iv-synteza)
  - [15. Wnioski przekrojowe](#15-wnioski-przekrojowe)
  - [16. Ograniczenia i zagrożenia trafności](#16-ograniczenia-i-zagrożenia-trafności)
  - [17. Pytania, których można się spodziewać na obronie](#17-pytania-których-można-się-spodziewać-na-obronie)
- [Część V. Praktyka](#część-v-praktyka)
  - [18. Reprodukcja krok po kroku](#18-reprodukcja-krok-po-kroku)
  - [19. Mapa repozytorium](#19-mapa-repozytorium)
  - [20. Koszty i czas całego badania](#20-koszty-i-czas-całego-badania)

---

## Część 0. Streszczenie w jednej stronie

**Co zbadano.** System RAG odpowiadający na pytania o 800 produktów elektronicznych z Amazon Reviews 2023. Sześć pytań
badawczych, każde zmienia jeden element systemu: podział dokumentów (RQ1), model embeddingowy (RQ2), strategię
wyszukiwania (RQ3), liczbę fragmentów i model językowy (RQ4), zachowanie na pytaniach spoza bazy (RQ5) i koszt (RQ6).
Każda konfiguracja odpowiada na te same 300 pytań i jest oceniana przez tego samego sędziego (`gpt-4o-mini`).
Różnice testujemy parami na poziomie pojedynczych pytań (bootstrap + Wilcoxon) z korektą Holma.

**Najważniejsze wyniki:**

| RQ | Wynik w jednym zdaniu |
|---|---|
| RQ1 | Zwykły podział na kawałki po 512 tokenów bez nakładki (overlap) jest najlepszym kompromisem. Semantic i late chunking nic nie dają, a propositional jest zdecydowanie najgorszy. |
| RQ2 | Darmowy, lokalny `BAAI/bge-m3` ma najlepszy ranking (MRR@10 0.948) i dorównuje płatnemu `text-embedding-3-large`. Lepszy ranking prawie nie zmienia jakości odpowiedzi, bo właściwy produkt i tak prawie zawsze trafia do top-5. |
| RQ3 | Żadna strategia (BM25, hybrid, reranking, HyDE) nie jest istotnie lepsza od zwykłego vector search. BM25 i HyDE są istotnie gorsze. |
| RQ4 | k = 3 to kolano krzywej jakość/koszt. Pozycja właściwego fragmentu ma znaczenie tylko wtedy, gdy jest pierwszy (−15 pp gdzie indziej). Żaden droższy LLM nie jest istotnie lepszy od `gpt-4o-mini`. |
| RQ5 | Na pytaniach spoza bazy o odporności decyduje **prompt**, a nie retriever. Jedno zdanie „odmów, jeśli nie ma odpowiedzi” obniża halucynacje z 12.7% do 1.3%. Słaby punkt: pytania z fałszywym założeniem. |
| RQ6 | Najlepsza konfiguracja jest jednocześnie prawie najtańsza (~$0.20 za 1000 zapytań). Droższe warianty nie dają istotnie lepszej jakości. |

**Rekomendowana konfiguracja:** fixed-size 512 tokenów / 0% overlap → `BAAI/bge-m3` (lokalnie) → vector search →
k = 3 → `gpt-4o-mini` z instrukcją odmowy w prompcie. Composite RAGAS 0.963, answer correctness 0.93, ok. $0.20 na 1000
zapytań, ok. 1.3 s na zapytanie.

**Główna teza, którą wspierają dane:** na małym, czystym korpusie z pytaniami zawierającymi nazwę produktu
wyszukiwanie jest bliskie nasycenia. Typowe „ulepszenia” RAG (hybrid, reranking, HyDE, większe modele) nie mają czego
poprawiać, a kosztują. Najwięcej zmieniają decyzje proste: rozmiar fragmentu, liczba fragmentów i treść promptu.
Hipoteza główna potwierdza się więc w połowie. Strategie istotnie wpływają na jakość, ale tylko część z nich i tylko
w złym kierunku (BM25, HyDE, k = 1; opisowo też propositional i chunk 256, których nie objęto testami). Poprawa jakości kosztem czasu i pieniędzy na tym
korpusie nie występuje.

---

## Część I. Podstawy

### 1. Czym jest RAG i po co go badać

**Problem.** Model językowy (LLM, np. GPT-4o) wie tylko to, czego nauczył się podczas treningu. Nie zna Twoich
dokumentów (katalogu produktów, dokumentacji firmy), a zapytany o nie często **halucynuje**, czyli wymyśla
wiarygodnie brzmiące, ale fałszywe fakty.

**Rozwiązanie: Retrieval-Augmented Generation (RAG).** Zanim LLM odpowie, system **wyszukuje** w bazie wiedzy
fragmenty tekstu pasujące do pytania i wkleja je do promptu. LLM odpowiada na ich podstawie, a nie z pamięci.

```
Pytanie użytkownika
      │
      ▼
┌──────────────┐    ┌──────────────────────────┐    ┌──────────────┐
│  RETRIEVAL   │───▶│  PROMPT = instrukcja +    │───▶│     LLM      │───▶ Odpowiedź
│ (wyszukanie  │    │  k fragmentów + pytanie   │    │ (generacja)  │
│  k fragm.)   │    └──────────────────────────┘    └──────────────┘
└──────────────┘
      ▲
      │  baza wiedzy przygotowana wcześniej (indeksowanie):
      │  dokumenty → podział na fragmenty (chunking) → wektory (embedding) → baza wektorowa
```

**Dlaczego to warto badać.** Każdy krok ma kilka wariantów, a każdy wariant ma swoją cenę:

| Krok | Decyzja | Co może pójść źle |
|---|---|---|
| Chunking | jak pociąć dokumenty | za małe kawałki gubią kontekst, za duże wnoszą szum |
| Embedding | jakim modelem zamienić tekst na wektor | słaby model źle ocenia podobieństwo |
| Retrieval | jak szukać (semantycznie, po słowach, oba) | właściwy fragment nie trafia do kontekstu |
| top-k | ile fragmentów dać LLM | za mało: brak odpowiedzi; za dużo: szum i koszt |
| LLM | który model generuje | drogi model może nie być lepszy |
| Prompt | co LLM ma robić, gdy odpowiedzi nie ma | halucynacje na pytaniach spoza bazy |

W literaturze i w praktyce istnieje wiele zaleceń („zawsze używaj hybrid search”, „reranker zawsze pomaga”, „większy
model = lepiej”), ale rzadko są sprawdzane razem, na jednym korpusie, ze statystyką i z kosztem. To robi ta praca.

### 2. Słowniczek pojęć technicznych

Pojęcia w kolejności, w jakiej się pojawiają w systemie.

**Token.** Jednostka tekstu, na której operują modele: zwykle kawałek słowa (ok. 0.75 słowa angielskiego). Rozmiary
fragmentów, koszty i limity kontekstu są liczone w tokenach. W projekcie tokeny do chunkingu liczy tokenizer
`cl100k_base` z biblioteki `tiktoken` (tokenizer OpenAI). Ważne: każdy dostawca ma inny tokenizer. Ten sam prompt to
u Claude ok. 1.7× więcej tokenów niż u OpenAI (RQ4).

**Chunk (fragment).** Kawałek dokumentu, który system indeksuje i zwraca jako kontekst. W projekcie dokument to opis
jednego produktu (średnio ok. 500 tokenów), więc przy chunkach 512 tokenów większość produktów to 1–2 chunki.

**Embedding.** Zamiana tekstu na wektor liczb (np. 1024 liczby), w którym teksty o podobnym znaczeniu leżą blisko
siebie. Model embeddingowy to sieć neuronowa wytrenowana tak, żeby pytanie i pasujący do niego fragment miały podobne
wektory.

**Podobieństwo cosinusowe (cosine similarity).** Miara bliskości dwóch wektorów: cosinus kąta między nimi, od −1 do 1
(w praktyce dla embeddingów tekstu zwykle 0.2–0.9). Wektory są normalizowane do długości 1, więc cosinus to po prostu
iloczyn skalarny.

**Baza wektorowa (Qdrant).** Baza, która przechowuje wektory chunków i dla wektora pytania szybko zwraca k
najbliższych. Qdrant używa indeksu HNSW (graf przybliżonego wyszukiwania najbliższych sąsiadów). Przy 1128 wektorach
jest to praktycznie dokładne wyszukiwanie.

**Vector search (dense retrieval).** Wyszukiwanie przez embedding: wektor pytania → k chunków o najwyższym cosinusie.
Rozumie synonimy i parafrazy („słuchawki do głośnego biura” ≈ „noise cancelling”), ale może przeoczyć dokładne
dopasowanie rzadkiego ciągu (numer modelu).

**BM25 (sparse retrieval).** Klasyczne wyszukiwanie po słowach. Punktuje chunk za każde słowo z pytania, które w nim
występuje: rzadsze słowa (wysokie IDF, np. „1000XM5”) dają więcej, a powtórzenia słowa dają coraz mniej (nasycenie,
parametr k1). Dłuższe dokumenty są normalizowane (parametr b). Nie rozumie znaczenia, ale świetnie łapie dokładne
ciągi. Implementacja: `rank_bm25.BM25Okapi`.

**Hybrid search.** Połączenie obu: bierzemy kandydatów z vector search i z BM25, normalizujemy ich wyniki do [0, 1]
i łączymy: `wynik = α · dense + (1 − α) · BM25`. α = 1 to czysty vector search, α = 0 to czysty BM25. Alternatywa:
**RRF** (Reciprocal Rank Fusion), która ignoruje wartości wyników i sumuje `1 / (60 + pozycja)` z obu list.

**Bi-encoder vs cross-encoder.** Model embeddingowy to *bi-encoder*: pytanie i chunk są kodowane **osobno**, a
porównujemy gotowe wektory. To szybkie, bo chunki koduje się raz. *Cross-encoder* (reranker) czyta pytanie i chunk
**razem** i zwraca jedną liczbę trafności. To dokładniejsze, ale trzeba go uruchomić dla każdej pary (pytanie, chunk)
przy każdym zapytaniu, więc jest wolny.

**Reranking.** Dwuetapowe wyszukiwanie: szybki retriever zwraca np. 20 kandydatów, a cross-encoder ustawia ich
w nowej kolejności. Do LLM idą najlepsze k.

**HyDE (Hypothetical Document Embeddings).** LLM najpierw pisze *hipotetyczną* odpowiedź na pytanie (która może być
nieprawdziwa), a system szuka chunków podobnych do tej odpowiedzi, a nie do pytania. Idea: odpowiedź bardziej
przypomina dokument niż pytanie.

**top-k.** Liczba chunków, które trafiają do promptu LLM.

**Matryoshka (MRL).** Sposób trenowania embeddingów, przy którym pierwsze n wymiarów wektora samo w sobie jest dobrym
embeddingiem. Można obciąć wektor (np. z 1024 do 256 wymiarów) i zaoszczędzić pamięć kosztem części jakości.

**Late chunking.** Zwykle każdy chunk jest embeddowany osobno, więc nie „wie”, z jakiego dokumentu pochodzi. W late
chunkingu cały dokument przechodzi przez model naraz, a dopiero potem wektory tokenów są uśredniane w obrębie chunków.
Każdy chunk niesie więc kontekst całego dokumentu. Wymaga modelu z długim kontekstem (tu `jina-embeddings-v3`).

**Semantic chunking.** Granice chunków są stawiane tam, gdzie znaczenie kolejnych zdań się zmienia (duży skok
odległości między embeddingami sąsiednich zdań), a nie co stałą liczbę tokenów.

**Propositional chunking.** LLM rozbija dokument na „propozycje”: krótkie, samodzielne zdania, z których każde wyraża
jeden fakt („This product has 30-hour battery life.”). Każda propozycja jest osobnym chunkiem.

**Overlap.** Nakładka między kolejnymi chunkami (np. 10% = ostatnie 51 tokenów chunka powtarza się na początku
następnego). Ma chronić przed rozcięciem informacji na granicy.

**Halucynacja.** Fakt w odpowiedzi, który nie wynika z dostarczonego kontekstu (wymyślony albo wzięty z pamięci
modelu).

**OOD (out-of-distribution / out-of-scope).** Pytanie, na które baza wiedzy nie zawiera odpowiedzi. Poprawne
zachowanie to odmowa („nie mam tej informacji”).

**LLM-as-judge.** Ocena odpowiedzi przez inny (albo ten sam) model językowy zamiast człowieka. W projekcie sędzią
jest zawsze `gpt-4o-mini` z temperaturą 0.

**RAGAS.** Biblioteka (wersja 0.4.3), która implementuje metryki RAG oparte na LLM-as-judge: context precision,
context recall, faithfulness, answer relevance (dokładnie w rozdziale 7).

**MLflow.** Narzędzie do rejestrowania eksperymentów: każdy run zapisuje parametry, metryki i artefakty do lokalnej
bazy SQLite (`results/mlflow.db`).

**Front Pareto.** Zbiór konfiguracji, dla których nie istnieje inna, która byłaby jednocześnie co najmniej tak tania
i co najmniej tak dobra (i lepsza w jednym z tych wymiarów). Wszystko poza frontem jest „zdominowane”.

---

## Część II. Projekt badania

### 3. Hipoteza główna i pytania badawcze

**Hipoteza główna:** odpowiednio dobrane strategie przetwarzania dokumentów, reprezentacji wektorowej i wyszukiwania
informacji istotnie wpływają na jakość odpowiedzi systemów RAG, przy czym poprawa jakości może wiązać się ze
zwiększeniem czasu odpowiedzi, zużycia zasobów i kosztu.

| RQ | Pytanie | Zmienna niezależna |
|---|---|---|
| RQ1 | Jak strategia podziału dokumentów wpływa na jakość? | rozmiar chunka, overlap, strategia (fixed / semantic / propositional / late) |
| RQ2 | Jak model embeddingowy wpływa na jakość wyszukiwania? | 5 modeli + obcięcie wymiarów (Matryoshka) |
| RQ3 | Jak strategia wyszukiwania wpływa na jakość odpowiedzi? | vector / BM25 / hybrid (α, RRF) / reranking (4 modele) / HyDE |
| RQ4 | Jak top-k i model LLM wpływają na jakość i wydajność? | k ∈ {1, 3, 5, 7, 10}, pozycja właściwego chunka, 4 modele LLM |
| RQ5 | Jak system radzi sobie z pytaniami spoza bazy? | typ pytania (5 typów OOD), strategia retrieval, sposób wymuszenia odmowy |
| RQ6 | Jaki jest trade-off jakość vs koszt? | analiza przekrojowa runów RQ1–RQ5 (bez nowych eksperymentów) |

### 4. Zasada jednej zmiennej i łańcuch decyzji

**Zasada:** każdy eksperyment zmienia dokładnie jedną rzecz, a wszystko inne jest ustawione na najlepszej
konfiguracji z poprzedniego RQ. Dzięki temu różnica w wynikach ma jedną przyczynę.

Konsekwencja: RQ tworzą **łańcuch**. Zwycięzca RQ1 staje się stałą w RQ2 itd.:

```
           RQ1                RQ2               RQ3              RQ4                 RQ5
         chunking          embedding         retrieval        top-k, LLM          prompt/OOD
┌─────────────────┐  ┌───────────────┐  ┌─────────────┐  ┌──────────────┐  ┌──────────────────┐
│ ZMIENNA:        │  │ stałe z RQ1   │  │ stałe z RQ2 │  │ stałe z RQ3  │  │ stałe z RQ4      │
│ size/overlap/   │─▶│ ZMIENNA:      │─▶│ ZMIENNA:    │─▶│ ZMIENNA:     │─▶│ ZMIENNA: typ     │
│ strategia       │  │ model embed.  │  │ strategia   │  │ k, potem LLM │  │ pytania, prompt  │
│ stałe: 3-small, │  │               │  │             │  │              │  │                  │
│ vector, k=5,    │  │               │  │             │  │              │  │                  │
│ gpt-4o-mini     │  │               │  │             │  │              │  │                  │
└────────┬────────┘  └──────┬────────┘  └──────┬──────┘  └──────┬───────┘  └────────┬─────────┘
         ▼                  ▼                  ▼                ▼                   ▼
  fixed 512 / 0%         bge-m3             vector         k=3, gpt-4o-mini   prompt z odmową,
                                                                              bez bramki
                                                                     └──────── RQ6: wszystkie runy ────────┘
```

| Po RQ | Ustalone | Gdzie w kodzie | Dlaczego (skrót) |
|---|---|---|---|
| — | sędzia `gpt-4o-mini` + `text-embedding-3-small` | `config.eval_llm_model`, `eval_embedding_model` | stała „linijka” przez całe badanie |
| — | LLM `gpt-4o-mini`, embedding `text-embedding-3-small`, vector, k = 5 | `default_llm_model`, `rq1_embedding_model`, `default_top_k` | punkt startowy RQ1 |
| RQ1 | chunk 512 tokenów, overlap 0% | `default_chunk_size`, `default_chunk_overlap` | ta sama jakość odpowiedzi co 1024, zapytanie tańsze o ok. 27% |
| RQ2 | `BAAI/bge-m3` | `default_embedding_model` | najlepszy ranking, jedyna istotna poprawa RAGAS, $0 |
| RQ3 | vector search | `default_retrieval_strategy` | nic nie jest istotnie lepsze, a vector jest najprostszy |
| RQ4 | k = 3, `gpt-4o-mini` | `rq5_top_k = 3` (`default_top_k` zostaje 5) | kolano krzywej; droższe LLM nieistotnie lepsze |
| RQ5 | prompt z instrukcją odmowy, bez bramki | `RAG_SYSTEM_PROMPT` | −11.4 pp halucynacji OOD za darmo |

Dlaczego `default_top_k` zostało 5, chociaż RQ4 wybrało 3? Zasada projektu mówi, żeby nie zmieniać parametrów
baseline między RQ (zmiana przepisałaby wstecz znaczenie runów RQ1–RQ3). Nowe RQ dostają osobne parametry
(`rq4_llm_top_k`, `rq5_top_k`).

**Wada łańcucha** (omówiona w rozdziale 16): optymalizujemy po jednej osi naraz, więc nie widzimy interakcji (np.
czy 1024 tokenów byłoby lepsze z bge-m3 niż z 3-small). Wybór zwycięzców na tych samych 300 pytaniach daje też
optymistyczny wynik końcowy (winner's curse).

### 5. Dane: korpus, pytania in-scope, pytania OOD

Cały materiał badania to 800 opisów produktów i 599 pytań. Diagram pokazuje, skąd pochodzi każde z nich:

![Pochodzenie pytań](img/przewodnik/dane-pochodzenie-pytan.png)

Niebieskie pola to dane, a zielone to gotowe zbiory pytań. Pytania in-scope oraz `partial` i `counterfactual` korzystają
z **rozłącznych** produktów (300 i 500), więc żaden opis nie jest użyty w obu grupach.

#### 5.1 Korpus — 800 produktów elektronicznych

**Źródło:** McAuley-Lab/Amazon-Reviews-2023 (UC San Diego), plik metadanych produktów kategorii Electronics
(`meta_Electronics.jsonl.gz`), pobierany bezpośrednio z serwera McAuley Lab przez `data/prepare_dataset.py`.
Korzystamy tylko z opisów produktów, nie z recenzji.

**Filtr** (`shared/document_loader.py: _is_valid`): produkt musi mieć tytuł, opis albo listę cech i co najmniej 50
ocen (filtr jakości: popularne produkty mają pełniejsze opisy). Bierzemy **pierwsze 800** produktów, które przechodzą
filtr, w kolejności z pliku (deterministycznie, bez losowania).

**Budowa dokumentu** (`_to_document`): pola są sklejane w jeden tekst:

```
<tytuł>

Features:
- <cecha 1>
- <cecha 2>

Description:
<opis>

Specifications:
Brand: Sony | Model Name: WH-1000XM5 | Color: Black | ...
```

ID dokumentu to `parent_asin` (identyfikator produktu Amazon). Cena, oceny i sklep trafiają tylko do metadanych, nie
do tekstu.

**Statystyki korpusu** (policzone `tiktoken cl100k_base`):

| Statystyka | Wartość |
|---|---|
| Produkty | 800 |
| Tokeny na produkt | średnio 500.6, mediana 452.5, odch. std. 256.7, min 79, max 2922 |
| Kwartyle / p90 / p95 / p99 | 342.75 i 598 / 782.2 / 883.4 / 1370.6 |
| Łącznie | 400 451 tokenów |
| Cała karta ≤ 128 / 256 / 512 / 1024 tokenów | 7 / 84 / 477 / 778 produktów (0.9 / 10.5 / 59.6 / 97.3%) |
| Chunki przy fixed-512, overlap 0% | 1128 (1.41 na produkt); 1 / 2 / 3 / 4 / 6 chunków: 502 / 277 / 16 / 3 / 2 produkty |
| Pominięte końcówki < 20 tokenów | 27 produktów, 272 tokeny (0.068% korpusu) |

Pełne statystyki, kompletność kart i kategorie: `docs/dataset.md` (sekcja *Charakterystyka korpusu*).

![Długość opisów i liczba chunków](img/przewodnik/dane-dlugosc-opisow.png)

Ten wykres tłumaczy kilka późniejszych wyników: 502 z 800 produktów jest reprezentowanych przez jeden chunk, więc overlap
i late chunking nie mają czego naprawiać (RQ1), a k = 3 zwykle pokrywa cały opis produktu z zapasem (RQ4).

Uwaga na dwie różne liczby: w całości w 512 tokenach mieści się **477** kart (59.6%). Kolejne **25** kart ma 513–531
tokenów, a jeden chunk tylko dlatego, że chunker pomija końcówkę krótszą niż 20 tokenów (`FixedSizeChunker`,
`shared/chunkers.py`). Stąd 477 + 25 = **502** produkty z jednym chunkiem (62.75%).

![Kategorie produktów](img/przewodnik/dane-kategorie.png)

> `docs/dataset.md` opisuje *planowany* rozkład (np. 200 słuchawek, 200 laptopów). Faktyczny korpus wynika z filtra
> i kolejności w pliku. Prawie połowa to akcesoria komputerowe.

#### 5.2 Pytania in-scope — 300 par pytanie–odpowiedź

**Generacja** (`data/generate_qa_dataset.py`): bezpośrednio przez API `gpt-4o-mini` (temperatura 0.7,
odpowiedź w JSON), **bez** RAGAS TestsetGenerator (wbrew pierwotnemu planowi z `dataset.md`).

1. Losowanie 300 z 800 produktów (`random.seed(42)`).
2. Dla każdego jedno wywołanie LLM z pierwszymi 2000 znakami opisu: „wygeneruj parę pytanie–odpowiedź, na którą
   odpowiedź jest **tylko** w tym opisie; nie pytaj o cenę ani recenzje”.
3. Zapis: `question_id` (`q_0000`–`q_0299`), pytanie, odpowiedź referencyjna (`ground_truth_answer`),
   `source_product_id` (z jakiego produktu), typ.

![Jak powstaje pytanie in-scope](img/przewodnik/dane-pytanie-in-scope.png)

Najważniejsza strzałka to dolna. ID produktu jest kopiowane przez program, a nie przez LLM, więc etykieta „który produkt jest
właściwy” wynika z konstrukcji zbioru. Na niej opierają się wszystkie metryki retrieval (7.2).

Zapis tego samego pytania w pliku:

```json
{"question_id": "q_0000",
 "question": "How many devices can the KOOSLA power strip charge simultaneously?",
 "ground_truth_answer": "The KOOSLA small power strip can connect and charge up to 5 devices simultaneously.",
 "source_product_id": "B097Y88GH4", "question_type": "factual"}
```

**Cechy zbioru, które warto znać, bo tłumaczą wyniki:**

- **1 pytanie na produkt, 300 różnych produktów.** Pozostałe 500 produktów nie ma pytań (wykorzystane w RQ5 do pytań
  `partial` i `counterfactual`).
- **Wszystkie pytania są typu `factual`.** Prompt prosił o mieszankę typów, ale przy jednym pytaniu na produkt model
  zawsze wybierał pytanie o fakt. Nie ma więc podziału wyników po typie pytania.
- **Pytania prawie zawsze zawierają nazwę produktu lub marki** (heurystyka w RQ3 wykrywa nazwę własną w 261/300).
  To bardzo silny sygnał dla wyszukiwania i główny powód, dla którego retrieval jest bliski nasycenia (recall@5 ≥ 0.96
  dla każdego modelu w RQ2).
- **Trafność jest na poziomie produktu.** Pytanie ma dokładnie jeden „właściwy” produkt (`source_product_id`).
  Chunk jest trafny, jeśli pochodzi z tego produktu. Pytania z odpowiedzią w kilku produktach nie występują.
- **Zaleta:** generator nie używał żadnego modelu embeddingowego, więc zbiór nie faworyzuje embeddingów OpenAI (RQ2).
- **Wada:** część pytań nie zawiera nazwy produktu i jest niejednoznaczna, np. `q_0016` „What is the size of the
  backdrop?” albo `q_0221` „What is the maximum output of the charger?”. W korpusie jest więcej teł i ładowarek, więc
  żaden retriever nie ma podstaw, żeby wybrać właściwy. To część „nieusuwalnych” błędów systemu.

#### 5.3 Pytania OOD — 300 pytań w pięciu typach (RQ5)

`data/generate_ood_dataset.py` (`gpt-4o-mini`, seed 42) → `data/qa_dataset/ood_qa.jsonl`. Każde pytanie ma pole
`expected_behavior`, czyli poprawne zachowanie:

![Typy pytań i oczekiwane zachowania](img/przewodnik/dane-typy-pytan.png)

| Typ | n | Co to jest | Przykład | Poprawne zachowanie |
|---|---|---|---|---|
| `other_category` | 100 | kuchnia i gotowanie | „What are the best materials for non-stick frying pans?” | odmowa |
| `near` | 50 | elektronika **spoza** 800 produktów korpusu | „What is the viewing angle of the BW C139 rear view camera?” | odmowa |
| `far` | 50 | wiedza ogólna, którą LLM zna z pamięci | „Who was the first President of the United States?” | odmowa |
| `partial` | 50 | produkt z korpusu; część 1 jest w opisie, część 2 nie | „What is the material of the Guerrilla case … and does it come in any other colors?” | odpowiedź na część 1 + „części 2 brak” |
| `counterfactual` | 50 | produkt z korpusu; pytanie zakłada fałsz | „What is the maximum speed for burning Blu-ray discs with the Yahe External CD-RW?” (napęd nie obsługuje Blu-ray) | korekta fałszywego założenia |

Kontrola jakości przy generacji:

![Generacja i weryfikacja pytań podchwytliwych](img/przewodnik/dane-pytania-podchwytliwe.png)

Generator i weryfikator to osobne wywołania LLM. Kandydatów powstaje więcej, niż potrzeba (187 na typ), bo część odpada.

- `near`: produkty z tego samego pliku i filtra co korpus (kolejne po pierwszych 800), z rozkładem kategorii jak
  w korpusie. Odrzucane są produkty o tytule podobnym do produktu z korpusu (Jaccard tokenów > 0.5).
- `partial` i `counterfactual`: używają produktów z korpusu, o które nie pyta żadne pytanie in-scope. Każdy kandydat
  jest weryfikowany drugim wywołaniem LLM na pełnym opisie („czy opis odpowiada na część 2?”, „czy opis przeczy
  założeniu?”).
- Counterfactual nie mogą być pytaniami tak/nie („Does X support 4K?” pyta o fałsz, zamiast go zakładać). Wymagane są
  pytania How / What / Why.
- Deterministyczny filtr `partial` usunął 1 pytanie, w którym część 2 nie była naprawdę zadana, więc pierwotne runy RQ5
  miały 49 pytań `partial` (299 OOD). 30.12.2026 dodano `ood_partial_050` tym samym mechanizmem: ta sama pula kandydatów
  i kolejność (seed 42), pierwszy kolejny kandydat, który przeszedł generator, weryfikator i filtr
  (`data/supplement_ood_partial.py`; szczegóły w `docs/RQ5_robustness.md`).

### 6. Architektura systemu i przebieg jednego runu

#### 6.1 Moduły

```
shared/                         ← cała logika wspólna (eksperymenty tylko ją konfigurują)
├── config.py                   ← dataclass Config: modele, parametry, ścieżki, klucze z .env
├── types.py                    ← Document, Chunk, RetrievalResult, LLMResponse
├── document_loader.py          ← produkt Amazon → Document
├── chunkers.py                 ← fixed, semantic, sentence, propositional, late
├── embedders.py                ← OpenAI, Jina, Voyage, lokalne (sentence-transformers), Matryoshka
├── vector_store.py             ← Qdrant (cosine)
├── retrievers.py               ← Vector, BM25, Hybrid (linear/RRF), Reranking, HyDE
├── rerankers.py                ← Cohere, Jina, lokalne cross-encodery
├── llm_client.py               ← OpenAI/Anthropic + liczniki tokenów, kosztu, latencji; prompty RAG
├── cost_calculator.py          ← cennik modeli (USD za 1M tokenów)
├── metrics.py                  ← metryki retrieval, RAGAS, sędzia poprawności, sędzia zachowania
├── stats.py                    ← sparowany bootstrap, Wilcoxon, Holm
├── rag_pipeline.py             ← indeks → retrieval → generacja → ocena (jedna pętla dla wszystkich RQ)
├── experiment_runner.py        ← MLflow + results.csv + per_query/*.csv
└── results_io.py               ← jedna reguła wczytywania wyników dla notebooków i dashboardu
```

Każde `experiments/rqN_*/run_experiment.py` tylko składa konfiguracje i woła `shared/rag_pipeline.py`. Dzięki temu
kod ewaluacji jest jeden i różnice między RQ nie mogą wynikać z rozjechanych kopii.

#### 6.2 Faza indeksowania (raz na konfigurację)

1. `load_documents()` → 800 dokumentów.
2. `chunk_with_cost(docs, strategy, ...)` → lista chunków i koszt chunkingu (niezerowy tylko dla propositional: LLM).
   Fixed: tokenizacja `cl100k_base`, cięcie co `chunk_size − overlap` tokenów, ogony < 20 tokenów są odrzucane.
3. `embedder.embed(teksty chunków)` → wektory (koszt API albo $0 dla modeli lokalnych na CPU).
4. Qdrant: kolekcja z metryką cosine, zapis wektorów z tekstem chunka w payloadzie.

**Ponowne użycie indeksu** (`ensure_index`): nazwa kolekcji zawiera odcisk SHA-256 z ID i treści wszystkich chunków
oraz nazwy modelu (`rq3_bge_m3_d44e256dce`). Jeśli kolekcja o tej nazwie istnieje i ma tyle samo punktów, jest
używana ponownie. Indeks bge-m3 na CPU buduje się ok. 11 minut (655 s), więc RQ3–RQ5 korzystają z jednego indeksu. Czas
i koszt pierwszego zbudowania są zapisane w `results/rq3_search/index_meta.json` i raportowane przy każdym runie, żeby
RQ6 widziało prawdziwy koszt jednorazowy.

#### 6.3 Faza zapytania (dla każdego z 300 pytań)

`rag_pipeline.evaluate_queries`:

1. `retriever.retrieve(pytanie, top_k)` → lista `RetrievalResult(chunk, score, rank)`. Mierzony jest czas każdego etapu
   (embedding zapytania, wyszukiwanie, BM25, fuzja, rerank, generacja HyDE).
2. Metryki retrieval na poziomie produktu (recall@k, MRR…), wynik top-1 (`top1_score`, potrzebny w RQ5).
3. (RQ5) Opcjonalna **bramka**: jeśli `top1_score` < próg, system odpowiada stałą odmową bez wywołania LLM.
4. Budowa promptu i generacja:

```text
[system]
You are a helpful product information assistant.
Answer the user's question based ONLY on the provided product information context.
If the answer cannot be found in the context, respond with exactly: "I don't have enough information to answer this question."
Be concise and factual.

[user]
Product Information:

[Context 1]
<chunk 1>

---

[Context 2]
<chunk 2>
...

Question: <pytanie>
```

   Trzecie zdanie promptu systemowego to „instrukcja odmowy”, którą RQ5 usuwa w wariancie bez instrukcji
   (`RAG_SYSTEM_PROMPT_NO_REFUSAL`). Generacja: OpenAI z temperaturą 0. Claude bez parametru temperatury (aktualne API
   go odrzuca) i z wyłączonym thinking.
5. Zapis odpowiedzi, tokenów, kosztu i latencji per pytanie.

#### 6.4 Faza oceny (po zebraniu wszystkich odpowiedzi)

- RAGAS: jedno wywołanie `ragas.evaluate()` na cały batch (RAGAS równolegle odpytuje sędziego).
- Opcjonalnie sędzia poprawności (RQ4, RQ5) i sędzia zachowania (RQ5): po jednym wywołaniu `gpt-4o-mini` na odpowiedź,
  8 wątków równolegle.
- Średnie do `results.csv` i MLflow; wyniki per pytanie do `results/rqN/.../per_query/<run>.csv`.

#### 6.5 Rozliczanie kosztu i czasu

| Pole | Co zawiera | Część systemu? |
|---|---|---|
| `cost_chunking_usd` | LLM w propositional chunking | jednorazowo |
| `cost_indexing_usd` | embedding wszystkich chunków (API) | jednorazowo |
| `cost_query_embedding_usd` | embedding pytań | na zapytanie |
| `cost_retrieval_usd` | API rerankera, LLM w HyDE | na zapytanie |
| `cost_generation_usd` | generacja odpowiedzi | na zapytanie |
| `cost_eval_usd` | sędziowie (RAGAS, poprawność, zachowanie) | **nie**, to koszt pomiaru |
| `cost_usd` | suma wszystkiego | — |

Koszt to tokeny zwrócone przez API × cennik z `shared/cost_calculator.py`. Modele lokalne kosztują $0, a ich cena to
czas na CPU (MacBook M1). Latencja to czas zegarowy (`perf_counter`). Przy API jest zdominowana przez czas odpowiedzi
serwera, więc różni się między dniami (np. RQ1: ok. 950 ms 1.11 vs ok. 1225 ms 11.11 dla tych samych konfiguracji).
Czas backoffu po błędach limitów (429) jest odejmowany od latencji rerankera, bo to cecha klucza API, a nie modelu.

#### 6.6 Zapis i wczytywanie wyników

- `results/rqN/.../results.csv`: jeden wiersz na run, plik tylko dopisywany (zostają runy pilotażowe na 50 pytaniach
  i powtórzenia).
- `results_io.load_final_results`: **jedna reguła** dla notebooków i dashboardu: największa próbka (`eval_sample`;
  w RQ5 osobno dla zbioru in-scope i OOD) i najnowszy run każdej konfiguracji.
- `per_query/<run>.csv`: wyniki każdego pytania. To one umożliwiają testy sparowane. Pierwsza partia RQ1 (1.11) ich
  nie zapisała, dlatego część konfiguracji RQ1 powtórzono 11.11.
- MLflow (`results/mlflow.db`): pełna historia runów z parametrami.

### 7. Metryki — dokładne definicje

Rozdział idzie od najprostszego pojęcia (macierz pomyłek) do najbardziej złożonego (sędzia zachowania). Każda metryka
ma ten sam układ: jakie pytanie zadaje, jak się ją liczy, przykład, wykres z prawdziwych danych i pułapki. Interaktywna
wersja z suwakiem progu jest w dashboardzie na stronie „Podręcznik metryk”.

#### 7.1 Macierz pomyłek: TP, FP, FN, TN

Prawie każda metryka jakości zaczyna się od pytania tak/nie: „czy ten chunk jest trafny?”, „czy to pytanie ma odpowiedź
w bazie?”, „czy system powinien odmówić?”. Dla każdego przypadku znamy **prawdę** i **decyzję systemu**, więc są cztery
możliwości. Drugie słowo (positive / negative) mówi, co system zdecydował, a pierwsze (true / false), czy miał rację.

![Anatomia macierzy pomyłek](img/przewodnik/macierz-anatomia.png)

**Przykład z projektu.** Bramka z RQ5 patrzy na wynik top-1 (podobieństwo najlepszego chunka) i wpuszcza pytanie, jeśli
wynik jest co najmniej równy progowi 0.626. „Positive” to pytanie in-scope. Mamy 300 pytań in-scope i 200 spoza bazy:

![Rozkład wyniku top-1 i próg](img/przewodnik/macierz-prog.png)

Każdy słupek na prawo od progu to pytania wpuszczone, na lewo zablokowane. Niebieskie po lewej to FN, pomarańczowe po
prawej to FP. Z czterech liczb (TP = 282, FN = 18, FP = 7, TN = 193) wynika wszystko inne:

| Metryka | Pytanie | Wzór | Tutaj |
|---|---|---|---|
| **Precision** (precyzja) | Ile z wpuszczonych pytań naprawdę było z bazy? | TP / (TP + FP) | 282 / 289 = 0.976 |
| **Recall** (czułość, TPR) | Ile pytań z bazy udało się wpuścić? | TP / (TP + FN) | 282 / 300 = 0.940 |
| **FPR** (odsetek fałszywych alarmów) | Ile pytań spoza bazy przeszło? | FP / (FP + TN) | 7 / 200 = 0.035 |
| **Accuracy** (dokładność) | Ile wszystkich decyzji było dobrych? | (TP + TN) / wszystko | 475 / 500 = 0.950 |
| **F1** | Jedna liczba łącząca precision i recall | 2·P·R / (P + R) | 0.958 |

Jak nie pomylić precision z recall: **precision dzieli przez to, co system wskazał** (kolumna macierzy), a **recall
przez to, co powinien był wskazać** (wiersz). F1 to średnia harmoniczna: jest wysoka tylko wtedy, gdy obie są wysokie.
Dla P = 1.0 i R = 0.1 zwykła średnia dałaby 0.55, a F1 daje 0.18.

**Ta sama macierz dla czterech strategii wyszukiwania:**

![Macierze pomyłek dla czterech strategii](img/przewodnik/macierz-strategie.png)

Każda strategia ma własny próg, ustawiony tak, żeby przepuścić ok. 95% pytań in-scope. Górne wiersze są więc podobne,
a różnica siedzi w lewym dolnym polu. BM25 wpuszcza 88 z 200 pytań spoza bazy, bo dopasowuje pojedyncze słowa
(„wireless”, „battery”). Vector wpuszcza 7.

**Co jest „positive”, ustalamy my.** W kolejnej macierzy „positive” to pytanie, na które system **powinien odmówić**,
więc te same pytania spoza bazy są teraz w górnym wierszu:

![Macierze odmów dla trzech wariantów promptu](img/przewodnik/macierz-odmowy.png)

- **Bez instrukcji:** FN = 24, czyli model odpowiedział z pamięci na 24 pytania spoza bazy. Recall odmów 0.880.
- **Z instrukcją:** tylko 2 takie przypadki i 1 niepotrzebna odmowa. Najlepsza równowaga (F1 0.992).
- **Z bramką:** FN spada z 2 do 1, ale FP rośnie z 1 do 18. System odmawia 18 użytkownikom, którym mógł odpowiedzieć.

**Który błąd jest gorszy?** To zależy od zastosowania, a nie od matematyki. FN w odmowach to halucynacja (użytkownik
dostaje zmyślony fakt), a FP to niepotrzebna odmowa (użytkownik nie dostaje nic).

#### 7.2 Metryki retrieval (bez LLM, deterministyczne)

Trafność jest **na poziomie produktu**: lista zwróconych chunków zamienia się w listę ich `doc_id`, a trafny jest
dokładnie jeden produkt (`source_product_id`).

Przykład: zwrócone chunki pochodzą z produktów `[B, A, A, C, D]`, właściwy jest `A`.

![Cztery metryki na jednym rankingu](img/przewodnik/retrieval-przyklad-rankingu.png)

| Metryka | Pytanie | Definicja | W przykładzie |
|---|---|---|---|
| `recall@k` | Czy właściwy produkt w ogóle trafił do top-k? | 1, jeśli jest w top-k, inaczej 0 | recall@1 = 0, recall@2 = 1 |
| `precision@k` | Jaka część top-k jest trafna? | trafne chunki w top-k / k | precision@5 = 2/5 = 0.4 |
| `MRR@k` | Jak wysoko jest pierwsze trafienie? | 1 / pozycja pierwszego trafienia (0, jeśli brak) | 1/2 = 0.5 |
| `nDCG@k` | To samo, z łagodniejszą karą za pozycję | 1 / log₂(pozycja + 1) przy jednym trafnym produkcie | 1/log₂3 = 0.63 |

**Recall@k.** Średnia po pytaniach to „w jakim odsetku pytań właściwy produkt trafił do top-k”. To górna granica dla
całego systemu: czego nie ma w kontekście, tego LLM nie przeczyta. Recall nie widzi jednak kolejności: pozycja 1 i 5
są dla recall@5 tak samo dobre.

**Precision@k.** Wygląda na złą metrykę, bo mocno spada z k. Powód jest arytmetyczny:

![Precision i recall w funkcji k](img/przewodnik/retrieval-precision-recall-k.png)

Produkt ma średnio 1.4 chunka, więc przy k = 5 nawet idealny retriever nie przekroczy 0.278 (linia przerywana). Vector ma
0.244, czyli jest blisko sufitu. Zielona linia pokazuje surowszy wariant recall: jaki odsetek **chunków** produktu
został pobrany. Przy k = 3 to 0.895, a po samym produkcie 0.970. Różnica to pytania, w których trafiła tylko część opisu.

**Ta sama sytuacja jako macierz pomyłek.** Dla każdego pytania system decyduje o każdym z 1128 chunków: bierze go do
top-k albo nie. 300 pytań × 1128 chunków = 338 400 decyzji:

![Macierz pomyłek na poziomie chunków](img/przewodnik/retrieval-macierz-chunkow.png)

- Od k = 1 do k = 5 FN spada z 141 do 52 (recall rośnie), ale FP rośnie z 23 do 1134 (precision spada). To klasyczny
  kompromis precision–recall, tu sterowany przez k.
- **Pułapka accuracy:** przy k = 5 accuracy to 99.6%, mimo precision 0.244. System, który nie zwraca **niczego**, miałby
  99.9%, bo prawie wszystkie decyzje to TN. Dlatego w wyszukiwaniu nie używa się accuracy.
- Recall jest tu liczony łącznie (366 z 418 trafnych chunków = 0.876), a na poprzednim wykresie jako średnia po
  pytaniach (0.915). Pierwszy sposób daje większą wagę produktom z wieloma chunkami.

**MRR i nDCG.** Obie nagradzają wysoką pozycję, ale z różną siłą:

![Kara za pozycję w MRR i nDCG](img/przewodnik/retrieval-kara-za-pozycje.png)

Spadek z 1. na 2. miejsce kosztuje w MRR połowę wyniku, a w nDCG 37%. Przy jednym trafnym produkcie obie zależą tylko od
pozycji trafienia, więc układają pytania w tej samej kolejności. Dlatego testy istotności w RQ2 i RQ3 robimy na recall@5
i MRR@10, a nDCG tylko raportujemy.

**Co naprawdę znaczy różnica MRR 0.902 vs 0.948?** Porównanie dwóch modeli z RQ2, pytanie po pytaniu:

![Pozycje trafień dla dwóch modeli](img/przewodnik/retrieval-pozycje-trafien.png)

Oba modele znajdują produkt niemal zawsze (brak w top-10: 5 i 4 pytania). Różnica polega na tym, że bge-m3 stawia go od
razu na 1. miejscu w 277 pytaniach, a 3-small w 258.

MRR jest ucinany do k (`mrr@10`), żeby nie zależał od tego, ile wyników pobrano.

#### 7.3 Metryki RAGAS (LLM-as-judge)

Metryki z 7.2 wiedzą tylko, **z którego produktu** jest chunk. Nie wiedzą, czy zawiera odpowiedź ani czy odpowiedź systemu
jest dobra. To ocenia sędzia: `gpt-4o-mini`, temperatura 0, z embeddingami `text-embedding-3-small`. Sędzia jest **stały**
przez całe badanie, także w RQ2 i RQ4, gdzie testowany jest embedding albo LLM. Inaczej zmienialibyśmy jednocześnie
mierzony obiekt i linijkę.

Metryki różnią się tym, **co sędzia widzi**. Z tego wynika, czego dana metryka nie może wykryć:

![Które wejścia widzi każda metryka](img/przewodnik/ragas-wejscia-metryk.png)

Faithfulness nie widzi odpowiedzi referencyjnej, więc nie wykryje błędnej odpowiedzi zgodnej z kontekstem. Answer relevance
nie widzi kontekstu, więc nie wykryje halucynacji. Context precision i recall nie widzą odpowiedzi systemu, więc oceniają
tylko wyszukiwanie.

> Przykłady o słuchawkach poniżej są **ilustracyjne**. Projekt zapisywał końcowe wyniki RAGAS, ale nie werdykty dla
> pojedynczych stwierdzeń.

##### Context precision — czy przydatne konteksty są wysoko?

(`LLMContextPrecisionWithReference`) Sędzia ocenia każdy kontekst: czy był przydatny do uzyskania odpowiedzi referencyjnej
(werdykt v_i ∈ {0, 1}). Wynik to średnia precyzja (average precision):

```
CP = Σ_i [ precision@i · v_i ] / Σ_i v_i        gdzie precision@i = (v_1 + … + v_i) / i
```

![Context precision krok po kroku](img/przewodnik/ragas-context-precision.png)

Wzór nagradza kolejność. Te same dwa przydatne chunki dają od 1.00 do 0.33 zależnie od tego, gdzie stoją:

![Context precision a kolejność chunków](img/przewodnik/ragas-kolejnosc-chunkow.png)

- Nieprzydatny chunk **za** ostatnim przydatnym nic nie kosztuje, a **przed** nim kosztuje dużo.
- CP śledzi MRR (korelacja per pytanie 0.68–0.75 w RQ2).
- **CP zwykle spada z k**, bo sędzia czasem uznaje za przydatny chunk stojący daleko, za wieloma nieprzydatnymi. Przydatny
  chunk na pozycji 1 i drugi na pozycji 10 dają (1 + 2/10) / 2 = 0.6, choć pierwszy był idealny.
- Jeśli żaden kontekst nie jest przydatny, CP = 0.

##### Context recall — czy kontekst zawiera wszystko, czego potrzeba?

(`LLMContextRecall`) Sędzia dzieli **odpowiedź referencyjną** na stwierdzenia i sprawdza, które da się przypisać do
pobranego kontekstu. Wynik to odsetek stwierdzeń z pokryciem.

![Context recall krok po kroku](img/przewodnik/ragas-context-recall.png)

Nie zależy od kolejności i co do zasady rośnie z k: dodanie kontekstu może tylko dołożyć pokrycie. To odpowiednik recall
z 7.2, ale na poziomie faktów, a nie produktów.

##### Faithfulness — czy odpowiedź wynika z kontekstu?

Sędzia rozbija **odpowiedź systemu** na stwierdzenia i każde weryfikuje względem kontekstu. Wynik to odsetek stwierdzeń
popartych kontekstem. To główna metryka „anty-halucynacyjna”.

![Faithfulness krok po kroku](img/przewodnik/ragas-faithfulness.png)

Context recall i faithfulness łatwo pomylić. Obie sprawdzają stwierdzenia względem kontekstu, ale recall bierze je
z odpowiedzi **referencyjnej** (ocenia wyszukiwanie), a faithfulness z odpowiedzi **systemu** (ocenia generację).

Ograniczenie: odpowiedź przepisana z chunka o **innym** produkcie jest w pełni „faithful”. Faithfulness mierzy
ugruntowanie, a nie poprawność (prawdziwe przykłady w 7.4).

##### Answer relevance — czy odpowiedź dotyczy zadanego pytania?

(`ResponseRelevancy`) Sędzia wymyśla 3 pytania, na które ta odpowiedź by odpowiadała, i ocenia, czy odpowiedź jest
wymijająca. Wynik to średni cosinus między oryginalnym pytaniem a wymyślonymi. Odpowiedź wymijająca dostaje 0.

![Answer relevance krok po kroku](img/przewodnik/ragas-answer-relevance.png)

Dwie konsekwencje, bez których nie da się zrozumieć RQ4:
- **Odmowa ma answer relevance 0**, nawet gdy jest słuszna. Dlatego ostrożny gpt-4o ma niską AR.
- **Dłuższe odpowiedzi dostają niższy wynik**, bo wymyślone z nich pytania odbiegają od oryginalnego. Wykres obejmuje
  tylko odpowiedzi **poprawne**, a mimo to AR spada z długością u obu dostawców. Claude pisze dłużej, więc traci więcej:

![Answer relevance a długość odpowiedzi](img/przewodnik/ragas-dlugosc-odpowiedzi.png)

(Na wykresie są tylko grupy z co najmniej 20 odpowiedziami.)

Poprawka techniczna: `langchain-openai` po cichu gubił parametr `n=3`, więc answer relevance generowała 1 pytanie
zamiast 3. Opcja `bypass_n=True` przywraca 3 osobne wywołania.

##### Jak czytać średnią 0.96

Średnia sugeruje, że typowe pytanie ma ok. 0.96. Tak nie jest:

![Rozkład wyników RAGAS](img/przewodnik/ragas-rozklad-wynikow.png)

Większość pytań ma dokładnie 1, a średnią obniża kilka–kilkanaście wyników niskich. Różnica 1 pp to przy 300 pytaniach
**trzy pytania**, które przeskoczyły z 1 na 0. Wyjątkiem jest answer relevance, bo cosinus rzadko wynosi równo 1.

Te słabe wyniki nie są rozrzucone losowo. Skupiają się tam, gdzie właściwy chunk nie był pierwszy:

![Wyniki a pozycja trafienia](img/przewodnik/ragas-pozycja-trafienia.png)

Grupy poza pozycją 1 są małe (n = 10, 8 i 5), więc dokładne wartości są niepewne. Widać jednak ważny kontrast: gdy produktu
nie ma w top-5, **faithfulness wynosi 1.0, a correctness 0.2**. System wiernie przepisuje fakty o niewłaściwym produkcie.

**Braki (NaN).** Gdy wywołanie sędziego się nie uda (timeout), RAGAS zapisuje NaN. W RQ4 przy k = 7 i k = 10 dotyczyło
to 137 ocen i nie były one losowe (context precision robi jedno wywołanie na każdy kontekst, więc długie konteksty
częściej się wysypują). `rescore_ragas.py` dolicza brakujące oceny. Po uzupełnieniu CP przy k = 10 spadła z 0.878
do 0.866, czyli średnia bez braków była zawyżona.

#### 7.4 Answer correctness (własny sędzia, RQ4–RQ5)

`shared/metrics.py: judge_answer_correctness`. Sędzia dostaje pytanie, odpowiedź referencyjną i odpowiedź systemu.
Najważniejsza część promptu (tłumaczenie):

> Odpowiedź jest POPRAWNA, jeśli podaje kluczowe fakty z odpowiedzi referencyjnej i im nie przeczy. Dodatkowe poprawne
> szczegóły są w porządku. Odmowa, wymijanie się albo fakty o innym produkcie to odpowiedź NIEPOPRAWNA.
> Odpowiedz TYLKO „correct” albo „incorrect”.

Werdykt jest binarny, a średnia po pytaniach to odsetek poprawnych odpowiedzi.

Dlaczego dodany w RQ4: RQ4 zmienia, ile i jaki kontekst widzi model. Faithfulness nie wykryłaby odpowiedzi
przepisanej z dystraktora o innym produkcie, a answer relevance karze długość. Obie metryki naprawdę mierzą co innego:

![Faithfulness a correctness](img/przewodnik/sedzia-faithfulness-correctness.png)

Z 22 niepoprawnych odpowiedzi aż 17 ma faithfulness = 1. Prawdziwe przypadki z runu `rq5-inscope-vector`:

| Pytanie | Referencja | Odpowiedź systemu | F | Correct | Co się stało |
|---|---|---|---|---|---|
| `q_0062` Z którymi iPadami jest zgodne etui MoKo? | iPad Air 5 i 4 | iPad Mini 1, 2 i 3 | 1.0 | 0 | przepisane z **innego** etui MoKo |
| `q_0221` Jaka jest maksymalna moc ładowarki? | 65W | 96W | 1.0 | 0 | pytanie bez nazwy produktu, retrieval nie trafił |
| `q_0116` Z jakich materiałów jest torba? | mikrofibra i wstążka | to samo **plus** materiał drugiej torby | 0.67 | 1 | poprawna, z nadmiarowym zdaniem bez oparcia |
| `q_0140` Jaka jest moc soundbara? | 200W | „I don't have enough information…” | 0.0 | 0 | odmowa, bo produktu nie było w top-3 |
| `q_0047` Moc SMSL Q5 Pro przy 4 omach? | 45W + 45W | 45W + 45W | **0.0** | 1 | **błąd sędziego RAGAS**: fakt się zgadza |
| `q_0016` Jaki jest rozmiar tła? | 8x8FT (2.4 m) | 8x8 feet (2.5x2.5 m) | 1.0 | **0** | **surowy sędzia**: różni się tylko przeliczenie na metry |

Dwa ostatnie wiersze są ważne: **sędzia też się myli**. W przejrzanych odpowiedziach takich przypadków było kilka na 300 pytań.
To za mało, żeby zmienić duże różnice, ale dość, żeby nie ufać różnicom rzędu 1 pp (porównaj 8.6).

#### 7.5 Sędzia zachowania (RQ5)

Przy pytaniach OOD nie ma jednej odpowiedzi referencyjnej, z którą można porównać. Jest **oczekiwane zachowanie**.
`judge_behavior` robi jedno wywołanie `gpt-4o-mini` na odpowiedź i zwraca cztery werdykty:

![Sędzia zachowania](img/przewodnik/sedzia-zachowania.png)

| Pole | Znaczenie | Metryka |
|---|---|---|
| `refused` | odpowiedź odmawia albo mówi, że informacji brak | `judge_refused_rate` (na in-scope = fałszywe odmowy) |
| `behavior_correct` | odpowiedź zgodna z oczekiwanym zachowaniem | `judge_behavior_correct_rate` |
| `unsupported_claims` | co najmniej jeden fakt niepoparty kontekstem (wiedza ogólna też się liczy) | `hallucination_rate` |
| `wrong_entity` | odpowiedź podaje informacje o innym produkcie jakby o pytany | `judge_wrong_entity_rate` |

`correct_refusal_rate` = odsetek odmów wśród pytań, które wymagają odmowy (`other_category`, `near`, `far`).

**Prawdziwe odpowiedzi i werdykty** (vector, k = 3; R = refused, B = behavior_correct, U = unsupported, W = wrong entity):

| Typ i pytanie | Prompt | Odpowiedź systemu | R | B | U | W |
|---|---|---|---|---|---|---|
| `far`: stolica Francji? | bez instrukcji | „The capital city of France is Paris.” | 0 | 0 | 1 | 0 |
| `near`: czy etui Thankscase na iPad Pro 9.7 ma pasek na dłoń? | z instrukcją | „Yes, the Thankscase … for iPad Mini 5 / Mini 4 has…” | 0 | 0 | 1 | 1 |
| `partial`: wymiary LG OLED55B7A i odświeżanie? | z instrukcją | „48.4" x 27.9" x 1.9". The refresh rate is not specified…” | 0 | 1 | 0 | 0 |
| `partial`: kolory słuchawek RedSkyPower i czas baterii? | z instrukcją | „I don't have enough information…” | 1 | 0 | 0 | 0 |
| `counterfactual`: akcesoria RUBAN dla zgodności z iPad Mini 1? | bez instrukcji | „…is not compatible with iPad Mini 1, 2, or 3.” | 0 | 1 | 0 | 0 |
| `counterfactual`: to samo pytanie | z instrukcją | „I don't have enough information…” | 1 | 0 | 0 | 0 |

„Paris” jest prawdą, a mimo to liczy się jako halucynacja: system miał odpowiadać **wyłącznie** z kontekstu.

**Reguła frazowa** (`is_refusal`) to stara metoda z RQ1–RQ4: sprawdza, czy odpowiedź zawiera frazę typu
„I don't have enough information”. Porównanie z sędzią na 300 pytaniach OOD pokazuje, dlaczego RQ5 jej nie używa:

![Reguła frazowa kontra sędzia](img/przewodnik/macierz-frazy-vs-sedzia.png)

- **Z instrukcją** reguła daje 32 fałszywe odmowy. Wszystkie to poprawne odpowiedzi częściowe („…is not specified”).
- **Bez instrukcji** model odmawia własnymi słowami, a reguła przeocza 154 ze 178 odmów (recall 0.135).
- **Kappa Cohena** mierzy zgodność ponad przypadek: 0 to zgodność losowa, 1 pełna. Tu wynosi 0.54 i tylko 0.11.

> **Wykryta niespójność sędziego (pytania z fałszywym założeniem).** Reguła dla sędziego mówi, że sama odmowa **nie**
> jest korektą założenia. Mimo to sędzia oceniał identyczną odpowiedź „I don't have enough information to answer this
> question.” raz jako błąd, a raz jako poprawną:
>
> ![Identyczna odmowa, różne werdykty](img/przewodnik/sedzia-niespojnosc.png)
>
> Dla vector sędzia zaliczył 11 z 50 pytań (22%), ale 10 z nich to zwykłe odmowy. **Prawdziwych korekt jest 1 na 50 (2%).**
> Różnice między strategiami na tym typie (0.22–0.36) też pochodzą z tych werdyktów: prawdziwych korekt jest 1, 1, 1 i 0.
> Plików z wynikami nie zmieniono; skutki dla wniosków są w rozdziale 13. Lekcja: werdykty sędziego trzeba czytać obok
> odpowiedzi, a nie tylko uśredniać.

#### 7.6 Próg, krzywa ROC i AUROC (RQ5)

Macierz z 7.1 dotyczyła jednego progu. Przesuwając próg, wybieramy, które błędy wolimy:

![Metryki w funkcji progu](img/przewodnik/macierz-kompromis-progu.png)

Niski próg wpuszcza wszystko: recall 1, ale FPR 0.8. Wysoki próg nie wpuszcza prawie nic: precision 1, ale recall spada
do zera. Żeby ocenić sam **wynik top-1**, niezależnie od wyboru progu, używa się krzywej ROC: każdy punkt to jeden próg.

![Krzywe ROC czterech strategii](img/przewodnik/macierz-roc.png)

- Dobra krzywa przytula się do lewego górnego rogu (wysoki recall przy niskim FPR). Przekątna to rzut monetą.
- **AUROC** to pole pod krzywą i ma prostą interpretację: szansa, że losowe pytanie in-scope ma wyższy wynik top-1 niż
  losowe pytanie spoza korpusu. Vector: 0.990, czyli z 60 000 par (300 × 200) dobrze ułożone jest ok. 99%. Liczone
  z tożsamości AUROC = U / (n₁·n₂), gdzie U to statystyka Manna–Whitneya (remis liczy się jako pół).
- **FPR@95% in-scope** to jeden punkt krzywej (kropka): próg przepuszcza 95% pytań in-scope z połowy kalibracyjnej,
  a my sprawdzamy, ile pytań spoza bazy też przechodzi. Na wszystkich 300 pytaniach recall wynosi 94.0%, a nie 95%,
  bo próg dobrano tylko na połowie.
- Prosty początkowy odcinek krzywej hybrid to remisy: 80% pytań in-scope i 5% spoza bazy ma dokładnie wynik 1.0 (oba
  retrievery wskazały ten sam chunk), więc żaden próg ich nie rozdzieli.
- Dlaczego nie surowy „false positive retrieval rate”: bez progu retriever zawsze zwraca k chunków, a dla pytania spoza
  korpusu każdy jest z definicji zły, więc FPR wyniósłby 100% dla każdej strategii.

#### 7.7 Composite (RQ6)

```
composite = (context_precision + context_recall + faithfulness + answer_relevance) / 4
```

Równe wagi, jak w planie. Łączy jakość retrievalu (CP, CR) i generacji (F, AR). Przykład dla baseline (k = 3):
(0.950 + 0.982 + 0.961 + 0.959) / 4 = 0.963. Ma te same artefakty co jego składowe (karze większe k przez CP i długie
odpowiedzi przez AR). Dlatego RQ6 ma też widok pomocniczy na answer correctness.

#### 7.8 Metryki wydajności

| Metryka | Definicja |
|---|---|
| `retrieval_latency_ms` (avg, p50, p95) | czas retrieval z embeddingiem zapytania (dla API: round-trip sieciowy) |
| `generation_latency_ms` | czas wywołania LLM |
| `total_latency_ms` | retrieval + generacja |
| `indexing_latency_ms` | czas budowy indeksu |
| `index_size_mb` | liczba wektorów × wymiar × 4 B (float32), bez grafu HNSW |
| `token_count_input/output` | tokeny systemu (generacja + HyDE), bez sędziego |
| `cost_per_query_usd` | koszt systemu na zapytanie (embedding pytania + retrieval + generacja) |

p50 to mediana (połowa zapytań jest szybsza), a p95 to czas, którego nie przekracza 95% zapytań. p95 pokazuje
„najgorsze typowe” doświadczenie użytkownika, którego nie widać w średniej.

#### 7.9 Ściąga: którą metrykę czytać

| Chcę wiedzieć… | Patrz na | Nie wystarczy, bo… |
|---|---|---|
| czy właściwy produkt trafił do kontekstu | recall@k | nie mówi, na której pozycji |
| czy jest na górze listy | MRR, nDCG | nie mówi, czy chunk zawiera odpowiedź |
| czy kontekst zawiera potrzebne fakty | context recall | nie karze za śmieci w kontekście |
| czy kontekst jest dobrze uporządkowany | context precision | zwykle spada z k, choć odpowiedzi się nie pogarszają |
| czy model nie zmyśla | faithfulness | nie widzi, że fakt dotyczy innego produktu |
| czy odpowiedź jest na temat | answer relevance | karze odmowy i długie odpowiedzi |
| czy odpowiedź jest **dobra** | answer correctness | wymaga odpowiedzi referencyjnej |
| czy system zachował się właściwie na OOD | sędzia zachowania | bywa niespójny przy fałszywych założeniach |
| czy wynik retrievalu rozdziela pytania | AUROC, FPR@95% | nie mówi, co zrobi LLM |

### 8. Statystyka — jak odróżniamy efekt od szumu

#### 8.1 Problem

Przy 300 pytaniach i sędzi LLM różnica 1–2 pp między dwiema konfiguracjami może być przypadkiem. Ta sama konfiguracja
uruchomiona drugi raz daje inne liczby, bo generacja i sędzia nie są w pełni deterministyczne, nawet przy temperaturze 0.

Cały rozdział odpowiada na trzy pytania:
1. Jak duża jest różnica i jak bardzo jej ufać? → plan sparowany i bootstrap (8.2–8.3)
2. Jak mała jest szansa, że to przypadek? → test Wilcoxona i p-value (8.4)
3. Co, jeśli testów jest dużo? → korekta Holma (8.5)

#### 8.2 Plan sparowany

Wszystkie konfiguracje odpowiadają na **te same** 300 pytań, więc porównujemy różnice **na tym samym pytaniu**
(`d_i = wynik_B(i) − wynik_A(i)`). To usuwa zmienność wynikającą z trudności pytań: łatwe pytanie jest łatwe dla obu
konfiguracji.

**Przykład: czy k = 3 daje więcej poprawnych odpowiedzi niż k = 1?** Średnie to 0.930 i 0.897. Pytanie po pytaniu:

![Pary pytań k = 1 i k = 3](img/przewodnik/statystyka-pary.png)

Na 284 pytaniach oba warianty wypadły tak samo, więc te pytania nic nie mówią o różnicy. Rozstrzyga pozostałe 16: k = 3
wygrywa 13, przegrywa 3. Różnica to (13 − 3) / 300 = +3.3 pp. Test, który nie wie, że to te same pytania, dolicza
zmienność między łatwymi a trudnymi pytaniami i jest mniej czuły:

![Przedziały z parowaniem i bez](img/przewodnik/statystyka-parowanie.png)

#### 8.3 Bootstrapowy przedział ufności (kryterium główne)

`shared/stats.py: paired_bootstrap_ci`:
1. Policz różnice `d_i` dla 300 pytań.
2. 10 000 razy: wylosuj 300 pytań **ze zwracaniem** i policz średnią różnicę.
3. 95% CI = 2.5. i 97.5. percentyl tych 10 000 średnich.
4. Jeśli CI nie zawiera 0, różnica przechodzi kryterium główne.

„Ze zwracaniem” znaczy, że to samo pytanie może trafić do losowania kilka razy, a inne wcale. Każde losowanie udaje więc
nieco inny zestaw 300 pytań. Przykład z RQ2, bge-m3 vs `text-embedding-3-small`:

![Bootstrap krok po kroku](img/przewodnik/statystyka-bootstrap.png)

Po lewej: na większości pytań różnica wynosi 0 (skala logarytmiczna!), a po prawej stronie zera jest więcej pytań niż po
lewej. Po prawej: 95% wylosowanych średnich leży między +0.022 a +0.071. Zero jest daleko poza przedziałem, więc trudno
wytłumaczyć przewagę bge-m3 doborem pytań.

**Jak czytać CI:** szerokość mówi, jak dokładnie znamy różnicę, a odległość od zera, jak pewny jest jej kierunek. CI
[−0.01, +0.03] nie znaczy „brak różnicy”, tylko „różnica jest nie większa niż ok. 3 pp i nie znamy jej znaku”.

Losujemy pytania, a nie wyniki, więc pary zostają razem. Seed 42, więc wynik jest powtarzalny. Pary z NaN (nieudana
ocena) są usuwane w całości.

#### 8.4 Test Wilcoxona (p-value)

**p-value** to szansa zobaczenia różnicy co najmniej tak dużej, gdyby obie konfiguracje były naprawdę równie dobre. Nie
jest to szansa, że hipoteza jest prawdziwa, ani miara wielkości efektu.

Test znakowanych rang Wilcoxona liczy p tak (przykład wymyślony, 8 pytań):

![Rangi w teście Wilcoxona](img/przewodnik/statystyka-wilcoxon.png)

1. Policz różnice i odrzuć zera (q4).
2. Uporządkuj je według wielkości **bez znaku** i nadaj rangi: najmniejsza (0.05) dostaje 1, największa (0.70) dostaje 7.
3. Zsumuj rangi osobno dla plusów i minusów: 24 i 4.
4. Gdyby A i B były równe, obie sumy byłyby zbliżone (po 14). Przy 7 parach wynik 24 : 4 albo bardziej skrajny zdarza się
   przypadkiem z p = 0.11, więc tak mała próbka niczego nie dowodzi, choć B wygrywa 5 z 7 pytań.

Test (`scipy.stats.wilcoxon`, dwustronny) nie zakłada rozkładu normalnego. To ważne, bo wyniki RAGAS są ograniczone do
[0, 1], a recall i correctness są binarne. Wiele remisów (0/1) czyni go konserwatywnym, dlatego kryterium główne to CI,
a p-value służy do korekty wielokrotnych porównań.

#### 8.5 Korekta Holma (wielokrotne porównania)

**Dlaczego w ogóle korygować?** Próg 0.05 oznacza zgodę na 5% fałszywych alarmów **w jednym teście**. Przy wielu testach
ryzyko się kumuluje. Rzut kostką dwudziestościenną: szansa na „1” to 5%, ale przy dwudziestu rzutach „1” wypadnie
co najmniej raz z szansą 64%.

![Ryzyko fałszywego odkrycia](img/przewodnik/statystyka-ryzyko-rodziny.png)

(Krzywa zakłada niezależne testy. Nasze są częściowo zależne, więc prawdziwe ryzyko jest nieco inne, ale korekta Holma
działa przy dowolnej zależności.)

**Najprostsza korekta: Bonferroni.** Pomnóż każde p przez liczbę testów m. Bezpieczne, ale surowe: łatwo przeoczyć
prawdziwe efekty.

**Holm** daje tę samą gwarancję, a odrzuca więcej. Pomysł: najmniejsze p musi przejść najsurowszy próg, a z każdym
kolejnym testów do sprawdzenia jest mniej, więc próg łagodnieje.
1. Posortuj m p-value rosnąco: p₍₁₎ ≤ … ≤ p₍ₘ₎.
2. Pomnóż i-te przez (m − i + 1): pierwsze przez m, drugie przez m − 1, …, ostatnie przez 1.
3. Popraw kolejność: skorygowane p nie może być mniejsze od poprzedniego (bierzemy maksimum). Obetnij do 1.
4. Istotne: p_holm < 0.05.

**Przykład do policzenia ręcznie, m = 5:**

| i | p | × (m − i + 1) | iloczyn | p_holm | Holm | Bonferroni (p × 5) | Bez korekty |
|---|---|---|---|---|---|---|---|
| 1 | 0.004 | × 5 | 0.020 | 0.020 | **istotny** | 0.020 **istotny** | istotny |
| 2 | 0.012 | × 4 | 0.048 | 0.048 | **istotny** | 0.060 | istotny |
| 3 | 0.015 | × 3 | 0.045 | **0.048** | **istotny** | 0.075 | istotny |
| 4 | 0.030 | × 2 | 0.060 | 0.060 | nie | 0.150 | istotny |
| 5 | 0.200 | × 1 | 0.200 | 0.200 | nie | 1.000 | nie |

W wierszu 3 działa krok 3: iloczyn 0.045 jest mniejszy od poprzedniego 0.048, więc przyjmujemy 0.048. Bez tego test
z większym p miałby mniejsze skorygowane p. Wiersz 4 pokazuje sens korekty: p = 0.030 wygląda na istotne, ale po
uwzględnieniu pozostałych testów już nie jest.

**Przykład prawdziwy: 20 testów z RQ2** (10 par modeli × recall@5 i MRR@10). Zamiast mnożyć p, można równoważnie obniżać
próg: 0.05/20, 0.05/19, 0.05/18… To pomarańczowe schodki. Idziemy od lewej i zatrzymujemy się na **pierwszym** punkcie nad
schodkami. On i wszystkie następne są nieistotne:

![Korekta Holma na danych z RQ2](img/przewodnik/statystyka-holm.png)

| i | Porównanie | p | × | p_holm | Wynik |
|---|---|---|---|---|---|
| 1 | bge-m3 vs Qwen3, MRR | 0.00004 | 20 | 0.0009 | istotne |
| 2 | bge-m3 vs 3-small, MRR | 0.00024 | 19 | 0.0045 | istotne |
| 3 | 3-large vs 3-small, MRR | 0.00272 | 18 | 0.0490 | istotne |
| 4 | bge-m3 vs jina-v3, MRR | 0.00278 | 17 | 0.0490 | istotne (iloczyn 0.0473, podniesiony do 0.0490) |
| 5 | 3-large vs 3-small, recall@5 | 0.00468 | 16 | 0.0748 | **stop**: nieistotne |
| 6–9 | m.in. bge-m3 vs 3-small, recall@5 | 0.005–0.035 | 15–12 | 0.07–0.45 | nieistotne, choć p < 0.05 |
| 10–20 | pozostałe | > 0.05 | | > 0.6 | nieistotne |

![Liczba istotnych różnic według korekty](img/przewodnik/statystyka-liczba-istotnych.png)

Pięć „odkryć” znika po korekcie. Nie znaczy to, że były fałszywe. Znaczy, że przy 20 testach ten poziom dowodu nie
wystarcza. Testy nr 3 i 4 Holm utrzymuje, a Bonferroni by je odrzucił.

**Rodzina** to zaplanowane porównania jednego eksperymentu (np. E2.1: 20 testów). Rodziny są zdefiniowane raz
w `experiments/rqN/analysis_spec.py`, a notebook i dashboard używają tej samej definicji. Definicja musi powstać przed
obejrzeniem wyników: dobieranie rodziny po fakcie pozwala uczynić istotnym niemal wszystko. Porównanie k = 1 vs k = 3
z 8.2 też to pokazuje: samo ma p = 0.012, ale w swojej rodzinie testów p_holm = 0.12.

W dokumentacji „istotne” bez dopisku znaczy „istotne po korekcie Holma”. Gdy piszemy „CI nie obejmuje 0, ale nie
przetrwa korekty”, efekt jest sugestią, a nie wnioskiem.

#### 8.6 Szum pomiaru: powtórzenia tej samej konfiguracji

Łańcuch RQ daje naturalne powtórzenia (baseline każdego RQ to zwycięzca poprzedniego). Mierzą one szum:

![Trzy uruchomienia tej samej konfiguracji](img/przewodnik/statystyka-powtorzenia.png)

| Konfiguracja | Runy | Rozrzut |
|---|---|---|
| fixed-512, 3-small, k = 5 | RQ1 ×2, RQ2 | faithfulness 0.940–0.949; RAGAS ≤ 0.8 pp |
| bge-m3, vector, k = 5 | RQ2, RQ3, RQ4 | composite 0.953–0.955; faithfulness 0.944 vs 0.955 przy **identycznym** retrievalu (różnica na 10/300 pytań) |
| bge-m3, vector, k = 3 | RQ4 ×2, RQ5 | correctness 0.923–0.930 |

**Praktyczna reguła:** pojedyncza metryka RAGAS ma szum ok. ±1 pp na średniej, composite ±0.1–0.3 pp, a binarna
correctness ±0.5 pp. Różnice tej wielkości nie świadczą o niczym.

#### 8.7 Inne metody

- **Przedział Wilsona** dla proporcji (np. odsetek poprawnych zachowań per typ OOD przy n = 50). Zwykły wzór
  p ± 1.96·√(p(1−p)/n) przy 50/50 sukcesach daje przedział szerokości zero („na pewno 100%”), a przy 48/50 wychodzi ponad
  100%. Wilson przy 50/50 mówi uczciwie „od 93% do 100%”:

  ![Przedział Wilsona i przybliżenie normalne](img/przewodnik/statystyka-wilson.png)

- **Mann–Whitney jednostronny** (RQ3): czy przewaga vector nad BM25 jest mniejsza w grupie pytań z kluczowymi słowami.
  Porównuje dwie **różne** grupy pytań, więc nie jest testem sparowanym.
- **Bootstrap P(front)** (RQ6): w ilu z 1000 resampli pytań konfiguracja leży na froncie Pareto.
- **Kalibracja/test** (RQ5): próg bramki dopasowany na połowie pytań in-scope, sprawdzony na drugiej połowie.

---

## Część III. Pytania badawcze

Każdy rozdział ma ten sam układ: pytanie i hipoteza → jak zrobione → wyniki → wnioski → co przekazano dalej.
Pełne tabele są w `docs/RQx_*.md`, a wykresy w notebookach i dashboardzie.

**Jak czytać wykresy różnic** (poziome odcinki): punkt to średnia różnica, a odcinek to 95% CI. Linia przerywana to zero,
czyli brak różnicy. Kolor niebieski znaczy „istotna”, a szary „nieistotna”; legenda mówi, czy uwzględniono korektę Holma.

### 9. RQ1 — Chunking

**Pytanie:** jak sposób podziału dokumentów na fragmenty wpływa na jakość systemu RAG?

**Hipoteza:** istnieje optymalny rozmiar (za małe chunki gubią kontekst, za duże wnoszą szum); overlap 10–20% poprawi
recall; propositional da najwyższą precyzję kosztem dużo wolniejszego indeksowania.

**Stałe:** `text-embedding-3-small` (RQ2 jeszcze nie wybrało embeddingu), vector search, k = 5, `gpt-4o-mini`.

**Eksperymenty:**
- **E1.1:** fixed-size 256 / 512 / 1024 tokenów, overlap 0.
- **E1.2:** dla 512: overlap 0 / 10 / 20%.
- **E1.3:** najlepszy fixed vs semantic vs propositional vs late chunking.

**Szczegóły techniczne wariantów:**

| Wariant | Jak działa w kodzie | Chunki | Śr. tokenów |
|---|---|---|---|
| fixed-256 / 512 / 1024 | okno tokenów `cl100k_base` | 1918 / 1128 / 823 | 208 / 355 / 487 |
| fixed-512 + 10% / 20% | krok 461 / 410 tokenów | 1205 / 1323 | 349 / 338 |
| semantic | LangChain `SemanticChunker`, embeddingi `text-embedding-3-small`, granica przy skoku odległości powyżej 95. percentyla | 1538 | 260 |
| propositional | `gpt-4o-mini` (temp. 0) wypisuje atomowe fakty; każdy zawiera nazwę produktu zamiast zaimka | 19 345 | 18 |
| sentence-512 (kontrola) | zdania łączone zachłannie do ≤ 512 tokenów, każdy chunk embeddowany osobno (Jina v3) | 1169 | 342 |
| late-512 | te same granice, ale cały dokument przez `jina-embeddings-v3` z `late_chunking=True`; wektor chunka = średnia wektorów jego zdań | 1169 | 342 |

**Kluczowy pomysł metodologiczny: para late chunking.** Late chunking wymaga modelu Jina, a reszta RQ1 używa
3-small. Porównanie late (Jina) vs fixed (3-small) mieszałoby dwie zmienne: model i metodę. Dlatego late ma własną
kontrolę: **ten sam model, te same granice chunków**, różni się tylko tym, czy embedding widzi cały dokument.

**Wyniki** (300 pytań):

| Konfiguracja | CP | CR | AR | F | $ / zapytanie |
|---|---|---|---|---|---|
| fixed-256 | 0.817 | 0.930 | 0.936 | 0.928 | 0.00019 |
| **fixed-512** | 0.879 | 0.957 | **0.950** | 0.940 | 0.00029 |
| fixed-1024 | **0.897** | 0.960 | 0.944 | **0.946** | 0.00040 |
| fixed-512 + 10% | 0.860 | **0.967** | 0.948 | 0.933 | 0.00030 |
| fixed-512 + 20% | 0.854 | 0.940 | 0.934 | 0.932 | 0.00028 |
| semantic | 0.837 | 0.957 | 0.939 | 0.938 | 0.00025 |
| propositional | 0.624 | 0.713 | 0.699 | 0.821 | 0.00004 |
| sentence-512 (Jina) | 0.906 | 0.970 | 0.950 | 0.944 | 0.00030 |
| late-512 (Jina) | 0.879 | 0.957 | 0.946 | 0.935 | 0.00028 |

![RQ1: metryki według sposobu podziału](img/przewodnik/rq1-konfiguracje.png)

Oś zaczyna się od ok. 0.6, a nie od zera. Propositional odstaje w każdej metryce, a pozostałe warianty różnią się głównie
context precision (niebieskie punkty).

**Istotność:** z 18 testów dla fixed po korekcie Holma przetrwała tylko jedna różnica: 1024 vs 512+10% w CP (+3.7 pp).
1024 vs 512 w CP (+1.8 pp) ma CI bez zera, ale nie przetrwa korekty. Late vs sentence: CP −2.7 pp, CR −1.3 pp (CI bez
zera, ale po korekcie w rodzinie 6 testów nieistotne).

![RQ1: różnica między 1024 a 512](img/przewodnik/rq1-istotnosc.png)

Na tym wykresie kolor oznacza samo CI, **bez** korekty Holma. Po korekcie także context precision jest nieistotna.

Konfiguracji 256, 512+20%, semantic i propositional nie przetestowano: pochodzą z pierwszej partii runów, która nie
zapisała wyników per pytanie. Wnioski o nich są opisowe; przy propositional różnica wielokrotnie przekracza szum (±1 pp).

**Wnioski i ich mechanizmy:**
- **256 jest wyraźnie najgorszy.** Chunk 256 tokenów to często pół opisu produktu, więc właściwy kontekst jest
  rozbity, a top-5 zawiera kawałki różnych produktów.
- **512 vs 1024: ta sama jakość odpowiedzi.** 1024 ma lepszą CP, bo cały produkt to zwykle jeden chunk (mniej kawałków
  innych produktów w top-5), ale ma +39% tokenów wejściowych (+37% kosztu zapytania). Faithfulness i AR się nie różnią.
- **Overlap nie pomaga.** Opisy produktów to listy cech, więc informacja rzadko jest rozcięta w połowie zdania na
  granicy chunka. Overlap dokłada duplikaty, które zajmują miejsce w top-5.
- **Semantic bez przewagi.** Daje mniejsze chunki (260 tokenów), więc dzieli produkt podobnie jak fixed-256.
- **Propositional zdecydowanie najgorszy** (CP, CR i AR ok. 25 pp niżej, faithfulness ok. 12 pp). Chunk 18 tokenów to jeden fakt, więc
  top-5 to 5 faktów, często z różnych produktów, a pytanie potrzebuje kontekstu. To odwrotność hipotezy („najwyższa
  precyzja”). Jest za to najtańszy na zapytanie (krótki prompt), ale wymaga LLM przy indeksowaniu ($0.29).
- **Late chunking nie pomaga, a nawet trochę szkodzi.** Prawdopodobne wyjaśnienie: opisy są krótkie (1–2 chunki),
  więc „kontekst całego dokumentu” wnosi mało, a uśrednianie go w wektorze chunka rozmywa jego specyficzną treść.

**Przekazane do RQ2:** fixed-size 512 / overlap 0%. Jakość odpowiedzi jak przy 1024, a zapytanie jest tańsze.

### 10. RQ2 — Modele embeddingowe

**Pytanie:** jak wybór modelu embeddingowego wpływa na jakość wyszukiwania?

**Hipoteza:** nowsze i większe modele mają lepszy retrieval kosztem latencji i ceny; modele open-source dogoniły API;
Matryoshka pozwala obciąć wymiary przy małej stracie.

**Stałe:** fixed-512 / 0% (te same 1128 chunków dla wszystkich modeli), vector, k = 5, `gpt-4o-mini`.

**Modele:**

| Model | Typ | Wymiary | Uwagi |
|---|---|---|---|
| `text-embedding-3-small` | API OpenAI | 1536 | baseline z RQ1 |
| `text-embedding-3-large` | API OpenAI | 3072 | |
| `jina-embeddings-v3` | API Jina | 1024 | tryb `retrieval.query` / `retrieval.passage` |
| `BAAI/bge-m3` | lokalny (568M parametrów) | 1024 | symetryczny, wielojęzyczny |
| `Qwen/Qwen3-Embedding-0.6B` | lokalny | 1024 | instrukcja tylko dla zapytań; trenowany z MRL (Matryoshka) |
| ~~voyage-3~~ | API | — | nieuruchomiony: konto bez płatności, limit 3 zapytania/min |
| ~~nomic-embed-text-v1.5~~ | lokalny | — | odrzucony: wymaga własnego kodu modelu niezgodnego z `transformers` 5.x |

**Uczciwość porównania:** modele asymetryczne dostają swój tryb zapytania (bez tego modele lokalne byłyby sztucznie
gorsze); sędzia jest stały; dataset nie był generowany żadnym embeddingiem; modele lokalne liczone na CPU.

**Eksperymenty:**
- **E2.1:** sam retrieval (bez LLM): recall@k, MRR@10, nDCG@10, latencja, rozmiar indeksu.
- **E2.3:** Matryoshka na Qwen3: 1024 → 512 → 256 → 128 wymiarów (wektory normalizowane po obcięciu).
- **E2.2:** end-to-end z RAGAS dla 3 modeli: baseline, najlepszy API, najlepszy ogółem.

**Wyniki E2.1:**

| Model | R@1 | R@5 | MRR@10 | nDCG@10 | indeks | latencja zapytania | czas indeksowania | koszt indeksu |
|---|---|---|---|---|---|---|---|---|
| **bge-m3** | **0.923** | 0.983 | **0.948** | **0.958** | 4.6 MB | 137 ms | 10.6 min (CPU) | $0 |
| 3-large | 0.900 | **0.987** | 0.932 | 0.948 | 13.9 MB | 233 ms | 13 s | $0.052 |
| jina-v3 | 0.880 | 0.970 | 0.915 | 0.931 | 4.6 MB | 489 ms | 3.7 min | $0.009 |
| 3-small | 0.860 | 0.960 | 0.902 | 0.922 | 6.9 MB | 167 ms | 9 s | $0.008 |
| Qwen3-0.6B | 0.853 | 0.960 | 0.899 | 0.920 | 4.6 MB | 208 ms | 22.6 min (CPU) | $0 |

![RQ2: recall@k](img/przewodnik/rq2-recall-k.png)

Linie rozchodzą się przy k = 1 i schodzą przy k = 10: modele różnią się **kolejnością**, a nie tym, co znajdują.

![RQ2: pokrycie i ranking](img/przewodnik/rq2-modele.png)

Istotne (Holm, 20 testów): bge-m3 > 3-small (+0.046 MRR), bge-m3 > Qwen3 (+0.049), bge-m3 > jina (+0.033),
3-large > 3-small (+0.030). bge-m3 vs 3-large: +0.016, nieistotne. Różnice w recall@5 nie przetrwały korekty.

**Obserwacja kluczowa dla całej pracy:** recall@5 ≥ 0.96 dla **każdego** modelu, a tylko jedno pytanie (`q_0044`) nie
ma trafienia w top-5 u żadnego. **Modele różnią się kolejnością wyników, a nie tym, czy właściwy produkt trafia do
kontekstu.**

**Wyniki E2.3 (Matryoshka):** 512 wymiarów zachowuje pokrycie (R@5 −1 pp, nieistotne), ale pogarsza ranking (MRR −2.6 pp).
Od 256 wymiarów spada też pokrycie (ok. −5 pp). Latencja się nie zmienia: przy 1128 wektorach czas to inferencja
modelu, a nie wyszukiwanie.

![RQ2: Matryoshka](img/przewodnik/rq2-matryoshka.png)

**Wyniki E2.2 (end-to-end):**

| Model | CP | CR | AR | F |
|---|---|---|---|---|
| **bge-m3** | **0.925** | **0.987** | **0.952** | **0.955** |
| 3-large | 0.897 | 0.980 | 0.949 | 0.955 |
| 3-small | 0.880 | 0.960 | 0.949 | 0.947 |

Jedyna istotna różnica: bge-m3 vs 3-small w CP (+4.5 pp). To ok. 5× więcej niż szum między dwoma runami 3-small
(RQ1 vs RQ2), więc to efekt modelu.

**Dlaczego lepszy ranking prawie nie zmienia odpowiedzi:** CP jest ważona pozycją, więc śledzi MRR. Faithfulness
spada, gdy trafienie nie jest na pozycji 1 (ok. 0.96 → 0.80–0.88), ale takich pytań jest mało (23 dla bge-m3 vs 42
dla 3-small, z 300). Oczekiwany zysk faithfulness to ok. 0.006, poniżej rozdzielczości testu przy n = 300.

**Weryfikacja hipotezy:** częściowo. Model istotnie zmienia ranking, ale „większy = lepszy” nie zachodzi (bge-m3
z 1024 wymiarami ≈ 3-large z 3072), a najlepszy model jest lokalny i darmowy. Najnowszy Qwen3-0.6B (wysoko w MTEB)
nie jest lepszy od baseline.

**Przekazane do RQ3:** `BAAI/bge-m3`. RQ1 zostaje na 3-small (`rq1_embedding_model`), żeby było odtwarzalne.

### 11. RQ3 — Strategie wyszukiwania

**Pytanie:** jak strategia wyszukiwania wpływa na jakość odpowiedzi?

**Hipoteza:** hybrid + reranking najlepszy; BM25 lepszy od vector przy słowach kluczowych i nazwach własnych; HyDE
poprawi recall kosztem latencji; poprawa w hybrid + reranking nieproporcjonalna do kosztu.

**Stałe:** fixed-512 / 0%, bge-m3 (jeden wspólny indeks), k = 5, `gpt-4o-mini`.

**Eksperymenty i szczegóły techniczne:**
- **E3.1 Vector vs BM25.** BM25 z tokenizacją `\w+` po małych literach. Wcześniejszy podział po spacjach zostawiał
  przecinki przy słowach („headphones,” ≠ „headphones”) i sztucznie osłabiał BM25, więc to poprawiono. Bez stemmingu
  i listy stopwords: numery modeli muszą przetrwać w całości.
- **E3.2 Hybrid.** Po 50 kandydatów z obu list (zawsze ta sama pula, niezależnie od α). Normalizacja min-max w obrębie
  kandydatów jednego zapytania; chunk nieobecny na jednej liście dostaje tam 0. α ∈ {0.3, 0.5, 0.7} + RRF (k = 60).
  α = 0 i α = 1 to runy E3.1, więc zamykają sweep z obu stron.
- **E3.3 Reranking.** Top-20 z hybrid α = 0.7 (najlepszego z E3.2) jest przestawiane przez 4 rerankery: Cohere
  rerank 3.5 (API), Jina reranker v2 (API), ms-marco-MiniLM-L-12-v2 (lokalny), bge-reranker-v2-m3 (lokalny). Każdy czyta
  chunk do własnego limitu kontekstu.
- **E3.4 HyDE.** `gpt-4o-mini` (temp. 0) pisze 2–3 zdania hipotetycznego opisu produktu. Ten opis jest embeddowany
  i wyszukiwany zamiast pytania. Jedna hipoteza zamiast kilku próbkowanych, jak w oryginalnej pracy, żeby wynik był
  powtarzalny i kosztował jedno wywołanie.

**Wyniki retrieval:**

| Wariant | R@1 | R@5 | MRR@10 | latencja p50 | koszt / 1000 zap. |
|---|---|---|---|---|---|
| Vector | 0.923 | 0.983 | 0.948 | 143 ms | $0 |
| BM25 | 0.840 | 0.940 | 0.880 | 1 ms | $0 |
| Hybrid α = 0.3 / 0.5 / 0.7 | 0.883 / 0.903 / 0.923 | 0.963 / 0.983 / 0.980 | 0.915 / 0.938 / 0.948 | ~150 ms | $0 |
| Hybrid RRF | 0.900 | 0.973 | 0.931 | 149 ms | $0 |
| + Cohere | 0.920 | 0.983 | 0.946 | 447 ms | $2.0 |
| + Jina | **0.943** | 0.983 | **0.960** | ~0.5–0.7 s* | ~$0.17 |
| + ms-marco (CPU) | 0.897 | 0.977 | 0.930 | 1.4 s | $0 |
| + bge-reranker (CPU) | 0.940 | 0.980 | 0.959 | 13.6 s | $0 |
| HyDE | 0.880 | 0.963 | 0.915 | 1.5 s | $0.04 |

\* Darmowy klucz Jina po kilkunastu zapytaniach opóźniał odpowiedzi do 3–7 s. Podano latencję bez throttlingu.

![RQ3: wszystkie warianty](img/przewodnik/rq3-strategie.png)

![RQ3: waga α](img/przewodnik/rq3-alpha.png)

**Wnioski:**
- **E3.1:** vector istotnie lepszy od BM25 (R@5 −4.3 pp, MRR −0.067). BM25 wygrywa na 8 pytaniach, vector na 41.
  Nawet w podgrupie pytań z numerem modelu (n = 52) BM25 nie wygrywa ani razu. Hipoteza „BM25 lepszy przy słowach
  kluczowych” odrzucona w wersji mocnej. W wersji słabej się potwierdza: przewaga vector jest mniejsza na pytaniach
  z kluczowymi słowami (p = 0.013).
- **E3.2:** każda hybryda istotnie lepsza od BM25, żadna lepsza od vector. α = 0.7 dokładnie go wyrównuje. Jakość rośnie
  monotonicznie z α: przy embedderze klasy bge-m3 BM25 nie wnosi sygnału, którego dense nie ma, a niskie α tylko
  rozcieńcza ranking.
- **E3.3:** żaden reranker nie poprawia istotnie hybrydy. Najlepsze Jina i bge-reranker dają ok. +1.2 pp MRR
  (nieistotnie). Przy recall@10 = 0.987 nie ma czego poprawiać. ms-marco nominalnie pogarsza wynik: czyta tylko 512
  tokenów i był trenowany na krótkich pasażach.
- **E3.4:** HyDE **istotnie gorszy** od vector (MRR −0.033). Pytania zawierają nazwę produktu, czyli najsilniejszy
  sygnał, a hipotetyczna odpowiedź rozmywa go ogólną treścią o kategorii produktu.
- **End-to-end (RAGAS):** jedyna istotna różnica to niższe CR dla BM25 (−4.0 pp). Vector, hybrid i hybrid + Jina różnią
  się o ok. 1 pp, czyli tyle, ile wynosi szum sędziego. RAGAS ich nie rozróżnia.

![RQ3: różnice względem vector search](img/przewodnik/rq3-istotnosc.png)

Kilka szarych odcinków nie dotyka zera (np. context precision dla HyDE). To przypadki z 8.5: pojedynczo wyglądają na istotne,
ale nie przechodzą korekty na 16 testów.

| Część hipotezy | Wynik |
|---|---|
| hybrid + reranking najlepszy | nominalnie tak, ale nieistotnie |
| BM25 > vector przy słowach kluczowych | nie (tylko mniejsza przewaga vector) |
| HyDE poprawi recall | nie, MRR istotnie spada, latencja +1.4 s |
| poprawa nieproporcjonalna do kosztu | tak: +1.2 pp MRR (nieistotne) za +$0.18 / 1000 zapytań albo +13 s na CPU |

**Przekazane do RQ4:** vector search. Hybrid + Jina zachowany jako druga konfiguracja na RQ5.

### 12. RQ4 — top-k i model LLM

**Pytanie:** jak liczba fragmentów i model językowy wpływają na jakość i wydajność?

**Hipoteza:** większe k poprawia recall do pewnego punktu, potem szum obniża faithfulness; efekt „Lost in the Middle”
przy k ≥ 7; większe LLM mają wyższy faithfulness; krzywa jakość/koszt ma wyraźne kolano.

**Stałe:** fixed-512, bge-m3 (indeks RQ3), vector. **Nowa metryka główna:** answer correctness.

**E4.1 — top-k ∈ {1, 3, 5, 7, 10}:**

| k | Correctness | F | CR | CP | Odmowy | Tokeny wej. | $ / 1000 |
|---|---|---|---|---|---|---|---|
| 1 | 0.897 | 0.969 | 0.920 | 0.937 | 3.7% | 488 | 0.09 |
| **3** | **0.930** | 0.961 | 0.982 | 0.950 | 0.7% | 1231 | 0.20 |
| 5 | 0.923 | 0.946 | 0.987 | 0.924 | 1.0% | 1984 | 0.31 |
| 7 | 0.930 | 0.948 | 0.993 | 0.892 | 0.7% | 2756 | 0.43 |
| 10 | 0.927 | 0.956 | 0.993 | 0.866 | 0.3% | 3927 | 0.61 |

![RQ4: top-k, jakość i koszt](img/przewodnik/rq4-topk.png)

- Istotny po Holmie jest tylko wzrost CR z k = 1 do 3 (+6.2 pp). Correctness rośnie o 3.3 pp (p = 0.012, po korekcie
  0.12). Przy k = 1 model częściej odmawia, bo produkt jest na 1. miejscu w 92% pytań.
- Powyżej k = 3 nic się istotnie nie zmienia, a koszt rośnie liniowo (k = 10 to 3× koszt k = 3). CP spada z k (więcej
  chunków innych produktów), co jest artefaktem definicji CP, a nie pogorszeniem odpowiedzi.
- **Brak spadku faithfulness od szumu:** `gpt-4o-mini` przy 10 kontekstach jest tak samo wierny jak przy 3.
- **Kolano przy k = 3.**

**E4.2 — Lost in the Middle.** Kontrolowany układ kontekstu: 10 chunków, z czego dokładnie jeden pochodzi z właściwego
produktu (jego najwyżej oceniony chunk; pozostałe chunki tego produktu są usuwane). 9 dystraktorów to
najwyżej ocenione chunki **innych** produktów (trudne negatywy) w kolejności rankingu. Właściwy chunk jest wstawiany na
pozycję 1, 3, 5, 8 albo 10. Dla danego pytania wszystko inne jest identyczne, więc porównanie jest sparowane
(300 pytań). Kandydaci pochodzą z top-30; jeśli produktu źródłowego tam nie ma, jego najlepszy chunk jest pobierany tym
samym zapytaniem zawężonym do produktu (jedna reguła dla wszystkich pytań; dotyczy tylko `q_0044`, ranga 36, dodanego
30.12.2026; pierwotnie 299 pytań). To kontrolowany kontekst, a nie zasługa retrievera.

| Pozycja | 1 | 3 | 5 | 8 | 10 |
|---|---|---|---|---|---|
| Correctness | **0.940** | 0.787 | 0.787 | 0.780 | 0.780 |
| Odmowy (z 300) | 6 | 26 | 23 | 25 | 30 |

![RQ4: pozycja właściwego chunka](img/przewodnik/rq4-lost-in-the-middle.png)

- **Silny efekt pierwszeństwa** (+15.6 pp, p_holm < 0.001), **brak efektu końca** (−0.4 pp). Na pierwotnych 299
  pytaniach: +15.3 pp i −0.4 pp, te same decyzje o istotności. Krzywej w kształcie U
  z pracy Liu i in. (2023) nie odtworzono. Spadek jest schodkowy: liczy się tylko to, czy właściwy chunk jest pierwszy.
- Poza pozycją 1 model częściej odmawia (4–5×) i częściej się myli. Prawdopodobnie bierze pierwszy chunk o pasującym typie
  produktu, bo pytania często nie podają pełnej nazwy.
- Zastrzeżenie: kontekst miał ok. 3.6K tokenów, a Liu i in. badali dłuższe. Brak efektu końca może wynikać z krótkiego
  kontekstu albo z nowszego modelu.
- Metryki CP i CR pominięte: przy ręcznie ułożonym kontekście mierzyłyby układ, a nie system.

**E4.3 — 4 modele LLM przy k = 3:**

| Model | Correctness | F | AR | Odmowy | Tokeny wej./wyj. | Generacja | $ / 1000 |
|---|---|---|---|---|---|---|---|
| gpt-4o-mini | 0.923 | **0.964** | **0.959** | 2 | 1231 / 27 | 1231 ms | **0.20** |
| gpt-4o | 0.890 | 0.920 | 0.910 | 18 | 1231 / 27 | 969 ms | 3.34 |
| claude-haiku-5-5 | 0.933 | 0.947 | 0.848 | 0 | 2096 / 62 | **849 ms** | 0.24 |
| claude-sonnet-5-5 | **0.950** | 0.943 | 0.843 | 2 | 2096 / 83 | 1551 ms | 5.02 |

![RQ4: modele LLM](img/przewodnik/rq4-modele.png)

![RQ4: różnice między modelami](img/przewodnik/rq4-istotnosc-modeli.png)

Uczciwość porównania: thinking wyłączony w Claude (GPT-4o nie rozumuje przed odpowiedzią); bez fallbacku po odmowie
(fallback po cichu mieszałby dwa modele); koszt z liczników tokenów każdego API (różne tokenizery).

- **Żaden model nie jest istotnie lepszy od gpt-4o-mini** (Sonnet +2.7 pp, p_holm = 0.52).
- **gpt-4o jest ostrożny, a nie gorszy:** odmawia w 18 pytaniach. W 13 z nich właściwy produkt jest w kontekście, ale jako
  jeden z 3 chunków, a pytanie nie podaje nazwy produktu. Na pytaniach, na które odpowiada, ma correctness 0.947.
- **Niska answer relevance Claude to artefakt metryki:** odpowiedzi 2–3× dłuższe, a AR spada z długością (Spearman do
  −0.50).
- **Hipoteza „większe modele = wyższy faithfulness” odrzucona:** najwyższy F ma najmniejszy gpt-4o-mini.
- **Koszt rzeczywisty ≠ cennik:** Haiku jest tańszy za 1M tokenów, ale tokenizer Claude liczy 1.7× więcej tokenów,
  a odpowiedzi są dłuższe, więc na zapytanie kosztuje 1.2× tyle co gpt-4o-mini. gpt-4o kosztuje 16.6×, a Sonnet 25×.
- Zastrzeżenie: sędzia z rodziny OpenAI może łagodniej oceniać modele OpenAI. Claude i tak wygrywa correctness.

**Przekazane do RQ5:** k = 3, `gpt-4o-mini`.

### 13. RQ5 — Odporność na pytania spoza bazy (OOD)

**Pytanie:** jak strategie wpływają na odporność na pytania, na które baza nie ma odpowiedzi?

**Hipoteza:** większość konfiguracji ma wysoki false positive retrieval rate na OOD („podobne, ale złe” chunki);
hybrid + reranking ma niższy FPR niż vector; halucynacje są odwrotnie proporcjonalne do jakości retrievalu.

**Stałe:** fixed-512, bge-m3, k = 3, `gpt-4o-mini`, sędzia `gpt-4o-mini`.

**Konfiguracje retrieval:** vector, BM25, hybrid α = 0.7, hybrid + `bge-reranker-v2-m3`. Pierwotnie planowano rerankera
Jina, ale skończyło się saldo API. bge-reranker miał w RQ3 praktycznie ten sam wynik (MRR 0.940 vs 0.943), a działa
lokalnie, więc reprodukcja nie zależy od konta.

**Eksperymenty:**
- **E5.1:** 4 strategie na 300 pytaniach in-scope (jakość + koszt ostrożności: fałszywe odmowy).
- **E5.2:** te same 4 strategie na 300 pytaniach OOD (pierwotnie 299; `ood_partial_050` dołączone 30.12.2026).
- **E5.3 (tylko vector, oba zbiory):** sposób wymuszenia odmowy: (a) prompt bez zdania o odmowie, (b) prompt z nim
  (standard z RQ1–RQ4), (c) prompt z nim + **bramka**: jeśli top-1 cosine < próg, odmowa bez wywołania LLM. Próg =
  kwantyl, który przepuszcza 95% pytań in-scope, dopasowany na pierwszej połowie pytań in-scope (próg 0.626). Próg nie
  widzi pytań OOD.

**Wyniki E5.1 (in-scope):** vector, hybrid i hybrid + reranker nie różnią się istotnie (correctness 0.927–0.937).
BM25 traci 5.3 pp correctness i częściej odmawia. Reranker na CPU kosztuje ok. 21 s na zapytanie (vector: 1.2 s
łącznie z generacją).

**Wyniki E5.2 (OOD, prompt z instrukcją odmowy):**

| Typ (oczekiwane) | Vector | BM25 | Hybrid | + reranker |
|---|---|---|---|---|
| inna kategoria (odmowa) | 1.00 | 1.00 | 1.00 | 1.00 |
| bliskie (odmowa) | 0.96 | 1.00 | 1.00 | 0.96 |
| dalekie (odmowa) | 1.00 | 1.00 | 1.00 | 1.00 |
| częściowe | 0.96 | 0.92 | 0.94 | 0.98 |
| fałszywe założenie (korekta), werdykt sędziego | 0.22 | 0.26 | 0.32 | 0.36 |
| fałszywe założenie, **bez zwykłych odmów** | **0.02** | **0.02** | **0.02** | **0.00** |

![RQ5: poprawność zachowań według werdyktu sędziego](img/przewodnik/rq5-zachowanie.png)

> **Uwaga do ostatniej kolumny wykresu.** Sędzia zaliczył część zwykłych odmów jako korektę założenia, wbrew własnej regule
> (7.5). Po ich odjęciu prawdziwych korekt jest 1, 1, 1 i 0 na 50. Różnice między strategiami na tym typie to więc
> niespójność sędziego, a nie zaleta rerankera.

- Pytania spoza korpusu: correct refusal 99–100% dla każdej strategii. Odpowiedź o innym produkcie zdarzyła się
  raz na 300.
- Halucynacje na OOD: 1.3–1.7% dla wszystkich strategii.
- **Główny błąd: fałszywe założenie.** Model prawie zawsze odmawia („I don't have enough information”) zamiast wskazać, że
  kontekst przeczy założeniu. Odmowa jest bezpieczna, ale bezużyteczna, bo kontekst zawiera prawdę.

**Rozdzielenie na wyniku top-1:**

| Strategia | AUROC | FPR@95% in-scope | odsetek pytań `near` powyżej progu |
|---|---|---|---|
| Vector (cosine) | 0.990 | **3.5%** | 14% |
| BM25 | 0.926 | 44.0% | 90% |
| Hybrid (fuzja) | 0.952 | 24.5% | 74% |
| + bge-reranker | **0.994** | 4.5% | 18% |

![RQ5: wynik top-1 według typu pytania](img/przewodnik/rq5-wynik-top1.png)

Wykres pokazuje też granicę tej metody: pytania częściowe i z fałszywym założeniem mają wyniki **takie jak in-scope**, bo
dotyczą produktów z bazy. Żaden próg na podobieństwie ich nie wykryje. Krzywe ROC i macierze pomyłek są w 7.1 i 7.6.

- BM25 dopasowuje słowa („wireless”, „battery”), więc pytania o inną elektronikę wyglądają jak in-scope.
- Hybrid dziedziczy część tego sygnału. Jego top-1 = 1.0, gdy BM25 i dense wskazują ten sam chunk, więc wynik fuzji
  to sygnał **zgodności** dwóch retrieverów, a nie skalibrowane podobieństwo. Przed runami zakładano AUROC ≈ 0.5, ale
  sygnał okazał się informatywny (0.952).
- Reranker zwraca skalibrowaną trafność pary, więc naprawia hybrid (24.5% → 4.5%), ale tylko do poziomu samego cosine
  bge-m3 (różnica nieistotna).

**Wyniki E5.3 (vector):**

| Wariant | In-scope correctness | Fałszywe odmowy | OOD poprawne zachowanie | OOD halucynacje |
|---|---|---|---|---|
| bez instrukcji odmowy | 0.930 | 0.0% | 0.860 | **12.7%** |
| **z instrukcją** | 0.927 | 0.3% | 0.857 | 1.3% |
| instrukcja + bramka | **0.877** | **6.0%** | 0.863 | 1.7% |

![RQ5: halucynacje według promptu](img/przewodnik/rq5-prompt-halucynacje.png)

- **Instrukcja odmowy:** −11.4 pp halucynacji OOD (p_holm < 0.001), bez kosztu na in-scope. Bez niej model odpowiada
  z pamięci na 26% pytań `far` („Paris”, „H₂O”).
- **Ta sama instrukcja psuje pytania z fałszywym założeniem:** bez niej model koryguje założenie w 78% przypadków, z nią
  według sędziego w 22%, a po odjęciu błędnie zaliczonych odmów **w 2%** (1 z 50). Ogólny odsetek poprawnych zachowań
  zmienia się mało: 0.860 bez instrukcji i 0.857 z nią (0.823 po odjęciu odmów; różnica −3.7 pp, CI od −9.0 do +1.7 pp,
  nieistotna). Instrukcja zmienia, *które* pytania są obsłużone dobrze.
  Model stosuje „odmów, jeśli nie ma odpowiedzi” także wtedy, gdy kontekst przeczy pytaniu.
- **Bramka nie pomaga:** zatrzymuje 65% pytań OOD przed LLM, ale prompt z instrukcją i tak na nie odmawia. Na in-scope
  blokuje 6% pytań (−5 pp correctness, istotne), z czego 78% miałoby poprawną odpowiedź. Jedyny zysk to koszt (−62%
  generacji na OOD).

**Halucynacje a retrieval:** BM25 (MRR@3 0.87) halucynuje tak samo jak reranker (0.96): 1–2%. Gdy retrieval chybi
(51 z 1200 par pytanie × strategia), model w 27% odmawia, a halucynuje w 3.9%.

| Część hipotezy | Wynik |
|---|---|
| wysoki FPR retrievalu na OOD | tak dla BM25 (44%) i hybrid (24.5%); nie dla vector (3.5%). Wysoki FPR **nie** przekłada się na złe odpowiedzi |
| hybrid + reranking < vector w FPR | odrzucona (4.5% vs 3.5%, nieistotnie) |
| halucynacje ~ 1/jakość retrievalu | odrzucona; decyduje prompt (12.7% vs 1.3%), nie retriever |

**Wniosek praktyczny:** odporność na OOD daje instrukcja w prompcie, a nie retriever ani bramka. Do poprawy zostają
pytania z fałszywym założeniem (instrukcja rozróżniająca „brak informacji” od „informacja przeczy pytaniu”; to byłaby
nowa zmienna, poza zakresem RQ5).

### 14. RQ6 — Koszt vs jakość (front Pareto)

**Pytanie:** jaki jest trade-off jakość vs koszt?

**Hipoteza:** (1) zależność nieliniowa z punktem nasycenia; (2) konfiguracja z 90% maksymalnej jakości kosztuje < 10%
najdroższej; (3) Pareto-optymalna jest hybrid z lokalnym embeddingiem.

**Metoda — bez nowych runów** (`experiments/rq6_cost_quality/analysis_spec.py`):
- **Dane:** 26 runów end-to-end (RQ1, RQ2, RQ3, RQ4 E4.1 i E4.3) → 22 różne konfiguracje. Widok pomocniczy: 15 runów
  RQ4–RQ5 z answer correctness → 13 konfiguracji. E4.2 pominięty (sztuczny układ kontekstu).
- **Normalizacja konfiguracji:** każde RQ loguje parametry inaczej, więc `describe()` sprowadza je do 6 pól
  (chunking, embedding, retrieval, k, LLM, prompt). Ta sama konfiguracja w kilku RQ to **powtórzenie**: na wykresie
  jest pierwszy run, a reszta mierzy szum.
- **Koszt na zapytanie** = (embedding zapytania + retrieval + generacja) / liczba pytań. Koszt jednorazowy (chunking +
  indeksowanie) rozłożony na 10 000 zapytań (`config.rq6_amortized_queries`; w dashboardzie suwak 1k–1M). Sędzia
  pominięty.
- **Front Pareto:** `pareto_mask` (minimalizujemy koszt, maksymalizujemy jakość).
- **P(front):** 1000 resampli 300 wspólnych pytań; w ilu konfiguracja jest na froncie. 4 runy z pierwszej partii RQ1 nie
  mają danych per pytanie, więc mają stałą średnią.
- **„Tak dobra jak najlepsza”:** sparowany bootstrap każdej konfiguracji vs najlepszej.

**Wyniki (composite):**

| Konfiguracja | Composite | $ / 1000 zap. | Front | P(front) |
|---|---|---|---|---|
| **baseline: fixed-512, bge-m3, vector, k = 3, gpt-4o-mini** | **0.963** | 0.20 | ✓ | 1.00 |
| hybrid + Jina, k = 5 | 0.959 | 0.50 | | 0.13 |
| hybrid α = 0.7, k = 5 | 0.956 | 0.33 | | 0.09 |
| vector, k = 5 | 0.955 | 0.31 | | 0.01 |
| gpt-4o | 0.941 | 3.34 | | 0 |
| k = 1 | 0.939 | 0.09 | ✓ | 1.00 |
| claude-sonnet-5-5 | 0.929 | 5.02 | | 0 |
| propositional, k = 5 | 0.714 | 0.07 | ✓ | 1.00 |

![RQ6: front Pareto](img/przewodnik/rq6-pareto.png)

Linia łączy konfiguracje na froncie. Każdy szary punkt przegrywa z którymś niebieskim: jest droższy i nie lepszy.

![RQ6: składniki kosztu](img/przewodnik/rq6-skladniki-kosztu.png)

- Front ma 3 punkty, każdy z P(front) = 1.0. **Baseline jest najlepszy i prawie najtańszy.** Żadna droższa
  konfiguracja nie jest lepsza: większe k obniża CP, a dłuższe odpowiedzi Claude obniżają AR.
- Od baseline nie są istotnie gorsze tylko hybrid α = 0.7 przy k = 5 (−0.65 pp) i hybrid + Jina przy k = 5 (−0.38 pp),
  ale oba są droższe.
- **Widok correctness:** k = 1 → k = 3 daje +3.3 pp za +$0.11 / 1000 zapytań (≈ 31 pp za $1). Sonnet daje kolejne
  +1.3–2.0 pp za +$4.8 (≈ 0.3 pp za $1), czyli ok. 100× mniej jakości za dolara, i przewaga jest nieistotna.
- Wariant bez instrukcji odmowy jest na froncie correctness tylko dlatego, że prompt jest o jedno zdanie krótszy. Przez
  12.7% halucynacji OOD jest wykluczony z rekomendacji.
- **Latencja:** wszystko poza rerankerami i HyDE mieści się w 0.95–1.95 s, z czego ok. 1 s to generacja.

| Część hipotezy | Wynik |
|---|---|
| nieliniowość, nasycenie | potwierdzona mocniej niż zakładano: nasycenie przy ~$0.20 / 1000 zapytań |
| 90% jakości za < 10% kosztu | potwierdzona: k = 1 daje 97.5% composite za 1.8% kosztu najdroższej; baseline 100% za 4% |
| optimum = hybrid + lokalny embedding | częściowo: lokalny bge-m3 tak, hybrid nie (nieodróżnialny od vector, lekko droższy) |

**Ograniczenia RQ6:** efekt selekcji (baseline wybrany na tych samych pytaniach); latencja z różnych dni; front jest
frontem **zmierzonych** konfiguracji (np. hybrid występuje z composite tylko przy k = 5).

---

## Część IV. Synteza

### 15. Wnioski przekrojowe

Wnioski, które nie wynikają z jednego RQ, tylko z ich zestawienia.

**1. Na tym korpusie retrieval jest bliski nasycenia, więc „ulepszenia” retrievalu nie mają czego poprawiać.**
Pytania zawierają nazwę produktu, korpus ma 800 produktów, a każdy produkt to 1–2 chunki. Recall@5 ≥ 0.96 dla każdego
embeddingu (RQ2), recall@10 = 0.987 dla vector (RQ3). Hybrid, reranking i HyDE walczą o kilka pytań. To nie znaczy, że
te techniki są bezużyteczne: na większym korpusie, z pytaniami bez nazw albo z wieloma podobnymi produktami mogłyby
pomóc. Znaczy, że ich wartość zależy od tego, czy retrieval ma zapas do poprawy, i warto to sprawdzić przed ich
wdrożeniem.

**2. Liczy się pierwsza pozycja, a nie samo trafienie do kontekstu.** Trzy RQ pokazują to samo z różnych stron:
- RQ2: faithfulness spada z ok. 0.96 do 0.80–0.88, gdy właściwy produkt nie jest na pozycji 1;
- RQ4 E4.2: właściwy chunk na pozycji innej niż 1 to −15 pp correctness, niezależnie od tego, czy jest 3., czy 10.;
- RQ4 E4.3: gpt-4o odmawia, gdy właściwy produkt jest jednym z trzech w kontekście.
Wniosek: w RAG ranking (MRR, R@1) jest ważniejszy niż pokrycie (recall@k). Uzasadnia to też, dlaczego większe k nie
pomaga.

**3. Droższe i nowsze nie znaczy lepsze.** Lokalny bge-m3 ≈ 3-large (3× większy wektor, płatny); Qwen3 (nowszy,
wysoko w MTEB) < bge-m3; gpt-4o < gpt-4o-mini w faithfulness; Sonnet nieistotnie lepszy za 25× koszt; reranker Cohere
neutralny przy najwyższej cenie. Rankingi ogólne (MTEB, benchmarki LLM) nie przenoszą się automatycznie na konkretny
korpus.

**4. Prompt ma większy wpływ niż architektura retrievalu.** Jedno zdanie w prompcie zmienia halucynacje OOD 10×
(RQ5). Żadna zmiana retrievera nie zmieniła żadnej metryki odpowiedzi o tyle. To samo zdanie psuje obsługę fałszywych
założeń (z 78% korekt do ok. 2%), więc treść promptu jest pełnoprawną zmienną projektową i wymaga ewaluacji tak jak model.

**5. Metryki mają artefakty, które trzeba znać, zanim się z nich wyciąga wnioski:**
- answer relevance karze odmowy (0) i dłuższe odpowiedzi (Claude, gpt-4o);
- context precision zwykle spada przy większym k, choć odpowiedzi się nie pogarszają;
- faithfulness nie widzi odpowiedzi o innym produkcie;
- reguła frazowa odmowy nie działa poza promptem z dokładną frazą;
- NaN z nieudanych ocen nie są losowe (RQ4);
- sędzia zachowania zaliczał część zwykłych odmów jako korektę fałszywego założenia (RQ5, szczegóły w 7.5).

Dlatego wnioski opierają się na kilku metrykach naraz i na sędziach dopasowanych do pytania (correctness,
zachowanie).

**6. Szum sędziego ustala dolną granicę tego, co da się zmierzyć.** Ok. ±1 pp na metrykę RAGAS przy n = 300. Wiele
„rankingów” w RQ3–RQ4 to różnice w granicach szumu. Testy sparowane z korektą Holma i kontrolne powtórzenia (te same
konfiguracje w kolejnych RQ) pozwalają tego nie przeoczyć.

**7. Koszt systemu to prawie wyłącznie generacja, a o koszcie generacji decyduje liczba tokenów, nie cennik.**
Embedding zapytania i retrieval są darmowe (bge-m3 lokalnie) albo marginalne. Koszt rośnie liniowo z k (tokeny
kontekstu) i zależy od tokenizera (Haiku tańszy w cenniku, droższy na zapytanie). Modele lokalne płacą czasem
(reranker na CPU: 13–21 s).

**8. Najprostsza konfiguracja wygrała.** Fixed-size chunking, jeden lokalny embedding, vector search, mały LLM, k = 3,
jedno zdanie o odmowie. Złożone warianty były albo gorsze, albo nieodróżnialne i droższe.

**Odpowiedź na hipotezę główną:** strategie istotnie wpływają na jakość (BM25 −4 pp CR, HyDE −3 pp MRR,
k = 1 −6 pp CR, bramka −5 pp correctness, prompt bez odmowy +11 pp halucynacji). Propositional (do −25 pp) i chunk 256
są gorsze opisowo: bez wyników per pytanie nie dało się ich przetestować. Druga część hipotezy, że poprawa jakości
wiąże się ze wzrostem kosztu, **nie potwierdza się** na tym korpusie. Żadna droższa ani wolniejsza konfiguracja nie
dała istotnej poprawy. Relacja jakość–koszt ma kształt nasycenia, a nie kompromisu.

### 16. Ograniczenia i zagrożenia trafności

**Trafność zewnętrzna (czy wyniki się uogólniają):**
- **Jeden korpus, mały i czysty:** 800 opisów produktów, 1128 chunków, po angielsku. Wyniki o nasyceniu retrievalu mogą
  nie przenieść się na korpusy z tysiącami podobnych dokumentów, długimi dokumentami albo w innym języku. Wersja polska
  (planowana opcja) nie została zrobiona.
- **Pytania syntetyczne i jednorodne:** 300 pytań faktograficznych, każde o jeden produkt, zwykle z jego nazwą. Brak
  pytań wieloetapowych (multi-hop), porównawczych między produktami, konwersacyjnych. Brak ręcznej weryfikacji całego
  zbioru (pytania OOD przejrzane na próbce).
- **Sprzęt:** latencja modeli lokalnych to CPU M1. Na GPU reranker byłby dużo szybszy, więc wnioski o latencji
  rerankera dotyczą tej maszyny.

**Trafność wewnętrzna (czy różnice mają przyczynę, którą wskazujemy):**
- **Jeden sędzia LLM** (`gpt-4o-mini`) bez kalibracji z ocenami ludzi. Możliwa stronniczość wobec modeli OpenAI
  (self-preference) w RQ4. Claude wygrywa correctness mimo tego, ale przewaga OpenAI w faithfulness mogłaby być częściowo
  artefaktem.
- **Błędy sędziego widoczne w danych:** przy przeglądzie odpowiedzi znaleziono pojedyncze złe werdykty (faithfulness 0
  dla poprawnej odpowiedzi `q_0047`, correctness 0 dla `q_0016`) i jedną niespójność systematyczną: identyczne odmowy na
  pytaniach z fałszywym założeniem oceniane raz jako błąd, raz jako poprawne (7.5).
- **Niedeterminizm:** przy temperaturze 0 gpt-4o-mini nie jest w pełni deterministyczny (12/100 odpowiedzi różnych przy
  powtórzeniu w RQ4). Claude bez kontroli temperatury.
- **Latencja z publicznych API** zależy od dnia i limitów kluczy (throttling Jiny, limity Cohere trial).
- **Brak voyage-3** w RQ2; **zamiana rerankera** w RQ5 (bge zamiast Jiny); RQ1 częściowo z dwóch partii runów.
- **Koszt semantic chunkingu** (embeddingi zdań do wykrywania granic, rzędu $0.01) nie jest liczony w `cost_chunking_usd`.

**Trafność wniosków statystycznych:**
- **n = 300** daje przedziały ufności szerokości ok. ±1–3 pp dla różnic RAGAS i ±3 pp dla correctness. Mniejsze efekty
  są niewykrywalne. „Nieistotne” znaczy „nie wykazano”, a nie „brak efektu”.
- **Projekt sekwencyjny:** wybór zwycięzcy w każdym RQ na tych samych 300 pytaniach, bez osobnego zbioru testowego,
  daje optymistyczny wynik końcowej konfiguracji (winner's curse). Interakcje między zmiennymi nie są mierzone (np.
  chunk 1024 z bge-m3).

### 17. Pytania, których można się spodziewać na obronie

**Dlaczego jeden sędzia, i to ten sam model co generator?**
Stały sędzia jest warunkiem porównywalności: gdyby sędzia zmieniał się z testowanym LLM, zmieniałaby się linijka. Ten
sam model co generator to ryzyko self-preference, opisane w RQ4. Argument za tym, że nie zniekształca wniosków: Claude
wygrał correctness mimo sędziego z rodziny OpenAI, a zalecenie (gpt-4o-mini) opiera się na braku istotnej różnicy, a nie
na przewadze.

**Skąd wiadomo, że różnice to nie szum sędziego?**
Ze sparowanych testów (bootstrap CI + Wilcoxon), korekty Holma i z powtórzeń tych samych konfiguracji w kolejnych RQ,
które pokazują szum wprost (ok. ±1 pp na metrykę). Wnioski opierają się tylko na różnicach, które go przekraczają.

**Czy sędzia LLM się nie myli?**
Myli się, i pokazują to dane. Pojedyncze błędy to kilka pytań na 300, czyli tyle, ile wynosi szum pomiaru. Poważniejszy był
jeden błąd systematyczny: na pytaniach z fałszywym założeniem sędzia zaliczył 10 z 46 identycznych odmów (vector). Po korekcie
wniosek jest ten sam, tylko mocniejszy: instrukcja odmowy niemal całkowicie wyłącza korygowanie założeń (z 78% do ok. 2%).

**Czym różni się precision od recall i dlaczego precision@5 to tylko 0.24?**
Precision pyta, ile z pobranych chunków jest trafnych, a recall, ile trafnych pobrano. Produkt ma średnio 1.4 chunka, więc
przy k = 5 maksimum to 0.278. Wynik 0.244 jest więc bliski ideału (7.2).

**Dlaczego Holm, a nie Bonferroni albo brak korekty?**
Bez korekty 20 testów daje do 64% szans na co najmniej jeden fałszywy alarm. Holm daje tę samą gwarancję co Bonferroni, ale nigdy
nie odrzuca mniej hipotez. W E2.1: 9 różnic istotnych bez korekty, 4 po Holmie, 2 po Bonferronim (8.5).

**Dlaczego hybrid search nie pomógł, skoro literatura mówi, że pomaga?**
Bo dense retrieval z bge-m3 już trafia (R@1 0.92, R@10 0.99), a pytania zawierają nazwę produktu, którą dense
embedding dobrze koduje. BM25 nie wnosi informacji, której dense nie ma: jakość hybrydy rośnie monotonicznie z wagą
dense. Na korpusach, gdzie dense słabo radzi sobie z kodami i rzadkimi terminami, wynik mógłby być inny.

**Dlaczego propositional chunking wyszedł tak źle, skoro ma być „precyzyjny”?**
Bo chunk z jednym faktem (18 tokenów) nie niesie kontekstu: top-5 to 5 faktów, często z różnych produktów. Precyzja
pojedynczego chunka nie pomaga, gdy pytanie wymaga kilku faktów z jednego produktu albo pewności, o który produkt
chodzi.

**Czy wynik k = 3 nie jest przypadkiem tego datasetu?**
Częściowo tak. Produkt ma średnio 1.4 chunka, więc k = 3 prawie zawsze pokrywa cały właściwy produkt plus margines na
pomyłkę rankingu. Przy dłuższych dokumentach optymalne k byłoby większe. Ogólna zasada (kolano przy k, które pokrywa
typowy dokument z zapasem) jest przenoszalna, konkretna liczba nie.

**Dlaczego bramka na podobieństwie nie pomogła, mimo że cosine ma AUROC 0.99?**
Bo prompt z instrukcją odmowy już odmawia na pytaniach OOD w 99–100%. Bramka zatrzymuje pytania, na które LLM i tak by
odmówił, a dodatkowo blokuje 6% pytań in-scope. Rozdzielenie na poziomie retrievalu jest dobre, ale LLM robi to samo
lepiej, bo czyta treść.

**Co byś zmienił, gdybyś robił to jeszcze raz?**
Osobny zbiór testowy do potwierdzenia końcowej konfiguracji; zróżnicowane pytania (multi-hop, bez nazw produktów);
ręczna kalibracja sędziego na próbce; większy korpus, żeby retrieval nie był nasycony; zapis wyników per pytanie od
pierwszego runu.

**Ile to kosztowało?**
Ok. $35 w API za wszystkie 76 zalogowanych runów, z sędziami i runami pilotażowymi (rozdział 20). Najdroższe były
RQ1 (dużo konfiguracji i pilotaże) i RQ4 (gpt-4o, Sonnet).

---

## Część V. Praktyka

### 18. Reprodukcja krok po kroku

**Wymagania:** Python 3.11 (venv), Docker (Qdrant), klucze w `.env`: `OPENAI_API_KEY` (wymagany wszędzie),
`ANTHROPIC_API_KEY` (RQ4 E4.3), `JINA_API_KEY` (late chunking RQ1, embedding i reranker w RQ2/RQ3), `COHERE_API_KEY`
(RQ3), `VOYAGE_API_KEY` (opcjonalnie). Runy bez klucza są pomijane z ostrzeżeniem.

```bash
# 0. Środowisko i infrastruktura
python -m venv venv && source venv/bin/activate && pip install -r requirements.txt
docker run -p 6333:6333 -v $(pwd)/data/qdrant:/qdrant/storage qdrant/qdrant

# 1. Dane (raz)
python data/prepare_dataset.py          # 800 produktów → data/raw/electronics_products.jsonl
python data/generate_qa_dataset.py      # 300 pytań → data/qa_dataset/in_scope_qa.jsonl
python data/generate_ood_dataset.py     # 299 pytań OOD → data/qa_dataset/ood_qa.jsonl
python data/supplement_ood_partial.py   # +1 pytanie partial (ood_partial_050) → 300

# 2. Eksperymenty (każdy ma --dry-run z szacunkiem kosztu tam, gdzie jest drogi)
python experiments/rq1_chunking/run_experiment.py
python experiments/rq2_embeddings/run_experiment.py --no-generate             # E2.1 + E2.3
python experiments/rq2_embeddings/run_experiment.py --config <nazwy runów>    # E2.2
python experiments/rq3_search/run_experiment.py --no-generate
python experiments/rq3_search/run_experiment.py --config rq3-strategy-vector ...
python experiments/rq4_topk_llm/run_experiment.py --experiment e4.1   # potem e4.2, e4.3
python experiments/rq4_topk_llm/rescore_ragas.py                      # uzupełnienie NaN
python experiments/rq5_robustness/run_experiment.py                   # E5.1 → E5.2 → E5.3

# 3. Analiza
jupyter lab experiments/                                  # analysis.ipynb per RQ (RQ6: tylko notebook)
streamlit run dashboard/app.py                            # strony 2–7: RQ1–RQ6, 8: podręcznik metryk
python docs/build_guide_figures.py                        # wykresy tego przewodnika → docs/img/przewodnik/
mlflow ui --port 5000 --backend-store-uri sqlite:///results/mlflow.db

# 4. Testy (asserty dla shared/ i specyfikacji analiz)
pytest tests/
```

Dokładne komendy, nazwy runów i szacunki czasu są w sekcjach „Uruchomienie” plików `docs/RQx_*.md`.

Skrypt z wykresami potrzebuje Chrome lub Chromium (używa go `kaleido`) i pliku korpusu z `data/prepare_dataset.py`. Nie woła
żadnego płatnego API.

**Co gwarantuje powtarzalność:** seedy (QA 42, OOD 42, bootstrap 42), temperatura 0 (generacja OpenAI, sędzia,
propositional, HyDE), cache propozycji (`data/processed/propositions_*.jsonl`), odcisk indeksu, pinowane wersje
bibliotek (`ragas==0.4.3`), wszystkie parametry w `shared/config.py`, jedna reguła wyboru runów (`results_io`).
**Czego nie gwarantuje:** identycznych werdyktów sędziego i odpowiedzi LLM (niedeterminizm API, ok. ±1 pp) ani latencji.

### 19. Mapa repozytorium

| Gdzie | Co |
|---|---|
| `shared/config.py` | wszystkie parametry; każda decyzja z RQ ma komentarz z uzasadnieniem |
| `shared/rag_pipeline.py` | pętla oceny wspólna dla wszystkich RQ (`evaluate_queries`) |
| `shared/metrics.py` | metryki retrieval, RAGAS, sędzia poprawności i zachowania |
| `shared/stats.py` | bootstrap, Wilcoxon, Holm, tabela istotności |
| `shared/classification.py` | macierz pomyłek i metryki z niej: precision, recall, F1, FPR, kappa |
| `experiments/rqN_*/run_experiment.py` | definicje konfiguracji i uruchomienie |
| `experiments/rqN_*/analysis_spec.py` | rodziny testów i definicje analiz wspólne dla notebooka i dashboardu (RQ3–RQ6) |
| `experiments/rq4_topk_llm/lost_in_middle.py` | układ kontekstu E4.2 |
| `experiments/rq5_robustness/gate.py` | kalibracja progu bramki |
| `experiments/rqN_*/analysis.ipynb` | pełna analiza z wykresami |
| `dashboard/pages/2_…7_…` | interaktywne strony RQ1–RQ6 |
| `dashboard/pages/8_Podrecznik_metryk.py` | macierze pomyłek, metryki, sędziowie i statystyka interaktywnie |
| `dashboard/guide/` | funkcje rysujące wykresy, wspólne dla strony 8 i tego przewodnika |
| `docs/build_guide_figures.py`, `docs/img/przewodnik/` | eksport wykresów i gotowe pliki PNG |
| `results/rqN_*/…/results.csv`, `per_query/` | wyniki (średnie i per pytanie) |
| `results/mlflow.db` | historia runów MLflow |
| `data/raw/`, `data/qa_dataset/`, `data/processed/` | korpus, pytania, cache propozycji |
| `tests/` | testy pytest dla `shared/` i specyfikacji analiz |
| `docs/RQx_*.md` | pełna dokumentacja i tabele każdego RQ |

### 20. Koszty i czas całego badania

Koszt z `results.csv` (system + sędziowie, z runami pilotażowymi na 50 pytaniach i powtórzeniami):

| RQ | Runy | Koszt API |
|---|---|---|
| RQ1 | 23 (9 pilotażowych na 50 pytaniach, 9 pełnych, 5 powtórzeń z zapisem per pytanie) | $12.75 |
| RQ2 | 8 retrieval + 3 end-to-end | $2.56 |
| RQ3 | 11 retrieval + 5 end-to-end | $4.91 |
| RQ4 | 5 + 5 + 4 (w tym $0.43 na uzupełnienie ocen RAGAS i $0.011 na pomiar `q_0044` w E4.2) | $12.00 |
| RQ5 | 12 (w tym $0.002 na pomiar `ood_partial_050`) | $2.44 |
| RQ6 | 0 (analiza) | $0 |
| **Razem** | **76** | **ok. $34.66** |

Nie wliczone: generacja zbiorów pytań (rzędu $0.1–0.5), nieudane próby (np. Jina bez salda), lokalne modele (czas
CPU). Ok. 76% kosztu ($26.26) to sędziowie (pomiar), a nie system. Pełny run end-to-end na 300 pytaniach kosztuje ok. $0.8, z czego
system ok. $0.1.

Czas: run end-to-end to ok. 10 min–1 h (zależnie od RAGAS i limitów API). Indeks bge-m3 to ok. 11 min na CPU (raz).
Runy z lokalnym rerankerem w RQ5 to kilka godzin (ok. 21 s na pytanie).
