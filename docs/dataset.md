# Dataset — Amazon Reviews 2023 (Electronics)

## Źródło

**Nazwa:** McAuley-Lab/Amazon-Reviews-2023  
**Link:** https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023  
**Strona oficjalna:** https://amazon-reviews-2023.github.io/  
**Autorzy:** McAuley Lab, UC San Diego  
**Wersja:** 2023 (dane do września 2023)

---

## Cel badawczy i scenariusz zastosowania

**Cel badawczy.** Praca bada, jak strategie przetwarzania (chunking, embedding) i wyszukiwania (vector, BM25, hybrid,
reranking, top-k) wpływają na jakość odpowiedzi systemu RAG, jego odporność na pytania spoza bazy i koszt. Korpus jest
narzędziem do tego pomiaru; wnioski dotyczą konfiguracji RAG na danych tego typu, a nie samego zbioru Amazon.

**Scenariusz biznesowy (założenie projektowe).** Asystent sklepu internetowego z elektroniką wielu marek, który odpowiada
na pytania klientów wyłącznie na podstawie kart produktowych. Scenariusz zakłada, że:

- jakość i kompletność kart jest nierówna (różni wystawcy, różne szablony, część kart bez opisu);
- sklep ma tylko informacje z karty (tytuł, lista cech, opis, specyfikacja), a nie pełną dokumentację techniczną;
- karty są krótkie: większość produktu mieści się w jednym lub dwóch fragmentach;
- klienci pytają o funkcje i parametry konkretnych produktów i muszą dostać odpowiedź o właściwym produkcie spośród
  wielu podobnych (np. dziesiątki etui na tablety);
- gdy karta nie zawiera odpowiedzi, poprawnym zachowaniem jest odmowa, a nie odpowiedź z pamięci modelu (RQ5);
- obowiązują ograniczenia kosztowe: liczy się koszt zapytania i indeksowania, a nie tylko jakość (RQ6).

**Właściwości zbioru (fakty, sekcja *Charakterystyka korpusu*).** 800 kart elektroniki z Amazon Reviews 2023; 662 różne
wartości pola `store`; 21 kategorii pierwszego poziomu, z przewagą akcesoriów komputerowych (46%); 47.6% kart bez sekcji
opisu; mediana 452.5 tokena na kartę. Te właściwości pasują do założeń scenariusza (wiele marek, nierówna kompletność,
krótkie karty), ale korpus **nie jest reprezentatywną próbą rynku ani asortymentu sklepu**: to pierwsze 800 produktów
spełniających filtr w kolejności pliku źródłowego, z jednej kategorii Amazon i jednego okresu (do 2023 r.). Wyniki należy
przenosić na inne sklepy ostrożnie, zwłaszcza na korpusy z dłuższą dokumentacją lub z pytaniami bez nazw produktów.

| Kryterium (pierwotne uzasadnienie wyboru) | Ocena |
|-----------|-------|
| Gotowy korpus opisów produktów | ✅ title + features + description + details |
| Testowalność BM25 vs Vector | ✅ numery modeli + opisy semantyczne |
| Skalowalność (można wybrać podzbiór) | ✅ 800 produktów |
| OOD pytania (RQ5) | ✅ pytania spoza korpusu i podchwytliwe pytania o produkty z korpusu |
| Dostępność | ✅ HuggingFace, bez rejestracji, licencja badawcza |

---

## Skala całego datasetu

| Statystyka | Wartość |
|-----------|---------|
| Liczba recenzji | 571.54 miliona |
| Unikalnych użytkowników | 54.51 miliona |
| Unikalnych produktów | 48.19 miliona |
| Kategorii | 33 |
| Okres danych | maj 1996 – wrzesień 2023 |

Nas interesuje wyłącznie **item metadata** (opisy produktów) z kategorii **Electronics**.

---

## Struktura produktu (item metadata)

Każdy produkt w datasecie ma następujące pola:

| Pole | Typ | Opis | Użycie w RAG |
|------|-----|------|-------------|
| `title` | string | Nazwa produktu | ✅ część dokumentu |
| `features` | list[str] | Lista punktowana cech | ✅ część dokumentu |
| `description` | list[str] | Opis słowny produktu | ✅ część dokumentu |
| `details` | dict | Specyfikacja techniczna (brand, wymiary, materiały, itp.) | ✅ część dokumentu |
| `main_category` | string | Główna kategoria (`Electronics`) | filtrowanie |
| `categories` | list[str] | Hierarchia kategorii | filtrowanie |
| `price` | string | Cena w USD | opcjonalnie |
| `average_rating` | float | Średnia ocena (1.0–5.0) | — |
| `rating_number` | int | Liczba ocen | — |
| `store` | string | Nazwa sklepu/marki, pod którą wystawiono ofertę (nie identyfikator sprzedawcy ani zweryfikowany producent) | — |
| `parent_asin` | string | ID produktu (unikalny) | klucz w QA dataset |
| `images` | list | Zdjęcia produktu | — |
| `bought_together` | list | Produkty kupowane razem | — |

---

## Przykładowy produkt

Poniżej przykład jak wygląda jeden produkt po wczytaniu i przetworzeniu na dokument RAG:

```json
{
  "parent_asin": "B09G9HD6PD",
  "title": "Sony WH-1000XM5 Wireless Industry Leading Noise Canceling Headphones",
  "main_category": "Electronics",
  "categories": ["Electronics", "Headphones", "Over-Ear Headphones"],
  "features": [
    "Industry-leading noise cancellation with two processors controlling 8 microphones",
    "Crystal clear hands-free calling with 4 beamforming microphones",
    "Up to 30-hour battery life with quick charging (3 min charge = 3 hours playback)",
    "Ultra-comfortable lightweight design at 250g",
    "Multipoint connection - connect to 2 Bluetooth devices simultaneously"
  ],
  "description": [
    "Hear nothing but your music with the WH-1000XM5, the latest in our industry-leading noise canceling headphones lineup. With our Integrated Processor V1, eight microphones, and two processors working in tandem, distractions are reduced even more effectively. The new Auto NC Optimizer automatically optimizes noise canceling performance for your situation and environment."
  ],
  "details": {
    "Brand": "Sony",
    "Model Name": "WH-1000XM5",
    "Color": "Black",
    "Form Factor": "Over Ear",
    "Connectivity Technology": "Bluetooth",
    "Impedance": "48 Ohm",
    "Battery Life": "30 hours"
  },
  "price": "$279.99",
  "average_rating": 4.4,
  "rating_number": 18432
}
```

### Jak wygląda dokument po konkatenacji pól (input do chunkera)

```
Sony WH-1000XM5 Wireless Industry Leading Noise Canceling Headphones

Features:
- Industry-leading noise cancellation with two processors controlling 8 microphones
- Crystal clear hands-free calling with 4 beamforming microphones
- Up to 30-hour battery life with quick charging (3 min charge = 3 hours playback)
- Ultra-comfortable lightweight design at 250g
- Multipoint connection - connect to 2 Bluetooth devices simultaneously

Description:
Hear nothing but your music with the WH-1000XM5, the latest in our industry-leading
noise canceling headphones lineup...

Specifications:
Brand: Sony | Model: WH-1000XM5 | Color: Black | Form Factor: Over Ear |
Connectivity: Bluetooth | Impedance: 48 Ohm | Battery Life: 30 hours
```

---

## Dlaczego Electronics pasuje do tej pracy

### BM25 vs Vector — przykłady kto wygrywa

| Typ pytania | Przykład | Wygrywa |
|-------------|----------|---------|
| Model/numer | *"headphones WH-1000XM5"* | **BM25** — exact match nazwy modelu |
| Specyfikacja | *"headphones with 48 ohm impedance"* | **BM25** — exact match wartości |
| Semantyczne | *"headphones for noisy office"* | **Vector** — semantyka, nie słowa kluczowe |
| Porównawcze | *"wireless headphones with long battery"* | **Hybrid** — i słowa kluczowe i semantyka |
| Kontekstowe | *"headphones compatible with Sony Xperia"* | **Hybrid + Reranking** |

To sprawia, że RQ3 (Search Strategies) da wyjątkowo czytelne i dobrze umotywowane wnioski.

---

## Charakterystyka korpusu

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

---

## QA Dataset — generowanie syntetyczne

> **Stan faktyczny.** Poniższy opis to pierwotny plan. Zbiory faktycznie użyte w pracy: 300 pytań in-scope
> wygenerowanych bezpośrednio przez `gpt-4o-mini` (`data/generate_qa_dataset.py`, bez RAGAS TestsetGenerator; wszystkie
> typu `factual`) i 300 pytań OOD w pięciu typach (`data/generate_ood_dataset.py` + `data/supplement_ood_partial.py`;
> 100 inna kategoria, 50 bliskie, 50 dalekie, 50 częściowe, 50 z fałszywym założeniem). Opis: `docs/PRZEWODNIK.md`
> (rozdz. 5.2–5.3) i `docs/RQ5_robustness.md`. W zbiorach są dokładne powtórzenia pytań: 1 para in-scope (o dwa różne
> produkty) i 4 pary w typie `other_category` (z pierwotnego `out_of_scope_qa.jsonl`); zostały zachowane dla
> porównywalności wyników.

Nie używamy gotowych QA par — **generujemy je syntetycznie** za pomocą RAGAS `TestsetGenerator`. To jest standardowe i akceptowalne podejście akademickie (stosowane w papierach 2024–2026).

### Typy pytań generowanych przez RAGAS

| Typ | Przykład | Użycie |
|-----|----------|--------|
| `simple` | *"How long is the battery life of WH-1000XM5?"* | RQ1–4 |
| `multi_context` | *"Which Sony headphone has better noise cancellation: WH-1000XM4 or XM5?"* | RQ4 (multi-hop) |
| `conditional` | *"Are these headphones suitable for professional audio mixing?"* | RQ5 (edge case) |
| `conversational` | follow-up na poprzednie pytanie | RQ4 (LLM comparison) |

### Rozmiar QA datasetu

| Zestaw | Liczba par | Typ | Użycie |
|--------|-----------|-----|--------|
| `in_scope_train` | ~300 | syntetyczny (RAGAS) | RQ1–4 główne eksperymenty |
| `in_scope_test` | ~100 | syntetyczny + ręczna weryfikacja 20% | finalna ewaluacja |
| `out_of_scope` | ~150 | pytania o Kitchen/Sports produkty | RQ5 OOD robustness |

Pliki: `data/qa_dataset/in_scope_qa.jsonl`, `data/qa_dataset/out_of_scope_qa.jsonl`

### Format QA par

```json
{
  "question_id": "q_001",
  "question": "How long does it take to fully charge the Sony WH-1000XM5?",
  "ground_truth_answer": "The Sony WH-1000XM5 supports quick charging: 3 minutes of charging provides 3 hours of playback. Full charge time is not explicitly stated, but battery life is up to 30 hours.",
  "source_product_asin": "B09G9HD6PD",
  "source_chunks": ["chunk_B09G9HD6PD_1"],
  "question_type": "simple",
  "difficulty": "easy"
}
```

---

## Wczytywanie datasetu

```python
from datasets import load_dataset

# Item metadata (opisy produktów) — to nas interesuje
dataset = load_dataset(
    "McAuley-Lab/Amazon-Reviews-2023",
    "raw_meta_Electronics",
    split="full",
    trust_remote_code=True
)

# Przykładowy produkt
product = dataset[0]
print(product.keys())
# dict_keys(['main_category', 'title', 'average_rating', 'rating_number',
#            'features', 'description', 'price', 'images', 'videos',
#            'store', 'categories', 'details', 'parent_asin', 'bought_together'])
```

### Filtrowanie do podzbioru projektu

```python
def is_valid_product(product: dict) -> bool:
    has_description = bool(product.get("description") or product.get("features"))
    has_title = bool(product.get("title", "").strip())
    has_enough_reviews = (product.get("rating_number") or 0) >= 50
    return has_description and has_title and has_enough_reviews

corpus = [p for p in dataset if is_valid_product(p)]
corpus_sample = corpus[:800]  # bierzemy pierwsze 800 po filtrowaniu
```

---

## Opcja rozszerzenia — Polski (sub-eksperyment RQ2)

Jeśli zdecydujemy się na polską wersję:

1. Wziąć te same 800 produktów z korpusu angielskiego
2. Przetłumaczyć `title + description + features` przez GPT-4o-mini (`translate to Polish`)
3. Wygenerować polskie QA pary przez RAGAS TestsetGenerator z polskim promptem
4. Uruchomić RQ2 (embeddingi) na obu wersjach: EN vs PL
5. Porównać `bge-m3` (multilingual) vs `text-embedding-3-small` (EN-optimized) na obu korpusach

Plik wyjściowy: `data/raw/electronics_products_pl.jsonl`

**Status: opcjonalne, po ukończeniu pełnego pipeline EN**

---

## Cytowanie

```bibtex
@article{hou2024bridging,
  title={Bridging Language and Items for Retrieval and Recommendation},
  author={Hou, Yupeng and Li, Jiacheng and He, Zhankui and Yan, An and Chen, Xiusi and McAuley, Julian},
  journal={arXiv preprint arXiv:2403.03952},
  year={2024}
}
```
