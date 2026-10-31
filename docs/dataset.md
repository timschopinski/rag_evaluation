# Dataset — Amazon Reviews 2023 (Electronics)

## Źródło

**Nazwa:** McAuley-Lab/Amazon-Reviews-2023  
**Link:** https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023  
**Strona oficjalna:** https://amazon-reviews-2023.github.io/  
**Autorzy:** McAuley Lab, UC San Diego  
**Wersja:** 2023 (dane do września 2023)

---

## Dlaczego ten dataset

| Kryterium | Ocena |
|-----------|-------|
| Gotowy korpus opisów produktów | ✅ title + features + description + details |
| Realistyczny use case RAG | ✅ e-commerce product search |
| Testowalność BM25 vs Vector | ✅ numery modeli + opisy semantyczne |
| Skalowalność (można wybrać podzbiór) | ✅ filtrujemy do ~800 produktów |
| OOD pytania (RQ5) | ✅ pytania o produkty z innej kategorii |
| Dostępność | ✅ HuggingFace, bez rejestracji |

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
| `store` | string | Nazwa sprzedawcy/marki | — |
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

## Dlaczego Electronics to idealny domain dla tej pracy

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

## Planowany podzbiór (corpus tego projektu)

| Parametr | Wartość |
|---------|---------|
| Kategoria | Electronics |
| Liczba produktów | ~800 |
| Minimalna długość opisu | ≥ 100 tokenów |
| Minimum ocen | ≥ 50 (filtr jakości) |
| Plik wyjściowy | `data/raw/electronics_products.jsonl` |

### Rozkład sub-kategorii (plan)

| Sub-kategoria | Liczba produktów | Uzasadnienie |
|---------------|-----------------|-------------|
| Headphones & Earbuds | ~200 | Bogate opisy, porównywalne produkty |
| Laptops & Computers | ~200 | Dużo spec technicznych → BM25 |
| Smartphones | ~150 | Mix semantycznych i technicznych pytań |
| Cameras | ~150 | Dobre dla pytań eksperckich |
| Smart Home | ~100 | Pytania o kompatybilność → OOD edge cases |

---

## QA Dataset — generowanie syntetyczne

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
