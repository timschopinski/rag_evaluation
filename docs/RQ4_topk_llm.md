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
- **Relevantny chunk:** najwyżej oceniony chunk produktu źródłowego w top-30 vector search. Pozostałe chunki tego produktu
  są usuwane, więc tylko jeden kontekst niesie odpowiedź.
- **Dystraktory:** 9 najwyżej ocenionych chunków *innych* produktów (hard negatives, jak w realnym retrievalu), w kolejności
  rankingu.
- **Parowanie:** dla danego pytania wszystkie pozycje mają ten sam relevantny chunk i te same dystraktory w tej samej kolejności.
  Zmienia się wyłącznie pozycja, więc porównanie jest sparowane per pytanie.
- **Pomijanie pytań:** pytanie jest pomijane na wszystkich pozycjach jednakowo, jeśli produkt źródłowy nie trafił do top-30
  (`skipped_questions`).
- **Metryka główna** to `answer_correctness`, a nie `faithfulness`. Odpowiedź przepisana z dystraktora o innym produkcie jest
  „faithful” wobec kontekstu, ale błędna. Faithfulness mierzy ugruntowanie w całym kontekście, nie trafienie w właściwy chunk.
  Raportowane są też `faithfulness`, `answer_relevance` i `refusal_rate`. Context precision i context recall są pominięte,
  bo przy ręcznie ułożonym kontekście mierzyłyby układ, a nie system.
- **`lost_in_middle_score`** = poprawność na najlepszej pozycji brzegowej (1 lub 10) minus poprawność na najgorszej pozycji
  środkowej (3, 5, 8). Wartość > 0 oznacza efekt U-kształtny.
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
| `lost_in_middle_score` | custom | E4.2, liczony w notebooku z per-query |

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
- Analiza: `experiments/rq4_topk_llm/analysis.ipynb`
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

# 2. E4.2 i E4.3 (niezależne od siebie)
python experiments/rq4_topk_llm/run_experiment.py --experiment e4.2
python experiments/rq4_topk_llm/run_experiment.py --experiment e4.3
```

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

> Uzupełnić po przeprowadzeniu eksperymentów.
