# Dodaj nowy model embeddingowy lub LLM

Dodaj obsługę nowego modelu do `shared/embedders.py` lub `shared/llm_client.py`.

## Użycie

Użytkownik poda nazwę modelu i provider (np. `voyage-3 voyageai` lub `Qwen3-Embedding qwen`).

## Kroki dla modelu embeddingowego

1. Sprawdź `shared/embedders.py` — znajdź gdzie są zdefiniowane inne modele API/local
2. Dodaj nowy provider/model zgodnie z istniejącym wzorcem
3. Dodaj model do `MODEL_REGISTRY` dict (nazwa → provider, dims, max_tokens, cost_per_1k)
4. Dodaj odpowiedni klucz API do `shared/config.py` i `.env.example` jeśli nowy provider
5. Zaktualizuj `docs/RQ2_embeddings.md` — dodaj model do tabeli

## Kroki dla modelu LLM

1. Sprawdź `shared/llm_client.py` — znajdź `MODEL_COSTS` dict
2. Dodaj cennik modelu: `{"input": X, "output": Y}` per 1M tokenów
3. Upewnij się że provider SDK jest w `requirements.txt`
4. Zaktualizuj `docs/RQ4_topk_llm.md` — dodaj model do tabeli

## Ważne

- Nie zmieniaj default modeli w `config.py` — to zaburzyłoby porównywalność wyników między RQ
- Nowe modele dodawaj tylko do listy "do przetestowania", nie jako nowy baseline
- Sprawdź czy model jest dostępny w Polsce / na koncie użytkownika przed dodaniem
