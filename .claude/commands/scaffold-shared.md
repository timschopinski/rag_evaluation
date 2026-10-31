# Scaffold modułu shared/

Utwórz lub rozszerz moduł w katalogu `shared/` tego projektu RAG Evaluation.

## Zasady

1. Sprawdź `shared/` czy moduł już istnieje — jeśli tak, rozszerz istniejący zamiast tworzyć nowy
2. Każda funkcja publiczna musi mieć type hints
3. Żadnych hardcoded wartości — wszystko przez `shared/config.py`
4. Każdy nowy moduł musi mieć jednolity interfejs (jeden główny entry point) — pozostałe eksperymenty używają go przez prosty `from shared.X import X`
5. Logowanie przez `logging`, nie `print`

## Moduły i ich odpowiedzialności

| Moduł | Główny interfejs |
|-------|-----------------|
| `config.py` | `Config.load() -> Config` |
| `document_loader.py` | `load_documents(path: Path) -> List[Document]` |
| `chunkers.py` | `chunk(docs, strategy, **kwargs) -> List[Chunk]` |
| `embedders.py` | `embed(texts, model) -> List[List[float]]` |
| `vector_store.py` | `VectorStore(config).index() / .search()` |
| `retrievers.py` | `retrieve(query, strategy, top_k, **kwargs) -> List[Chunk]` |
| `llm_client.py` | `LLMClient(config).generate(prompt) -> LLMResponse` |
| `metrics.py` | `evaluate(question, answer, contexts, ground_truth) -> MetricsDict` |
| `experiment_runner.py` | `ExperimentRunner(name, results_dir)` |
| `cost_calculator.py` | `calculate_cost(model, tokens_in, tokens_out) -> float` |

## Po implementacji

Sprawdź że nowy moduł:
- Importuje się poprawnie: `from shared.X import X`
- Nie wprowadza circular imports
- Loguje kluczowe operacje (embed batch, chunk count, retrieval time) na poziomie INFO
