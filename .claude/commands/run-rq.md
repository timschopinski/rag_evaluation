# Uruchomienie eksperymentów dla RQ

Uruchom wszystkie eksperymenty dla konkretnego pytania badawczego lub pojedynczy run.

## Użycie

Użytkownik poda numer RQ (np. `rq1`) lub pełną ścieżkę do `run_experiment.py`.

## Przed uruchomieniem — checklist

Sprawdź kolejno:

1. **Qdrant działa?**
   ```bash
   curl -s http://localhost:6333/healthz | grep -q "healthz check passed"
   ```
   Jeśli nie: poinformuj użytkownika `docker run -p 6333:6333 qdrant/qdrant`

2. **MLflow server działa?** (opcjonalne, logi i tak są zapisywane lokalnie)

3. **Plik .env istnieje i zawiera potrzebne klucze?**
   Sprawdź które klucze API są potrzebne dla danego RQ (np. RQ1 potrzebuje `OPENAI_API_KEY` dla baseline embeddings).

4. **Wymagania zainstalowane?**
   ```bash
   pip install -r requirements.txt
   ```

5. **Poprzedni RQ zakończony?** (sprawdź `results/rqN-1/` — musi mieć wyniki)

## Uruchomienie

```bash
python experiments/rq{N}_*/run_experiment.py
```

## Po uruchomieniu

1. Sprawdź logi czy nie ma błędów
2. Sprawdź czy wyniki pojawiły się w `results/rqN_*/`
3. Podaj użytkownikowi summary: ile runów, jakie metryki (min/max/avg faithfulness)
4. Zaproponuj otwarcie `analysis.ipynb` do szczegółowej analizy
5. Jeśli to był ostatni RQ przed kolejnym — wskaż jaka "best config" zostaje zafixowana
