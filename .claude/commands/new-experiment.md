# Scaffold nowego eksperymentu

Utwórz kompletny scaffold dla nowego modułu eksperymentu w tym projekcie RAG Evaluation.

## Instrukcje

Użytkownik poda numer RQ i nazwę eksperymentu (np. `rq1 fixed-size-chunking` lub `rq3 hyde-retrieval`).

Utwórz następującą strukturę:

```
experiments/rq{N}_{name}/
├── run_experiment.py     ← główny skrypt eksperymentu
├── configs/
│   └── default.yaml      ← konfiguracja YAML dla eksperymentu
└── analysis.ipynb        ← notebook Jupyter do analizy wyników
```

### run_experiment.py — szablon

```python
"""
RQ{N}: {name}
Eksperyment: {opis eksperymentu}
"""

import logging
import mlflow
from pathlib import Path

from shared.config import Config
from shared.experiment_runner import ExperimentRunner
from shared.metrics import evaluate_rag_response

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

EXPERIMENT_NAME = "RQ{N}_{name}"
RESULTS_DIR = Path("results/rq{N}_{name}")


def run_single_config(config: Config, runner: ExperimentRunner, **params) -> dict:
    """Uruchamia jeden wariant eksperymentu i zwraca metryki."""
    # TODO: implementacja
    raise NotImplementedError


def main():
    config = Config.load()
    runner = ExperimentRunner(experiment_name=EXPERIMENT_NAME, results_dir=RESULTS_DIR)

    configs_to_test = [
        # TODO: lista konfiguracji do przetestowania
    ]

    for params in configs_to_test:
        run_name = runner.build_run_name(params)
        logger.info(f"Starting run: {run_name}")

        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(params)
            metrics = run_single_config(config, runner, **params)
            mlflow.log_metrics(metrics)
            runner.save_to_csv(run_name, params, metrics)

        logger.info(f"Completed run: {run_name} | faithfulness={metrics.get('faithfulness', 'N/A'):.3f}")


if __name__ == "__main__":
    main()
```

### configs/default.yaml — szablon

```yaml
experiment:
  name: "rq{N}_{name}"
  rq: {N}

# Ustalone (nie zmieniać — patrz CLAUDE.md)
fixed:
  embedding_model: "text-embedding-3-small"  # aktualizuj po RQ2
  llm_model: "gpt-4o-mini"
  top_k: 5

# Parametry do przetestowania w tym eksperymencie
sweep:
  # TODO: uzupełnić
```

### analysis.ipynb — szablon

Notebook z sekcjami:
1. Wczytanie wyników z `results/rq{N}_{name}/`
2. Tabela porównawcza wszystkich runów
3. Wykresy Plotly (odpowiednie dla danego RQ — patrz `docs/RQ{N}_*.md`)
4. Wnioski i rekomendacja najlepszej konfiguracji

## Po utworzeniu scaffoldu

Poinformuj użytkownika:
1. Które pliki zostały utworzone
2. Co należy uzupełnić (`TODO` w run_experiment.py)
3. Jakie metryki mają być logowane (wg `docs/RQ{N}_*.md`)
4. Którą fixed config zabrać z poprzedniego RQ
