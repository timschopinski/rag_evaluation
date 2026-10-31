import csv
import logging
import time
from pathlib import Path

import mlflow

logger = logging.getLogger(__name__)


class ExperimentRunner:
    def __init__(self, experiment_name: str, results_dir: Path, tracking_uri: str = "./results/mlflow"):
        self.experiment_name = experiment_name
        self.results_dir = results_dir
        self.results_dir.mkdir(parents=True, exist_ok=True)

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        logger.info(f"MLflow experiment: '{experiment_name}' @ {tracking_uri}")

    def build_run_name(self, params: dict) -> str:
        """Buduje nazwę runu z parametrów: rq1-chunk_size-512-overlap-0.1"""
        parts = [self.experiment_name.split("_")[0].lower()]  # np. "rq1"
        for k, v in params.items():
            parts.append(f"{k}-{v}".replace("_", "-"))
        return "_".join(parts)

    def save_to_csv(self, run_name: str, params: dict, metrics: dict) -> None:
        csv_path = self.results_dir / "results.csv"
        row = {"run_name": run_name, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), **params, **metrics}

        write_header = not csv_path.exists()
        with csv_path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def log_run(self, params: dict, metrics: dict, artifacts: dict | None = None) -> str:
        """Loguje pojedynczy run do MLflow i CSV. Zwraca run_id."""
        run_name = self.build_run_name(params)
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            if artifacts:
                for name, path in artifacts.items():
                    mlflow.log_artifact(str(path), artifact_path=name)
            run_id = run.info.run_id

        self.save_to_csv(run_name, params, metrics)
        logger.info(f"Run '{run_name}' zapisany (run_id={run_id})")
        return run_id
