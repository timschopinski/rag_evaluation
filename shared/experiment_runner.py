import csv
import logging
import time
from pathlib import Path

import mlflow

logger = logging.getLogger(__name__)


class ExperimentRunner:
    def __init__(
        self,
        experiment_name: str,
        results_dir: Path,
        tracking_uri: str = "sqlite:///results/mlflow.db",
        artifact_root: str = "results/mlflow/artifacts",
    ):
        self.experiment_name = experiment_name
        self.results_dir = results_dir
        self.results_dir.mkdir(parents=True, exist_ok=True)

        mlflow.set_tracking_uri(tracking_uri)
        # With a DB backend MLflow would otherwise drop artifacts into ./mlruns of the cwd
        if mlflow.get_experiment_by_name(experiment_name) is None:
            artifact_dir = Path(artifact_root).resolve()
            artifact_dir.mkdir(parents=True, exist_ok=True)
            mlflow.create_experiment(experiment_name, artifact_location=artifact_dir.as_uri())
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

        # Runs may log different metric sets (e.g. --no-generate skips RAGAS), so the
        # file is rewritten with the union of columns instead of appending blindly
        rows: list[dict] = []
        fieldnames: list[str] = []
        if csv_path.exists():
            with csv_path.open(newline="") as f:
                reader = csv.DictReader(f)
                fieldnames = list(reader.fieldnames or [])
                rows = list(reader)
        fieldnames += [k for k in row if k not in fieldnames]
        rows.append(row)

        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
            writer.writeheader()
            writer.writerows(rows)

    def save_per_query(self, run_name: str, rows: list[dict]) -> Path:
        """
        Per-question scores are what makes paired significance tests possible (shared/stats.py).
        One file per run name, overwritten on rerun, so it always matches the latest
        results.csv row; the copy logged to MLflow keeps the history.
        """
        out_dir = self.results_dir / "per_query"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{run_name}.csv"
        fieldnames: list[str] = []
        for row in rows:
            fieldnames += [k for k in row if k not in fieldnames]
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
            writer.writeheader()
            writer.writerows(rows)
        return path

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
