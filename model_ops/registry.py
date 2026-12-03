import json
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature

from model_ops.config import MODEL_NAME
from model_ops.training import TrainedModel

KEY = "modelops.key"
RUN_ID = "modelops.run_id"


class Registry:
    def __init__(self, tracking_uri: str):
        mlflow.set_tracking_uri(tracking_uri)
        self.client = MlflowClient(tracking_uri=tracking_uri)

    def _experiment(self, name: str) -> str:
        experiment = self.client.get_experiment_by_name(name)
        if experiment:
            return experiment.experiment_id
        try:
            return self.client.create_experiment(name)
        except MlflowException as exc:
            if exc.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
            return self.client.get_experiment_by_name(name).experiment_id

    def _existing_run(self, experiment: str, key: str):
        matches = self.client.search_runs([experiment], filter_string=f"tags.`{KEY}` = '{key}'")
        return matches[0] if matches else None

    def _registered_version(self, key: str) -> int | None:
        try:
            versions = self.client.search_model_versions(f"name = '{MODEL_NAME}'")
        except MlflowException as exc:
            if exc.error_code == "RESOURCE_DOES_NOT_EXIST":
                return None
            raise
        for version in versions:
            if version.tags.get(KEY) == key:
                return int(version.version)
        return None

    def training_result(self, key: str) -> tuple[int, dict] | None:
        version = self._registered_version(key)
        if version is None:
            return None
        model_version = self.client.get_model_version(MODEL_NAME, str(version))
        run = self.client.get_run(model_version.tags[RUN_ID])
        return version, run.data.metrics

    def save_training(self, key: str, trained: TrainedModel, metrics: dict) -> tuple[int, dict]:
        existing = self.training_result(key)
        if existing:
            return existing
        experiment = self._experiment("churn-training")
        previous = self._existing_run(experiment, key)
        run_options = (
            {"run_id": previous.info.run_id}
            if previous
            else {"experiment_id": experiment, "run_name": key, "tags": {KEY: key}}
        )
        with mlflow.start_run(**run_options) as run, TemporaryDirectory() as directory:
            mlflow.log_params(trained.params)
            mlflow.log_metrics({**trained.metrics, **metrics})
            mlflow.log_dict(trained.inputs, "data-lineage.json")
            mlflow.log_dict(trained.trials, "optuna-trials.json")
            example = trained.reference.iloc[:1]
            mlflow.log_dict(example.iloc[0].to_dict(), "smoke-input.json")
            reference_path = Path(directory) / "reference.csv"
            trained.reference.to_csv(reference_path, index=False)
            mlflow.log_artifact(str(reference_path))
            source = self.client.get_run(run.info.run_id).data.tags.get("modelops.model_uri")
            if not source:
                info = mlflow.sklearn.log_model(
                    trained.pipeline,
                    name="pipeline",
                    input_example=example,
                    signature=infer_signature(example, trained.pipeline.predict_proba(example)),
                    pyfunc_predict_fn="predict_proba",
                    serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
                    pip_requirements=serving_requirements(),
                )
                source = info.model_uri
                mlflow.set_tag("modelops.model_uri", source)
            version = mlflow.register_model(
                source, MODEL_NAME, tags={KEY: key, RUN_ID: run.info.run_id}
            )
            return int(version.version), {**trained.metrics, **metrics}

    def _version_run_id(self, version: int) -> str:
        registered = self.client.get_model_version(MODEL_NAME, str(version))
        return registered.tags[RUN_ID]

    def load_pipeline(self, version: int):
        return mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version}")

    def load_reference(self, version: int) -> pd.DataFrame:
        with TemporaryDirectory() as directory:
            path = self.client.download_artifacts(
                self._version_run_id(version), "reference.csv", directory
            )
            return pd.read_csv(path)

    def smoke_input(self, version: int) -> dict:
        with TemporaryDirectory() as directory:
            path = self.client.download_artifacts(
                self._version_run_id(version), "smoke-input.json", directory
            )
            return json.loads(Path(path).read_text(encoding="utf-8"))

    def sync_champion(self, version: int | None) -> None:
        try:
            existing = self.client.get_model_version_by_alias(MODEL_NAME, "champion")
        except MlflowException as exc:
            if exc.error_code not in {"RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"}:
                raise
        else:
            if version == int(existing.version):
                return
            if version is None:
                self.client.delete_registered_model_alias(MODEL_NAME, "champion")
                return
        if version is not None:
            self.client.set_registered_model_alias(MODEL_NAME, "champion", str(version))

    def save_drift(self, key: str, snapshot, summary: dict) -> str:
        experiment = self._experiment("churn-monitoring")
        previous = self._existing_run(experiment, key)
        run_options = (
            {"run_id": previous.info.run_id}
            if previous
            else {"experiment_id": experiment, "run_name": key, "tags": {KEY: key}}
        )
        with mlflow.start_run(**run_options) as run, TemporaryDirectory() as directory:
            report_path = Path(directory) / "drift.html"
            snapshot.save_html(str(report_path))
            mlflow.log_artifact(str(report_path))
            mlflow.log_dict(summary, "drift.json")
            mlflow.log_metric("drift_share", summary["drift_share"])
            return run.info.run_id


def serving_requirements() -> list[str]:
    packages = ["cloudpickle", "mlflow", "numpy", "pandas", "scikit-learn"]
    try:
        metadata.version("xgboost-cpu")
    except metadata.PackageNotFoundError:
        packages.append("xgboost")
    else:
        packages.append("xgboost-cpu")
    return [f"{package}=={metadata.version(package)}" for package in packages]
