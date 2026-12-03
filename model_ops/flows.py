import os
import time
from datetime import UTC, datetime
from itertools import pairwise

import httpx
import pandas as pd
from prefect import flow, get_run_logger, serve

from model_ops.config import PROMOTION_GAIN, Settings
from model_ops.db import Activation, Store
from model_ops.monitoring import (
    eligible_labels,
    evaluate_quality,
    measure_drift,
    quality_rollback_needed,
)
from model_ops.registry import Registry
from model_ops.schema import feature_frame, validate_labeled
from model_ops.training import (
    classification_metrics,
    distinct_examples,
    enough_classes,
    fit_candidates,
    load_partitions,
    novel_examples,
    split_labeled,
)


def sync_champion(store: Store, registry: Registry) -> None:
    with store.lock("modelops-alias"):
        active = store.active()
        if active and active.status == "pending":
            active = store.activation(active.previous_id) if active.previous_id else None
        registry.sync_champion(active.version if active else None)


def settle_activation(
    store: Store, registry: Registry, api_url: str, activation: Activation
) -> str:
    if activation.status != "pending":
        sync_champion(store, registry)
        return activation.status
    with httpx.Client(base_url=api_url, timeout=2) as client:
        while datetime.now(UTC) < activation.deadline:
            active = store.active()
            if not active or active.id != activation.id or active.status != "pending":
                break
            try:
                response = client.get("/readyz")
            except httpx.RequestError:
                pass
            else:
                if response.is_success and response.json().get("activation_id") == activation.id:
                    store.confirm(activation.id)
                    break
            time.sleep(1)
    active = store.active()
    if active and active.id == activation.id and active.status == "pending":
        store.rollback(activation.id, "readiness check failed", pending_only=True)
    sync_champion(store, registry)
    return store.activation(activation.id).status


@flow(name="bootstrap", retries=1, retry_delay_seconds=5, persist_result=True)
def bootstrap(attempt: int = 1) -> dict:
    settings = Settings.from_env()
    store = Store(settings.database_url)
    registry = Registry(settings.tracking_uri)
    key = f"bootstrap:{attempt}"
    with store.lock("modelops-bootstrap"):
        active = store.active()
        if active:
            status = settle_activation(store, registry, settings.api_url, active)
            return {"status": status, "version": active.version}
        if existing := store.operation(key):
            return {"status": existing.status, "version": existing.version}
        result = registry.training_result(key)
        if result is None:
            train, validation, _ = load_partitions(settings.dataset)
            trained = fit_candidates(train, validation, settings.optuna_trials)
            if trained.metrics["average_precision"] <= trained.metrics["prevalence"]:
                raise ValueError("Bootstrap did not beat the holdout churn prevalence")
            result = registry.save_training(key, trained, {})
        version, _ = result
        activation = store.activate(version, None, key, "bootstrap")
        if not activation:
            return {"status": "stale", "version": version}
        status = settle_activation(store, registry, settings.api_url, activation)
        return {"status": status, "version": version}


def _train_challenger(
    settings: Settings, store: Store, registry: Registry, job: dict, active: Activation
):
    records = [
        {**row["features"], "churn": row["churn"]} for row in store.job_rows(job["prediction_ids"])
    ]
    new = distinct_examples(validate_labeled(pd.DataFrame.from_records(records)))
    new = novel_examples(new, registry.load_reference(active.version))
    if not enough_classes(new, 12):
        return None
    incoming_fit, holdout = split_labeled(new, 0.25)
    if not enough_classes(holdout, 3):
        return None
    bootstrap_fit, _, _ = load_partitions(settings.dataset)
    bootstrap_fit = novel_examples(bootstrap_fit, holdout)
    train = distinct_examples(pd.concat([bootstrap_fit, incoming_fit], ignore_index=True))
    trained = fit_candidates(train, holdout, settings.optuna_trials)
    champion = classification_metrics(registry.load_pipeline(active.version), holdout)
    return registry.save_training(
        job["key"],
        trained,
        {
            "champion_average_precision": champion["average_precision"],
            "promotion_gain": trained.metrics["average_precision"] - champion["average_precision"],
        },
    )


@flow(name="retrain", retries=1, retry_delay_seconds=5)
def retrain(job: dict) -> dict:
    settings = Settings.from_env()
    store = Store(settings.database_url)
    registry = Registry(settings.tracking_uri)
    key = job["key"]
    with store.lock(f"modelops-job:{key}"):
        job = store.retraining_job(key, job["activation_id"], job["prediction_ids"])
        if job["result"] is not None:
            return job["result"]
        if activation := store.operation(key):
            status = settle_activation(store, registry, settings.api_url, activation)
            result = {
                "status": "promoted" if status == "healthy" else "rolled_back",
                "version": activation.version,
            }
        else:
            result = _evaluate_job(settings, store, registry, job)
        store.finish_job(key, result)
        get_run_logger().info("Retraining decision for %s: %s", key, result)
        return result


def _evaluate_job(settings: Settings, store: Store, registry: Registry, job: dict) -> dict:
    active = store.active()
    if not active or active.id != job["activation_id"] or active.status != "healthy":
        return {"status": "stale"}
    candidate = registry.training_result(job["key"]) or _train_challenger(
        settings, store, registry, job, active
    )
    if candidate is None:
        return {"status": "insufficient_distinct_labels"}
    version, metrics = candidate
    gain = metrics["promotion_gain"]
    result = {"version": version, "average_precision_gain": gain}
    if gain + 1e-12 < PROMOTION_GAIN:
        return {"status": "rejected", **result}
    activation = store.activate(version, active.id, job["key"], "challenger promotion")
    if not activation:
        return {"status": "stale", **result}
    status = settle_activation(store, registry, settings.api_url, activation)
    return {"status": "promoted" if status == "healthy" else "rolled_back", **result}


@flow(name="rollback", retries=1, retry_delay_seconds=5, persist_result=True)
def rollback(expected_activation: int, reason: str = "operator rollback") -> dict:
    settings = Settings.from_env()
    store = Store(settings.database_url)
    registry = Registry(settings.tracking_uri)
    restored = store.operation(f"rollback:{expected_activation}") or store.rollback(
        expected_activation, reason
    )
    sync_champion(store, registry)
    if not restored:
        return {"status": "no_rollback"}
    get_run_logger().info("Restored model version %s after %s", restored.version, restored.reason)
    return {"status": "rolled_back", "version": restored.version, "activation_id": restored.id}


def _observe_windows(store: Store, registry: Registry, active: Activation) -> list[dict]:
    store.close_windows(active.id)
    windows = store.windows(active.id)
    previous = store.activation(active.previous_id) if active.previous_id else None
    reference = previous_pipeline = None
    for window in windows:
        if window["report"] is not None and window["quality"] is not None:
            continue
        rows = store.window_rows(window)
        if window["report"] is None:
            if reference is None:
                reference = registry.load_reference(active.version)
            features = feature_frame([row["features"] for row in rows])
            snapshot, summary = measure_drift(features, reference)
            run_id = registry.save_drift(f"drift:{window['id']}", snapshot, summary)
            window["report"] = {**summary, "run_id": run_id}
            store.record_report(window["id"], window["report"])
        labeled = eligible_labels(rows)
        if labeled is not None and window["quality"] is None:
            if previous and previous_pipeline is None:
                previous_pipeline = registry.load_pipeline(previous.version)
            window["quality"] = evaluate_quality(labeled, previous_pipeline)
            store.record_quality(window["id"], window["quality"])
    return windows


def _reserve_retraining(store: Store, activation_id: int, windows: list[dict]) -> None:
    reserved = store.reserved_jobs(activation_id)
    for first, second in pairwise(windows):
        if not all(window["report"]["drifted"] and window["quality"] for window in (first, second)):
            continue
        key = f"retrain:{activation_id}:{first['id']}:{second['id']}"
        if key not in reserved:
            prediction_ids = [
                row["prediction_id"]
                for window in (first, second)
                for row in store.window_rows(window)
                if row["churn"] is not None
            ]
            store.retraining_job(key, activation_id, prediction_ids)


@flow(name="monitor", retries=1, retry_delay_seconds=5, persist_result=True)
def monitor() -> dict:
    settings = Settings.from_env()
    store = Store(settings.database_url)
    registry = Registry(settings.tracking_uri)
    if (pending := store.active()) and pending.status == "pending":
        settle_activation(store, registry, settings.api_url, pending)
    else:
        sync_champion(store, registry)
    windows = []
    with store.lock("modelops-monitor"):
        active = store.active()
        if active and active.status == "healthy":
            windows = _observe_windows(store, registry, active)
            latest = windows[-2:]
            if quality_rollback_needed(latest):
                return rollback(active.id, "sustained live quality regression")
            _reserve_retraining(store, active.id, windows)
    decisions = [retrain(job) for job in store.pending_jobs()]
    return {
        "status": "monitored" if active else "no_model",
        "windows": len(windows),
        "decisions": decisions,
    }


def run_worker() -> None:
    os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "true")
    serve(
        bootstrap.to_deployment(name="local"),
        monitor.to_deployment(name="local", interval=300),
        rollback.to_deployment(name="local"),
        pause_on_shutdown=False,
    )
