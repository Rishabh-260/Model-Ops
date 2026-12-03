import argparse
import json

import httpx
from prefect.deployments import run_deployment
from prefect.exceptions import ObjectNotFound

from model_ops.config import Settings
from model_ops.db import Store
from model_ops.flows import run_worker
from model_ops.schema import FEATURE_NAMES
from model_ops.training import load_partitions, replay_cohorts


def deployment(name: str, **parameters) -> dict:
    try:
        run = run_deployment(f"{name}/local", parameters=parameters, timeout=600, poll_interval=1)
    except ObjectNotFound:
        raise SystemExit(
            f"Prefect deployment {name}/local is unavailable. Check the runner logs."
        ) from None
    if not run.state or not run.state.is_completed():
        state = run.state.name if run.state else "unknown"
        raise SystemExit(f"Prefect run {run.id} ended in state {state}. Check the run in Prefect.")
    return run.state.result()


def send_cohort(client: httpx.Client, rows, name: str) -> list[dict]:
    labels = []
    for row in rows.to_dict("records"):
        response = client.post("/predict", json={key: row[key] for key in FEATURE_NAMES})
        response.raise_for_status()
        labels.append({"prediction_id": response.json()["prediction_id"], "churn": row["churn"]})
    print(f"Sent {len(labels)} {name} predictions.", flush=True)
    return labels


def submit_labels(client: httpx.Client, labels: list[dict], token: str) -> None:
    response = client.post("/labels", json=labels, headers={"Authorization": f"Bearer {token}"})
    response.raise_for_status()


def run_demo(settings: Settings) -> dict:
    boot = deployment("bootstrap")
    if boot["status"] != "healthy":
        raise SystemExit(f"Bootstrap did not reach readiness: {boot}")
    _, _, replay = load_partitions(settings.dataset)
    stable, shifted = replay_cohorts(replay)
    with httpx.Client(base_url=settings.api_url, timeout=15) as client:
        readiness = client.get("/readyz")
        readiness.raise_for_status()
        initial_activation = readiness.json()["activation_id"]
        submit_labels(client, send_cohort(client, stable, "ordinary"), settings.labels_token)
        ordinary = deployment("monitor")
        labels = send_cohort(client, shifted, "shifted")
        before_labels = deployment("monitor")
        submit_labels(client, labels, settings.labels_token)
        after_labels = deployment("monitor")
    store = Store(settings.database_url)
    active = store.active()
    return {
        "initial_model_version": boot["version"],
        "active_model_version": active.version if active else None,
        "ordinary_traffic": ordinary,
        "shifted_traffic_before_labels": before_labels,
        "shifted_traffic_after_labels": after_labels,
        "drift_reports": [
            {
                "window_id": window["id"],
                "drifted": window["report"]["drifted"],
                "drifted_features": window["report"]["drifted_features"],
                "mlflow_run_id": window["report"]["run_id"],
            }
            for window in store.windows(initial_activation)
            if window["report"]
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="Run the Model Ops lifecycle")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("worker", help="Register and serve Prefect deployments")
    boot = commands.add_parser("bootstrap", help="Train and activate the first model")
    boot.add_argument("--attempt", type=int, default=1)
    commands.add_parser("monitor", help="Run the scheduled monitoring flow now")
    commands.add_parser("demo", help="Replay ordinary and shifted UCI records with delayed labels")
    rollback = commands.add_parser("rollback", help="Restore the previous healthy model")
    rollback.add_argument("--activation", type=int, required=True)
    args = parser.parse_args()

    if args.command == "worker":
        run_worker()
        return
    if args.command == "demo":
        result = run_demo(Settings.from_env())
    elif args.command == "bootstrap":
        result = deployment("bootstrap", attempt=args.attempt)
    elif args.command == "rollback":
        result = deployment("rollback", expected_activation=args.activation)
    else:
        result = deployment("monitor")
    print(json.dumps(result, indent=2))
    if args.command == "bootstrap" and result["status"] != "healthy":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
