import os
import time
from uuid import uuid4

import httpx
import pytest
from mlflow import MlflowClient

from model_ops.config import MODEL_NAME, Settings
from model_ops.training import FEATURES, load_partitions

pytestmark = [
    pytest.mark.stack,
    pytest.mark.skipif(
        os.getenv("MODELOPS_TEST_STACK") != "1", reason="requires the running demo stack"
    ),
]


def test_stack_after_replay():
    settings = Settings.from_env()
    registry = MlflowClient(tracking_uri=settings.tracking_uri)
    with httpx.Client(base_url=settings.api_url, timeout=10) as api:
        readiness = api.get("/readyz")
        readiness.raise_for_status()
        version = readiness.json()["model_version"]
        assert int(registry.get_model_version_by_alias(MODEL_NAME, "champion").version) == version
        assert f"modelops_model_version {version}" in api.get("/metrics").text

        features = load_partitions(settings.dataset)[2].iloc[0][FEATURES].to_dict()
        submitted = [api.post("/predict", json=features) for _ in range(2)]
        for response in submitted:
            response.raise_for_status()
        first, second = [response.json() for response in submitted]
        assert first["prediction_id"] != second["prediction_id"]
        assert first["model_version"] == second["model_version"] == version
        assert 0 <= first["churn_probability"] <= 1
        assert api.post("/predict", json={**features, "churn": 1}).status_code == 422

        def label(prediction_id, churn):
            return {"prediction_id": prediction_id, "churn": churn}

        headers = {"Authorization": f"Bearer {settings.labels_token}"}
        first_id, second_id = first["prediction_id"], second["prediction_id"]
        assert api.post("/labels", json=[label(second_id, 1)]).status_code == 401
        assert (
            api.post("/labels", headers=headers, json=[label(str(uuid4()), 1)]).status_code == 404
        )
        assert api.post("/labels", headers=headers, json=[label(second_id, 1)]).status_code == 200
        assert (
            api.post(
                "/labels", headers=headers, json=[label(first_id, 0), label(second_id, 0)]
            ).status_code
            == 409
        )
        assert (
            api.post(
                "/labels", headers=headers, json=[label(first_id, 1), label(second_id, 1)]
            ).status_code
            == 200
        )

    monitoring = registry.get_experiment_by_name("churn-monitoring")
    reports = registry.search_runs([monitoring.experiment_id])
    assert len(reports) == 3
    for report in reports:
        assert "drift.html" in {
            artifact.path for artifact in registry.list_artifacts(report.info.run_id)
        }
    training = registry.get_experiment_by_name("churn-training")
    runs = registry.search_runs([training.experiment_id])
    assert sum("promotion_gain" in run.data.metrics for run in runs) == 1


def test_prometheus_and_grafana_observe_the_active_version():
    version = httpx.get(f"{Settings.from_env().api_url}/readyz", timeout=10).json()["model_version"]
    prometheus_url = os.getenv("MODELOPS_PROMETHEUS_URL", "http://localhost:9090")
    for _ in range(15):
        response = httpx.get(
            f"{prometheus_url}/api/v1/query", params={"query": "modelops_model_version"}, timeout=3
        )
        response.raise_for_status()
        samples = response.json()["data"]["result"]
        if samples and int(float(samples[0]["value"][1])) == version:
            break
        time.sleep(2)
    else:
        pytest.fail("Prometheus did not report the current model version")

    grafana_url = os.getenv("MODELOPS_GRAFANA_URL", "http://localhost:3000")
    password = os.getenv("GRAFANA_ADMIN_PASSWORD", "modelops")
    dashboard = httpx.get(
        f"{grafana_url}/api/dashboards/uid/modelops", auth=("admin", password), timeout=10
    )
    dashboard.raise_for_status()
    assert any(
        panel["title"] == "Active model version"
        for panel in dashboard.json()["dashboard"]["panels"]
    )


def test_prefect_dashboard_is_served():
    prefect_url = f"http://127.0.0.1:{os.getenv('PREFECT_PORT', '4200')}"
    dashboard = httpx.get(prefect_url, follow_redirects=True, timeout=10)
    dashboard.raise_for_status()
    assert "text/html" in dashboard.headers["content-type"]
    assert "<title>Prefect" in dashboard.text
