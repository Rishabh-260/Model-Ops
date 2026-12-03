from datetime import UTC, datetime
from time import monotonic, sleep
from uuid import UUID

import numpy as np
from fastapi.testclient import TestClient

from model_ops.api import create_app
from model_ops.config import Settings
from model_ops.db import Activation
from model_ops.schema import FEATURE_NAMES


def test_serving_contract_and_metrics():
    features = dict.fromkeys(FEATURE_NAMES, 1)
    active = Activation(9, 3, None, "bootstrap:1", "bootstrap", "healthy", datetime.now(UTC))

    class Store:
        recorded = {}

        def active(self):
            return active

        def save_prediction(self, prediction_id, activation, values, probability):
            self.recorded[prediction_id] = (activation, values, probability)

        def save_labels(self, labels):
            assert all(label.prediction_id in self.recorded for label in labels)
            return len(labels)

        def monitoring_metrics(self):
            return {}

    class Model:
        def predict_proba(self, frame):
            return np.tile([0.25, 0.75], (len(frame), 1))

    class Registry:
        def load_pipeline(self, version):
            assert version == active.version
            return Model()

        def smoke_input(self, _version):
            return features

    store = Store()
    with TestClient(create_app(Settings(), store, Registry())) as client:
        deadline = monotonic() + 3
        while (ready := client.get("/readyz")).status_code == 503 and monotonic() < deadline:
            sleep(0.02)
        assert ready.json() == {"status": "ready", "activation_id": 9, "model_version": 3}
        assert client.post("/predict", json={**features, "call_frequency": -1}).status_code == 422
        prediction = client.post("/predict", json=features).json()
        prediction_id = UUID(prediction["prediction_id"])
        assert prediction["churn_probability"] == 0.75
        assert prediction["model_version"] == 3 and prediction["prediction"] == 1
        assert store.recorded[prediction_id] == (active, features, 0.75)

        body = [{"prediction_id": str(prediction_id), "churn": 1}]
        assert client.post("/labels", json=body).status_code == 401
        headers = {"Authorization": f"Bearer {Settings.labels_token}"}
        assert client.post("/labels", headers=headers, json=body).json() == {"accepted": 1}
        metrics = client.get("/metrics").text
        assert "modelops_model_version 3.0" in metrics
        assert 'modelops_inference_requests_total{status="200"} 1.0' in metrics
