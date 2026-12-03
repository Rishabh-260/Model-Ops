import logging
from contextlib import nullcontext
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import httpx
import numpy as np

from model_ops import flows
from model_ops.config import Settings
from model_ops.db import Activation
from model_ops.monitoring import evaluate_quality, quality_rollback_needed
from model_ops.schema import FEATURE_NAMES


def activation(version=1, previous_id=None, status="healthy", deadline=None):
    return Activation(
        version,
        version,
        previous_id,
        f"bootstrap:{version}",
        "test",
        status,
        deadline or datetime.now(UTC) + timedelta(seconds=10),
    )


class MemoryStore:
    def __init__(self):
        self.versions = {1: activation()}
        self.current = 1
        self.operations = {}
        self.job_results = {}

    def lock(self, _name, **_kwargs):
        return nullcontext(True)

    def active(self):
        return self.versions[self.current]

    def activation(self, activation_id):
        return self.versions[activation_id]

    def operation(self, key):
        value = self.operations.get(key)
        return self.versions[value] if value is not None else None

    def activate(self, version, expected_id, key, _reason):
        if self.current != expected_id:
            return None
        self.versions[version] = activation(version, expected_id, status="pending")
        self.operations[key] = version
        self.current = version
        return self.active()

    def confirm(self, expected_id):
        self.versions[expected_id] = replace(self.active(), status="healthy")
        return True

    def rollback(self, expected_id, reason, *, pending_only=False):
        target = self.active()
        if target.id != expected_id or (pending_only and target.status != "pending"):
            return None
        previous = self.versions[target.previous_id]
        key = f"rollback:{target.id}"
        self.versions[target.id] = replace(target, status="failed")
        self.current = max(self.versions) + 1
        self.versions[self.current] = replace(
            previous, id=self.current, operation_key=key, reason=reason
        )
        self.operations[key] = self.current
        return self.active()

    def retraining_job(self, key, activation_id, prediction_ids):
        return {
            "key": key,
            "activation_id": activation_id,
            "prediction_ids": prediction_ids,
            "result": self.job_results.get(key),
        }

    def finish_job(self, key, result):
        self.job_results[key] = result


class FixtureRegistry:
    def __init__(self, gain):
        self.gain = gain
        self.alias = 1
        self.lookups = 0

    def training_result(self, _key):
        self.lookups += 1
        return 2, {"promotion_gain": self.gain}

    def sync_champion(self, version):
        self.alias = version


def test_promotion_checks_readiness_and_retries_reuse_result(monkeypatch):
    store = MemoryStore()
    registry = FixtureRegistry(gain=0.02)
    monkeypatch.setattr(flows, "Store", lambda _: store)
    monkeypatch.setattr(flows, "Registry", lambda _: registry)
    monkeypatch.setattr(flows, "get_run_logger", lambda: logging.getLogger(__name__))
    client = httpx.Client
    transport = httpx.MockTransport(
        lambda _: httpx.Response(200, json={"activation_id": 2, "model_version": 2})
    )
    monkeypatch.setattr(
        flows.httpx, "Client", lambda **kwargs: client(transport=transport, **kwargs)
    )
    job = {"key": "retrain:1:1:2", "activation_id": 1, "prediction_ids": []}

    first = flows.retrain.fn(job)
    assert first["status"] == "promoted"
    assert flows.retrain.fn(job) == first
    assert store.active().status == "healthy"
    assert store.active().version == registry.alias == 2
    assert registry.lookups == 1


def test_challenger_below_gate_and_stale_job_cannot_change_champion():
    store = MemoryStore()
    registry = FixtureRegistry(gain=0.019)
    job = {"key": "retrain:1:1:2", "activation_id": 1}
    assert flows._evaluate_job(Settings(), store, registry, job)["status"] == "rejected"
    assert store.active().version == registry.alias == 1
    store.activate(2, 1, "unrelated", "test")
    store.confirm(2)
    assert flows._evaluate_job(Settings(), store, registry, job)["status"] == "stale"
    assert store.active().version == 2


def test_unverified_version_reverts_after_readiness_deadline():
    store = MemoryStore()
    registry = FixtureRegistry(gain=0.05)
    candidate = store.activate(2, 1, "next", "test")
    candidate = replace(candidate, deadline=datetime.now(UTC) - timedelta(seconds=1))
    store.versions[2] = candidate
    assert flows.settle_activation(store, registry, "http://example.invalid", candidate) == "failed"
    assert store.active().version == registry.alias == 1
    assert store.active().id != 1


def test_sustained_live_quality_rolls_back(monkeypatch):
    class PreviousPipeline:
        def predict_proba(self, features):
            positives = features["call_failures"].to_numpy() / 20
            return np.column_stack((1 - positives, positives))

    rows = [
        {
            "churn": index % 2,
            "probability": 0.9 if index % 2 == 0 else 0.1,
            "features": {**dict.fromkeys(FEATURE_NAMES, 1), "call_failures": 20 * (index % 2)},
        }
        for index in range(200)
    ]
    poor = evaluate_quality(rows, PreviousPipeline())
    assert poor == {"active_ap": 0.5, "previous_ap": 1.0, "label_count": 200}
    assert not quality_rollback_needed([{"quality": poor}, {"quality": None}])
    assert quality_rollback_needed([{"quality": poor}, {"quality": poor}])

    store = MemoryStore()
    store.activate(2, 1, "candidate", "test")
    store.confirm(2)
    registry = FixtureRegistry(gain=0.05)
    registry.alias = 2
    windows = [
        {"id": 1, "quality": poor, "report": {"drifted": False}},
        {"id": 2, "quality": poor, "report": {"drifted": False}},
    ]
    monkeypatch.setattr(flows, "Store", lambda _: store)
    monkeypatch.setattr(flows, "Registry", lambda _: registry)
    monkeypatch.setattr(flows, "_observe_windows", lambda *_: windows)
    monkeypatch.setattr(flows, "get_run_logger", lambda: logging.getLogger(__name__))
    monkeypatch.setattr(flows, "rollback", flows.rollback.fn)
    assert flows.monitor.fn()["status"] == "rolled_back"
    assert store.active().version == registry.alias == 1
    assert store.active().reason == "sustained live quality regression"


def test_delayed_labels_can_trigger_retraining_after_newer_stable_window():
    class WindowStore:
        def __init__(self):
            self.jobs = {}

        def reserved_jobs(self, _activation_id):
            return self.jobs.keys()

        def retraining_job(self, key, _activation_id, prediction_ids):
            assert key not in self.jobs
            self.jobs[key] = prediction_ids

        def window_rows(self, window):
            return [
                {"prediction_id": f"{window['id']}-a", "churn": 0},
                {"prediction_id": f"{window['id']}-b", "churn": None},
            ]

    store = WindowStore()
    windows = [
        {"id": 1, "report": {"drifted": True}, "quality": None},
        {"id": 2, "report": {"drifted": True}, "quality": {"label_count": 200}},
        {"id": 3, "report": {"drifted": False}, "quality": {"label_count": 200}},
    ]
    flows._reserve_retraining(store, 5, windows)
    assert store.jobs == {}
    windows[0]["quality"] = {"label_count": 200}
    flows._reserve_retraining(store, 5, windows)
    flows._reserve_retraining(store, 5, windows)
    assert store.jobs == {"retrain:5:1:2": ["1-a", "2-a"]}
