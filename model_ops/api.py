import asyncio
import logging
import math
import time
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from hmac import compare_digest
from typing import Annotated
from uuid import uuid4

import psycopg
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)
from prometheus_client.core import GaugeMetricFamily
from pydantic import Field
from sklearn.pipeline import Pipeline

from model_ops.config import WINDOW_SIZE, Settings
from model_ops.db import Activation, LabelConflict, StaleActivation, Store, UnknownPrediction
from model_ops.registry import Registry
from model_ops.schema import Features, Label, Prediction, feature_frame
from model_ops.training import probabilities

logger = logging.getLogger(__name__)
Labels = Annotated[list[Label], Field(min_length=1, max_length=500)]


@dataclass(frozen=True)
class LoadedModel:
    activation: Activation
    pipeline: Pipeline


class ModelCache:
    def __init__(self, store: Store, registry: Registry):
        self.store = store
        self.registry = registry
        self.loaded: LoadedModel | None = None

    def _load(self, activation: Activation) -> LoadedModel:
        pipeline = self.registry.load_pipeline(activation.version)
        example = Features.model_validate(self.registry.smoke_input(activation.version))
        score = float(probabilities(pipeline, feature_frame([example.model_dump()]))[0])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("The model returned an invalid smoke-test probability")
        return LoadedModel(activation, pipeline)

    def refresh(self) -> None:
        target = self.store.active()
        if target is None:
            self.loaded = None
            return
        if self.loaded and self.loaded.activation.id == target.id:
            return
        if self.loaded and self.loaded.activation.version == target.version:
            self.loaded = LoadedModel(target, self.loaded.pipeline)
            return
        try:
            loaded = self._load(target)
        except Exception:
            logger.exception("Could not load model version %s", target.version)
            if self.loaded or target.previous_id is None:
                return
            loaded = self._load(self.store.activation(target.previous_id))
        current = self.store.active()
        if current and current.id == target.id:
            self.loaded = loaded


class LifecycleMetrics:
    def __init__(self, cache: ModelCache):
        self.cache = cache

    def describe(self):
        return []

    def collect(self):
        loaded = self.cache.loaded
        if loaded:
            yield GaugeMetricFamily(
                "modelops_model_version",
                "Version loaded for inference",
                value=loaded.activation.version,
            )
        try:
            snapshot = self.cache.store.monitoring_metrics()
        except psycopg.Error:
            yield GaugeMetricFamily(
                "modelops_monitoring_store_up", "Monitoring database reachable", value=0
            )
            return
        yield GaugeMetricFamily(
            "modelops_monitoring_store_up", "Monitoring database reachable", value=1
        )
        if not snapshot:
            return
        report = snapshot["report"]
        yield GaugeMetricFamily(
            "modelops_drift_share", "Share of features with drift", value=report["drift_share"]
        )
        yield GaugeMetricFamily(
            "modelops_drift_detected",
            "Whether window drift triggered",
            value=int(report["drifted"]),
        )
        yield GaugeMetricFamily(
            "modelops_label_coverage",
            "Share of latest window with labels",
            value=snapshot["labeled"] / WINDOW_SIZE,
        )
        yield GaugeMetricFamily(
            "modelops_window_updated_timestamp_seconds",
            "Last time the monitoring window was updated",
            value=float(snapshot["updated_at"]),
        )
        quality = snapshot["quality"]
        if quality:
            yield GaugeMetricFamily(
                "modelops_live_average_precision",
                "Serving average precision",
                value=quality["active_ap"],
            )
            if quality["previous_ap"] is not None:
                yield GaugeMetricFamily(
                    "modelops_previous_average_precision",
                    "Previous version average precision on the same rows",
                    value=quality["previous_ap"],
                )


def create_app(
    settings: Settings | None = None, store: Store | None = None, registry: Registry | None = None
) -> FastAPI:
    settings = settings or Settings.from_env()
    cache = ModelCache(
        store or Store(settings.database_url), registry or Registry(settings.tracking_uri)
    )
    metrics = CollectorRegistry()
    metrics.register(LifecycleMetrics(cache))
    requests = Counter(
        "modelops_inference_requests_total",
        "Inference requests by HTTP status",
        ["status"],
        registry=metrics,
    )
    latency = Histogram(
        "modelops_inference_duration_seconds", "Inference request duration", registry=metrics
    )

    async def refresh_loop():
        while True:
            try:
                await asyncio.to_thread(cache.refresh)
            except Exception:
                logger.exception("Model refresh failed")
            await asyncio.sleep(2)

    @asynccontextmanager
    async def lifespan(_app):
        refresh = asyncio.create_task(refresh_loop())
        try:
            yield
        finally:
            refresh.cancel()
            with suppress(asyncio.CancelledError):
                await refresh

    app = FastAPI(title="Model Ops", version="0.1.0", lifespan=lifespan)

    @app.middleware("http")
    async def track_inference(request: Request, call_next):
        if request.url.path != "/predict":
            return await call_next(request)
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            requests.labels(status=str(status)).inc()
            latency.observe(time.perf_counter() - start)

    @app.get("/healthz")
    def health():
        return {"status": "alive"}

    @app.get("/readyz")
    def ready():
        try:
            target = cache.store.active()
        except psycopg.Error:
            raise HTTPException(503, "Deployment store unavailable") from None
        loaded = cache.loaded
        if not target or not loaded or target.id != loaded.activation.id:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "loading",
                    "model_version": loaded.activation.version if loaded else None,
                },
            )
        return {"status": "ready", "model_version": target.version, "activation_id": target.id}

    @app.post("/predict", response_model=Prediction)
    def predict(features: Features):
        loaded = cache.loaded
        if not loaded:
            raise HTTPException(503, "No model is ready")
        record = features.model_dump()
        probability = float(probabilities(loaded.pipeline, feature_frame([record]))[0])
        if not 0 <= probability <= 1:
            raise HTTPException(503, "The model returned an invalid probability")
        prediction_id = uuid4()
        try:
            cache.store.save_prediction(prediction_id, loaded.activation, record, probability)
        except (psycopg.Error, StaleActivation):
            raise HTTPException(503, "Inference could not be recorded") from None
        return Prediction(
            prediction_id=prediction_id,
            model_version=loaded.activation.version,
            churn_probability=probability,
            prediction=int(probability >= 0.5),
        )

    @app.post("/labels")
    def submit_labels(labels: Labels, authorization: Annotated[str | None, Header()] = None):
        expected = f"Bearer {settings.labels_token}".encode()
        if not authorization or not compare_digest(authorization.encode(), expected):
            raise HTTPException(401, "A valid labels token is required")
        try:
            return {"accepted": cache.store.save_labels(labels)}
        except UnknownPrediction as exc:
            raise HTTPException(404, str(exc)) from exc
        except LabelConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        except psycopg.Error:
            raise HTTPException(503, "Label store unavailable") from None

    @app.get("/metrics", include_in_schema=False)
    def prometheus():
        return Response(generate_latest(metrics), media_type=CONTENT_TYPE_LATEST)

    return app
