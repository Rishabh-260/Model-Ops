# Model Ops

An automated ML lifecycle for customer churn prediction. Model Ops trains a classifier, serves versioned predictions, records delayed outcomes, and uses live evidence to retrain or roll back a model.

## Run the demo

Start Docker Desktop or another Docker Engine with Compose v2, then run these commands from the project directory.

```sh
docker compose build api
docker compose up --no-build --wait
docker compose exec -T runner python -m model_ops demo
```

Run the demo on a fresh stack for reproducible results. It bootstraps a champion from the bundled UCI dataset, sends 200 ordinary and 400 shifted customer records through FastAPI, runs monitoring before and after labels arrive, and prints the challenger decision and MLflow report IDs. A challenger can be rejected when its held-out improvement falls below the promotion gate. [Dataset and license](data/README.md)

| Service | Local URL |
| --- | --- |
| FastAPI and request schemas | [localhost:8000/docs](http://localhost:8000/docs) |
| MLflow experiments and model registry | [localhost:5000](http://localhost:5000) |
| Prefect workflows | [localhost:4200](http://localhost:4200) |
| Prometheus | [localhost:9090](http://localhost:9090) |
| Grafana dashboard | [localhost:3000/d/modelops/model-ops](http://localhost:3000/d/modelops/model-ops) |

Grafana’s demo credentials are `admin` and `modelops`. Copy `.env.example` to `.env` to customize ports, the labels token, the Grafana password, and the Optuna trial budget. Compose binds exposed services to loopback.

## Lifecycle

```mermaid
flowchart LR
    UCI[UCI dataset] --> Train[Prefect training]
    Train --> Registry[MLflow registry]
    Registry --> API[FastAPI inference]
    API --> DB[(PostgreSQL)]
    Labels[Delayed churn labels] --> API
    DB --> Monitor[Prefect monitoring]
    Monitor --> Drift[Evidently drift reports]
    Monitor --> Train
    Monitor --> Rollback[Prefect rollback]
    Rollback --> DB
    API --> Prometheus --> Grafana
```

1. Bootstrap compares a Scikit-learn logistic regression pipeline with Optuna-tuned XGBoost using three-fold stratified cross-validation and average precision. MLflow tracks candidate parameters, trial scores, model artifacts, fingerprints, and the holdout metrics.
2. Every five minutes, Prefect evaluates completed windows of 200 predictions for the current activation. Evidently checks for distribution shift against the model’s training reference. A window flags drift when at least three of nine features cross their thresholds.
3. Two consecutive drifted windows trigger retraining once both are at least 90% labeled and have at least 10 labels per class. The challenger and champion are evaluated on the same fresh 25% holdout. Promotion requires an average-precision gain of at least 0.02.
4. A promotion has 60 seconds to load and pass a serving check. Prefect restores the previous healthy version if readiness fails or if the previous model beats the active version by at least 0.03 average precision on matched labeled rows in each of the two latest completed windows. PostgreSQL records activations and MLflow mirrors the confirmed champion.

## API and operator commands

- `POST /predict` accepts the nine integer features defined in OpenAPI. It returns `prediction_id`, `model_version`, `churn_probability`, and `prediction`.
- `POST /labels` accepts up to 500 objects such as `{"prediction_id":"<uuid>","churn":1}` with the header `Authorization: Bearer model-ops-local-demo` when using the default token. Resubmitting the same label is safe.
- `GET /readyz` returns the loaded model version and its `activation_id` when ready. `GET /metrics` exposes model and inference metrics for Prometheus.

```sh
docker compose exec -T runner python -m model_ops bootstrap
docker compose exec -T runner python -m model_ops monitor
docker compose exec -T runner python -m model_ops rollback --activation <activation_id>
docker compose down
```

If the first bootstrap fails its serving check, rerun it with `--attempt 2` after fixing the underlying issue. `docker compose down` preserves model, database, and dashboard volumes.

## Testing and releases

```sh
uv sync --locked
uv run --locked ruff check model_ops tests
uv run --locked python -m pytest -m "not stack"
```

GitHub Actions builds the app image, runs the public-data replay in Compose, and checks the serving API, registry, and dashboard. On `v*` tags it publishes the tested image to `ghcr.io/<owner>/<repository>` with the release tag and a `sha-<commit>` tag. Set `MODELOPS_IMAGE=ghcr.io/<owner>/<repository>:<tag>` in `.env` to pull and run a release.

```sh
docker compose pull
docker compose up --no-build --wait
```
