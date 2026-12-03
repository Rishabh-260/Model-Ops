import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "customer-churn"
SEED = 42
WINDOW_SIZE = 200
MIN_LABEL_COVERAGE = 0.90
MIN_CLASS_COUNT = 10
PROMOTION_GAIN = 0.02
ROLLBACK_GAIN = 0.03
READY_TIMEOUT = 60


@dataclass(frozen=True)
class Settings:
    database_url: str = "postgresql://modelops:modelops@localhost:5432/modelops"
    tracking_uri: str = "http://localhost:5000"
    api_url: str = "http://localhost:8000"
    labels_token: str = "model-ops-local-demo"
    dataset: Path = PROJECT_ROOT / "data" / "iranian-churn.csv"
    optuna_trials: int = 12

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            database_url=os.getenv("MODELOPS_DATABASE_URL", cls.database_url),
            tracking_uri=os.getenv("MLFLOW_TRACKING_URI", cls.tracking_uri),
            api_url=os.getenv("MODELOPS_API_URL", cls.api_url),
            labels_token=os.getenv("MODELOPS_LABELS_TOKEN", cls.labels_token),
            dataset=Path(os.getenv("MODELOPS_DATASET", str(cls.dataset))),
            optuna_trials=int(os.getenv("MODELOPS_OPTUNA_TRIALS", str(cls.optuna_trials))),
        )
