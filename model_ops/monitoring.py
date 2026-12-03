from collections import Counter

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.metrics import ValueDrift
from sklearn.metrics import average_precision_score

from model_ops.config import MIN_CLASS_COUNT, MIN_LABEL_COVERAGE, ROLLBACK_GAIN, WINDOW_SIZE
from model_ops.schema import CATEGORICAL, FEATURE_NAMES, NUMERICAL, feature_frame
from model_ops.training import probabilities

NUMERICAL_CUTOFF = 0.01
CATEGORICAL_CUTOFF = 0.10
MIN_DRIFTED = 3


def measure_drift(current: pd.DataFrame, reference: pd.DataFrame):
    definition = DataDefinition(
        numerical_columns=list(NUMERICAL), categorical_columns=list(CATEGORICAL)
    )
    metrics = [
        *(ValueDrift(column=name, method="ks", threshold=NUMERICAL_CUTOFF) for name in NUMERICAL),
        *(
            ValueDrift(column=name, method="jensenshannon", threshold=CATEGORICAL_CUTOFF)
            for name in CATEGORICAL
        ),
    ]
    snapshot = Report(metrics).run(
        current_data=Dataset.from_pandas(current, data_definition=definition),
        reference_data=Dataset.from_pandas(reference, data_definition=definition),
    )
    scores = {
        name: float(metric["value"])
        for name, metric in zip(FEATURE_NAMES, snapshot.dict()["metrics"], strict=True)
    }
    changed = [
        name
        for name in FEATURE_NAMES
        if (
            scores[name] < NUMERICAL_CUTOFF
            if name in NUMERICAL
            else scores[name] >= CATEGORICAL_CUTOFF
        )
    ]
    return snapshot, {
        "feature_scores": scores,
        "drifted_features": changed,
        "drift_share": len(changed) / len(FEATURE_NAMES),
        "drifted": len(changed) >= MIN_DRIFTED,
    }


def eligible_labels(rows: list[dict]) -> list[dict] | None:
    labeled = [row for row in rows if row["churn"] is not None]
    counts = Counter(row["churn"] for row in labeled)
    if len(labeled) >= WINDOW_SIZE * MIN_LABEL_COVERAGE and all(
        counts[label] >= MIN_CLASS_COUNT for label in (0, 1)
    ):
        return labeled
    return None


def evaluate_quality(rows: list[dict], previous_pipeline) -> dict:
    labels = [row["churn"] for row in rows]
    active_ap = float(average_precision_score(labels, [row["probability"] for row in rows]))
    previous_ap = None
    if previous_pipeline is not None:
        features = feature_frame([row["features"] for row in rows])
        previous_ap = float(
            average_precision_score(labels, probabilities(previous_pipeline, features))
        )
    return {"active_ap": active_ap, "previous_ap": previous_ap, "label_count": len(rows)}


def quality_rollback_needed(windows: list[dict]) -> bool:
    if len(windows) != 2:
        return False
    for window in windows:
        quality = window["quality"]
        if not quality or quality["previous_ap"] is None:
            return False
        if quality["previous_ap"] - quality["active_ap"] + 1e-12 < ROLLBACK_GAIN:
            return False
    return True
